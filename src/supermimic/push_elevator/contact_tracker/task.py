"""Final-contact Mani task and physically sourced PSPI resets."""

import json
import math
from typing import ClassVar, NamedTuple

import torch
from unilab.utils.math import quat_apply, quat_apply_inverse

from ..climbing import command_limits
from ..teacher import flatten_history, proprio_frame
from ..unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from ..unilab.task import TaskState, rotate_inverse
from .data import SLOPES
from .pspi import NODES, OUTCOMES, PSPI

AUDIT_GEOMS = (
    "robot/Head_upper_collision",
    "robot/Head_lower_collision",
    *(
        f"robot/{leg}_{part}_collision"
        for leg in ("FL", "FR", "RL", "RR")
        for part in ("calf", "calflower", "calflower1")
    ),
)
ACTOR_GROUPS = ("proprio", "linear_velocity", "position", "normal", "actual")
STEP_METRICS = (
    "foot_error_m",
    "front_error_m",
    "rear_error_m",
    "operation_gap_m",
    "forward_m",
    "pitch_change_deg",
    "joint_clip",
    "target_jump_rad",
)
TASK_REWARDS = (
    "approach",
    "approach_progress",
    "front_reach",
    "rear_reach",
    "contact",
    "dual",
    "stable",
    "posture",
)


class ResidualTargets(NamedTuple):
    lower: torch.Tensor
    upper: torch.Tensor
    default: torch.Tensor
    scale: torch.Tensor

    def encode(self, target):
        return (target - self.default) / self.scale

    def decode(self, action):
        return (self.default + self.scale * action).clamp(self.lower, self.upper)


def operation_gap(x, front_x):
    # A broad support region centered behind the front goal, in the toe frame.
    center = front_x - 0.31
    return (abs(x - center) - 0.10).clamp_min(0)


def final_contact_rewards(
    gap, previous_gap, distance, front, rear, stable_quality, joint_error, cfg, dt
):
    dual = front.all(-1) & rear.all(-1)
    proximity = (-distance / cfg["reach_sigma_m"]).exp()
    contact = front * (
        1 + cfg["contact_alpha"] * (-distance[..., :2] / cfg["contact_sigma_m"]).exp()
    )
    return (
        cfg["approach"] * (-(gap / cfg["approach_sigma_m"]).square()).exp(),
        cfg["approach_progress"] * ((previous_gap - gap) / dt).clamp(-0.65, 0.65) * ~dual,
        cfg["reach"] * proximity[..., :2].mean(-1),
        cfg["rear_reach"] * proximity[..., 2:].mean(-1),
        cfg["contact"] * contact.mean(-1),
        cfg["dual"] * dual,
        cfg["stable"] * dual * stable_quality,
        cfg["posture"] * front.all(-1) * (-joint_error / cfg["posture_sigma_rad"] ** 2).exp(),
    )


class ContactTrackerTask(TaskState):
    OBS_WIDTHS: ClassVar = dict(
        zip((*ACTOR_GROUPS, "privileged"), (210, 3, 12, 12, 8, 25), strict=True)
    )

    def __init__(self, env, model, *args, tracker, data_path, evaluation=None, **kwargs):
        super().__init__(env, model, *args, **kwargs)
        self.tracker = tracker
        self.mode.fill_(True)
        limits = command_limits(model, self, tracker["joint_margin_rad"])
        self.targets = ResidualTargets(
            *limits, self.default, torch.full_like(self.default, tracker["action_scale_rad"])
        )
        self.audit_cols = self._index(
            [
                int(model.sensor(f"audit_{i}_{j}").adr[0])
                for i in range(2)
                for j in range(len(AUDIT_GEOMS))
            ]
        )
        goal_data = json.loads(data_path.read_text())
        self.standing_pose = self.default.new_tensor(goal_data["standing_pose"])
        bank = goal_data["slopes"]
        if tuple(row["slope"] for row in bank) != SLOPES:
            raise ValueError("Goal bank must cover every slope in order")
        self.goal_row = []
        records = []
        for row in bank:
            starts = len(records)
            records.extend(row["goals"])
            if len(records) == starts or any(
                r["hold"]["stable_seconds"] < 5 or r["hold"]["collision"] for r in row["goals"]
            ):
                raise ValueError(f"Unvalidated terminal goal at {row['slope']} degrees")
            self.goal_row.append((starts, len(records) - starts))
        self.goal_start = self._index([row[0] for row in self.goal_row])
        self.goal_count = self._index([row[1] for row in self.goal_row])
        self.positions, self.normals, self.references = (
            self.default.new_tensor([r[k] for r in records]) for k in ("goal", "normal", "pose")
        )
        self.goal = torch.zeros_like(self.rows)
        self.group = torch.zeros_like(self.rows)
        self.age = torch.zeros_like(self.rows)
        self.node = torch.zeros_like(self.rows)
        self.peak = torch.zeros_like(self.rows)
        self.hold_peak_steps = torch.zeros_like(self.rows)
        self.hold_steps = round(5 / self.dt)
        self.engaged = torch.zeros_like(self.mode)
        self.dual_engaged = torch.zeros_like(self.mode)
        self.head_hit = torch.zeros_like(self.mode)
        self.calf_hit = torch.zeros_like(self.mode)
        self.ended_collision = torch.zeros_like(self.mode)
        self.completed = torch.zeros_like(self.mode)
        self.timed_out = torch.zeros_like(self.mode)
        self.needs_restore = torch.zeros_like(self.mode)
        self.saved_force = torch.zeros_like(self.contact_force)
        self.previous_gap = torch.zeros_like(self.slip)
        self.start_x = torch.zeros_like(self.slip)
        self.start_pitch = torch.zeros_like(self.slip)
        self.initial_foot_gap = torch.zeros_like(self.slip)
        self.start_near = torch.zeros_like(self.mode)
        self.near_distances = self.default.new_tensor(tracker["near_stand_distance_m"])
        self.precise_hold = torch.zeros_like(self.rows)
        self.reached_precision = torch.zeros_like(self.mode)
        self.stage_reward = torch.zeros_like(self.slip)
        self.target_change = torch.zeros_like(self.previous_target)
        self.clipped = torch.zeros_like(self.previous_target, dtype=torch.bool)
        self.last_episode = self.default.new_zeros((self.n, len(OUTCOMES)))
        self.episode_count = torch.zeros_like(self.rows)
        self.control_step = 0
        self.update = 0
        self.evaluation = evaluation
        level, node = evaluation[:2] if evaluation is not None else (None, None)
        self.evaluation_spawn = (
            evaluation[2] if evaluation is not None and len(evaluation) > 2 else "mixed"
        )
        self.pspi = PSPI(
            len(SLOPES), self.n, tracker["pspi"], self.device, self.generator, level, node
        )
        self.standing_outcomes = self.default.new_zeros((len(SLOPES) * 2, len(OUTCOMES)))
        self.standing_steps = torch.zeros(len(SLOPES) * 2, dtype=torch.long, device=self.device)
        self.episode_start_near = torch.zeros_like(self.mode)
        self.step_sums = self.default.new_zeros((self.pspi.groups, len(STEP_METRICS)))
        self.window_steps_by_group = torch.zeros_like(self.pspi.steps)
        self.reward_names = (
            *TASK_REWARDS,
            "success",
            "action_rate",
            "power",
            "limits",
            "slip",
            "safety",
            "timeout",
        )
        self.reward_sums = self.default.new_zeros((self.pspi.groups, len(self.reward_names)))
        self.terminal_goal = torch.zeros_like(self.rows)
        self.terminal_node = torch.zeros_like(self.rows)
        self.terminal_contact = torch.zeros_like(self.contact_force[:, 0, :, 0], dtype=torch.bool)

    def set_training_update(self, update):
        self.update = update

    def curriculum_state(self):
        return {"pspi": self.pspi.state_dict(), "control_step": self.control_step}

    def restore_curriculum(self, state):
        self.pspi.load(state["pspi"])
        self.control_step = state["control_step"]
        self.age.zero_()

    def contact_status(self):
        ramp = (self.contact_force[:, 1] * self.normals[self.goal, :1]).sum(-1)
        return self.contact_force[:, 0, :, 2], ramp

    def measure(self, *, interval_events=False, record_events=True):
        data = (
            torch.from_numpy(self.cpu_sensors.read())
            if self.cpu_sensors is not None
            else self.env.backend.get_state_views("sensordata", device=self.device)["sensordata"]
        )
        pair = data.index_select(1, self.contact_columns).view(self.n, 2, 4, 4)
        if record_events:
            terrain = data.index_select(1, self.total_columns)
            self.substep_collision |= ((terrain - pair[..., 0].sum(-1)) > 0.5).any(-1) | (
                data[:, self.self_contact] > 0.5
            )
            audit = data.index_select(1, self.audit_cols).view(self.n, 2, len(AUDIT_GEOMS)) > 0.5
            self.head_hit |= audit[:, :, :2].any(dim=(1, 2))
            self.calf_hit |= audit[:, :, 2:].any(dim=(1, 2))
        if not interval_events:
            self.contact_force.copy_(pair[..., 1:])
            self.torque.copy_(data.index_select(1, self.torque_columns))

    def reset(self, rows):
        self.finish_episodes(rows[self.age[rows] > 0])
        ps = self.pspi
        nodes = len(NODES)
        group = ps.proposed[rows]
        level = group // nodes
        from_pool = (group % nodes > 0) & (ps.count[group] > 0)
        group = torch.where(from_pool, group, level * nodes)
        self.group[rows] = group
        self.terrain_level[rows] = level
        if self.fixture_rows is not None:
            indices = level if self.evaluation is None else torch.zeros_like(level)
            self.fixture_rows.write(rows, self.bank, indices, self.mode[rows])
        ps.resets.index_add_(0, group, torch.ones_like(group))
        goals = self.goal_start[level] + (self._rand(len(rows)) * self.goal_count[level]).long()
        state = self.default.new_zeros((len(rows), 37))
        lo, hi = self.tracker["stand_distance_m"]
        near = (self._rand(len(rows)) < self.tracker["near_stand_fraction"]) & ~from_pool
        if self.evaluation_spawn != "mixed":
            near = ~from_pool if self.evaluation_spawn == "near" else torch.zeros_like(near)
        near_lo, near_hi = self.near_distances[level].unbind(-1)
        draw = self._rand(len(rows))
        state[:, 0] = -torch.where(near, torch.lerp(near_lo, near_hi, draw), lo + draw * (hi - lo))
        self.start_near[rows] = near
        state[:, 1:19] = self.standing_pose[1:]
        target = self.default.expand(len(rows), 12).clone()
        history = (
            proprio_frame(state, self.default, torch.zeros_like(target), torch.zeros_like(target))[
                :, None
            ]
            .expand(-1, 5, -1)
            .clone()
        )
        force = self.contact_force.new_zeros((len(rows), 2, 4, 3))
        source = from_pool.nonzero().flatten()
        if len(source):
            groups = group[source]
            slot = (self._rand(len(source)) * ps.count[groups].clamp_max(ps.capacity)).long()
            for name, dest in (
                ("state", state),
                ("history", history),
                ("target", target),
                ("force", force),
                ("goal", goals),
            ):
                dest[source] = ps.pool[name][groups, slot]
        self.goal[rows] = goals
        self.write_snapshot(rows, state, history, target, force)
        self.node[rows] = group % nodes
        self.peak[rows] = self.node[rows]
        for value in (
            self.age,
            self.hold,
            self.hold_peak_steps,
            self.precise_hold,
            self.reached_precision,
            self.engaged,
            self.dual_engaged,
            self.completed,
            self.timed_out,
            self.fall,
            self.substep_collision,
            self.head_hit,
            self.calf_hit,
        ):
            value[rows] = 0

    def write_snapshot(self, rows, state, history, target, force):
        root = self.default.new_zeros((self.n, 13))
        root[:, 3] = 1
        root[rows, :7], root[rows, 7:10] = state[:, :7], state[:, 19:22]
        root[rows, 10:13] = quat_apply(state[:, 3:7], state[:, 22:25])
        joints, velocity = (self.default.new_zeros((self.n, 12)) for _ in range(2))
        joints[rows], velocity[rows] = state[:, 7:19], state[:, 25:]
        mask = torch.zeros_like(self.mode)
        mask[rows] = True
        self.env.scene["robot"].write_motion_state_tensor_to_sim(
            root_state=root, position=joints, velocity=velocity, reset_mask=mask
        )
        self.history[rows] = history
        self.previous_target[rows] = target
        self.executed_action[rows] = self.targets.encode(target)
        self.action[rows] = self.executed_action[rows]
        self.saved_force[rows] = force
        self.needs_restore[rows] = True

    def refresh_contacts_on_reset(self):
        rows = self.needs_restore.nonzero().flatten()
        self.env._control.index_copy_(
            0, rows, self.previous_target[rows].index_select(1, self.actuator_order)
        )
        self.measure(record_events=False)
        ps = rows[self.group[rows] % len(NODES) > 0]
        self.contact_force[ps] = self.saved_force[ps]
        state = self.pose_state()
        self.start_x[rows] = state[rows, 0]
        self.start_pitch[rows] = self.pitch(state[rows])
        self.previous_gap[rows] = self.gap(state)[rows]
        self.initial_foot_gap[rows] = self.foot_gap(go2_feet_world(state)[0])[rows]
        self.needs_restore.zero_()

    def prepare_action(self, actions):
        self.action.copy_(actions)
        raw = self.default + self.targets.scale * actions
        target = self.targets.decode(actions)
        self.clipped.copy_(raw != target)
        self.target_change.copy_(target - self.previous_target)
        self.previous_target.copy_(target)
        self.executed_action.copy_(self.targets.encode(target))
        for field in (self.substep_collision, self.head_hit, self.calf_hit):
            field.zero_()

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        quat = state[:, 3:7]
        ground, ramp = self.contact_status()
        forces = rotate_inverse(quat, self.contact_force.flatten(1, 2)).flatten(1) / 100
        time_left = (1 - self.age.float() / self.env.max_episode_length).clamp(0, 1)
        return (
            flatten_history(self.history),
            quat_apply_inverse(quat, state[:, 19:22]),
            rotate_inverse(quat, self.positions[self.goal] - state[:, None, :3]).flatten(1),
            rotate_inverse(quat, self.normals[self.goal]).flatten(1),
            torch.cat((ground > 0.1, ramp > 0.1), dim=-1).float(),
            torch.cat((forces, time_left[:, None]), dim=-1),
        )

    @staticmethod
    def pitch(state):
        w, x, y, z = state[:, 3:7].unbind(-1)
        return (2 * (w * y - z * x)).clamp(-1, 1).asin()

    def gap(self, state):
        return operation_gap(state[:, 0], self.positions[self.goal, :2, 0].mean(-1))

    @staticmethod
    def foot_gap(feet):
        # All courses share the same toe origin and approach direction.
        return (-feet[:, :2, 0] - GO2_FOOT_RADIUS).clamp_min(0).mean(-1)

    def fallen(self):
        self.measure()
        state = self.pose_state()
        goal, normal = self.positions[self.goal], self.normals[self.goal]
        feet, velocity = go2_feet_world(state)
        distance = (feet - GO2_FOOT_RADIUS * normal - goal).norm(dim=-1)
        ground, ramp = self.contact_status()
        upright = 1 - 2 * state[:, 4:6].square().sum(-1)
        self.fall.copy_((state[:, 2] < 0.17) | (upright < math.cos(math.radians(105))))
        safe = ~(self.fall | self.substep_collision)
        self.ended_collision.copy_(self.substep_collision)
        axis = torch.where((ramp > 0.1)[..., None], self.normals[self.goal, :1], self.up)
        slip = (velocity - (velocity * axis).sum(-1, keepdim=True) * axis).norm(dim=-1)
        actual = (ground > 0.1) | (ramp > 0.1)
        mean_slip = (slip * actual).sum(-1) / actual.sum(-1).clamp_min(1)
        first = ramp[:, :2] >= self.tracker["front_load_n"]
        rear = ground[:, 2:] >= self.tracker["rear_load_n"]
        dual_support = first.all(-1) & rear.all(-1)
        exact = (distance <= self.tracker["position_tolerance_m"]).all(-1)
        stable = (
            dual_support
            & safe
            & (slip.amax(-1) < self.tracker["slip_mps"])
            & (state[:, 19:22].norm(dim=-1) < self.tracker["base_speed_mps"])
            & (state[:, 22:25].norm(dim=-1) < self.tracker["angular_speed_rad_s"])
        )
        self.engaged |= first.any(-1) & safe
        self.dual_engaged |= first.all(-1) & safe
        self.hold.copy_((self.hold + 1) * stable)
        self.hold_peak_steps.copy_(torch.maximum(self.hold, self.hold_peak_steps))
        self.completed.copy_(self.hold >= self.hold_steps)
        self.precise_hold.copy_((self.precise_hold + 1) * stable * exact)
        self.reached_precision |= self.precise_hold >= self.hold_steps
        self.current_state.copy_(state)
        self.age += 1
        self.timed_out.copy_((self.age >= self.env.max_episode_length) & safe & ~self.completed)
        done = ~safe | self.completed | self.timed_out
        gap = self.gap(state)
        target_joints = self.references[self.goal, 7:]
        joint_error = (state[:, 7:19] - target_joints).square().mean(-1)
        speed = state[:, 19:22].norm(dim=-1)
        spin = state[:, 22:25].norm(dim=-1)
        quality = (
            -(slip.amax(-1) / self.tracker["slip_mps"]).square()
            - (speed / self.tracker["base_speed_mps"]).square()
            - (spin / self.tracker["angular_speed_rad_s"]).square()
        ).exp()
        quality *= 0.5 + 0.5 * (self.hold.float() * self.dt).clamp(0, 1)
        q = state[:, 7:19]
        limits = (self.soft[:, 0] - q).clamp_min(0) + (q - self.soft[:, 1]).clamp_min(0)
        w = self.tracker["rewards"]
        task_terms = final_contact_rewards(
            gap, self.previous_gap, distance, first, rear, quality, joint_error, w, self.dt
        )
        self.previous_gap.copy_(gap)
        terms = torch.stack(
            (
                *(value * safe * self.dt for value in task_terms),
                w["success"] * self.completed,
                -w["action_rate"] * self.target_change.square().mean(-1) * self.dt,
                -w["power"] * (self.torque * state[:, 25:]).abs().sum(-1) * self.dt,
                -w["limits"] * limits.sum(-1) * self.dt,
                -w["slip"] * mean_slip * self.dt,
                -w["safety"] * ~safe,
                -w["timeout"] * self.timed_out,
            ),
            dim=-1,
        )
        self.stage_reward.copy_(terms.sum(-1))
        self.reward_sums.index_add_(0, self.group, terms)
        self.window_steps_by_group.index_add_(0, self.group, torch.ones_like(self.group))
        standing = (self.group % len(NODES) == 0).long()
        self.standing_steps.index_add_(
            0, 2 * self.terrain_level + (~self.start_near).long(), standing
        )
        forward = state[:, 0] - self.start_x
        pitch_change = (self.pitch(state) - self.start_pitch).abs().rad2deg()
        self.step_sums.index_add_(
            0,
            self.group,
            torch.stack(
                (
                    distance.mean(-1),
                    distance[:, :2].mean(-1),
                    distance[:, 2:].mean(-1),
                    gap,
                    forward,
                    pitch_change,
                    self.clipped.float().mean(-1),
                    self.target_change.abs().mean(-1),
                ),
                dim=-1,
            ),
        )
        # Classification uses measured contacts and motion as well as distance.
        loaded = torch.cat((first, ground[:, 2:] >= self.tracker["rear_load_n"]), dim=-1)
        toe_gap = self.foot_gap(feet)
        moved = (forward > 0.045) | (self.initial_foot_gap - toe_gap > 0.055)
        approach = moved & (toe_gap < 0.23) & (actual.sum(-1) >= 2)
        adjust = (
            approach & (toe_gap < 0.13) & rear.all(-1) & ((forward > 0.08) | (pitch_change > 5))
        )
        self.node.copy_(approach.long())
        self.node.masked_fill_(adjust, 2)
        self.node.masked_fill_(first.any(-1) & loaded[:, 2:].any(-1), 3)
        self.node.masked_fill_(loaded.all(-1), 4)
        self.node.masked_fill_(self.hold >= round(2 / self.dt), 5)
        self.peak.copy_(torch.maximum(self.peak, self.node * safe))
        if self.evaluation is not None:
            self.terminal_goal.copy_(self.goal)
            self.terminal_node.copy_(self.node)
            self.terminal_contact.copy_(actual)
        frame = proprio_frame(
            state, self.default, self.executed_action, torch.zeros_like(self.executed_action)
        )
        self.history.copy_(torch.cat((self.history[:, 1:], frame[:, None]), dim=1))
        self.control_step += 1
        if self.evaluation is None and self.control_step % 8 == 0:
            valid = (
                ~done
                & (self.node > 0)
                & (self.age >= self.tracker["pspi"]["min_age_steps"])
                & (self.age < self.env.max_episode_length - 8)
                & (actual.sum(-1) >= 2)
                & (state[:, 19:22].norm(dim=-1) < 1.5)
                & (state[:, 22:25].norm(dim=-1) < 4)
            )
            self.pspi.capture(
                self.terrain_level,
                self.node,
                valid,
                {
                    "state": state,
                    "history": self.history,
                    "target": self.previous_target,
                    "force": self.contact_force,
                    "goal": self.goal,
                    "level": self.terrain_level,
                    "node": self.node,
                },
                self.update,
            )
        return done

    def compute_reward(self):
        return self.stage_reward

    def finish_episodes(self, rows):
        if self.evaluation is not None:
            rows = rows[self.episode_count[rows] == 0]
        if not len(rows):
            return
        tallies = torch.stack(
            (
                torch.ones_like(rows),
                self.completed[rows],
                self.peak[rows] > self.group[rows] % len(NODES),
                self.engaged[rows],
                self.dual_engaged[rows],
                self.hold_peak_steps[rows] >= round(2 / self.dt),
                self.completed[rows],
                self.ended_collision[rows],
                self.head_hit[rows],
                self.calf_hit[rows],
                self.fall[rows],
                self.timed_out[rows],
                self.hold_peak_steps[rows] * self.dt,
                self.reached_precision[rows],
            ),
            dim=-1,
        ).float()
        self.last_episode[rows] = tallies
        self.episode_start_near[rows] = self.start_near[rows]
        standing = rows[(self.group[rows] % len(NODES)) == 0]
        standing_group = 2 * self.terrain_level[standing] + (~self.start_near[standing]).long()
        self.standing_outcomes.index_add_(
            0, standing_group, tallies[(self.group[rows] % len(NODES)) == 0]
        )
        self.episode_count[rows] += 1
        self.pspi.window.index_add_(0, self.group[rows], tallies)

    def climbing_metrics(self):
        ps = self.pspi
        window = ps.process(self.update + 1)
        ps.steps += self.window_steps_by_group
        steps, sums, rewards = (
            value.tolist()
            for value in (self.window_steps_by_group, self.step_sums, self.reward_sums)
        )
        sizes, proposed, totals, visits, resets = (
            ps.count.clamp_max(ps.capacity).tolist(),
            ps.proposed.bincount(minlength=ps.groups).tolist(),
            ps.totals.tolist(),
            ps.first_visit.tolist(),
            ps.resets.tolist(),
        )
        self.window_steps_by_group.zero_()
        self.step_sums.zero_()
        self.reward_sums.zero_()
        result = {
            "course/level": ps.frontier,
            "course/slope": SLOPES[ps.frontier],
            "course/streak": ps.streak,
        }
        count = max(sum(steps), 1)
        for i in range(ps.groups):
            if not any((steps[i], proposed[i], sizes[i], window[i, 0])):
                continue
            prefix = f"{SLOPES[i // len(NODES)]}deg/{NODES[i % len(NODES)]}"
            result.update(
                {f"{prefix}/{k}": float(v) for k, v in zip(OUTCOMES, window[i], strict=True)}
            )
            result.update(
                {
                    f"{prefix}/{k}": v / max(steps[i], 1)
                    for k, v in zip(STEP_METRICS, sums[i], strict=True)
                }
            )
            result.update(
                {
                    f"{prefix}/reward/{k}": v / max(steps[i], 1)
                    for k, v in zip(self.reward_names, rewards[i], strict=True)
                }
            )
            result.update(
                {
                    f"{prefix}/steps": steps[i],
                    f"{prefix}/step_share": steps[i] / count,
                    f"{prefix}/reset_count": resets[i],
                    f"{prefix}/pool_size": sizes[i],
                    f"{prefix}/allocated_worlds": proposed[i],
                    f"{prefix}/first_visit_update": visits[i],
                    f"{prefix}/success_rate": float(totals[i][1] / max(totals[i][0], 1)),
                    f"{prefix}/advance_rate": float(totals[i][2] / max(totals[i][0], 1)),
                    f"{prefix}/recent_failure": float(1 - ps.recent[i, 0]),
                    f"{prefix}/recent_advance": float(ps.recent[i, 1]),
                }
            )
        spawn_steps = self.standing_steps.tolist()
        for i, values in enumerate(self.standing_outcomes.tolist()):
            if spawn_steps[i] or values[0]:
                prefix = f"{SLOPES[i // 2]}deg/standing_{('near', 'far')[i % 2]}"
                result.update(
                    {f"{prefix}/{key}": value for key, value in zip(OUTCOMES, values, strict=True)}
                )
                result[f"{prefix}/steps"] = spawn_steps[i]
        self.standing_outcomes.zero_()
        self.standing_steps.zero_()
        return result
