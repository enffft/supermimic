"""State-driven Mani contact commands and rewards on GPU or CPU physics."""

import math
from typing import ClassVar, NamedTuple

import numpy as np
import torch
from unilab.utils.math import quat_apply, quat_apply_inverse

from ..climbing import command_limits
from ..teacher import flatten_history, proprio_frame
from ..unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from ..unilab.task import TaskState, rotate_inverse
from .data import EVENT_FIELDS, GROUPS, HOLD, PHASES

AUDIT_GEOMS = (
    "robot/Head_upper_collision",
    "robot/Head_lower_collision",
    *(
        f"robot/{leg}_{part}_collision"
        for leg in ("FL", "FR", "RL", "RR")
        for part in ("calf", "calflower", "calflower1")
    ),
)
ACTOR_GROUPS = (
    "proprio",
    "next_position",
    "next_normal",
    "next_time",
    "next_valid",
    "actual",
    "desired",
    "anchor",
    "anchor_normal",
    "linear_velocity",
)
OUTCOMES = (
    "episode",
    "first_front",
    "second_front",
    "stable_2s",
    "stable_5s",
    "success",
    "fall",
    "collision",
    "head_collision",
    "calf_collision",
    "timeout",
    "hold_peak_seconds",
)
STEP_METRICS = (
    "steps",
    "transfer_feet",
    "hold_feet",
    "target_error_m",
    "target_error_feet",
    "target_change_rad",
    "joint_clip_fraction",
    "slip_mps",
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


def local_goal(anchor, destination, normal, move, com, forward, lookahead):
    """Subdivide an out-of-range forward floor placement along its own ordered edge."""
    delta = destination - anchor
    length = delta.norm(dim=-1)
    along = ((anchor - com[:, None]) * forward[:, None]).sum(-1)
    step = (delta * forward[:, None]).sum(-1)
    # Reserve at least 6 cm on both sides. A short or lateral step keeps its plan point.
    smallest = 0.06 / length.clamp_min(0.12)
    fraction = ((lookahead - along) / step.clamp_min(1e-6)).maximum(smallest)
    local = move & (normal[..., 2] > 0.5) & (step > 0) & (length > 0.12) & (fraction < 1 - smallest)
    fraction = torch.where(local, fraction, 1.0)
    return anchor + fraction[..., None] * delta, local


def contact_terms(
    pending, old_contact, target_contact, surface_contact, reach_error, hold_error, cfg
):
    """Average each role over its own feet so the three supports cannot dilute Reach."""
    hold = ~pending | target_contact
    detach = pending & ~target_contact & ~old_contact
    reach = pending * (-reach_error / cfg["reach_sigma_m"]).exp()
    keep = hold & surface_contact
    score = keep * (1 + cfg["hold_alpha"] * (-hold_error / cfg["hold_sigma_m"]).exp())
    transfer_count = pending.sum(-1).clamp_min(1)
    return (
        detach.sum(-1) / transfer_count,
        reach.sum(-1) / transfer_count,
        score.sum(-1) / hold.sum(-1).clamp_min(1),
    )


class ContactTrackerTask(TaskState):
    OBS_WIDTHS: ClassVar = dict(
        zip((*ACTOR_GROUPS, "privileged"), (210, 12, 12, 4, 4, 4, 4, 12, 12, 3, 24), strict=True)
    )

    def __init__(self, env, model, *args, tracker, data_path, evaluation=None, variation=0.0):
        super().__init__(env, model, *args)
        self.tracker = tracker
        limits = command_limits(model, self, tracker["joint_margin_rad"])
        self.targets = ResidualTargets(
            limits.lower,
            limits.upper,
            self.default,
            torch.full_like(self.default, tracker["action_scale_rad"]),
        )
        self.mode.fill_(True)
        self.normal_wall = self.default.new_tensor((-1.0, 0.0, 0.0))
        self.audit_cols = self._index(
            [
                int(model.sensor(f"audit_{i}_{j}").adr[0])
                for i in range(self.contact_force.shape[1])
                for j in range(len(AUDIT_GEOMS))
            ]
        )
        self.com_col = int(model.sensor("robot_com").adr[0])
        self.contact_steps = round(tracker["contact_seconds"] / self.dt)
        self.stable_steps = round(5.0 / self.dt)
        self.mix = self.default.new_tensor(tracker["reset_mix"])
        if (
            self.mix.shape != (3,)
            or (self.mix < 0).any()
            or not torch.isclose(self.mix.sum(), self.mix.new_tensor(1.0))
        ):
            raise ValueError("Provide reset fractions for standing, transition, and final Hold")
        self.evaluation = evaluation
        self.variation = float(variation)
        with np.load(data_path, allow_pickle=False) as bank:
            self.labels = bank["labels"].tolist()
            self.events = {
                key: torch.as_tensor(bank[key], device=self.device, dtype=dtype)
                for key, dtype in zip(
                    EVENT_FIELDS,
                    (
                        torch.float32,
                        torch.float32,
                        torch.bool,
                        torch.float32,
                        torch.long,
                        torch.long,
                    ),
                    strict=True,
                )
            }
            if float(bank["action_scale_rad"]) != tracker["action_scale_rad"]:
                raise ValueError("Contact data was built for a different action scale")
            for name in ("lengths", "reset_sequence", "reset_cursor", "reset_group", "reset_route"):
                setattr(self, name, self._index(bank[name]))
            for name in (
                "reset_state",
                "reset_target",
                "reset_force",
                "reset_history",
                "reset_anchor",
                "reset_normal",
            ):
                setattr(self, name, self.default.new_tensor(bank[name]))
        if (
            not all(
                x.isfinite().all()
                for x in (self.reset_state, self.reset_target, self.reset_history, self.reset_force)
            )
            or (
                (self.reset_target < self.targets.lower) | (self.reset_target > self.targets.upper)
            ).any()
            or (self.reset_history[:, :, -12:].abs() > 1).any()
            or not torch.allclose(
                self.reset_history[:, -1, -12:], self.targets.encode(self.reset_target), atol=2e-6
            )
        ):
            raise ValueError("Invalid RSI state or physically re-encoded action history")
        self.pools = [
            [
                (self.reset_group.eq(i) & self.reset_route.eq(j)).nonzero().flatten()
                for j in ((0, 1) if i < 3 else (-1,))
            ]
            for i in range(len(GROUPS))
        ]
        if any(not len(pool) for pools in self.pools for pool in pools):
            raise ValueError("An expected reset pool is empty")

        def zeros(*dims, dtype=torch.float32):
            return torch.zeros(self.n, *dims, device=self.device, dtype=dtype)

        self.seq = zeros(dtype=torch.long)
        self.sample = zeros(dtype=torch.long)
        self.cursor = zeros(dtype=torch.long)
        self.group = zeros(dtype=torch.long)
        self.terrain_offset = zeros(4, 3)
        self.anchor = zeros(4, 3)
        self.normal = zeros(4, 3)
        self.goal = zeros(4, 3)
        self.goal_normal = zeros(4, 3)
        self.com = zeros(3)
        self.pending = zeros(4, dtype=torch.bool)
        self.waypoint = zeros(4, dtype=torch.bool)
        self.event_elapsed = zeros()
        self.event_run = zeros(4, dtype=torch.long)
        self.needs_goal = zeros(dtype=torch.bool)
        self.stable_run = zeros(dtype=torch.long)
        self.max_stable = zeros(dtype=torch.long)
        self.target_change = zeros(12)
        self.clipped = zeros(12, dtype=torch.bool)
        self.engaged = zeros(2, dtype=torch.bool)
        self.audit_latched = zeros(2, dtype=torch.bool)
        self.completed = zeros(dtype=torch.bool)
        self.timed_out = zeros(dtype=torch.bool)
        self.took_step = zeros(dtype=torch.bool)
        self.stage_reward = zeros()
        self.phase_seen = zeros(len(PHASES), dtype=torch.bool)
        self.phase_done = zeros(len(PHASES), dtype=torch.bool)
        self.phase_timed_out = zeros(len(PHASES), dtype=torch.bool)
        self.phase_time = zeros(len(PHASES))
        self.window_episodes = self.default.new_zeros(len(GROUPS), len(OUTCOMES))
        self.window_step_stats = self.default.new_zeros(len(GROUPS), len(STEP_METRICS))
        self.window_phase = self.default.new_zeros(len(GROUPS), len(PHASES), 4)
        self.window_rewards = self.default.new_zeros(len(GROUPS), len(tracker["rewards"]))
        self.last_episode = zeros(len(OUTCOMES))
        self.last_episode_id = zeros(dtype=torch.long)
        self.last_terms = {}
        self.best_score = {}

    def encode(self, target):
        return self.targets.encode(target)

    def set_training_update(self, update):
        pass

    def curriculum_state(self):
        return {"best_score": self.best_score}

    def restore_curriculum(self, state):
        self.best_score = state["best_score"]

    def _pick(self, count, group, right):
        left = self.pools[group][0]
        sample = self._rand(count)
        selected = left[(len(left) * sample).long()]
        if group < 3:
            other = self.pools[group][1]
            selected = torch.where(right, other[(len(other) * sample).long()], selected)
        return selected

    def reset(self, rows):
        self.finish_episodes(rows[self.took_step[rows]])
        count = len(rows)
        right = self._rand(count) < 0.5
        if self.evaluation:
            group = GROUPS.index(self.evaluation)
            reset = self._pick(count, group, right)
        else:
            draw = self._rand(count)
            split = self.mix[0] + 0.5 * self.mix[1]
            group = (
                (draw >= self.mix[0]).long() + (draw >= split) + (draw >= self.mix[0] + self.mix[1])
            )
            reset = torch.zeros_like(rows)
            for g in range(len(GROUPS)):
                reset = torch.where(group == g, self._pick(count, g, right), reset)
        self.sample[rows] = reset
        self.group[rows] = self.reset_group[reset]
        self.seq[rows] = self.reset_sequence[reset]
        self.cursor[rows] = self.reset_cursor[reset]
        state = self.reset_state[reset].clone()
        self.terrain_offset[rows] = 0
        lateral = (2 * self._rand(count) - 1) * self.variation
        self.terrain_offset[rows, :, 1] = lateral[:, None]
        state[:, 1] += lateral
        root = self.default.new_zeros(self.n, 13)
        root[:, 3] = 1.0
        joints = self.default.new_zeros(self.n, 12)
        velocity = torch.zeros_like(joints)
        root[rows, :7], root[rows, 7:10] = state[:, :7], state[:, 19:22]
        root[rows, 10:13] = quat_apply(state[:, 3:7], state[:, 22:25])
        joints[rows], velocity[rows] = state[:, 7:19], state[:, 25:]
        mask = torch.zeros_like(self.mode)
        mask[rows] = True
        self.env.scene["robot"].write_motion_state_tensor_to_sim(
            root_state=root,
            position=joints,
            velocity=velocity,
            reset_mask=mask,
        )
        self.previous_target[rows] = self.reset_target[reset]
        self.history[rows] = self.reset_history[reset]
        self.executed_action[rows] = self.history[rows, -1, -12:]
        self.action[rows] = self.executed_action[rows]
        self.anchor[rows] = self.reset_anchor[reset] + self.terrain_offset[rows]
        self.normal[rows] = self.reset_normal[reset]
        self.needs_goal[rows] = True
        for name in (
            "stable_run",
            "max_stable",
            "engaged",
            "took_step",
            "audit_latched",
            "completed",
            "timed_out",
            "fall",
            "substep_collision",
            "contact_force",
            "phase_seen",
            "phase_done",
            "phase_timed_out",
            "phase_time",
        ):
            getattr(self, name)[rows] = 0

    def prepare_action(self, actions):
        self.action.copy_(actions)
        raw_target = self.default + self.targets.scale * actions
        command = raw_target.clamp(self.targets.lower, self.targets.upper)
        self.clipped.copy_(raw_target != command)
        self.target_change.copy_(command - self.previous_target)
        self.previous_target.copy_(command)
        self.executed_action.copy_(self.encode(command))
        self.substep_collision.zero_()
        self.audit_latched.zero_()

    def measure(self, *, interval_events=False, record_events=True):
        data = (
            torch.from_numpy(self.cpu_sensors.read())
            if self.cpu_sensors is not None
            else self.env.backend.get_state_views("sensordata", device=self.device)["sensordata"]
        )
        pair = data.index_select(1, self.contact_columns).view(self.n, -1, 4, 4)
        count = pair[..., 0]
        terrain = data.index_select(1, self.total_columns)
        collision = (
            ((terrain - count.sum(-1)) > 0.5).any(-1)
            | (count[:, 1, 2:] > 0.5).any(-1)
            | (count[:, 2:] > 0.5).any(dim=(1, 2))
            | (data[:, self.self_contact] > 0.5)
        )
        if record_events:
            audit = data.index_select(1, self.audit_cols).view(self.n, -1, len(AUDIT_GEOMS)) > 0.5
            self.audit_latched[:, 0] |= audit[:, :, :2].any(dim=(1, 2))
            self.audit_latched[:, 1] |= audit[:, :, 2:].any(dim=(1, 2))
            self.substep_collision |= collision
        if not interval_events:
            self.com.copy_(data[:, self.com_col : self.com_col + 3])
            self.contact_force.copy_(pair[..., 1:])
            self.torque.copy_(data.index_select(1, self.torque_columns))

    def refresh_contacts_on_reset(self):
        self.measure(record_events=False)
        rows = self.needs_goal.nonzero().flatten()
        # Match JointTargets.apply_actions and keep reset row indices on the sim device.
        controls = self.previous_target[rows].index_select(1, self.actuator_order)
        self.env._control.index_copy_(0, rows, controls)
        # The reset-time forward pass has no preceding PD action. Restore the
        # physical contact readings paired with the recovered sampling state.
        self.contact_force[rows, :2] = self.reset_force[self.sample[rows]]
        self._load_goal(self.needs_goal, self.pose_state()[:, 3:7])
        self.needs_goal.zero_()

    def _load_goal(self, rows, quat, retry=None):
        selected = self.seq, self.cursor
        move = self.events["move"][selected]
        if retry is not None:
            move = move & (~retry.any(-1, keepdim=True) | retry)
        position = self.events["position"][selected] + self.terrain_offset
        normal = self.events["normal"][selected]
        forward = quat_apply(quat, self.normal_wall.neg().expand_as(self.com))
        heading = torch.nn.functional.normalize(forward[:, :2], dim=-1)
        heading = torch.cat((heading, torch.zeros_like(heading[:, :1])), dim=-1)
        destination, waypoint = local_goal(
            self.anchor,
            position,
            normal,
            move,
            self.com,
            heading,
            self.tracker["local_lookahead_m"],
        )
        change = rows[:, None] & move
        reset = rows[:, None]
        self.goal.copy_(
            torch.where(
                change[..., None],
                destination,
                torch.where(reset[..., None], self.anchor, self.goal),
            )
        )
        self.goal_normal.copy_(
            torch.where(
                change[..., None],
                normal,
                torch.where(reset[..., None], self.normal, self.goal_normal),
            )
        )
        self.pending.copy_(torch.where(reset, move, self.pending))
        self.waypoint.copy_(torch.where(reset, waypoint, self.waypoint))
        self.event_elapsed.masked_fill_(rows, 0)
        self.event_run.masked_fill_(reset, 0)

    def _frame(self):
        stage = self.events["stage"][self.seq, self.cursor]
        nominal = self.events["duration"][self.seq, self.cursor]
        return {
            "anchor": self.anchor,
            "normal": self.normal,
            "next_position": self.goal,
            "next_normal": self.goal_normal,
            "desired": ~self.pending,
            "valid": torch.ones_like(self.pending),
            "next_time": (nominal - self.event_elapsed).clamp_min(0)[:, None] * self.pending,
            "stage": stage,
        }

    def contact_status(self):
        ground = self.contact_force[:, 0, :, 2] > 0.1
        wall_load = self.contact_force[:, 1] @ self.normal_wall
        return ground | (wall_load > 0.1), ground, wall_load

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        root, quat = state[:, None, :3], state[:, 3:7]
        frame = self._frame()
        actual, _, _ = self.contact_status()
        return (
            flatten_history(self.history),
            rotate_inverse(quat, frame["next_position"] - root).flatten(1),
            rotate_inverse(quat, frame["next_normal"]).flatten(1),
            (frame["next_time"] / self.tracker["timing_horizon_s"]).clamp_max(1),
            frame["valid"].float(),
            actual.float(),
            frame["desired"].float(),
            rotate_inverse(quat, frame["anchor"] - root).flatten(1),
            rotate_inverse(quat, frame["normal"]).flatten(1),
            quat_apply_inverse(quat, state[:, 19:22]),
            torch.cat(
                (
                    rotate_inverse(quat, self.contact_force[:, 0]).flatten(1) / 100,
                    rotate_inverse(quat, self.contact_force[:, 1]).flatten(1) / 100,
                ),
                -1,
            ),
        )

    def fallen(self):
        # UniLab queries termination before reward; score the pre-transition command once.
        self.measure()
        state = self.pose_state()
        upright = 1 - 2 * state[:, 4:6].square().sum(-1)
        self.fall.copy_((state[:, 2] < 0.17) | (upright < math.cos(math.radians(105))))
        self._score_step(state)
        return self.fall | self.substep_collision | self.timed_out | self.completed

    def _score_step(self, state):
        self.current_state.copy_(state)
        frame = self._frame()
        stage = frame["stage"]
        hold_phase = stage == HOLD
        feet, velocity = go2_feet_world(state)
        actual, ground, wall_load = self.contact_status()
        minimum_force = self.cfg["mani"]["minimum_normal_force"]
        wall = wall_load >= minimum_force
        old_wall = self.normal[..., 0] < -0.5
        next_wall = self.goal_normal[..., 0] < -0.5
        old_error = (feet - GO2_FOOT_RADIUS * self.normal - self.anchor).norm(dim=-1)
        goal_error = (feet - GO2_FOOT_RADIUS * self.goal_normal - self.goal).norm(dim=-1)
        tolerance = self.tracker["position_tolerance_m"]
        old_contact = torch.where(old_wall, wall_load > 0.1, ground) & (old_error <= tolerance)
        loaded = torch.where(next_wall, wall, ground) & (goal_error <= tolerance)
        safe = ~(self.fall | self.substep_collision)
        pending = self.pending
        qualified = pending & loaded & safe[:, None]
        self.event_run.copy_((self.event_run + 1) * qualified)
        landed = self.event_run >= self.contact_steps
        hold_error = torch.where(qualified, goal_error, old_error)
        surface = torch.where(torch.where(qualified, next_wall, old_wall), wall_load > 0.1, ground)
        detach, reach, hold = contact_terms(
            pending,
            old_contact,
            qualified,
            surface,
            goal_error,
            hold_error,
            self.tracker,
        )
        # Real load outcomes remain visible even during a candidate transition.
        front = wall[:, :2] & safe[:, None]
        self.engaged[:, 0] |= front.any(-1)
        self.engaged[:, 1] |= front.all(-1) & ground[:, 2:].all(-1)
        actual_axis = torch.where((wall_load > 0.1)[..., None], self.normal_wall, self.up)
        slip = (velocity - (velocity * actual_axis).sum(-1, keepdim=True) * actual_axis).norm(
            dim=-1
        )
        end = self.lengths[self.seq] - 1
        final_pos = self.events["position"][self.seq, end] + self.terrain_offset
        final_normal = self.events["normal"][self.seq, end]
        final_error = (feet - GO2_FOOT_RADIUS * final_normal - final_pos).norm(dim=-1)
        stable = (
            front.all(-1)
            & ground[:, 2:].all(-1)
            & (final_error <= tolerance).all(-1)
            & (slip.amax(-1) < self.cfg["mani"]["maximum_slip_speed"])
            & (state[:, 19:22].norm(dim=-1) < self.cfg["mani"]["maximum_base_speed"])
            & (state[:, 22:25].norm(dim=-1) < self.cfg["mani"]["maximum_angular_speed"])
        )
        self.stable_run.copy_((self.stable_run + 1) * stable)
        self.max_stable.copy_(self.max_stable.maximum(self.stable_run))
        self.completed.copy_(hold_phase & (self.stable_run >= self.stable_steps))
        self.timed_out.copy_(
            (self.env.episode_length_buf >= self.env.max_episode_length) & safe & ~self.completed
        )
        next_pending = pending & ~landed
        group_complete = pending.any(-1) & ~next_pending.any(-1)
        intermediate = self.waypoint.any(-1)
        advance = group_complete & ~intermediate
        next_cursor = self.cursor + advance
        next_stage = self.events["stage"][self.seq, next_cursor]
        phase_done = (advance & (next_stage != stage)) | self.completed

        power = (self.torque * state[:, 25:]).abs().sum(-1)
        limits = (self.soft[:, 0] - state[:, 7:19]).clamp_min(0) + (
            state[:, 7:19] - self.soft[:, 1]
        ).clamp_min(0)
        mean_slip = (slip * actual).sum(-1) / actual.sum(-1).clamp_min(1)
        delta = self.target_change
        weight = self.tracker["rewards"]
        self.last_terms = {
            "detach": weight["detach"] * detach * self.dt,
            "reach": weight["reach"] * reach * self.dt,
            "hold": weight["hold"] * hold * self.dt,
            "event": weight["event"] * (landed & ~self.waypoint).sum(-1),
            "success": weight["success"] * self.completed,
            "action_rate": -weight["action_rate"] * delta.square().mean(-1) * self.dt,
            "power": -weight["power"] * power * self.dt,
            "limits": -weight["limits"] * limits.sum(-1) * self.dt,
            "slip": -weight["slip"] * mean_slip * self.dt,
            "safety": -weight["safety"] * (~safe),
            "timeout": -weight["timeout"] * self.timed_out,
        }
        terms = torch.stack(tuple(self.last_terms.values()), -1)
        self.stage_reward.copy_(terms.sum(-1))
        record = self.last_episode_id == 0 if self.evaluation else torch.ones_like(safe)
        self.window_rewards.index_add_(0, self.group, terms * record[:, None])
        target_mask = pending | hold_phase[:, None]
        values = torch.stack(
            (
                torch.ones_like(delta[:, 0]),
                pending.sum(-1),
                (~pending | qualified).sum(-1),
                (target_mask * goal_error).sum(-1),
                target_mask.sum(-1),
                delta.abs().mean(-1),
                self.clipped.float().mean(-1),
                mean_slip,
            ),
            -1,
        )
        self.window_step_stats.index_add_(0, self.group, values * record[:, None])
        self.phase_seen[self.rows, stage] = True
        self.phase_done[self.rows, stage] |= phase_done
        self.phase_timed_out[self.rows, stage] |= self.timed_out
        self.phase_time[self.rows, stage] += self.dt
        self.took_step.fill_(True)

        self.anchor.copy_(torch.where(landed[..., None], self.goal, self.anchor))
        self.normal.copy_(torch.where(landed[..., None], self.goal_normal, self.normal))
        self.pending.copy_(next_pending)
        self.cursor.copy_(next_cursor)
        self.event_elapsed += self.dt
        retry = self.waypoint & (group_complete & intermediate)[:, None]
        self._load_goal(group_complete, state[:, 3:7], retry)
        proprio = proprio_frame(
            state, self.default, self.executed_action, torch.zeros_like(self.previous_target)
        )
        self.history.copy_(torch.cat((self.history[:, 1:], proprio[:, None]), dim=1))

    def compute_reward(self):
        return self.stage_reward

    def finish_episodes(self, rows):
        if self.evaluation:
            rows = rows[self.last_episode_id[rows] == 0]
        peak = self.max_stable[rows] * self.dt
        outcomes = torch.stack(
            (
                torch.ones_like(peak),
                *self.engaged[rows].unbind(-1),
                peak >= 2.0,
                self.max_stable[rows] >= self.stable_steps,
                self.completed[rows],
                self.fall[rows],
                self.substep_collision[rows],
                *self.audit_latched[rows].unbind(-1),
                self.timed_out[rows],
                peak,
            ),
            -1,
        )
        self.last_episode[rows] = outcomes
        self.last_episode_id[rows] += 1
        self.window_episodes.index_add_(0, self.group[rows], outcomes)
        phase = torch.stack(
            (
                self.phase_seen[rows],
                self.phase_done[rows],
                self.phase_timed_out[rows],
                self.phase_time[rows] * self.phase_done[rows],
            ),
            -1,
        )
        self.window_phase.index_add_(0, self.group[rows], phase)

    def climbing_metrics(self):
        result = {}
        for group, episodes, steps, reward, phases in zip(
            GROUPS,
            self.window_episodes.tolist(),
            self.window_step_stats.tolist(),
            self.window_rewards.tolist(),
            self.window_phase.tolist(),
            strict=True,
        ):
            counts = dict(zip(OUTCOMES, episodes, strict=True))
            n = max(counts["episode"], 1)
            result[f"{group}/episodes"] = counts["episode"]
            result.update(
                {
                    f"{group}/{name}": value / n
                    for name, value in counts.items()
                    if name != "episode"
                }
            )
            result[f"{group}/single_to_double_rate"] = counts["second_front"] / max(
                counts["first_front"], 1
            )
            values = dict(zip(STEP_METRICS, steps, strict=True))
            k = max(values["steps"], 1)
            result[f"{group}/steps"] = values["steps"]
            result[f"{group}/target_error_m"] = values["target_error_m"] / max(
                values["target_error_feet"], 1
            )
            for name in (
                "transfer_feet",
                "hold_feet",
                "target_change_rad",
                "joint_clip_fraction",
                "slip_mps",
            ):
                result[f"{group}/{name}"] = values[name] / k
            for name, value in zip(self.last_terms, reward):
                result[f"{group}/reward/{name}"] = value / k
            for name, (seen, done, timeout, seconds) in zip(PHASES, phases, strict=True):
                prefix = f"{group}/phase/{name}"
                result[f"{prefix}/entered"] = seen
                result[f"{prefix}/completed"] = done
                result[f"{prefix}/completion_rate"] = done / max(seen, 1)
                result[f"{prefix}/timeout"] = timeout
                result[f"{prefix}/seconds"] = seconds / max(done, 1)
        for value in (
            self.window_episodes,
            self.window_step_stats,
            self.window_rewards,
            self.window_phase,
        ):
            value.zero_()
        return result
