"""Batched contact instructions, position control and physically gated rewards."""

import math
from typing import ClassVar

import numpy as np
import torch
from unilab.utils.math import quat_apply, quat_apply_inverse

from ..climbing import command_limits
from ..teacher import flatten_history, proprio_frame
from ..unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from ..unilab.task import TaskState, rotate_inverse
from .data import APPROACH, FLOOR, FRAME_FIELDS, GROUPS, HOLD, PHASES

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
)
OUTCOMES = (
    "episode",
    "gait_approach",
    "wall_front_stand",
    "first_front",
    "second_front",
    "stable_2s",
    "stable_5s",
    "success",
    "fall",
    "collision",
    "head_collision",
    "calf_collision",
    "event_timeout",
    "stop_stable",
    "sequence_fraction",
    "hold_peak_seconds",
)
STEP_METRICS = (
    "steps",
    "vx_mps",
    "slip_mps",
    "diagonal_support",
    "air_sync_fl_rr",
    "air_union_fl_rr",
    "air_sync_fr_rl",
    "air_union_fr_rl",
    "touchdowns",
    "stride_sum_m",
    "strides",
    "timing_mismatch_feet",
    "scheduled_feet",
    "touchdown_delay_s",
    "matched_touchdowns",
    "error_FL_m",
    "error_FR_m",
    "error_RL_m",
    "error_RR_m",
)


class ContactTrackerTask(TaskState):
    OBS_WIDTHS: ClassVar = dict(
        zip((*ACTOR_GROUPS, "privileged"), (210, 12, 12, 4, 4, 4, 4, 12, 12, 27), strict=True)
    )

    def __init__(self, env, model, *args, tracker, data_path, evaluation=None, variation=0.0):
        super().__init__(env, model, *args)
        self.tracker = tracker
        self.targets = command_limits(model, self, tracker["joint_margin_rad"])
        self.mode.fill_(True)
        self.normal_wall = self.default.new_tensor((-1.0, 0.0, 0.0))
        self.audit_cols = self._index(
            [
                int(model.sensor(f"audit_{i}_{j}").adr[0])
                for i in range(self.contact_force.shape[1])
                for j in range(len(AUDIT_GEOMS))
            ]
        )
        self.mix = self.default.new_tensor(tracker["reset_mix"])
        if (self.mix < 0).any() or not torch.isclose(self.mix.sum(), self.mix.new_tensor(1.0)):
            raise ValueError("Reset fractions must sum to one")
        self.evaluation = evaluation
        self.variation = float(variation)
        self.terrain_offset = self.default.new_zeros(self.n, 4, 3)
        with np.load(data_path, allow_pickle=False) as bank:
            self.labels = bank["labels"].tolist()
            self.frames = {}
            for key in FRAME_FIELDS:
                dtype = (
                    torch.bool
                    if key in ("desired", "valid", "swing_mask")
                    else torch.long
                    if key in ("stage", "gate", "deadline", "age", "next_time")
                    else torch.float32
                )
                self.frames[key] = torch.as_tensor(bank[key], device=self.device, dtype=dtype)
            self.lengths = self._index(bank["lengths"])
            self.reset_seq = self._index(bank["reset_sequence"])
            self.reset_frame = self._index(bank["reset_frame"])
            self.reset_group = self._index(bank["reset_group"])
            self.reset_state = self.default.new_tensor(bank["reset_state"])
            self.reset_target = self.default.new_tensor(bank["reset_target"])
            self.reset_history = self.default.new_tensor(bank["reset_history"])
        if (
            not all(
                x.isfinite().all()
                for x in (self.reset_state, self.reset_target, self.reset_history)
            )
            or (
                (self.reset_target < self.targets.lower) | (self.reset_target > self.targets.upper)
            ).any()
            or not torch.allclose(
                self.reset_history[:, -1, -12:], self.encode(self.reset_target), atol=2e-6
            )
        ):
            raise ValueError("Invalid RSI state or physically re-encoded action history")
        self.pools = [(self.reset_group == i).nonzero().flatten() for i in range(len(GROUPS))]
        if not all(len(pool) for pool in self.pools):
            raise ValueError("The tracker requires sampled starts for all four groups")
        flat = self.pools[0]
        self.normal_floor = flat[self.reset_frame[flat] == 0]
        named_continuous = self.labels.index("forward_continuous")
        continuous = self.normal_floor[self.reset_seq[self.normal_floor] == named_continuous]
        self.eval_pool = {
            "flat": continuous,
            "flat_stop": self.normal_floor[self.reset_seq[self.normal_floor] != named_continuous],
            "approach": self.pools[1],
            "wall": self.pools[1],
            "transition_rsi": self.pools[2],
            "hold_rsi": self.pools[3],
        }
        if evaluation is not None and not len(self.eval_pool[evaluation]):
            raise ValueError(f"No matching evaluation sequences for {evaluation}")

        def zeros(*dims, dtype=torch.float32):
            return torch.zeros(self.n, *dims, device=self.device, dtype=dtype)

        self.seq = zeros(dtype=torch.long)
        self.cursor = zeros(dtype=torch.long)
        self.end = zeros(dtype=torch.long)
        self.group = zeros(dtype=torch.long)
        self.gate_elapsed = zeros(dtype=torch.long)
        self.phase_elapsed = zeros(dtype=torch.long)
        self.contact_run = zeros(dtype=torch.long)
        self.stable_run = zeros(dtype=torch.long)
        self.max_stable = zeros(dtype=torch.long)
        self.prior_actual = zeros(4, dtype=torch.bool)
        self.prior_desired = zeros(4, dtype=torch.bool)
        self.prior_anchor = zeros(4, 3)
        self.earned = zeros(4, dtype=torch.bool)
        self.event_open = zeros(4, dtype=torch.bool)
        self.last_landing = zeros(4, 3)
        self.has_landing = zeros(4, dtype=torch.bool)
        self.rate_target = zeros(12)
        self.flags = zeros(9, dtype=torch.bool)
        self.gait_steps = zeros()
        self.gait_matched = zeros()
        self.took_step = zeros(dtype=torch.bool)
        self.window_episodes = self.default.new_zeros(len(GROUPS), len(OUTCOMES))
        self.window_steps_stats = self.default.new_zeros(len(GROUPS), len(STEP_METRICS))
        self.window_phase = self.default.new_zeros(len(GROUPS) * len(PHASES), 3)
        self.window_rewards = self.default.new_zeros(len(GROUPS), len(tracker["rewards"]))
        self.last_episode = zeros(len(OUTCOMES))
        self.last_episode_id = zeros(dtype=torch.long)
        self.audit_latched = zeros(2, dtype=torch.bool)
        self.completed = zeros(dtype=torch.bool)
        self.timed_out = zeros(dtype=torch.bool)
        self.stage_reward = zeros()
        self.update_index = 0
        self.last_terms = {}
        self.grace_steps = round(tracker["transition_grace_s"] / self.dt)
        self.best_score = {}

    def encode(self, target):
        return (target - self.targets.midpoint) / self.targets.scale

    def set_training_update(self, update):
        self.update_index = update

    def curriculum_state(self):
        return {"best_score": self.best_score}

    def restore_curriculum(self, state):
        self.best_score = state["best_score"]

    def _pick(self, count, pool):
        return pool[(len(pool) * self._rand(count)).long()]

    def reset(self, rows):
        self.finish_episodes(rows[self.took_step[rows]])
        count = len(rows)
        if self.evaluation:
            reset = self._pick(count, self.eval_pool[self.evaluation])
        else:
            sample = self._rand(count)
            group = (sample[:, None] >= self.mix.cumsum(0)[:-1]).sum(-1)
            reset = torch.zeros_like(rows)
            for i, pool in enumerate(self.pools):
                reset = torch.where(group == i, self._pick(count, pool), reset)
            # Anneal the share of flat motion starts from 2/3 to 1/4.
            assisted = max(0.25, 2 / 3 - self.update_index / 600)
            reset = torch.where(
                (group == 0) & (self._rand(count) >= assisted),
                self._pick(count, self.normal_floor),
                reset,
            )
        self.group[rows] = self.reset_group[reset]
        self.seq[rows] = self.reset_seq[reset]
        self.cursor[rows] = self.reset_frame[reset]
        selected = self.seq[rows]
        self.end[rows] = self.lengths[selected] - 1
        if self.evaluation == "approach":
            stop = (self.frames["stage"][selected] == APPROACH) & (
                self.frames["gate"][selected] == 1
            )
            self.end[rows] = stop.long().argmax(-1)
        state = self.reset_state[reset].clone()
        self.terrain_offset[rows] = 0
        spread = 0.0 if self.evaluation else min(self.update_index / 15000, 0.025)
        lateral = (self._rand(count) * 2 - 1) * (spread + self.variation)
        state[:, 1] += lateral
        self.terrain_offset[rows, :, 1] = lateral[:, None]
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
        self.rate_target[rows] = self.previous_target[rows]
        self.history[rows] = self.reset_history[reset]
        self.executed_action[rows] = self.history[rows, -1, -12:]
        self.action[rows] = self.executed_action[rows]
        self.prior_anchor[rows] = (
            self.frames["anchor"][selected, self.cursor[rows]] + self.terrain_offset[rows]
        )
        self.prior_desired[rows] = self.frames["desired"][selected, self.cursor[rows]]
        for name in (
            "gate_elapsed",
            "phase_elapsed",
            "contact_run",
            "stable_run",
            "max_stable",
            "prior_actual",
            "earned",
            "event_open",
            "last_landing",
            "has_landing",
            "flags",
            "gait_steps",
            "gait_matched",
            "took_step",
            "audit_latched",
            "completed",
            "timed_out",
            "fall",
            "collision",
            "substep_collision",
            "contact_force",
        ):
            getattr(self, name)[rows] = 0

    def prepare_action(self, actions):
        self.action.copy_(actions)
        self.executed_action.copy_(actions.clamp(-1, 1))
        self.rate_target.copy_(self.previous_target)
        self.previous_target.copy_(self.targets.decode(self.executed_action))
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
            self.contact_force.copy_(pair[..., 1:])
            self.torque.copy_(data.index_select(1, self.torque_columns))

    def refresh_contacts_on_reset(self):
        self.measure(record_events=False)

    def _frame(self):
        frame = {name: array[self.seq, self.cursor] for name, array in self.frames.items()}
        if self.evaluation == "approach":
            after_stop = self.cursor[:, None] + frame["next_time"] > self.end[:, None]
            frame["valid"] &= ~after_stop | frame["desired"]
            frame["next_time"].masked_fill_(after_stop, 0)
            frame["next_position"] = torch.where(
                after_stop[..., None], frame["anchor"], frame["next_position"]
            )
            frame["next_normal"] = torch.where(
                after_stop[..., None], frame["normal"], frame["next_normal"]
            )
        return frame

    def contact_status(self):
        force = self.contact_force
        ground = force[:, 0, :, 2] > 0.1
        wall_load = force[:, 1] @ self.normal_wall
        actual = ground | (wall_load > 0.1)
        return actual, ground, wall_load

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        root, quat = state[:, None, :3], state[:, 3:7]
        frame = self._frame()
        desired = frame["desired"]
        valid = frame["valid"]
        actual, _, _ = self.contact_status()
        remain = (frame["next_time"] * (self.dt / self.tracker["timing_horizon_s"])).clamp_max(1)
        return (
            flatten_history(self.history),
            (
                rotate_inverse(quat, frame["next_position"] + self.terrain_offset - root)
                * valid[..., None]
            ).flatten(1),
            (rotate_inverse(quat, frame["next_normal"]) * valid[..., None]).flatten(1),
            remain * valid,
            valid.float(),
            actual.float(),
            desired.float(),
            (
                rotate_inverse(quat, frame["anchor"] + self.terrain_offset - root)
                * desired[..., None]
            ).flatten(1),
            (rotate_inverse(quat, frame["normal"]) * desired[..., None]).flatten(1),
            torch.cat(
                (
                    quat_apply_inverse(quat, state[:, 19:22]),
                    rotate_inverse(quat, self.contact_force[:, 0]).flatten(1) / 100,
                    rotate_inverse(quat, self.contact_force[:, 1]).flatten(1) / 100,
                ),
                -1,
            ),
        )

    def fallen(self):
        # UniLab computes terminations before querying reward. Advance once here,
        # with the same physical state and pre-transition command for both.
        self.measure()
        state = self.pose_state()
        quat = state[:, 3:7]
        upright = 1 - 2 * quat[:, 1:3].square().sum(-1)
        limit = torch.where(
            self.group == 0, math.cos(math.radians(70)), math.cos(math.radians(105))
        )
        self.fall.copy_((state[:, 2] < 0.17) | (upright < limit))
        self._score_step(state)
        return self.fall | self.substep_collision | self.timed_out | self.completed

    def _score_step(self, state):
        self.current_state.copy_(state)
        frame = self._frame()
        feet, velocity = go2_feet_world(state)
        desired, valid = frame["desired"], frame["valid"]
        anchor, axis = frame["anchor"] + self.terrain_offset, frame["normal"]
        actual, ground, wall_load = self.contact_status()
        wall = axis[..., 0] < -0.5
        loaded = torch.where(wall, wall_load >= self.cfg["mani"]["minimum_normal_force"], ground)
        error = (feet - GO2_FOOT_RADIUS * axis - anchor).norm(dim=-1)
        next_error = (
            feet
            - GO2_FOOT_RADIUS * frame["next_normal"]
            - frame["next_position"]
            - self.terrain_offset
        ).norm(dim=-1)
        correct = loaded & (error < self.tracker["position_tolerance_m"]) & desired
        safe = ~(self.fall | self.substep_collision)
        new_event = desired & (~self.prior_desired | (anchor != self.prior_anchor).any(-1))
        self.earned &= ~new_event
        self.event_open = (self.event_open | new_event) & desired
        self.event_open &= (frame["age"] <= self.grace_steps) | (frame["stage"][:, None] != FLOOR)
        reached = correct & self.event_open & ~self.earned & safe[:, None]
        self.earned |= reached
        release = ~desired & ~actual
        grace = frame["age"] <= self.grace_steps
        matched = (correct | release).float()
        timing = torch.where(grace, matched * 0.20, 2 * matched - 1)
        reach = torch.where(desired, error, next_error)
        tangent = velocity - (velocity * axis).sum(-1, keepdim=True) * axis
        slip = tangent.norm(dim=-1)
        actual_axis = torch.where((wall_load > 0.1)[..., None], self.normal_wall, self.up)
        actual_tangent = velocity - (velocity * actual_axis).sum(-1, keepdim=True) * actual_axis
        actual_slip = actual_tangent.norm(dim=-1)
        stable = (
            correct.all(-1)
            & safe
            & (actual_slip.amax(-1) < self.cfg["mani"]["maximum_slip_speed"])
            & (state[:, 19:22].norm(dim=-1) < self.cfg["mani"]["maximum_base_speed"])
            & (state[:, 22:25].norm(dim=-1) < self.cfg["mani"]["maximum_angular_speed"])
        )
        stage, gate = frame["stage"], frame["gate"]
        qualified = correct.all(-1) & safe & ((stage != APPROACH) | stable)
        self.contact_run = (self.contact_run + 1) * qualified
        final = stage == HOLD
        self.stable_run = (self.stable_run + 1) * stable * final
        self.max_stable = self.max_stable.maximum(self.stable_run)
        gated = (gate == 1) & (self.contact_run >= torch.where(stage == APPROACH, 12, 3))
        held = (gate == 2) & (self.stable_run * self.dt >= 5.0)
        advance = (gate == 0) | gated
        scheduled_end = gate == 3
        tracked_gait = (self.gait_steps >= 25) & (self.gait_matched >= 0.65 * self.gait_steps)
        self.completed = safe & (
            held | (scheduled_end & tracked_gait) | (gated & (self.cursor == self.end))
        )
        self.gate_elapsed = (self.gate_elapsed + 1) * (gate > 0)
        self.timed_out = (
            ((gate == 1) | (gate == 2)) & (self.gate_elapsed >= frame["deadline"]) & ~(gated | held)
        )
        self.timed_out |= scheduled_end & ~tracked_gait
        ground_stance = (gate == 1) & (stage == APPROACH)
        wall_front = (wall_load[:, :2] >= self.cfg["mani"]["minimum_normal_force"]) & correct[:, :2]
        self.flags[:, 0] |= gated & ground_stance & (self.group != 0)
        self.flags[:, 1] |= wall_front.any(-1) & safe
        self.flags[:, 2] |= wall_front.all(-1) & ground[:, 2:].all(-1) & safe
        self.flags[:, 3] |= self.substep_collision
        self.flags[:, 4:6] |= self.audit_latched
        self.flags[:, 6] |= self.timed_out
        self.flags[:, 7] |= gated & ground_stance
        self.flags[:, 8] |= self.fall
        gait = stage == FLOOR
        self.gait_steps += gait
        self.gait_matched += gait * matched.mean(-1)
        power = (self.torque * state[:, 25:]).abs().sum(-1)
        limits = (self.soft[:, 0] - state[:, 7:19]).clamp_min(0) + (
            state[:, 7:19] - self.soft[:, 1]
        ).clamp_min(0)
        weight = self.tracker["rewards"]
        hold_score = (correct * (-slip / 0.12).exp()).sum(-1) / desired.sum(-1).clamp_min(1)
        self.last_terms = {
            "reach": weight["reach"]
            * ((-reach / self.tracker["reach_sigma_m"]).exp() * (desired | valid)).mean(-1)
            * self.dt,
            "contact": weight["contact"] * correct.float().mean(-1) * self.dt,
            "timing": weight["timing"] * timing.mean(-1) * self.dt,
            "hold": weight["hold"] * hold_score * self.dt,
            "event": weight["event"] * (reached.float().mean(-1) + 0.5 * gated),
            "sequence": weight["sequence"] * self.completed,
            "action_rate": -weight["action_rate"]
            * (self.previous_target - self.rate_target).square().mean(-1)
            * self.dt,
            "power": -weight["power"] * power * self.dt,
            "limits": -weight["limits"] * limits.sum(-1) * self.dt,
            "slip": -weight["slip"] * (actual_slip * actual).mean(-1) * self.dt,
            "safety": -weight["safety"] * (~safe),
            "timeout": -weight["timeout"] * self.timed_out,
        }
        terms = torch.stack(tuple(self.last_terms.values()), -1)
        self.stage_reward = terms.sum(-1)
        record = self.last_episode_id == 0 if self.evaluation else torch.ones_like(safe)
        self.window_rewards.index_add_(0, self.group, terms * record[:, None])
        self._step_metrics(
            state,
            frame,
            feet,
            actual_slip,
            actual,
            error,
            next_error,
            matched,
            reached,
            gated | held,
            record,
        )
        self.prior_desired.copy_(desired)
        self.prior_anchor.copy_(anchor)
        self.prior_actual.copy_(actual)
        self.took_step.fill_(True)
        new_cursor = (self.cursor + advance).minimum(self.end)
        self.gate_elapsed *= new_cursor == self.cursor
        new_stage = self.frames["stage"][self.seq, new_cursor]
        self.contact_run *= new_stage == stage
        self.phase_elapsed = (self.phase_elapsed + 1) * (new_stage == stage)
        self.cursor.copy_(new_cursor)
        proprio = proprio_frame(
            state, self.default, self.executed_action, torch.zeros_like(self.previous_target)
        )
        self.history.copy_(torch.cat((self.history[:, 1:], proprio[:, None]), dim=1))

    def _step_metrics(
        self,
        state,
        frame,
        feet,
        slip,
        actual,
        error,
        next_error,
        matched,
        reached,
        phase_done,
        record,
    ):
        touchdown = actual & ~self.prior_actual
        strides = touchdown & self.has_landing
        stride = (feet[..., :2] - self.last_landing[..., :2]).norm(dim=-1)
        self.last_landing.copy_(torch.where(touchdown[..., None], feet, self.last_landing))
        self.has_landing |= touchdown
        a, b, c, d = (~actual).unbind(-1)
        diagonal = (actual.sum(-1) == 2) & ((a & d) | (b & c))
        values = torch.stack(
            (
                torch.ones_like(state[:, 0]),
                state[:, 19],
                (slip * actual).sum(-1) / actual.sum(-1).clamp_min(1),
                diagonal.float(),
                (a & d).float(),
                (a | d).float(),
                (b & c).float(),
                (b | c).float(),
                touchdown.sum(-1),
                (stride * strides).sum(-1),
                strides.sum(-1),
                (1 - matched).sum(-1),
                torch.full_like(state[:, 0], 4),
                (frame["age"] * reached).sum(-1) * self.dt,
                reached.sum(-1),
                *torch.where(frame["desired"], error, next_error).unbind(-1),
            ),
            -1,
        )
        self.window_steps_stats.index_add_(0, self.group, values * record[:, None])
        bucket = self.group * len(PHASES) + frame["stage"]
        self.window_phase.index_add_(
            0,
            bucket,
            torch.stack(
                (
                    phase_done.float(),
                    (self.phase_elapsed + 1) * self.dt * phase_done,
                    self.timed_out.float(),
                ),
                -1,
            )
            * record[:, None],
        )

    def compute_reward(self):
        return self.stage_reward

    def finish_episodes(self, rows):
        if self.evaluation:
            rows = rows[self.last_episode_id[rows] == 0]
        data = torch.stack(
            (
                torch.ones_like(self.gait_steps[rows]),
                (
                    (self.gait_steps[rows] >= 25)
                    & (self.gait_matched[rows] >= 0.65 * self.gait_steps[rows])
                    & self.flags[rows, 7]
                ).float(),
                self.flags[rows, 0],
                self.flags[rows, 1],
                self.flags[rows, 2],
                self.max_stable[rows] * self.dt >= 2.0,
                self.max_stable[rows] * self.dt >= 5.0,
                self.completed[rows],
                self.flags[rows, 8],
                self.flags[rows, 3],
                self.flags[rows, 4],
                self.flags[rows, 5],
                self.flags[rows, 6],
                self.flags[rows, 7],
                self.cursor[rows] / self.end[rows].clamp_min(1),
                self.max_stable[rows] * self.dt,
            ),
            -1,
        )
        self.last_episode[rows] = data
        self.last_episode_id[rows] += 1
        self.window_episodes.index_add_(0, self.group[rows], data)

    def climbing_metrics(self):
        result = {}
        for group, episodes, steps, reward, phases in zip(
            GROUPS,
            self.window_episodes.tolist(),
            self.window_steps_stats.tolist(),
            self.window_rewards.tolist(),
            self.window_phase.view(len(GROUPS), len(PHASES), 3).tolist(),
            strict=True,
        ):
            tracked = dict(zip(OUTCOMES, episodes, strict=True))
            n = max(1.0, tracked["episode"])
            result[f"{group}/episodes"] = tracked["episode"]
            result.update(
                {f"{group}/{key}": value / n for key, value in tracked.items() if key != "episode"}
            )
            result[f"{group}/single_to_double_rate"] = tracked["second_front"] / max(
                1, tracked["first_front"]
            )
            frame = dict(zip(STEP_METRICS, steps, strict=True))
            k = max(1, frame["steps"])
            for name in (
                "vx_mps",
                "slip_mps",
                "diagonal_support",
                "error_FL_m",
                "error_FR_m",
                "error_RL_m",
                "error_RR_m",
            ):
                result[f"{group}/{name}"] = frame[name] / k
            for pair in ("fl_rr", "fr_rl"):
                result[f"{group}/swing_sync_{pair}"] = frame[f"air_sync_{pair}"] / max(
                    1, frame[f"air_union_{pair}"]
                )
            result[f"{group}/timing_mismatch_fraction"] = frame["timing_mismatch_feet"] / max(
                1, frame["scheduled_feet"]
            )
            result[f"{group}/matched_late_touchdown_s"] = frame["touchdown_delay_s"] / max(
                1, frame["matched_touchdowns"]
            )
            result[f"{group}/stride_m"] = frame["stride_sum_m"] / max(1, frame["strides"])
            result[f"{group}/touchdowns_hz_per_foot"] = frame["touchdowns"] / (k * 4 * self.dt)
            result.update(
                {
                    f"{group}/reward/{name}": value / k
                    for name, value in zip(self.last_terms, reward, strict=True)
                }
            )
            for phase, (done, seconds, timeout) in zip(PHASES, phases, strict=True):
                result[f"{group}/phase/{phase}_completed"] = done
                result[f"{group}/phase/{phase}_seconds"] = seconds / max(1, done)
                result[f"{group}/phase/{phase}_timeout_fraction"] = timeout / max(1, done + timeout)
        for value in (
            self.window_episodes,
            self.window_steps_stats,
            self.window_rewards,
            self.window_phase,
        ):
            value.zero_()
        return result
