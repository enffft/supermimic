"""Episode tasks, pre-contact handoff and physical observations for dual-head PPO."""

import math
from typing import ClassVar, NamedTuple

import torch

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi

from .climbing import ClimbingTask
from .teacher import locomotion_targets
from .terrain import terrain_table
from .unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from .unilab.task import rotate_inverse

LOCO_TASK, MANI_TASK = 0, 1
LOCO_HEAD, MANI_HEAD = 0, 1


class SwitchGeometry(NamedTuple):
    remaining: torch.Tensor
    lateral_error: torch.Tensor
    yaw_error: torch.Tensor
    toe_setback: torch.Tensor
    front_clearance: torch.Tensor


class DualHeadTask(ClimbingTask):
    OBS_WIDTHS: ClassVar = {
        **ClimbingTask.OBS_WIDTHS,
        "front_regions": 6,
        "task_mode": 1,
        "active_head": 1,
    }
    OUTCOMES = (
        *ClimbingTask.OUTCOMES,
        "head_switch",
        "time_to_switch",
        "direct_mani",
        "fall_before_switch",
        "fall_after_switch",
        "fall_within_0.5s_after_switch",
        "fall_from_direct_mani",
    )

    def __init__(
        self,
        *args,
        head_switch,
        loco_command_curriculum,
        head_routing="precontact",
        mani_spawn=None,
        historical_loco=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if head_routing not in ("precontact", "task_fixed"):
            raise ValueError("Unknown Dual-Head PPO routing mode")
        self.task_fixed = head_routing == "task_fixed"
        self.historical_loco = historical_loco
        if historical_loco and not self.task_fixed:
            raise ValueError("Historical Go2 action targets require task-fixed routing")
        self.mani_spawn = mani_spawn
        if mani_spawn is not None:
            near, medium = mani_spawn["near"], mani_spawn["medium"]
            limits = (mani_spawn["lateral_limit_m"], mani_spawn["yaw_limit_deg"])
            if not (
                0 < near[0] < near[1] <= medium[0] < medium[1]
                and all(math.isfinite(x) and x >= 0 for x in (*near, *medium, *limits))
            ):
                raise ValueError("Invalid staged standing spawn bounds")
            self.spawn_ranges = self.default.new_tensor([medium, near])
        self.head_switch = head_switch
        self.loco_command_curriculum = loco_command_curriculum
        self.velocity_params.cfg.action_rate = self.climbing["rewards"]["target_rate"]
        self.set_training_update(0)
        self.active_head = torch.full_like(self.reset_kind, LOCO_HEAD)
        self.head_switched = torch.zeros_like(self.mode)
        self.direct_mani = torch.zeros_like(self.mode)
        self.confirmation_count = torch.zeros_like(self.active_head)
        self.steps_since_switch = torch.zeros_like(self.active_head)
        self.time_to_switch = torch.zeros_like(self.slip)
        self.jump_count = torch.zeros((), device=self.device)
        self.jump_sum = torch.zeros_like(self.jump_count)
        self.jump_max = torch.zeros_like(self.jump_count)
        self.window_yaw_tracking = torch.zeros_like(self.jump_count)
        self.window_starts = self.default.new_zeros(2, len(self.OUTCOMES))

    @property
    def task_mode(self):
        # The existing task allocation never changes within or between episodes.
        return self.mode

    @property
    def time_since_switch(self):
        return self.steps_since_switch * self.dt

    def set_training_update(self, update):
        cfg = self.loco_command_curriculum
        progress = min(1.0, update / cfg["full_speed_update"])
        self.command_scale = cfg["initial_scale"] + (1.0 - cfg["initial_scale"]) * progress

    def _sample_velocity(self, rows):
        super()._sample_velocity(rows)
        if self.fixed_command is None:
            self.command[rows] *= self.command_scale

    def switch_geometry(self, state, feet, rows=slice(None)):
        key = self.key_index[rows]
        goal = self.approach_goals[key]
        c, s = goal[:, 2].cos(), goal[:, 2].sin()
        axis = torch.stack((c, s), -1)
        side = torch.stack((-s, c), -1)
        offset = goal[:, :2] - state[:, :2]
        region = self.region.rows(key)
        toe = region.origin[:, :2]
        # Euclidean distance from each front-foot sphere to the finite support face.
        u, v, n = region.local(feet[:, :2]).unbind(-1)
        half = self.fixture_half_size[key]
        du = (-u).clamp_min(0) + (u - 2 * half[:, :1]).clamp_min(0)
        dv = (v.abs() - half[:, 1:2]).clamp_min(0)
        clearance = (du.square() + dv.square() + n.square()).sqrt() - GO2_FOOT_RADIUS
        return SwitchGeometry(
            (offset * axis).sum(-1),
            (offset * side).sum(-1),
            wrap_to_pi(goal[:, 2] - heading_yaw(state[:, 3:7])),
            ((toe - state[:, :2]) * axis).sum(-1),
            clearance,
        )

    def init_regions(self):
        super().init_regions()
        if self.guided:
            self.fixture_half_size = terrain_table(self.env).half_size[1:]
            uv = 0.5 * (self.region.lower + self.region.upper)
            self.region_centers = self.region.origin[:, None] + (
                uv @ self.region.frame[:, :, :2].transpose(1, 2)
            )

    def can_switch(self, geometry):
        cfg = self.head_switch
        return (
            (geometry.remaining <= cfg["approach_distance"])
            & (geometry.lateral_error.abs() <= cfg["lateral_tolerance"])
            & (geometry.yaw_error.abs() <= math.radians(cfg["yaw_tolerance_deg"]))
            & (geometry.toe_setback >= cfg["minimum_toe_setback"])
            & (geometry.front_clearance >= cfg["minimum_front_clearance"]).all(-1)
            & (geometry.front_clearance <= cfg["maximum_front_distance"]).all(-1)
        )

    def _reset_control(self, rows, root, joints):
        self.active_head[rows] = LOCO_HEAD
        self.head_switched[rows] = self.direct_mani[rows] = False
        self.confirmation_count[rows] = self.steps_since_switch[rows] = 0
        self.time_to_switch[rows] = 0
        action = ((joints[rows] - self.targets.midpoint) / self.targets.scale).clamp(-1, 1)
        if self.historical_loco:
            historical = ((joints[rows] - self.default) / self.velocity_params.action_scales).clamp(
                -1, 1
            )
            action = torch.where(self.mode[rows, None], action, historical)
        self.history[rows, :, -12:] = action[:, None]
        self.previous_action[rows] = action
        if self.task_fixed:
            self.active_head[rows] = self.mode[rows].long()
            self.direct_mani[rows] = self.mode[rows]
        elif self.guided:
            state = torch.cat((root[rows, :7], joints[rows], self.prev_state[rows, 19:] * 0), -1)
            feet, _ = go2_feet_world(state)
            direct = (
                self.mode[rows]
                & (self.reset_kind[rows] == 1)
                & self.can_switch(self.switch_geometry(state, feet, rows))
            )
            self.direct_mani[rows] = direct
            self.active_head[rows] = direct.long()
            self.approached[rows] = direct

    def _adjust_standing_spawn(self, stand, key, reset_kind, sample):
        if self.mani_spawn is None or not self.guided:
            return stand
        goal = self.approach_goals[key]
        yaw = goal[:, 2]
        forward = torch.stack((yaw.cos(), yaw.sin()), -1)
        lateral = torch.stack((-yaw.sin(), yaw.cos()), -1)
        bounds = self.spawn_ranges[reset_kind.clamp_max(1)]
        distance = torch.lerp(bounds[:, 0], bounds[:, 1], sample[:, 2])
        toe = self.region.origin[key, :2]
        goal_setback = ((toe - goal[:, :2]) * forward).sum(-1)
        offset = (2 * sample[:, 4] - 1) * self.mani_spawn["lateral_limit_m"]
        yaw_delta = (2 * sample[:, 3] - 1) * math.radians(self.mani_spawn["yaw_limit_deg"])
        stand[:, :2] = goal[:, :2] + (goal_setback - distance)[:, None] * forward
        stand[:, :2] += offset[:, None] * lateral
        stand[:, 3], stand[:, 6] = ((yaw + yaw_delta) / 2).cos(), ((yaw + yaw_delta) / 2).sin()
        return stand

    def _advance_head(self, state, feet):
        self.steps_since_switch.add_(self.active_head == MANI_HEAD)
        eligible = (
            self.mode
            & (self.active_head == LOCO_HEAD)
            & ~self.fall
            & ~self.substep_collision
            & ~self.wrong
            & ~(self.contact_count[:, 1, :2] > 0).any(-1)
            & self.can_switch(self.switch_geometry(state, feet))
        )
        self.confirmation_count.copy_(torch.where(eligible, self.confirmation_count + 1, 0))
        switched = self.confirmation_count >= self.head_switch["confirmation_steps"]
        self.head_switched |= switched
        self.active_head.masked_fill_(switched, MANI_HEAD)
        self.time_to_switch.copy_(
            torch.where(switched, self.mani_metrics[:, 1] * self.dt, self.time_to_switch)
        )

    def decode_targets(self, action):
        full = self.targets.decode(action)
        if self.historical_loco:
            historical = locomotion_targets(action.clamp(-1, 1), self.velocity_params)
            return torch.where(self.mode[:, None], full, historical)
        return full

    def _update_targets(self):
        self.rate_target.copy_(self.previous_target)
        self.previous_target.copy_(self.decode_targets(self.executed_action))
        if self.task_fixed:
            return
        first = self.head_switched & (self.steps_since_switch == 0)
        jump = (self.previous_target - self.rate_target).abs() * first[:, None]
        self.jump_sum.add_(jump.mean(-1).sum())
        self.jump_count.add_(first.sum())
        self.jump_max.copy_(self.jump_max.maximum(jump.amax()))

    def _history_action(self, reward_action):
        return self.executed_action

    def _reward_actions(self):
        return self.previous_target, self.rate_target

    def compute_reward(self):
        reward = super().compute_reward()
        self.previous_action.copy_(self.executed_action)
        return reward

    def _locomotion_reward_mask(self):
        return self.active_head == LOCO_HEAD

    def _climbing_reward_mask(self):
        return self.active_head == MANI_HEAD

    def _accumulate_loco(self, linear, ang, velocity):
        super()._accumulate_loco(linear, ang, velocity)
        self.window_yaw_tracking.add_((self.last_stats["yaw_sq"] * ~self.mode).sum())

    def _update_step_outcomes(self, state, feet):
        if not self.task_fixed:
            self._advance_head(state, feet)
            self.approached.copy_(self.active_head == MANI_HEAD)
        super()._update_step_outcomes(state, feet)

    def geometry(self, state):
        geometry = super().geometry(state)
        if self.guided:
            face = self.region.origin[self.key_index]
            normal = self.bank.normals[self.key_index]
            geometry[:, 6] = ((state[:, :3] - face) * normal).sum(-1)
        return geometry

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        proprio, task, *extra = super().observation_parts(student=student, state=state)
        # Loco sees the same features on flat ground and during the approach.
        mani = (self.active_head == MANI_HEAD)[:, None]
        task[:, 3:] *= mani
        if student:
            return proprio, task
        centers = self.default.new_zeros((self.n, 6))
        if self.guided:
            offset = self.region_centers[self.key_index] - state[:, None, :3]
            centers = rotate_inverse(state[:, 3:7], offset).flatten(1).clamp(-2, 2) * mani
        return (proprio, task, *extra, centers, self.task_mode[:, None], self.active_head[:, None])

    def episode_outcomes(self, rows=slice(None)):
        outcomes = super().episode_outcomes(rows)
        fall = self.episode_fall[rows]
        switched = self.head_switched[rows]
        direct = self.direct_mani[rows]
        short = self.time_since_switch[rows] <= 0.5
        handoff = torch.stack(
            (
                switched,
                self.time_to_switch[rows],
                direct,
                fall & ~switched & ~direct,
                fall & switched,
                fall & switched & short,
                fall & direct,
            ),
            dim=-1,
        )
        return torch.cat((outcomes, handoff), dim=-1)

    def finish_mani(self, rows):
        if self.guided:
            eligible = (
                ~self.episode_settled[rows]
                & self.mode[rows]
                & (self.reset_kind[rows] < 2)
                & (self.mani_metrics[rows, 1] > 0)
            )
            outcomes = self.episode_outcomes(rows) * eligible[:, None]
            self.window_starts.index_add_(0, self.reset_kind[rows].clamp_max(1), outcomes)
        super().finish_mani(rows)

    @classmethod
    def outcome_metrics(cls, row):
        count = dict(zip(cls.OUTCOMES, row, strict=True))
        episodes = max(1, count["episodes"])
        switches = max(1, count["head_switch"])
        eligible = max(1, count["episodes"] - count["direct_mani"])
        return {
            "episodes": count["episodes"],
            **{
                name + "_rate": count[name] / episodes
                for name in ClimbingTask.OUTCOMES[1:]
                if name != "hold_duration"
            },
            "hold_duration": count["hold_duration"] / episodes,
            "head_switch_rate": count["head_switch"] / eligible,
            "head_switch_count": count["head_switch"],
            "time_to_switch": count["time_to_switch"] / switches,
            "direct_mani_rate": count["direct_mani"] / episodes,
            "fall_before_switch": count["fall_before_switch"] / eligible,
            "fall_after_switch": count["fall_after_switch"] / switches,
            "fall_within_0.5s_after_switch": count["fall_within_0.5s_after_switch"] / switches,
            "fall_from_direct_mani": count["fall_from_direct_mani"] / max(1, count["direct_mani"]),
        }

    def climbing_metrics(self):
        starts = self.window_starts.tolist()
        steps, yaw = torch.stack((self.window_loco_tracking[1], self.window_yaw_tracking)).tolist()
        metrics = super().climbing_metrics()
        metrics = {
            key.replace("climb/", "mani/", 1): value
            for key, value in metrics.items()
            if not key.startswith("climb/")
            or "/episodes" in key
            or key.endswith("/brace_success_rate")
        }
        metrics["loco/yaw_rmse"] = math.sqrt(yaw / max(1, steps))
        metrics["loco/command_scale"] = self.command_scale
        for slope in self.slopes:
            metrics[f"curriculum/level_distribution/{slope}deg"] = metrics[
                f"curriculum/envs_{slope}deg"
            ]
        ordinary, wall_front = ("medium", "near") if self.mani_spawn else ("standing", "wall_front")
        rows = (
            ("mani/", [a + b for a, b in zip(*starts, strict=True)]),
            (f"mani/{ordinary}/", starts[0]),
            (f"mani/{wall_front}/", starts[1]),
        )
        for prefix, row in rows:
            metrics.update(
                {prefix + key: value for key, value in self.outcome_metrics(row).items()}
            )
        count, total, peak = torch.stack((self.jump_count, self.jump_sum, self.jump_max)).tolist()
        metrics.update(
            {
                "head/switch_target_jump_count": count,
                "head/switch_target_jump_mean_rad": total / max(1, count),
                "head/switch_target_jump_max_rad": peak,
            }
        )
        self.window_starts.zero_()
        self.window_yaw_tracking.zero_()
        self.jump_count.zero_()
        self.jump_sum.zero_()
        self.jump_max.zero_()
        return metrics
