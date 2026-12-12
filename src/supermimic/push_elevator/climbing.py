"""Real-physics task for PPO climbing and double-front-foot bracing."""

import math
from typing import ClassVar, NamedTuple

import torch
from unilab.utils.math import quat_apply_inverse

from .rewards import contact_slip, root_angle_sq
from .teacher import approach_guidance, dual_front_support, heading_velocity
from .terrain import TerrainContext, terrain_table
from .unilab.feet import GO2_FOOT_RADIUS
from .unilab.task import TaskState, rotate_inverse


class JointTargets(NamedTuple):
    lower: torch.Tensor
    upper: torch.Tensor

    @property
    def midpoint(self):
        return (self.lower + self.upper) * 0.5

    @property
    def scale(self):
        return (self.upper - self.lower) * 0.5

    def decode(self, action):
        return self.midpoint + self.scale * action.clamp(-1, 1)


def command_limits(model, task, margin):
    """Intersect active control limits with the simulated mechanical stops."""
    joint_ids = model.actuator_trnid[:, 0]
    if sorted(joint_ids.tolist()) != list(range(1, 13)):
        raise ValueError("Expected one position actuator per Go2 hinge")
    order = joint_ids.argsort()
    if not model.jnt_limited[1:13].all() or not model.actuator_forcelimited.all():
        raise ValueError("Expected active Go2 position stops and effort limits")
    pd = task.default.new_tensor(model.actuator_biasprm[order, :3])
    if not (
        torch.allclose(pd[:, 0], torch.zeros_like(task.default))
        and torch.allclose(pd[:, 1], -task.velocity_params.kp)
        and torch.allclose(pd[:, 2], -task.velocity_params.kd)
        and torch.allclose(
            task.default.new_tensor(model.actuator_forcerange[order, 1]),
            task.velocity_params.effort_limits,
        )
    ):
        raise ValueError("Go2 actuator PD or effort contract changed")
    ctrl = task.default.new_tensor(model.actuator_ctrlrange[order])
    limited = torch.as_tensor(model.actuator_ctrllimited[order], device=task.device)
    lo, hi = task.limits.unbind(-1)
    lower = torch.where(limited, lo.maximum(ctrl[:, 0]), lo) + margin
    upper = torch.where(limited, hi.minimum(ctrl[:, 1]), hi) - margin
    result = JointTargets(lower, upper)
    old_lo = task.default - task.velocity_params.action_scales
    old_hi = task.default + task.velocity_params.action_scales
    if not ((old_lo >= lower) & (old_hi <= upper)).all():
        raise ValueError("Historical targets fall outside the fixed command range")
    if not ((old_lo >= task.soft[:, 0]) & (old_hi <= task.soft[:, 1])).all():
        raise ValueError("Historical targets need a nonlinear soft-limit conversion")
    return result


class SupportRegions(NamedTuple):
    origin: torch.Tensor
    frame: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor

    def local(self, points):
        return (points - self.origin[:, None]) @ self.frame

    def distance(self, sole):
        local = self.local(sole)
        uv = local[..., :2]
        outside = (self.lower - uv).clamp_min(0) + (uv - self.upper).clamp_min(0)
        return (outside.square().sum(-1) + local[..., 2].square()).sqrt()

    def within(self, sole, normal_tolerance):
        local = self.local(sole)
        uv = local[..., :2]
        return ((uv >= self.lower) & (uv <= self.upper)).all(-1) & (
            local[..., 2].abs() <= normal_tolerance
        )

    def rows(self, index):
        return SupportRegions(*(field[index] for field in self))


def button_region_distance(contact_point, center, normal, radius):
    """Distance on the cap's tangent plane from a physical contact point."""
    delta = contact_point - center
    planar = delta - (delta * normal).sum(-1, keepdim=True) * normal
    return (planar.norm(dim=-1) - radius).clamp_min(0)


def support_regions(terrain, cfg):
    half = terrain.half_size
    frame = terrain.frame
    origin = terrain.wall_center + half[:, 2:] * frame[:, :, 2] - half[:, :1] * frame[:, :, 0]
    center = ((terrain.support_goals - origin[:, None]) @ frame)[..., :2]
    width = center.new_tensor([cfg["region_half_u"], cfg["region_half_v"]])
    edge = cfg["region_edge_clearance"]
    lo = center - width
    hi = center + width
    lo[..., 0].clamp_(min=cfg["region_min_u"])
    hi[..., 0] = hi[..., 0].minimum(2 * half[:, :1] - edge)
    lo[..., 1] = lo[..., 1].maximum(-half[:, 1:2] + edge)
    hi[..., 1] = hi[..., 1].minimum(half[:, 1:2] - edge)
    split = center[..., 1].mean(-1)
    # Shrink the inward sides if the bank places the feet closer together.
    lo[:, 0, 1] = lo[:, 0, 1].maximum(split + GO2_FOOT_RADIUS + 1e-6)
    hi[:, 1, 1] = hi[:, 1, 1].minimum(split - GO2_FOOT_RADIUS - 1e-6)

    caps = ((terrain.caps - origin[:, None]) @ frame)[..., :2]
    clear = terrain.button[:, :1] + GO2_FOOT_RADIUS + cfg["button_clearance"]
    for i in range(caps.shape[1]):
        u, v = caps[:, i, :, None].unbind(1)
        overlap = (
            terrain.valid[:, 2 + i, None] & (v + clear >= lo[..., 1]) & (v - clear <= hi[..., 1])
        )
        hi[..., 0] = torch.where(
            overlap & (center[..., 0] <= u), hi[..., 0].minimum(u - clear), hi[..., 0]
        )
        lo[..., 0] = torch.where(
            overlap & (center[..., 0] > u), lo[..., 0].maximum(u + clear), lo[..., 0]
        )

    if not (
        ((lo <= center) & (center <= hi)).all()
        and (hi > lo).all()
        and (lo[:, 0, 1] - hi[:, 1, 1] >= 2 * GO2_FOOT_RADIUS).all()
    ):
        raise ValueError("Bank support rectangles are invalid or overlap")
    return SupportRegions(origin, frame, lo, hi)


class ClimbingTask(TaskState):
    allow_foot_cap_contact = False
    OBS_WIDTHS: ClassVar = {"proprio": 210, "task": 12, "teacher": 7, "privileged": 51}
    OUTCOMES = (
        "episodes",
        "approach_success",
        "front_region_reach",
        "single_front_support",
        "dual_front_support",
        "dual_region_support",
        "brace_success",
        "fall",
        "hold_duration",
        "manipulation_ready",
    )

    def __init__(self, env, model, *args, climbing):
        super().__init__(env, model, *args)
        self.climbing = climbing
        self.targets = command_limits(model, self, climbing["joint_margin_rad"])
        self.rate_target = torch.zeros_like(self.previous_target)
        self.episode_stepped = torch.zeros_like(self.mode)
        self.loco_episodes = torch.zeros(2, device=self.device)
        self.climb_outcomes = torch.zeros(len(self.slopes), len(self.OUTCOMES), device=self.device)
        self.window_loco = torch.zeros_like(self.loco_episodes)
        self.window_climb = torch.zeros_like(self.climb_outcomes)
        self.window_loco_tracking = torch.zeros(2, device=self.device)
        if self.guided:
            self.region_loaded = self.default.new_zeros((self.n, 2))
            self.air_time = torch.zeros_like(self.region_loaded)
            self.last_planted_dist = torch.zeros_like(self.region_loaded)
            self.planted = torch.zeros_like(self.region_loaded, dtype=torch.bool)
            self.region_reached = torch.zeros_like(self.mode)
            self.single_support = torch.zeros_like(self.mode)
            self.dual_region_support = torch.zeros_like(self.mode)
            self.ready = torch.zeros_like(self.mode)
            self.ready_ever = torch.zeros_like(self.mode)
            self.front_distance = torch.zeros_like(self.region_loaded)
            self.rear_ground = torch.zeros_like(self.planted)

    def init_regions(self):
        if self.guided:
            terrain = TerrainContext(*(column[1:] for column in terrain_table(self.env)))
            self.region = support_regions(terrain, self.climbing)

    def reset(self, rows):
        super().reset(rows)
        self.rate_target[rows] = self.previous_target[rows]
        self.episode_stepped[rows] = False
        if self.guided:
            for value in (
                self.region_loaded,
                self.air_time,
                self.last_planted_dist,
                self.planted,
                self.region_reached,
                self.single_support,
                self.dual_region_support,
                self.ready,
                self.ready_ever,
                self.front_distance,
                self.rear_ground,
            ):
                value[rows] = 0

    def _update_targets(self):
        self.rate_target.copy_(self.previous_target)
        self.previous_target.copy_(self.targets.decode(self.executed_action))

    def _reward_actions(self):
        # Use historical physical units for the inherited actor input and Loco cost.
        scale = self.velocity_params.action_scales
        return (self.previous_target - self.default) / scale, (
            self.rate_target - self.default
        ) / scale

    def guidance(self, state, memory=None):
        return approach_guidance(
            state,
            self.approach_goals[self.key_index],
            self.approach_memory if memory is None else memory,
            self.cfg["approach"],
            base_goal=self.bank.qpos[self.key_index, :3],
            dual_support=dual_front_support(
                self.region_loaded, self.cfg["mani"]["minimum_normal_force"]
            ),
            continue_past_approach=True,
        )

    def observation_parts(self, *, student=False, state=None):
        state = self.pose_state() if state is None else state
        proprio, task = self.actor_observation(state, student=student)
        if student:
            return proprio, task
        quat = state[:, 3:7]
        force = self.contact_force[:, :2]
        contacts = (force.norm(dim=-1) > 0.1).any(1)
        velocity = quat_apply_inverse(quat, state[:, 19:22])
        teacher = torch.cat(((velocity / 1.5).clamp(-3, 3), contacts), -1)
        if self.bank is None:
            force = torch.cat((force, torch.zeros_like(force)), dim=1)
        forces = rotate_inverse(quat, force.flatten(1, 2))
        goal = (
            torch.zeros_like(state[:, :7])
            if self.bank is None
            else self.bank.qpos[self.key_index, :7]
        )
        target = quat_apply_inverse(quat, goal[:, :3] - state[:, :3]).clamp(-2, 2)
        reference = torch.cat((target, goal[:, 3:7]), -1) * self.mode[:, None]
        geometry = self.default.new_zeros((self.n, 8))
        if self.guided:
            region = self.region.rows(self.key_index)
            geometry = torch.cat((region.lower.flatten(1), region.upper.flatten(1)), -1)
            geometry = geometry * self.mode[:, None]
        privileged = torch.cat(
            (
                (forces / 40).clamp(-5, 5).flatten(1),
                reference,
                geometry,
                (self.torque / self.velocity_params.effort_limits).clamp(-2, 2),
            ),
            -1,
        )
        return proprio, task, teacher, privileged

    def _accumulate_loco(self, linear, ang, velocity):
        super()._accumulate_loco(linear, ang, velocity)
        self.window_loco_tracking.add_(
            torch.stack(
                (
                    (self.last_stats["velocity_xy_sq"] * ~self.mode).sum(),
                    (~self.mode).sum(),
                )
            )
        )

    def compute_reward(self):
        reward = super().compute_reward()
        self.episode_stepped.fill_(True)
        loco_fall = self.climbing["rewards"]["fall"] * (self.fall & ~self.mode)
        self.last_terms["loco/fall"] = loco_fall
        return reward + loco_fall

    def _climbing_reward_mask(self):
        return self.mode

    def _landing_reward(self, planted, distance, region_u, gate):
        landed = planted & (self.air_time > 0)
        gain = ((self.last_planted_dist - distance) / 0.16).clamp(0, 1)
        cfg = self.climbing
        duration = (self.air_time / cfg["air_target_seconds"]).clamp(0, 1)
        duration *= ((cfg["air_max_seconds"] - self.air_time) / 0.15).clamp(0, 1)
        payoff = landed * duration * gain * ((region_u - 0.05) / 0.20).clamp(0, 1)
        self.air_time.copy_(torch.where(planted, 0.0, self.air_time + self.planted * self.dt))
        self.last_planted_dist.copy_(torch.where(planted, distance, self.last_planted_dist))
        self.planted |= planted
        return payoff.mean(-1) * gate

    def _manipulation(self, state, gravity, feet, velocity, guide=None, loco=None):
        cfg = self.climbing
        physics = self.cfg["mani"]
        active, idx = self.mode, self.key_index
        climbing = self._climbing_reward_mask()
        normal = self.bank.normals[idx]
        regions = self.region.rows(idx)
        sole = feet[:, :2] - GO2_FOOT_RADIUS * normal[:, None]
        distance = regions.distance(sole)
        inside = regions.within(sole, cfg["normal_tolerance"])
        ground = self.contact_force[:, 0, :, 2] > 0.1
        wall = self.preferred_support_force
        support = wall >= physics["minimum_normal_force"]
        self.region_loaded.copy_(wall * inside)
        configured = (support & inside).all(-1) & ground[:, 2:].all(-1)
        actual_wall = (self.contact_force[:, 1] * normal[:, None]).sum(-1) > 0.1
        slip = contact_slip(velocity, normal, ground.float(), actual_wall.float()).amax(-1)
        speed = state[:, 19:22].norm(dim=-1)
        angular = state[:, 22:25].norm(dim=-1)

        if getattr(self, "button_sequence", False):
            valid_press = self.attempt & self.supported_press & ~self.substep_collision
            self.wrong |= active & (
                self.bad_press_candidate | (self.threshold_observed & ~valid_press & ~self.pressed)
            )
            self.pressed |= valid_press & ~self.wrong & ~self.collision_latched & ~self.fall
        else:
            self.wrong |= (self.threshold_observed | self.bad_press_candidate) & active
        self.target_triggered |= self.threshold_observed & active
        self.collision_latched |= self.substep_collision & active
        clean = ~self.fall & ~self.wrong & ~self.collision_latched
        stable = (
            climbing
            & clean
            & configured
            & (slip < physics["maximum_slip_speed"])
            & (speed < physics["maximum_base_speed"])
            & (angular < physics["maximum_angular_speed"])
        )
        self.hold.copy_(torch.where(stable, self.hold + 1, 0))
        brace_event = (self.hold >= self.hold_steps) & ~self.braced
        self.braced |= brace_event
        self.hold_peak.copy_(self.hold_peak.maximum(self.hold * self.dt))
        self.mani_metrics[:, 1] += active

        next_guide = self.guidance(state, guide.memory)
        self.approach_memory.copy_(torch.where(active, next_guide.memory, 0))
        approach_cfg = self.cfg["approach"]
        arrived = (next_guide.distance <= approach_cfg["transition_end_distance"]) & (
            next_guide.yaw_error.abs() <= math.radians(approach_cfg["yaw_tolerance_deg"])
        )
        self.approached |= active & clean & (arrived | configured)
        self.region_reached |= inside.all(-1) & active
        self.single_support |= support.any(-1) & active
        self.dual |= support.all(-1) & active
        self.dual_region_support |= (support & inside).all(-1) & active

        target = self.bank.qpos[idx, :7]
        root_dist = (state[:, :3] - target[:, :3]).norm(dim=-1)
        root_angle = root_angle_sq(state, target).sqrt()
        leg = self.bank.legs[idx]
        cap = self.bank.caps[idx, 0] - self.displacement[:, :1] * normal
        button_distance = button_region_distance(
            sole[self.rows, leg], cap, normal, self.config["scene"]["button_diameter"] / 2
        )
        self.ready.copy_(
            stable
            & self.braced
            & (root_dist <= cfg["ready_root_position"])
            & (root_angle <= cfg["ready_root_angle_rad"])
            & (button_distance >= cfg["ready_min_button_distance"])
            & (button_distance <= cfg["ready_max_button_distance"])
        )
        self.ready_ever |= self.ready
        self.front_distance.copy_(distance)
        self.rear_ground.copy_(ground[:, 2:])
        self.last_stats.update(
            root_distance=root_dist,
            root_angle=root_angle,
            button_region_distance=button_distance,
            stable=stable,
            approach_distance=next_guide.distance,
        )

        cue = guide.velocity
        w = cfg["rewards"]
        stance = (self.region_loaded / cfg["force_reference"]).clamp(0, 1)
        quality = (
            ((speed / 0.20).square() + (angular / 0.70).square() + (slip / 0.12).square())
            .neg()
            .exp()
        )
        hold_gate = configured * quality
        foot_planted = ground[:, :2] | (wall > 0.1)
        air = self._landing_reward(foot_planted, distance, regions.local(sole)[..., 0], guide.gate)
        air *= ~configured & clean & ~self.braced
        region_progress = (-(distance / cfg["region_sigma"]).square()).exp().mean(-1)
        terms = {
            "linear": w["linear"]
            * (-5 * (heading_velocity(state) - cue[:, :2]).norm(dim=-1)).exp(),
            "yaw": w["yaw"]
            * (-5 * (state[:, 22:25] * -gravity).sum(-1).sub(cue[:, 2]).abs()).exp(),
            "region": w["region"] * region_progress * (0.25 + 0.75 * guide.gate),
            "single_support": w["single_support"] * stance.mean(-1),
            "dual_support": w["dual_support"] * stance.prod(-1) * ground[:, 2:].float().mean(-1),
            "stability": w["stability"] * hold_gate,
            "root_regularization": w["root_regularization"]
            * hold_gate
            * (-((root_dist / 0.45).square() + (root_angle / 0.9).square())).exp(),
            "target_rate": w["target_rate"]
            * (self.previous_target - self.rate_target).square().sum(-1),
            "hip_position": w["hip_position"] * state[:, 7:19:3].square().sum(-1),
            "work": w["work"] * (self.torque * state[:, 25:]).abs().sum(-1),
            "slip": w["slip"] * slip,
            "collision": w["collision"] * (self.substep_collision | self.wrong),
            "joint_acceleration": loco["joint_acceleration"],
            "joint_limit": loco["joint_limit"],
        }
        result = {"climb/" + key: self.dt * value * climbing for key, value in terms.items()}
        # Event rewards are applied once, independent of the control timestep.
        result["climb/feet_air"] = w["feet_air"] * air * climbing
        result["climb/fall"] = w["fall"] * (self.fall & active)
        result["climb/brace_event"] = w["brace_event"] * (brace_event & (self.reset_kind != 2))
        self._update_step_outcomes(state, feet)
        return result

    def _update_step_outcomes(self, state, feet):
        self.last_stats["climb_outcomes"] = self.episode_outcomes()

    def finish_mani(self, rows):
        valid = ~self.episode_settled[rows]
        loco = valid & ~self.mode[rows] & self.episode_stepped[rows]
        loco_count = torch.stack((loco.sum(), (loco & self.episode_fall[rows]).sum())).float()
        self.loco_episodes += loco_count
        self.window_loco += loco_count
        if self.guided:
            eligible = (
                valid
                & self.mode[rows]
                & (self.reset_kind[rows] != 2)
                & (self.mani_metrics[rows, 1] > 0)
            )
            events = self.episode_outcomes(rows) * eligible[:, None]
            level = self.terrain_level[rows]
            self.climb_outcomes.index_add_(0, level, events)
            self.window_climb.index_add_(0, level, events)
        super().finish_mani(rows)

    def episode_outcomes(self, rows=slice(None)):
        fall = self.episode_fall[rows]
        clean = ~fall & ~self.wrong[rows] & ~self.collision_latched[rows]
        return torch.stack(
            (
                self.mode[rows],
                self.approached[rows],
                self.region_reached[rows],
                self.single_support[rows],
                self.dual[rows],
                self.dual_region_support[rows],
                self.braced[rows] & clean,
                fall,
                self.hold_peak[rows],
                self.ready_ever[rows] & clean,
            ),
            -1,
        )

    def curriculum_state(self):
        return {
            **super().curriculum_state(),
            "climb_outcomes": self.climb_outcomes.detach().cpu(),
            "loco_episodes": self.loco_episodes.detach().cpu(),
        }

    def set_training_update(self, update):
        pass

    def climbing_metrics(self):
        window = self.window_climb.sum(0).cpu().tolist()
        outcomes = self.climb_outcomes.cpu().tolist()
        lc, lf = self.window_loco.cpu().tolist()
        xy, steps = self.window_loco_tracking.cpu().tolist()
        metrics = {
            "loco/episodes": lc,
            "loco/fall_rate": lf / lc if lc else 0.0,
            "loco/velocity_rmse": math.sqrt(xy / steps) if steps else 0.0,
            "climb/episodes": window[0],
        }
        for i, name in enumerate(self.OUTCOMES[1:], 1):
            suffix = name if name == "hold_duration" else name + "_rate"
            metrics["climb/" + suffix] = window[i] / max(1, window[0])
        counts = torch.bincount(self.terrain_level[self.mode], minlength=len(self.slopes)).tolist()
        for slope, count, row in zip(self.slopes, counts, outcomes, strict=True):
            metrics[f"curriculum/envs_{slope}deg"] = count
            metrics[f"climb/{slope}deg/episodes"] = row[0]
            metrics[f"climb/{slope}deg/brace_success_rate"] = row[6] / max(1, row[0])
        metrics.update(
            {
                "curriculum/mean_slope": sum(s * n for s, n in zip(self.slopes, counts))
                / max(1, sum(counts)),
                "curriculum/max_slope": max(
                    (s for s, n in zip(self.slopes, counts) if n), default=0
                ),
                "curriculum/promotion_count": int(self.promotion_count),
            }
        )
        self.window_climb.zero_()
        self.window_loco.zero_()
        self.window_loco_tracking.zero_()
        return metrics
