"""Independent speed and physical terrain curricula for the mixed Go2W atlas."""

import numpy as np
import torch

from unisupermimic.rl.algos.supermimic.geometry import matvec
from unisupermimic.tasks.velocity.go2.command_sampler import command_modes

from .curriculum import UnifiedCurriculum, UnifiedSampler
from .traversal import wheel_centers


def pure_skill(goal):
    """Standing is zero. Pure signed x/y/yaw are 1–6. Coupled commands are -1."""
    active = goal != 0
    count = active.sum(-1)
    axis = active.long().argmax(-1)
    signed = 1 + 2 * axis + (goal.gather(-1, axis[..., None]).squeeze(-1) < 0).long()
    return torch.where(count == 0, 0, torch.where(count == 1, signed, -1))


class GroundedSampler(UnifiedSampler):
    def __init__(self, cfg, device):
        super().__init__(cfg.curriculum, device)
        self.grounding = cfg.grounding
        self.cfg = cfg.curriculum
        self.initial = torch.tensor(self.cfg.initial_command_ranges, device=device)
        self.target = torch.tensor(self.cfg.target_command_ranges, device=device)
        if (
            len(self.cfg.motion_mix) != 4
            or min(self.cfg.motion_mix) < 0
            or abs(sum(self.cfg.motion_mix) - 1.0) > 1e-6
            or not 0 <= self.cfg.target_command_coverage <= 1
            or not 0 <= self.cfg.stand_fraction < 1
            or not 0 <= self.cfg.stair_straight_fraction <= 1
            or not 0.10 < self.cfg.stair_forward_range[0] < self.cfg.stair_forward_range[1]
        ):
            raise ValueError("Invalid V1 command mixture")
        if (
            self.initial.shape != (3, 2)
            or self.target.shape != (3, 2)
            or bool((self.initial[:, 0] >= 0).any() or (self.initial[:, 1] <= 0).any())
            or bool(
                (self.target[:, 0] > self.initial[:, 0]).any()
                or (self.target[:, 1] < self.initial[:, 1]).any()
            )
        ):
            raise ValueError("Target signed command ranges must include initial ranges")

    def sample(self, domain, speed_levels):
        n = len(domain)
        rand = torch.rand(n, 12, device=self.device, generator=self.rng)
        axes = torch.arange(3, device=self.device)
        negative = rand[:, :3] < 0.5
        idx = 1 + 2 * axes + negative.long()
        progress = speed_levels.gather(1, idx) / 9
        target_sample = rand[:, 3] < self.cfg.target_command_coverage
        progress = torch.where(target_sample[:, None], 1.0, progress)
        low = torch.lerp(self.initial[:, 0], self.target[:, 0], progress)
        high = torch.lerp(self.initial[:, 1], self.target[:, 1], progress)
        magnitude = torch.where(negative, -low, high)
        signed = torch.where(negative, -1, 1)
        goal = signed * (0.05 + rand[:, 4:7] * (magnitude - 0.05))
        thresholds = torch.as_tensor(self.cfg.motion_mix, device=self.device).cumsum(0)
        mode = (rand[:, 7, None] >= thresholds[:3]).sum(-1)
        goal = goal * ((axes == mode[:, None]) | (mode[:, None] == 3))
        goal = torch.where((rand[:, 8] < self.cfg.stand_fraction)[:, None], 0.0, goal)
        obstacle = domain >= 2
        straight = rand[:, 9] < self.cfg.stair_straight_fraction
        low, high = self.cfg.stair_forward_range
        directed = torch.stack(
            (
                low + (high - low) * rand[:, 4],
                (2 * rand[:, 5] - 1) * 0.035 * ~straight,
                (2 * rand[:, 6] - 1) * 0.12 * ~straight,
            ),
            -1,
        )
        goal = torch.where(obstacle[:, None], directed, goal)
        hold = torch.where(
            domain == 0,
            2.0 + 3.0 * rand[:, 11],
            self.grounding.terrain_seconds + 0.02,
        )
        return goal, command_modes(goal), domain >= 4, hold


class GroundedCurriculum(UnifiedCurriculum):
    def __init__(self, n, origins, cfg, command_domain, device):
        if origins.shape != (6, 8, 3):
            raise ValueError("Expected six terrain levels and eight Go2W domains")
        super().__init__(
            n,
            np.concatenate((origins[:, 1:], origins[-1:, 1:].repeat(4, axis=0))),
            cfg,
            command_domain,
            device,
        )
        self.flat_origin = torch.as_tensor(
            origins[0, 0], device=device, dtype=torch.float32
        ).clone()
        # The entire flat column shares one continuous surface across six atlas rows.
        self.flat_origin[0] = float(origins[:, 0, 0].mean())
        self.coverage_level.clamp_(max=5)
        self.episode_timeout = torch.zeros_like(self.episode_fall)
        self.episode_collision = torch.zeros_like(self.episode_fall)
        self.support_steps = torch.zeros_like(self.steps)
        self.flat_tracking = torch.zeros((n, 7, 4), device=device)
        self.flat_tracking_count = torch.zeros((n, 7), device=device)
        self.statistics.update(
            {
                key: torch.zeros((8, 6), dtype=torch.long, device=device)
                for key in (
                    "attempts",
                    "successes",
                    "falls_v1",
                    "stuck",
                    "timeouts",
                    "illegal_collisions",
                    "promotion_count",
                    "demotion_count",
                )
            }
        )

    flat_skill_index = staticmethod(pure_skill)

    def observe(self, state, goal, fallen, heading=0.0, traversal=None):
        super().observe(state, goal, fallen, heading, traversal)
        skill = self.skill.clamp(0, 6)
        ids = torch.arange(len(goal), device=goal.device)
        eligible = (self.fixed_domain == 0) & (self.skill > 0)
        axis = ((skill - 1).clamp_min(0) // 2)[:, None]
        rotation = state[1].transpose(-1, -2)
        velocity = torch.cat(
            (matvec(rotation, state[2])[:, :2], matvec(rotation, state[3])[:, 2:3]), -1
        )
        command = goal.gather(1, axis).squeeze(-1)
        measured = velocity.gather(1, axis).squeeze(-1)
        scale = torch.where(axis.squeeze(-1) == 2, 0.09, 0.045)
        tolerance = torch.maximum(scale, command.abs() * 0.45)
        tracking_error = ((measured - command) / tolerance).square()
        # Measure off-axis motion in units specific to each axis.
        drift = (velocity / velocity.new_tensor([0.10, 0.10, 0.24])).square()
        drift.scatter_(1, axis, 0.0)
        observation = torch.stack(
            (
                tracking_error,
                drift.sum(-1),
                measured * command.sign(),
                command.abs(),
            ),
            -1,
        )
        self.flat_tracking[ids, skill] += torch.where(eligible[:, None], observation, 0.0)
        self.flat_tracking_count[ids, skill] += eligible
        self.skill_episode_level[ids, skill] = torch.where(
            eligible | ((self.fixed_domain == 0) & (self.skill == 0)),
            self.flat_levels[ids, skill],
            self.skill_episode_level[ids, skill],
        )

    def flat_skill_outcomes(self, ids, promote, demote):
        count = self.flat_tracking_count[ids, 1:]
        error, drift, directed, target = self.flat_tracking[ids, 1:].unbind(-1)
        enough = count >= max(50, self.cfg.min_steps)
        ratio = directed / target.clamp_min(1e-6)
        survives = (~self.episode_fall[ids] & ~self.episode_collision[ids])[:, None]
        promote[:, 1:] = (
            enough
            & survives
            & (error <= count)
            & (drift <= count)
            & (ratio >= self.cfg.flat_promote)
            & (ratio <= 1.35)
        )
        demote[:, 1:] = enough & (
            ~survives | (ratio < self.cfg.flat_demote) | (ratio > 1.7) | (error > 2.25 * count)
        )
        promote[:, :1] &= survives
        return promote, demote

    def terrain_promotion_override(self, ids):
        domain = self.fixed_domain[ids]
        steps = self.steps[ids].clamp_min(1)
        supported = self.support_steps[ids] >= 0.70 * steps
        safe = ~self.episode_fall[ids] & ~self.episode_collision[ids] & supported
        tracking = (self.error[ids] / steps).sqrt()
        rough = (self.expected[ids] >= self.cfg.min_translation) & (tracking < 0.25)
        slope = self.in_channel[ids] & (self.max_safe_progress[ids] >= 3.8)
        return safe & torch.where(domain == 1, rough, slope)

    def _mastery(self, ids, *, track_flat=True):
        levels = self.terrain_level[ids].clamp_max(5)
        domain = self.fixed_domain[ids]
        eligible = self.episode_ended[ids]
        old = self.mastery[ids].clone()
        # The legacy progression uses a geometric proxy. Replace it with physical traversal.
        self.curriculum_crossed_obstacle[ids] = self.traversal_success[ids]
        super()._mastery(ids, track_flat=track_flat)
        physical = self.mastery[ids].clamp_max(5)
        self.mastery[ids] = torch.where(domain == 0, self.mastery[ids], physical)
        scope = domain * 6 + levels
        distance = self.max_safe_progress[ids]
        timeouts = self.episode_timeout[ids]
        flat_success = (
            (self.steps[ids] >= self.cfg.min_steps)
            & ~self.episode_fall[ids]
            & ~self.episode_collision[ids]
            & ((self.error[ids] / self.steps[ids].clamp_min(1)).sqrt() < 0.22)
        )
        success = torch.where(
            domain == 0,
            flat_success,
            torch.where(
                domain >= 4, self.traversal_success[ids], self.terrain_promotion_override(ids)
            ),
        )
        for name, flag in {
            "attempts": eligible,
            "successes": eligible & success,
            "falls_v1": eligible & self.episode_fall[ids],
            "stuck": eligible & timeouts & (domain >= 4) & ~success & (distance < 0.25),
            "timeouts": eligible & timeouts,
            "illegal_collisions": eligible & self.episode_collision[ids],
            "promotion_count": eligible & (self.mastery[ids] > old),
            "demotion_count": eligible & (self.mastery[ids] < old),
        }.items():
            self.statistics[name].view(-1).scatter_add_(0, scope, flag.long())

    def reset(self, ids, rng, *, track_flat=True):
        # Flat speed levels can reach nine, but flat geometry always uses level zero.
        positions = super().reset(ids, rng, track_flat=track_flat)
        flat = self.fixed_domain[ids] == 0
        self.terrain_level[ids] = torch.where(flat, 0, self.terrain_level[ids])
        positions[flat] = self.flat_origin
        self.start_xy[ids] = positions[:, :2]
        self.previous_xy[ids] = positions[:, :2]
        self.episode_timeout[ids] = False
        self.episode_collision[ids] = False
        self.support_steps[ids] = 0
        self.flat_tracking[ids] = 0
        self.flat_tracking_count[ids] = 0
        return positions

    def summary(self):
        result = super().summary()
        for key in (
            "attempts",
            "successes",
            "falls_v1",
            "stuck",
            "timeouts",
            "illegal_collisions",
            "promotion_count",
            "demotion_count",
        ):
            result["falls" if key == "falls_v1" else key] = self.statistics[key].cpu().tolist()
        return result


def physical_success(command, state, contacts, fallen):
    meta = command.traversal
    wheels = wheel_centers(state)
    progress = (wheels[..., 0] - meta[:, None, 3]).amin(-1)
    z = state[0][:, 2]
    in_lane = (torch.cat((wheels[..., 1], state[0][:, 1:2]), -1) - meta[:, 1:2]).abs()
    ready = (
        (meta[:, 9] > 0)
        & (progress > 0.10)
        & (state[0][:, 0] > meta[:, 3] + 0.08)
        & ((z - meta[:, 2]).abs() < 0.12)
        & (state[1][:, 2, 2] > 0.8)
        & (state[2][:, 2].abs() < 0.25)
        & (in_lane.amax(-1) < 0.5)
        & command.curriculum.in_channel
        & ~fallen
        & ~command.curriculum.episode_fall
        & ~command.curriculum.episode_collision
        & contacts["contact_valid"]
        & (contacts["wheel_contact"].sum(-1) >= 3)
        & ~contacts["nonwheel_collision"][:, 1]
    )
    command.success_hold.copy_(torch.where(ready, command.success_hold + 1, 0))
    return command.success_hold >= 10
