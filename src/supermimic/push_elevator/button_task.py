"""Closed-loop foot placement on top of the learned approach and stance controller."""

import math

import torch
from unilab.utils.math import quat_apply, quat_apply_inverse

from .dual_head_task import DualHeadTask
from .unilab.feet import GO2_FOOT_RADIUS


def front_ik(point, leg):
    """Front foot centre in trunk coordinates, knee bent backwards (Go2)."""
    side = 1.0 - 2.0 * leg
    x, y, z = point.unbind(-1)
    x, y = x - 0.1934, y - 0.0465 * side
    down = (y.square() + z.square() - 0.0955**2).clamp_min(1e-6).sqrt()
    hip = torch.atan2(y, -z) - torch.atan2(0.0955 * side, down)
    a, b = 0.213, math.hypot(0.213, 0.002)
    k = -torch.acos(((x.square() + down.square() - a * a - b * b) / (2 * a * b)).clamp(-1, 1))
    k = k.clamp(max=-0.86)
    thigh = torch.atan2(-x, down) - torch.atan2(b * k.sin(), a + b * k.cos())
    return torch.stack((hip, thigh, k - math.atan2(0.002, a)), -1)


class ButtonTask(DualHeadTask):
    allow_foot_cap_contact = True
    button_sequence = True
    OUTCOMES = (
        *DualHeadTask.OUTCOMES,
        "attempt",
        "press",
        "release_rebrace",
        "collision",
        "wrong_press",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Joint offsets from the last stable command, mirrored for right-foot tasks.
        self.shift = self.default.new_tensor([0.34, 0.44, 0.79] * 2 + [0.12, 0.45, 0.58] * 2)
        self.head_offset = self.default.new_tensor([0.293, 0.0, -0.06]).expand(self.n, 3)
        self.stance = torch.zeros_like(self.previous_target)
        self.departure = self.default.new_zeros((self.n, 3))
        self.return_age = torch.zeros_like(self.braced_age)
        self.attempt = torch.zeros_like(self.mode)

    def reset(self, rows):
        super().reset(rows)
        self.departure[rows] = 0
        self.return_age[rows] = 0
        self.attempt[rows] = False

    def _update_targets(self):
        super()._update_targets()
        if not self.guided:
            return
        idx = self.key_index
        leg = self.bank.legs[idx]
        active = self.attempt & ~self.collision_latched & ~self.wrong & ~self.recovered
        # Lift away from the panel, travel tangentially, then push into the spring.
        phase = (self.braced_age / 0.36).clamp(0, 1)
        phase = phase * (1 - (self.return_age - 0.16) / 0.27).clamp(0, 1)
        t = (self.braced_age - 0.36).clamp_min(0) * 2.2
        returning = self.pressed
        sweep = ((t - 0.12) / 0.32).clamp(0, 1)
        sweep = torch.where(returning, 1 - ((self.return_age - 0.036) / 0.12).clamp(0, 1), sweep)
        lift = torch.where(returning, self.return_age * 3, t)
        clearance = (lift / 0.12).clamp(0, 1) * (1 - (lift - 0.44) / 0.18).clamp(0, 1)
        normal = self.bank.normals[idx]
        target = self.bank.caps[idx, 0] + normal * (GO2_FOOT_RADIUS - 0.009)
        point = torch.lerp(self.departure, target, sweep[:, None]) + normal * (
            0.063 * clearance[:, None]
        )
        state = self.prev_state
        goal = front_ik(quat_apply_inverse(state[:, 3:7], point - state[:, :3]), leg)
        before = self.rate_target.view(self.n, 4, 3)[self.rows, leg]
        command = self.previous_target.view(self.n, 4, 3)
        shift = self.shift.expand(self.n, -1).clone()
        shift[:, ::3] *= 1 - 2 * leg[:, None]
        stance = self.stance + shift * phase[:, None]
        blend = (self.braced_age / 0.10).clamp(0, 1) * (1 - (self.return_age - 0.18) / 0.22).clamp(
            0, 1
        )
        self.previous_target.lerp_(stance, (blend * active)[:, None])
        raw = command[self.rows, leg]
        weight = torch.where(
            returning, (1 - (self.return_age - 0.14) / 0.08).clamp(0, 1), (t / 0.10).clamp(0, 1)
        )
        desired = torch.lerp(raw, goal, weight[:, None])
        limited = before + (desired - before).clamp(-0.24, 0.24)
        command[self.rows, leg] = torch.where(active[:, None], limited, raw)
        self.previous_target.clamp_(self.targets.lower, self.targets.upper)
        executed = (self.previous_target - self.targets.midpoint) / self.targets.scale
        self.executed_action.copy_(torch.where(active[:, None], executed, self.executed_action))

    def _manipulation(self, state, gravity, feet, velocity, guide=None, loco=None):
        prior_dirty = self.wrong | self.collision_latched
        old_press = self.pressed.clone()
        old_return = self.recovered.clone()
        terms = super()._manipulation(state, gravity, feet, velocity, guide, loco)
        clean = self.mode & ~self.fall & ~self.wrong & ~self.collision_latched
        leg = self.bank.legs[self.key_index]
        foot = feet[self.rows, leg]
        start = self.braced & ~self.attempt & clean & self.last_stats["stable"]
        self.departure.copy_(torch.where(start[:, None], foot, self.departure))
        self.stance.copy_(torch.where(start[:, None], self.previous_target, self.stance))
        self.attempt |= start
        self.braced_age.add_(self.attempt * self.dt)
        self.return_age.add_(self.pressed * self.dt)
        restored = (
            self.pressed
            & clean
            & self.last_stats["stable"]
            & (self.displacement[:, 0] < 0.0005)
            & (self.return_age >= 0.7)
        )
        self.recover_hold.copy_(torch.where(restored, self.recover_hold + 1, 0))
        self.recovered |= self.recover_hold >= self.recover_steps
        # The stance controller must allow unloading one front foot during a reach.
        reach = self.attempt & ~self.recovered & clean
        for key in (
            "linear",
            "yaw",
            "region",
            "single_support",
            "dual_support",
            "stability",
            "root_regularization",
            "feet_air",
        ):
            terms["climb/" + key] *= clean & ~reach
        dirty = self.mode & (self.wrong | self.collision_latched)
        terms["button/invalid"] = -2.0 * (dirty & ~prior_dirty)
        head = state[:, :3] + quat_apply(state[:, 3:7], self.head_offset)
        normal = self.bank.normals[self.key_index]
        clearance = ((head - self.region.origin[self.key_index]) * normal).sum(-1) - 0.047
        terms["button/head_clearance"] = (
            -self.dt * clean * ((0.045 - clearance) / 0.045).clamp(0, 1)
        )
        terms["button/brace_to_reach"] = 2.0 * start
        partner = self.region_loaded[self.rows, 1 - leg] >= self.cfg["mani"]["minimum_normal_force"]
        support = partner & self.rear_ground.all(-1)
        target = self.bank.caps[self.key_index, 0] + GO2_FOOT_RADIUS * normal
        error = (foot - target).norm(dim=-1)
        precision = torch.exp(-(error / 0.08).square())
        calm = torch.exp(-state[:, 22:25].square().sum(-1))
        terms["button/support"] = (
            self.dt * reach * support * (0.5 + calm + 2 * precision * ~self.pressed)
        )
        terms["button/trigger"] = 12.0 * (self.pressed & ~old_press & clean)
        terms["button/return"] = 6.0 * (self.recovered & ~old_return & clean)
        self.last_stats["climb_outcomes"] = self.episode_outcomes()
        return terms

    def episode_outcomes(self, rows=slice(None)):
        base = super().episode_outcomes(rows)
        clean = base[:, 6].bool()
        extra = torch.stack(
            (
                self.attempt[rows],
                self.pressed[rows] & clean,
                self.recovered[rows] & clean,
                self.collision_latched[rows],
                self.wrong[rows],
            ),
            -1,
        )
        return torch.cat((base, extra), -1)

    @classmethod
    def outcome_metrics(cls, row):
        metrics = super().outcome_metrics(row)
        for name, value in zip(cls.OUTCOMES[-5:], row[-5:], strict=True):
            metrics[name + "_rate"] = value / max(1, row[0])
        return metrics
