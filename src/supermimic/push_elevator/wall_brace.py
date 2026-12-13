"""Autonomous standing approach and sustained bilateral wall contact."""

import torch
from unilab.utils.math import quat_apply

from .dual_head_task import MANI_HEAD, DualHeadTask


def configure_wall_brace(cfg):
    """Use one standing start. Locomotion still drives the approach."""
    cfg.pop("mani_spawn", None)
    cfg["head_routing"] = "precontact"
    cfg["task_distribution"].update(locomotion_fraction=0.0, manipulation_fraction=1.0)
    cfg["loco_command_curriculum"]["initial_scale"] = 1.0
    cfg["climbing"]["wall_brace"] = {
        "setback": 0.955,
        "finish_seconds": 2.0,
        "loco_noise_scale": 0.35,
        "std_scale": 0.50,
        # First half retains all levels, second half can progress on clean holds.
        "initial_slopes": [15, 20, 30, 40, 50, 60, 70, 80, 90, 30, 40, 40, 50, 50, 60, 60, 70, 90],
    }
    cfg["ppo"].update(
        learning_rate=3e-6,
        schedule="fixed",
        learning_epochs=3,
        minibatch_size=4096,
        entropy_coef=0.0005,
        save_interval=10,
    )
    return cfg


class WallBraceTask(DualHeadTask):
    OUTCOMES = (*DualHeadTask.OUTCOMES, "finish_stable", "collision", "wrong_press")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.climbing["wall_brace"]
        self.finish_steps = round(cfg["finish_seconds"] / self.dt)
        self.head_offset = self.default.new_tensor([0.293, 0.0, -0.06]).expand(self.n, 3)
        self.best_reach = torch.zeros_like(self.slip)
        self.best_hold = torch.zeros_like(self.slip)
        self.practice = self.rows % len(cfg["initial_slopes"]) < len(cfg["initial_slopes"]) // 2

    def seed_course(self):
        levels = [self.slopes.index(s) for s in self.climbing["wall_brace"]["initial_slopes"]]
        self.terrain_level.copy_(self.rows.new_tensor(levels)[self.rows % len(levels)] * self.mode)

    def _adjust_standing_spawn(self, stand, key, reset_kind, sample):
        goal = self.approach_goals[key]
        yaw = goal[:, 2]
        axis = torch.stack((yaw.cos(), yaw.sin()), -1)
        toe = self.region.origin[key, :2]
        setback = ((toe - goal[:, :2]) * axis).sum(-1)
        stand[:, :2] = (
            goal[:, :2] + axis * (setback - self.climbing["wall_brace"]["setback"])[:, None]
        )
        stand[:, 3], stand[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
        return stand

    def reset(self, rows):
        super().reset(rows)
        self.best_reach[rows] = 0
        self.best_hold[rows] = 0

    def fallen(self):
        # End disqualified trials immediately, but keep physical falls separate.
        physical = super().fallen()
        return physical | (
            self.mode
            & (self.substep_collision | self.threshold_observed | self.bad_press_candidate)
        )

    def promotion_success(self, rows, braced):
        return braced & ~self.practice[rows] & (self.hold[rows] >= self.finish_steps)

    def _front_progress(self, valid):
        reach = (-self.front_distance.amax(-1) / 0.32).exp()
        improvement = (reach - self.best_reach).clamp_min(0) * valid
        self.best_reach.add_(improvement)
        return 5.0 * improvement, reach, reach

    def _manipulation(self, state, gravity, feet, velocity, guide=None, loco=None):
        mani = self.active_head == MANI_HEAD
        terms = super()._manipulation(state, gravity, feet, velocity, guide, loco)
        invalid = self.collision_latched | self.wrong
        valid = mani & ~invalid & ~self.fall
        idx = self.key_index
        normal = self.bank.normals[idx]
        # Reward the worse foot. The broad kernel still has a gradient before contact.
        progress_reward, reach, upright_reach = self._front_progress(valid)
        head = state[:, :3] + quat_apply(state[:, 3:7], self.head_offset)
        gap = ((head - self.region.origin[idx]) * normal).sum(-1) - 0.047
        closing = (-(velocity[:, :2] * normal[:, None]).sum(-1)).clamp_min(0)
        near = self.front_distance < 0.10
        # Do not reward tracking a forward command into the wall.
        terms["climb/linear"] *= (gap / 0.25).clamp(0, 1)
        terms["climb/feet_air"] *= 0.25
        terms["climb/collision"].zero_()
        for key in (
            "linear",
            "yaw",
            "region",
            "single_support",
            "dual_support",
            "stability",
            "root_regularization",
        ):
            terms["climb/" + key] *= valid
        terms["wall/progress"] = progress_reward
        terms["wall/reach"] = (
            self.dt
            * valid
            * (
                2.5 * reach
                + 0.8 * torch.exp(-self.last_stats["root_angle"].square() / 0.25) * upright_reach
            )
        )
        terms["wall/clearance"] = (
            -self.dt
            * valid
            * (3 * ((0.10 - gap) / 0.10).clamp(0, 1) + 0.25 * (closing.square() * near).sum(-1))
        )
        terms["wall/invalid"] = -2.5 * invalid * self.mode
        # Peak progress cannot be collected twice by repeatedly breaking contact.
        progress = (self.hold.float() / self.finish_steps).clamp_max(1)
        advance = (progress - self.best_hold).clamp_min(0) * valid
        self.best_hold.add_(advance)
        terms["wall/hold"] = 5 * advance + self.dt * valid * self.last_stats["stable"] * (
            1.0 + 2.0 * progress
        )
        return terms

    def episode_outcomes(self, rows=slice(None)):
        base = super().episode_outcomes(rows)
        final = base[:, 6].bool() & (self.hold[rows] >= self.finish_steps)
        return torch.cat(
            (base, torch.stack((final, self.collision_latched[rows], self.wrong[rows]), -1)), -1
        )

    @classmethod
    def outcome_metrics(cls, row):
        results = super().outcome_metrics(row)
        for key, value in zip(cls.OUTCOMES[-3:], row[-3:], strict=True):
            results[key + "_rate"] = value / max(row[0], 1)
        return results

    def climbing_metrics(self):
        window = self.window_climb.tolist()
        metrics = super().climbing_metrics()
        for slope, row in zip(self.slopes, window, strict=True):
            prefix = f"wall/{slope}deg/"
            metrics[prefix + "episodes"] = row[0]
            for name in (
                "finish_stable",
                "brace_success",
                "dual_region_support",
                "collision",
                "fall",
            ):
                metrics[prefix + name + "_count"] = row[self.OUTCOMES.index(name)]
        return metrics
