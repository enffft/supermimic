"""Flat-ground Stage 0 with the historical dual-head policy contract."""

import math

import torch

from .dual_head_task import DualHeadTask
from .unilab.curriculum import LATERAL, TURNING


LOCO_DIRECTIONS = (
    "forward",
    "backward",
    "left",
    "yaw_left",
    "mixed",
    "standing",
    "right",
    "yaw_right",
)


class LocoOnlyTask(DualHeadTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.guided or self.bank is not None or not self.task_fixed or self.mode.any():
            raise ValueError("Stage 0 requires the flat scene and only the Loco Head")
        self.direction_totals = self.default.new_zeros(len(LOCO_DIRECTIONS), 6)

    def _accumulate_loco(self, linear, ang, velocity):
        super()._accumulate_loco(linear, ang, velocity)
        direction = torch.where(
            (self.command_type == LATERAL) & (self.command[:, 1] < 0), 6, self.command_type
        )
        direction = torch.where(
            (self.command_type == TURNING) & (self.command[:, 2] < 0), 7, direction
        )
        target_delta = (self.previous_target - self.rate_target).abs().mean(-1)
        self.direction_totals.index_add_(
            0,
            direction,
            torch.stack(
                (
                    torch.ones_like(self.slip),
                    self.last_stats["velocity_xy_sq"],
                    self.last_stats["yaw_sq"],
                    self.slip,
                    target_delta,
                    self.last_stats["saturation"],
                ),
                -1,
            ),
        )

    def climbing_metrics(self):
        result = super().climbing_metrics()
        for name, values in zip(LOCO_DIRECTIONS, self.direction_totals.tolist(), strict=True):
            count, xy, yaw, slip, delta, saturation = values
            denom = max(1, count)
            key = f"loco/direction/{name}"
            result.update(
                {
                    f"{key}/samples": count,
                    f"{key}/xy_rmse": math.sqrt(xy / denom),
                    f"{key}/yaw_rmse": math.sqrt(yaw / denom),
                    f"{key}/slip_mps": slip / denom,
                    f"{key}/target_delta_rad": delta / denom,
                    f"{key}/action_saturation": saturation / denom,
                }
            )
        self.direction_totals.zero_()
        return result
