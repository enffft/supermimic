"""Configuration and checkpoint contracts for the Stage 1 contact-gait Tracker."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackerTuning:
    contact_reward_weight: float = 0.6
    support_force_scale: float = 40.0
    unload_force_scale: float = 15.0
    clearance_reward_weight: float = 0.5
    clearance_sigma: float = 0.020
    lateral_slip_weight: float = 0.5
    lateral_slip_scale: float = 0.09
    jaw_residual_scale: float = 0.010
    tcp_correction_limit: float = 0.15
    tcp_correction_outer_distance: float = 0.30
    tcp_correction_inner_distance: float = 0.10
    tcp_blend_frames: int = 5
    fine_align_weight: float = 1.0
    fine_align_sigma: float = 0.025


TRACKER_TUNING = TrackerTuning()
GAIT_SIZE = 6
JAW_ABSOLUTE = "absolute_opening"
JAW_RESIDUAL = "command_plus_residual"


def checkpoint_gait(metadata):
    """Validate both parts of the coupled observation/action contract."""
    size = metadata.get("gait_condition_size", 0)
    jaw = metadata.get("jaw_action", JAW_ABSOLUTE)
    if (size, jaw) == (GAIT_SIZE, JAW_RESIDUAL):
        return True
    if (size, jaw) == (0, JAW_ABSOLUTE):
        return False
    raise ValueError(f"Unsupported Tracker gait/action contract: {size}, {jaw}")
