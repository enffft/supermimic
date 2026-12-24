"""Pure kinematic-reference tracking terms for flat Go2W training."""

import torch

from unisupermimic.rl.algos.supermimic.geometry import quat_to_mat

from .traversal import wheel_centers

TRACKING_WEIGHTS = {
    "base_linear_velocity": 0.20,
    "base_angular_velocity": 0.10,
    "relative_se2": 0.15,
    "leg_position": 0.20,
    "leg_velocity": 0.08,
    "wheel_velocity": 0.10,
    "wheel_center": 0.05,
    "contact": 0.07,
    "body_pose": 0.05,
}

SCALES = {
    "base_linear_velocity": (0.25, 0.25, 0.08),
    "base_angular_velocity": (0.50, 0.50, 0.30),
    "relative_se2": (0.06, 0.06, 0.12),
    "leg_position": 0.25,
    "leg_velocity": 3.0,
    "wheel_velocity": 3.0,
    "wheel_center": 0.05,
    "contact": 0.20,
    "body_pose": (0.03, 0.15, 0.15),
}


def _score(error, scale):
    scale = error.new_tensor(scale)
    normalized = error / scale
    return torch.exp(-normalized.square().flatten(1).mean(-1))


def tracking_reward_terms(previous, state, reference_previous, reference, wheel_radius):
    """Return normalized, differentiable tracking scores for one transition.

    ``reference`` is the state at the next reference frame. Relative SE(2)
    uses the previous and next reference positions, so the target stays aligned
    to the transition even when a replay window starts in the middle of a clip.
    """
    p, rotation, linear, angular, q, qd = state
    previous_position = previous[0]
    ref_position = reference["base_pos"]
    ref_previous_position = reference_previous["base_pos"]
    ref_rotation = quat_to_mat(reference["base_quat"])

    body_velocity = torch.cat((linear[..., :2], angular[..., 2:3]), -1)
    reference_velocity = torch.cat(
        (reference["base_lin_vel"][..., :2], reference["base_ang_vel"][..., 2:3]), -1
    )
    base_velocity = _score(
        body_velocity - reference_velocity,
        SCALES["base_linear_velocity"][:2] + SCALES["base_linear_velocity"][2:],
    )
    angular_velocity = _score(
        angular - reference["base_ang_vel"], SCALES["base_angular_velocity"]
    )

    actual_delta = p - previous_position
    reference_delta = ref_position - ref_previous_position
    actual_yaw_delta = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    reference_yaw_delta = torch.atan2(ref_rotation[..., 1, 0], ref_rotation[..., 0, 0])
    relative_se2 = _score(
        torch.cat((actual_delta[..., :2] - reference_delta[..., :2],
                   (actual_yaw_delta - reference_yaw_delta).unsqueeze(-1)), -1),
        SCALES["relative_se2"],
    )

    leg_position = _score(q[..., :12] - reference["leg_q"], SCALES["leg_position"])
    leg_velocity = _score(qd[..., :12] - reference["leg_qd"], SCALES["leg_velocity"])
    valid = reference["wheel_rate_valid"].float()
    wheel_error = (qd[..., 12:] - reference["wheel_qd"]) * valid
    wheel_velocity = torch.exp(
        -wheel_error.square().sum(-1) / (SCALES["wheel_velocity"] ** 2 * valid.sum(-1).clamp_min(1))
    )

    actual_wheels = wheel_centers(state) - p[..., None, :]
    reference_wheels = reference["wheel_center_fk"] - ref_position[..., None, :]
    wheel_center = _score(actual_wheels - reference_wheels, SCALES["wheel_center"])

    actual_contact = torch.sigmoid(
        (0.015 - (wheel_centers(state)[..., 2] - wheel_radius).abs()) / 0.004
    )
    reference_contact = reference["contact_mask"].float()
    contact = _score(actual_contact - reference_contact, SCALES["contact"])

    actual_up = rotation[..., :, 2]
    reference_up = ref_rotation[..., :, 2]
    body_pose = _score(
        torch.cat((p[..., 2:3] - ref_position[..., 2:3],
                   actual_up[..., :2] - reference_up[..., :2]), -1),
        SCALES["body_pose"],
    )

    return {
        "base_linear_velocity": base_velocity,
        "base_angular_velocity": angular_velocity,
        "relative_se2": relative_se2,
        "leg_position": leg_position,
        "leg_velocity": leg_velocity,
        "wheel_velocity": wheel_velocity,
        "wheel_center": wheel_center,
        "contact": contact,
        "body_pose": body_pose,
    }


def tracking_reward(previous, state, reference_previous, reference, wheel_radius):
    terms = tracking_reward_terms(previous, state, reference_previous, reference, wheel_radius)
    reward = sum(TRACKING_WEIGHTS[name] * value for name, value in terms.items())
    return reward, terms
