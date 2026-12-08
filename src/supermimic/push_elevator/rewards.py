"""Manipulation shaping and historical Go2 flat-ground gait regularizers."""

import numpy as np
import torch

from .physics import attitude_error
from .scene import GROUND, WALL


def gait_reward_terms(positions, velocities, radius, goal, weights):
    """Historical Go2 gait equations with native MuJoCo sphere FK and velocity.

    Coefficients and equations follow the Go2 PPO/SuperMimic comparison source
    snapshot (supermimic/tasks/go2_gait.py). Contact here is the same smooth
    geometric proxy used in the historical velocity reward.
    """
    height = positions[..., 2] - radius
    speed_sq = velocities[..., :2].square().sum(-1)
    speed = (goal[..., :2].square().sum(-1) + (0.25 * goal[..., 2]).square() + 1.0e-8).sqrt() - 1.0e-4
    moving = ((speed - 0.03) / 0.12).clamp(0.0, 1.0)
    swing_speed = torch.tanh((torch.sqrt(speed_sq + 1.0e-6) - 0.001) / 0.5)
    clearance = torch.exp(-((height - 0.05) / 0.025).square())
    swing = torch.sigmoid((height - 0.025) / 0.008)
    diagonal_error = 0.5 * ((swing[..., 0] - swing[..., 3]).square() + (swing[..., 1] - swing[..., 2]).square())
    support_error = ((swing.sum(-1) - 2.0) / 2.0).square()
    stance = torch.sigmoid((0.015 - height) / 0.005)
    return {
        "feet_clearance": weights["feet_clearance"] * moving * (clearance * swing_speed).mean(-1),
        "diagonal_gait": weights["diagonal_gait"] * moving * (diagonal_error + support_error),
        "feet_slip": weights["feet_slip"] * (stance * speed_sq).mean(-1),
    }


def manipulation_terms(
    scene,
    goal,
    leg,
    foot_velocity,
    contact,
    displacement,
    event,
    completed,
    action,
    previous_action,
    weights,
    previous_normal_force,
):
    d = scene.data
    n = scene.surface.normal_world
    feet = d.geom_xpos[scene.foot]
    pose = 0 if goal.brace_only else 1
    support = slice(0, 2) if goal.brace_only else [1 - leg]
    support_point = feet[support] - scene.radius[support, None] * n
    apex = feet[leg] - scene.radius[leg] * n
    delta = scene.surface.world_to_surface(
        apex - scene.button_center[0] + scene.surface.origin_world
    )
    tangent, normal = np.linalg.norm(delta[:2]), delta[2]
    support_load = max(0.0, np.min(contact.forces[support, WALL] @ n))
    support_centred = np.exp(
        -(np.linalg.norm(support_point - goal.contact_points[pose, support]) ** 2) / 0.13**2
    )
    base_pos = np.exp(-(np.linalg.norm(d.qpos[:3] - goal.qpos[pose, :3]) ** 2) / 0.22**2)
    base_rot = np.exp(-(attitude_error(d.qpos[3:7], goal.qpos[pose, 3:7]) ** 2) / 0.6**2)
    support_activity = min(support_load / goal.support_normal_threshold, 1.0)
    rear = contact.active[2:, GROUND].mean()
    gate = 0.10 + 0.90 * support_centred * support_activity * rear
    approach = 1.0 - float(completed and not goal.brace_only)
    button_gate = 0.0 if goal.brace_only else approach * gate
    alignment = np.exp(-((tangent / 0.060) ** 2))
    clearance = np.exp(-((max(0.0, normal) / 0.065) ** 2))
    actual_press = np.clip(displacement[0] / scene.button_geometry.trigger, 0.0, 1.0)
    active = contact.active[:, GROUND] | contact.active[:, WALL]
    slip = foot_velocity.copy()
    on_surface = contact.active[:, WALL]
    slip[on_surface] -= (slip[on_surface] @ n)[:, None] * n
    slip[~on_surface, 2] = 0.0
    # The successful task state stays internal to the reward and termination logic.
    upright = np.exp(-(attitude_error(d.qpos[3:7], np.array([1.0, 0.0, 0.0, 0.0])) ** 2) / 0.45**2)
    standing = (
        np.exp(-(((d.qpos[2] - 0.33) / 0.09) ** 2)) * upright * contact.active[:, GROUND].mean()
    )
    normal_forces = np.linalg.norm(contact.forces, axis=-1).sum(axis=-1)
    rates = {
        "mani_base_position": approach * base_pos,
        "mani_base_orientation": approach * base_pos * base_rot,
        "mani_support_foot_position": approach * support_centred,
        "mani_support_contact": approach * support_activity * support_centred * rear,
        "mani_button_tangent_alignment": button_gate * alignment,
        "mani_button_normal_approach": button_gate * alignment * clearance,
        "mani_button_displacement": button_gate * actual_press * contact.button_feet[0, leg],
        "mani_button_success": float(event[0] and not goal.brace_only),
        "mani_recovery": float(completed and not goal.brace_only) * standing,
        "action_rate": np.sum((action - previous_action) ** 2),
        "joint_velocity": np.sum(d.qvel[6:18] ** 2),
        "joint_torque": np.sum(d.qfrc_actuator[6:18] ** 2),
        "contact_impact": np.sum(
            np.maximum(normal_forces - previous_normal_force - 12.0, 0.0) ** 2
        ),
        "support_slip": np.sum(slip[active] ** 2),
        "unwanted_collision": min(contact.unexpected_count, 8),
        "wrong_button": float(event.any() if goal.brace_only else event[1:].any()),
    }
    # Success and wrong-button events are impulses. All other weights are rates.
    return {key: float(val) * weights[key] for key, val in rates.items()}, normal_forces
