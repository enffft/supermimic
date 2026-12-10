"""Manipulation shaping and historical Go2 flat-ground gait regularizers."""

import numpy as np
import torch

from .physics import attitude_error
from .scene import GROUND, WALL
from .teacher import _smoothstep, heading_velocity


def gait_reward_terms(positions, velocities, radius, goal, weights):
    """Historical Go2 gait equations with native MuJoCo sphere FK and velocity.

    Coefficients and equations follow the Go2 PPO/SuperMimic comparison source
    snapshot (supermimic/tasks/go2_gait.py). Contact here is the same smooth
    geometric proxy used in the historical velocity reward.
    """
    height = positions[..., 2] - radius
    speed_sq = velocities[..., :2].square().sum(-1)
    speed = (
        goal[..., :2].square().sum(-1) + (0.25 * goal[..., 2]).square() + 1.0e-8
    ).sqrt() - 1.0e-4
    moving = ((speed - 0.03) / 0.12).clamp(0.0, 1.0)
    swing_speed = torch.tanh((torch.sqrt(speed_sq + 1.0e-6) - 0.001) / 0.5)
    clearance = torch.exp(-((height - 0.05) / 0.025).square())
    swing = torch.sigmoid((height - 0.025) / 0.008)
    diagonal_error = 0.5 * (
        (swing[..., 0] - swing[..., 3]).square() + (swing[..., 1] - swing[..., 2]).square()
    )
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


def brace_errors(state, feet, normal, base_goal, support_goals, radius):
    apex = feet[:, :2] - radius * normal[:, None]
    base_error = (state[:, :3] - base_goal[:, :3]).square().sum(-1)
    foot_error = (apex - support_goals).square().sum(-1)
    return apex, base_error, foot_error


def contact_slip(velocity, normal, ground, wall):
    up = normal.new_tensor((0.0, 0.0, 1.0))
    ground_tangent = velocity - (velocity * up).sum(-1, keepdim=True) * up
    wall_tangent = velocity - (velocity * normal[:, None]).sum(-1, keepdim=True) * normal[:, None]
    return wall * wall_tangent.norm(dim=-1) + (1 - wall) * ground * ground_tangent.norm(dim=-1)


def batched_manipulation_terms(
    state,
    gravity,
    normal,
    leg,
    apex,
    base_goal,
    base_error,
    foot_error,
    wall_force,
    ground,
    tangent_speed,
    cap,
    displacement,
    trigger,
    load_foot,
    established,
    age,
    pressed,
    press_event,
    wrong_event,
    collision,
    action,
    previous_action,
    torque,
    loading,
    previous_loading,
    post_brace_scale,
    standing_z,
    enabled,
    active,
    weights,
    dt,
):
    """The real and imagined reward share shaping and time units.

    Contact and progress inputs are measured hard values in the simulator and
    continuous probabilities in imagination. Success and wrong presses are
    impulses. The remaining terms are rates.
    """
    rows = torch.arange(state.shape[0], device=state.device)
    angle_sq = root_angle_sq(state, base_goal)
    handover = (age / 0.25).clamp(0, 1) * enabled
    orientation_position = base_error / 0.22**2
    shaping = (1 - (1 - post_brace_scale) * handover) * (1 - pressed)
    base_weight = (1 - 0.75 * handover) * shaping
    front = (-foot_error / 0.13**2).exp()
    partner = 1 - leg
    support_shape = front[rows, partner]
    support_pos = torch.lerp(front.mean(-1), support_shape, handover)
    effective = torch.lerp(wall_force[:, :2].amin(-1), wall_force[rows, partner], handover)
    support = (effective / 5.0).clamp(0, 1)
    rear = ground[:, 2:].mean(-1)
    delta = apex[rows, leg] - cap
    clearance = (delta * normal).sum(-1)
    tangent_sq = (delta - clearance[:, None] * normal).square().sum(-1)
    align = (-tangent_sq / 0.060**2).exp()
    approach = (-(clearance.clamp_min(0) / 0.065).square()).exp()
    gate = (1 - pressed) * (0.05 + 0.95 * handover * rear * support * support_shape) * enabled
    recovery = (
        -((state[:, 2] - standing_z) / 0.09).square() - gravity[:, :2].square().sum(-1) / 0.16
    ).exp() * ground.mean(-1)
    rate = {
        "mani_base_position": base_weight * (-base_error / 0.22**2).exp(),
        "mani_base_orientation": base_weight * (-orientation_position - angle_sq / 0.6**2).exp(),
        "mani_support_foot_position": support_pos * shaping,
        "mani_support_contact": support * support_pos * rear * shaping,
        "mani_button_tangent_alignment": gate * align,
        "mani_button_normal_approach": gate * align * approach,
        "mani_button_displacement": gate
        * load_foot
        * established
        * (displacement / trigger).clamp(0, 1),
        "mani_button_success": press_event,
        "mani_recovery": recovery * pressed,
        "action_rate": (action - previous_action).square().sum(-1),
        "joint_velocity": state[:, 25:].square().sum(-1),
        "joint_torque": torque.square().sum(-1),
        "contact_impact": (loading - previous_loading - 12.0).clamp_min(0).square().sum(-1),
        "support_slip": tangent_speed.square().sum(-1),
        "unwanted_collision": collision,
        "wrong_button": wrong_event,
    }
    return {
        "mani/" + key: value
        * active
        * weights[key]
        * (1.0 if key in ("mani_button_success", "wrong_button") else dt)
        for key, value in rate.items()
    }


def root_angle_sq(state, base_goal):
    # acos² has a finite derivative at one, but acos alone does not.
    cosine = (state[:, 3:7] * base_goal[:, 3:7]).sum(-1).abs().clamp(0, 1)
    angle_sq = torch.where(
        cosine > 0.999, 8 * (1 - cosine), 4 * cosine.clamp_max(0.999).acos().square()
    )
    return angle_sq


def climbing_terms(
    state,
    base_goal,
    base_error,
    apex,
    support_goals,
    foot_error,
    velocity,
    wall_force,
    ground,
    slip,
    guide,
    mode,
    settings,
    training,
    dt,
):
    """Shape the transfer onto two finite support targets before tracking the root."""
    cfg = training["approach_brace_reward"]
    weights = training["manipulation_reward"]
    front = wall_force[:, :2]
    load = (front / cfg["support_force_ref"]).clamp(0, 1)
    effective = _smoothstep(front / settings["minimum_normal_force"])
    single, pair = load.mean(-1), load.prod(-1)
    rear = ground[:, 2:]
    pose_weight = torch.lerp(
        torch.full_like(single, cfg["root_pose_floor"]),
        torch.ones_like(single),
        0.5 * (effective.mean(-1) + guide.dual_support),
    )
    reach = (-foot_error / cfg["front_reach_sigma"] ** 2).exp()
    precise = (-foot_error / 0.13**2).exp()
    # Only upward motion below the target that also closes the 3D distance.
    # This vanishes at the target, during a hover, and on a loaded leg.
    delta = support_goals - apex
    toward = (delta * velocity[:, :2]).sum(-1) / foot_error.clamp_min(1e-8).sqrt()
    lift = (
        (velocity[:, :2, 2].clamp_min(0) / 0.20).tanh()
        * (toward.clamp_min(0) / 0.20).tanh()
        * _smoothstep(delta[:, :, 2] / 0.08)
        * (1 - effective)
        * reach
    ).mean(-1)
    stability = (
        -(state[:, 19:22].norm(dim=-1) / settings["maximum_base_speed"]).square()
        - (state[:, 22:25].norm(dim=-1) / settings["maximum_angular_speed"]).square()
        - (slip.amax(-1) / settings["maximum_slip_speed"]).square()
    ).exp()
    region = torch.maximum(guide.gate, guide.dual_support)
    rate = {
        "mani_base_position": weights["mani_base_position"]
        * pose_weight
        * (-base_error / 0.22**2).exp()
        * region,
        "mani_base_orientation": weights["mani_base_orientation"]
        * pose_weight
        * (-root_angle_sq(state, base_goal) / 0.6**2).exp()
        * region,
        "front_reach": cfg["front_reach"]
        * reach.mean(-1)
        * (0.10 + 0.90 * region)
        * (1 - 0.5 * guide.dual_support),
        "front_lift": cfg["front_lift"] * lift * guide.gate * (1 - guide.dual_support),
        "mani_support_foot_position": weights["mani_support_foot_position"]
        * precise.mean(-1)
        * guide.dual_support,
        "single_support": cfg["single_support"] * single * rear.mean(-1),
        "dual_support": cfg["dual_support"] * pair * rear.prod(-1) * (0.5 + 0.5 * stability),
    }
    return {"mani/" + key: val * mode * dt for key, val in rate.items()}


def climbing_velocity_terms(state, command, cfg):
    """Track the horizontal heading-frame command during large body pitch."""
    goal = command[:, :2]
    velocity = heading_velocity(state)
    speed = goal.norm(dim=-1)
    track = (-(velocity - goal).square().sum(-1) / cfg.tracking_sigma_sq).exp()
    if cfg.zero_speed_baseline:
        track = track - (-speed.square() / cfg.tracking_sigma_sq).exp()
    direction = ((goal * velocity).sum(-1) / speed.clamp_min(1e-4) / 0.3).tanh()
    return {
        "track_lin_vel_xy": cfg.linear_tracking * track,
        "command_direction": cfg.command_direction * speed / (speed + 0.1) * direction,
    }


def blend_approach_brace(
    loco,
    brace,
    guide,
    next_guide,
    mode,
    fall,
    first_brace,
    hold,
    state,
    settings,
    params,
):
    """Identical approach/brace mixing on the true and predicted transitions."""
    walking = 1 - guide.gate
    climbing = settings["approach"]["climb_tracking_scale"] * guide.gate
    # Loaded feet brake the command immediately. Retain a little zero-speed
    # tracking until the continuous brace hold has had time to settle.
    settling = _smoothstep(hold / settings["mani"]["hold_seconds"])
    track_weight = 1 - guide.dual_support * (0.65 + 0.35 * settling)
    tracking = climbing_velocity_terms(state, guide.velocity, params.cfg)
    dt = params.dt
    result = {}
    for name, value in loco.items():
        if name in ("action_rate", "joint_torque"):
            continue  # Charged once by the Mani regularizers.
        rate = value * walking
        if name in tracking or name == "track_yaw_rate":
            rate = (rate + tracking.get(name, value) * climbing) * track_weight
        result["mani/approach_" + name] = rate * mode * dt
    for name, value in brace.items():
        if not name.startswith("mani/mani_"):
            # Ground slip is already present among the walking terms.
            result[name] = value * guide.gate if name == "mani/support_slip" else value
    advance = guide.remaining.clamp_min(0) - next_guide.remaining.clamp_min(0)
    align = guide.distance - next_guide.distance
    result["mani/approach_progress"] = (
        settings["approach"]["progress_weight"]
        * torch.lerp(align, advance, guide.gate)
        * (1 - guide.dual_support)
        * mode
    )
    result["mani/fall"] = settings["approach"]["fall_cost"] * fall * mode
    result["mani/brace_event"] = settings["approach"]["brace_success"] * first_brace * mode
    return result
