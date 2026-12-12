"""Historical Direct Goal policy contract, shared by collection and BPTT."""

import hashlib
import math
from pathlib import Path, PosixPath
from typing import NamedTuple

import torch
import torch.nn.functional as F

from supermimic.kinematics.rotations import (
    heading_yaw,
    projected_gravity,
    quat_apply_inverse,
    wrap_to_pi,
)
from supermimic.policy.nets import Policy, PolicyCfg

HISTORY_TERMS = (12, 12, 3, 3, 12)
ACTOR_WIDTH = 222
GO2_ASSET_HASH = "4f306754e9b3d73930ac8362aa456eb8912f2e886665618e7eced9627c1704a4"


def make_actor():
    return Policy(
        PolicyCfg(
            history=5,
            num_joints=12,
            goal_dim=12,
            goal_term_sizes=(3, 1, 3, 3, 1, 1),
            goal_term_scale=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            goal_interface="loco_mani",
            goal_encoding="direct",
            action_output="tanh",
        )
    )


def load_historical_actor(actor, path, joint_names):
    with torch.serialization.safe_globals([PosixPath]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = payload["config"]["policy"]
    required = {
        "history": 5,
        "num_joints": 12,
        "goal_dim": 3,
        "goal_encoding": "direct",
        "action_output": "tanh",
    }
    expected = (
        payload.get("robot_name") == "go2"
        and payload.get("task_name") == "velocity_command"
        and tuple(payload.get("robot_joint_names", ())) == tuple(joint_names)
        and payload.get("robot_model_sha256") == GO2_ASSET_HASH
        and payload.get("actuator_model_version")
        == "go2_urdf_builtin_pd_kp40_kd1_effort_23p7_35p55_v2"
        and all(cfg.get(k) == v for k, v in required.items())
    )
    if not expected:
        raise ValueError("Historical checkpoint robot, actuators, or Actor contract differs")
    source = payload["policy"]
    dest = actor.state_dict()
    if set(source) != set(dest) or any(not torch.isfinite(v).all() for v in source.values()):
        raise ValueError("Historical Actor keys differ or contain non-finite values")
    if not torch.equal(source["decoder.scale"], dest["decoder.scale"].cpu()) or not torch.equal(
        source["decoder.goal_scale"], dest["decoder.goal_scale"][:3].cpu()
    ):
        raise ValueError("Historical Actor observation or command scales differ")
    first = next(
        name for name in dest if name.startswith("decoder.mlp.") and name.endswith(".weight")
    )
    if source[first].shape[1] != 213 or dest[first].shape[1] != ACTOR_WIDTH:
        raise ValueError("Unexpected historical Actor input width")
    mapped = dict(
        source,
        **{
            first: torch.nn.functional.pad(source[first], (0, 9)),
            "decoder.goal_scale": dest["decoder.goal_scale"],
        },
    )
    actor.load_state_dict(mapped, strict=True)
    old = Policy(
        PolicyCfg(
            history=5,
            num_joints=12,
            goal_dim=3,
            goal_term_sizes=(3,),
            goal_term_scale=(1.0,),
            goal_encoding="direct",
            action_output="tanh",
        )
    )
    old.load_state_dict(source, strict=True)
    device = actor.decoder.scale.device
    generator = torch.Generator().manual_seed(504)
    with torch.no_grad():
        history, goal = (
            torch.randn(32, 210, generator=generator),
            torch.randn(32, 3, generator=generator),
        )
        expected_action = old(history, goal)
        error = (
            (
                actor(history.to(device), torch.nn.functional.pad(goal, (0, 9)).to(device)).cpu()
                - expected_action
            )
            .abs()
            .max()
            .item()
        )
    if error > 5e-6:
        raise ValueError(f"Expanded Actor changed historical output by {error}")
    with Path(path).open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    return {"path": str(Path(path).resolve()), "sha256": sha, "max_output_error": error}


def flatten_history(history):
    return torch.cat([term.flatten(1) for term in history.split(HISTORY_TERMS, -1)], -1)


def proprio_frame(state, default, clean_action, bias):
    return torch.cat(
        (
            state[:, 7:19] - default + bias,
            state[:, 25:],
            state[:, 22:25],
            projected_gravity(state[:, 3:7]),
            clean_action,
        ),
        -1,
    )


def task_command(state, context, velocity, virtual_velocity=None):
    quat, pos = state[:, 3:7], state[:, :3]
    normal = context.normal
    mani = context.mode[:, None]
    relative = quat_apply_inverse(quat, context.caps[:, 0] - pos)
    normal_body = quat_apply_inverse(quat, normal)
    face = context.wall_center + normal * context.half_size[:, 2:]
    distance = ((pos - face) * normal).sum(-1, keepdim=True)
    return torch.cat(
        (
            torch.where(mani, virtual_velocity, velocity)
            if virtual_velocity is not None
            else velocity * ~mani,
            mani,
            relative * mani,
            normal_body * mani,
            distance * mani,
            context.leg[:, None] * mani,
        ),
        -1,
    )


def locomotion_targets(executed, params):
    """Historical Go2 position targets with the original soft joint limits."""
    soft_lo, soft_hi = params.soft_joint_limits.unbind(-1)
    return (params.default_joint_pos + params.action_scales * executed).clamp(soft_lo, soft_hi)


def joint_targets(executed, previous, mode, alpha, params, limits, slew, guide_gate=None):
    default = params.default_joint_pos
    lo, hi = limits.unbind(-1)
    # Use the same per-joint historical scales and soft limits in both phases.
    loco = locomotion_targets(executed, params)
    span = torch.where(executed >= 0, hi - default, default - lo)
    wide = default + executed * span
    if guide_gate is not None:
        alpha = alpha * guide_gate[:, None]
    target = torch.lerp(loco, wide, alpha)
    target = previous + (target - previous).clamp(-slew, slew)
    use_slew = mode if guide_gate is None else mode & (guide_gate > 0)
    return torch.where(use_slew[:, None], target, loco)


class Approach(NamedTuple):
    distance: torch.Tensor
    yaw_error: torch.Tensor
    velocity: torch.Tensor
    gate: torch.Tensor
    memory: torch.Tensor
    dual_support: torch.Tensor
    remaining: torch.Tensor


def approach_goal(context, settings):
    """A level, heading-aligned region behind the foot of the finite fixture."""
    forward = F.normalize(-context.normal[:, :2], dim=-1)
    toe = (
        context.wall_center
        + context.normal * context.half_size[:, 2:3]
        - context.frame[:, :, 0] * context.half_size[:, :1]
    )[:, :2]
    goal = context.base_goal[:, :2]
    station = ((goal - toe) * forward).sum(-1)
    approach_station = (station - settings["root_backoff"]).clamp(
        min=-settings.get("max_toe_clearance", math.inf), max=-settings["toe_clearance"]
    )
    xy = goal + (approach_station - station)[:, None] * forward
    yaw = torch.atan2(forward[:, 1], torch.where(context.mode, forward[:, 0], 1.0))
    return torch.cat((xy, yaw[:, None]), -1)


def _smoothstep(value):
    u = value.clamp(0.0, 1.0)
    return u.square() * (3.0 - 2.0 * u)


def heading_velocity(state):
    yaw = heading_yaw(state[:, 3:7])
    x, y = state[:, 19:21].unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((x * c + y * s, y * c - x * s), -1)


def dual_front_support(front_load, minimum):
    """Continuous braking strength from both front feet on the fixture."""
    return _smoothstep(front_load / minimum).prod(-1)


def approach_guidance(
    state, goal, memory, settings, *, base_goal, dual_support, continue_past_approach=False
):
    """Align to Goal A, then drive up the fixture toward the brace region."""
    offset = goal[:, :2] - state[:, :2]
    distance = offset.norm(dim=-1)
    yaw = heading_yaw(state[:, 3:7])
    error = wrap_to_pi(goal[:, 2] - yaw)
    c, s = yaw.cos(), yaw.sin()
    axis = torch.stack((goal[:, 2].cos(), goal[:, 2].sin()), -1)
    side_axis = torch.stack((-axis[:, 1], axis[:, 0]), -1)
    along = (offset * axis).sum(-1)
    across = (offset * side_axis).sum(-1)
    remaining = ((base_goal[:, :2] - state[:, :2]) * axis).sum(-1)
    near = _smoothstep(
        (settings["transition_start_distance"] - distance)
        / (settings["transition_start_distance"] - settings["transition_end_distance"])
    )
    tolerance = math.radians(settings["yaw_tolerance_deg"])
    aligned = _smoothstep(2.0 - error.abs() / tolerance)
    upright = -projected_gravity(state[:, 3:7])[:, 2]
    safe = _smoothstep((upright - 0.65) / 0.25) * _smoothstep((state[:, 2] - 0.18) / 0.05)
    entry = near * aligned * safe
    retained = torch.maximum(memory, _smoothstep((entry - 0.92) / 0.08))
    # Memory survives ordinary pitching and passing Goal A, but a robot that
    # backs out of the climbing corridor uses the original narrow action map.
    corridor_distance = torch.stack((along.clamp_min(0), across), -1).norm(dim=-1)
    corridor = _smoothstep(
        (settings["transition_start_distance"] - corridor_distance)
        / (settings["transition_start_distance"] - settings["transition_end_distance"])
    )
    gate = torch.maximum(retained * corridor, entry)
    if continue_past_approach:
        gate = corridor
    gain = settings["position_gain"]
    side = settings["max_lateral_speed"]
    turn = settings["max_yaw_rate"]
    # Stay aligned during the climb, including after crossing Goal A.
    lane = _smoothstep(2.0 - across.abs() / settings["transition_end_distance"])
    approach_speed = gain * (along.clamp_min(0) if continue_past_approach else along)
    approach_speed = approach_speed.clamp_max(0) + approach_speed.clamp_min(0) * aligned
    braking = (
        1.0
        if continue_past_approach
        else _smoothstep(remaining / settings["climb_braking_distance"])
    )
    climb_speed = settings["climb_forward_speed"] * aligned * lane * braking
    speed = torch.lerp(approach_speed, climb_speed, gate) * (1 - dual_support)
    world = speed[:, None] * axis + (gain * across * (1 - dual_support))[:, None] * side_axis
    forward = world[:, 0] * c + world[:, 1] * s
    lateral = -world[:, 0] * s + world[:, 1] * c
    cue = torch.stack(
        (
            forward.clamp(-settings["max_backward_speed"], settings["max_forward_speed"]),
            lateral.clamp(-side, side),
            (error * settings["yaw_gain"]).clamp(-turn, turn) * (1 - dual_support),
        ),
        -1,
    )
    return Approach(distance, error, cue, gate, retained, dual_support, remaining)
