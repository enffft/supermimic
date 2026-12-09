"""Historical Direct Goal policy contract, shared by collection and BPTT."""

import hashlib
from pathlib import Path, PosixPath

import torch

from supermimic.kinematics.rotations import projected_gravity, quat_apply_inverse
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


def task_command(state, context, velocity):
    quat, pos = state[:, 3:7], state[:, :3]
    normal = context.normal
    mani = context.mode[:, None]
    relative = quat_apply_inverse(quat, context.caps[:, 0] - pos)
    normal_body = quat_apply_inverse(quat, normal)
    face = context.wall_center + normal * context.half_size[:, 2:]
    distance = ((pos - face) * normal).sum(-1, keepdim=True)
    return torch.cat(
        (
            velocity * ~mani,
            mani,
            relative * mani,
            normal_body * mani,
            distance * mani,
            context.leg[:, None] * mani,
        ),
        -1,
    )


def joint_targets(executed, previous, mode, alpha, params, limits, slew):
    default = params.default_joint_pos
    lo, hi = limits.unbind(-1)
    # Use the same per-joint historical scales and soft limits in both phases.
    soft_lo, soft_hi = params.soft_joint_limits.unbind(-1)
    loco = (default + params.action_scales * executed).clamp(soft_lo, soft_hi)
    span = torch.where(executed >= 0, hi - default, default - lo)
    wide = default + executed * span
    target = torch.lerp(loco, wide, alpha)
    target = previous + (target - previous).clamp(-slew, slew)
    return torch.where(mode[:, None], target, loco)
