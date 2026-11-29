"""Train the M1 WBC from scratch on explicit locomotion and TCP commands."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.kinematics.rotations import (
    matrix_from_quat, projected_gravity, quat_apply_inverse, quat_inv, quat_mul, yaw_quat,
)
from supermimic.policy.nets import Policy, PolicyCfg
from supermimic.robots.spec import get_robot_spec
from supermimic.sugarv2.references import load_reference, pilot_index
from supermimic.tasks.action_contract import inverse_m1_setpoint_action

COMMAND_VERSION = "m1_tcp_twist_v2"
COMMAND_FIELDS = (
    "vx_heading_m_s", "vy_heading_m_s", "yaw_rate_world_rad_s",
    "base_height_m", "base_roll_rad", "base_pitch_rad",
    "tcp_x_body_m", "tcp_y_body_m", "tcp_z_body_m",
    "tcp_vx_body_m_s", "tcp_vy_body_m_s", "tcp_vz_body_m_s",
    "tcp_r00", "tcp_r01", "tcp_r10", "tcp_r11", "tcp_r20", "tcp_r21",
)
FUTURE_OFFSETS = (0, 2, 4, 6, 8)
HISTORY = 5


def spec_for_wbc():
    """A simulation action envelope for the ball-collection reference family."""
    spec = get_robot_spec("m1_piper", m1_pose_profile="dataset_carry")
    urdf = ElementTree.parse(spec.model_path).getroot()
    limits = {j.get("name"): j.find("limit") for j in urdf.findall("joint")}
    wheels = set(spec.wheel_joint_names)
    bounds = tuple((0., 0.) if name in wheels else
                   (float(limits[name].get("lower")), float(limits[name].get("upper")))
                   for name in spec.joint_names)
    wheel_scales = tuple(min(12., float(limits[name].get("velocity"))) if name in wheels else 0.
                         for name in spec.joint_names)
    return replace(spec, position_target_bounds=bounds, action_scales=wheel_scales)


def relative_tcp_velocity(root, quat, linear, angular, tcp, tcp_lin):
    """Time derivative of the TCP position expressed in the rotating base frame."""
    return quat_apply_inverse(quat, tcp_lin - linear - torch.cross(angular, tcp - root, dim=-1))


def frame_commands(root, quat, linear, angular, rpy, tcp, tcp_quat, tcp_lin):
    """18 values per frame, with heading-frame base and body-frame TCP commands."""
    linear_h = quat_apply_inverse(yaw_quat(quat), linear)
    tcp_b = quat_apply_inverse(quat, tcp - root)
    velocity_b = relative_tcp_velocity(root, quat, linear, angular, tcp, tcp_lin)
    orientation_b = matrix_from_quat(quat_mul(quat_inv(quat), tcp_quat))[..., :2].flatten(-2)
    return torch.cat((linear_h[..., :2], angular[..., 2:3], root[..., 2:3],
                      rpy[..., :2], tcp_b, velocity_b, orientation_b), dim=-1)


def commands_from_reference(clip):
    keys = ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "base_rpy")
    base = [torch.as_tensor(clip[key], dtype=torch.float32) for key in keys]
    tcp = torch.as_tensor(clip["ee_pose_reference_world"], dtype=torch.float32)
    velocity = torch.gradient(tcp[:, :3], spacing=(.02,), dim=(0,), edge_order=2)[0]
    return frame_commands(*base, tcp[:, :3], tcp[:, 3:], velocity)


def command_window(commands, frames):
    offsets = torch.as_tensor(FUTURE_OFFSETS, device=frames.device)
    indices = (frames[..., None] + offsets).clamp_max(len(commands) - 1)
    return commands[indices].flatten(-2)


def wheel_indices(spec):
    return [spec.joint_names.index(name) for name in spec.wheel_joint_names]


def reference_actions(reference, spec, *, clip=True):
    return inverse_m1_setpoint_action(reference["joint_pos"], reference["joint_vel"][..., wheel_indices(spec)],
                                      robot_spec=spec, clip=clip)


def pretrain_features(reference, target, frames, spec):
    history_frames = (frames[:, None] + torch.arange(1 - HISTORY, 1, device=frames.device)).clamp_min(0)
    q = reference["joint_pos"] - reference["joint_pos"].new_tensor(spec.default_joint_pos)
    q[:, wheel_indices(spec)] = 0.
    angular = quat_apply_inverse(reference["root_quat_w"], reference["root_ang_vel_w"])
    gravity = projected_gravity(reference["root_quat_w"])
    previous = torch.cat((torch.zeros_like(target[:1]), target[:-1]))
    return torch.cat([item[history_frames].flatten(1) for item in
                      (q, reference["joint_vel"], angular, gravity, previous)], dim=1)


def policy_from_scratch():
    return Policy(PolicyCfg(
        encoder_hidden=(256, 192), decoder_hidden=(384, 256, 192),
        latent_dim=32, history=HISTORY, num_joints=22, goal_interface=COMMAND_VERSION,
        goal_dim=len(FUTURE_OFFSETS) * len(COMMAND_FIELDS), goal_term_sizes=(2, 1, 1, 2, 3, 3, 6),
        goal_term_scale=(.4, .4, .4, .2, .5, .4, 1.),
    ))


def pretrain(args):
    from supermimic.sugarv2.training import split_scenes

    torch.manual_seed(args.seed)
    spec = spec_for_wbc()
    rows = pilot_index(args.dataset)
    split = split_scenes(rows, args.seed)
    parts = {group: [] for group in ("train", "validation", "test")}
    excursions = {name: 0 for name in spec.joint_names}
    total_frames = 0
    for row in rows:
        path = args.dataset / row["npz_path"]
        ref = {key: torch.from_numpy(value) for key, value in load_reference(path).items()}
        raw = reference_actions(ref, spec, clip=False)
        for joint, count in zip(spec.joint_names, (raw.abs() > 1.00001).sum(0).tolist()):
            excursions[joint] += count
        total_frames += len(raw)
        targets = raw.clamp(-1., 1.)
        frames = torch.arange(0, len(targets) - 1, args.stride)
        with np.load(path, allow_pickle=False) as clip:
            goals = command_window(commands_from_reference(clip), frames)
        parts[split[row["episode_id"]]].append(
            (pretrain_features(ref, targets, frames, spec), goals, targets[frames + 1]))
    data = {group: tuple(torch.cat(items) for items in zip(*pieces)) for group, pieces in parts.items()}
    policy = policy_from_scratch().to(args.device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=.001)
    train = [item.to(args.device) for item in data["train"]]
    validation = [item.to(args.device) for item in data["validation"]]
    best = float("inf")
    for epoch in range(args.epochs):
        for indices in torch.randperm(len(train[0]), device=args.device).split(768):
            obs, goal, labels = [tensor[indices] for tensor in train]
            # A reference history is cleaner than the history encountered in simulation.
            noisy_obs = obs + .02 * torch.randn_like(obs)
            action = policy(noisy_obs, goal)
            loss = F.smooth_l1_loss(action, labels, beta=.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = float((policy(*validation[:2]) - validation[2]).abs().mean())
        if score < best:
            best = score
            best_state = {key: value.detach().cpu().clone() for key, value in policy.state_dict().items()}
        print(f"Epoch {epoch + 1}/{args.epochs} normalized action val MAE {score:.4f}", flush=True)
    policy.load_state_dict(best_state)
    report = {"command_version": COMMAND_VERSION, "command_fields": COMMAND_FIELDS,
              "future_offsets_frames": FUTURE_OFFSETS, "frames": total_frames,
              "out_of_envelope_counts": excursions, "initialization": "random", "seed": args.seed,
              "split": split, "offline": {}}
    with torch.no_grad():
        for group, (obs, goal, labels) in data.items():
            result = torch.cat([policy(x.to(args.device), y.to(args.device)).cpu()
                                for x, y in zip(obs.split(2048), goal.split(2048))])
            report["offline"][group] = {"samples": len(labels),
                                        "normalized_action_mae": float((result - labels).abs().mean())}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.save({"policy": best_state, "policy_cfg": asdict(policy.cfg), "command_version": COMMAND_VERSION,
                "split": split, "initialization": "random",
                "action_scales": spec.action_scales, "position_target_bounds": spec.position_target_bounds},
               args.output_dir / "wbc.pt")
    (args.output_dir / "pretrain_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def load_wbc(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["command_version"] != COMMAND_VERSION or checkpoint["initialization"] != "random":
        raise ValueError("WBC command layout mismatch")
    spec = spec_for_wbc()
    if (checkpoint["action_scales"], checkpoint["position_target_bounds"]) != (
            spec.action_scales, spec.position_target_bounds):
        raise ValueError("WBC action layout mismatch")
    policy = Policy(PolicyCfg(**checkpoint["policy_cfg"]))
    policy.load_state_dict(checkpoint["policy"])
    return policy.to(device).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.stride) < 1:
        parser.error("epochs and stride must be positive")
    torch.set_num_threads(2)
    pretrain(args)


if __name__ == "__main__":
    main()
