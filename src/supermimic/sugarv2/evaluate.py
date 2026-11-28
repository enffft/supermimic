"""Compare frozen-decoder tracking with and without privileged student commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg
from supermimic.kinematics.rotations import quat_apply
from supermimic.robots.spec import M1_ARM_JOINTS
from supermimic.sugarv2.references import pilot_index
from supermimic.sugarv2.student import file_sha256, load_student, privileged_features
from supermimic.sugarv2.wbc import (
    command_window, commands_from_reference, load_wbc, reference_actions, spec_for_wbc,
)


@torch.inference_mode()
def evaluate(args):
    policy, checkpoint = load_wbc(args.controller, args.device)
    student = None
    if args.student is not None:
        student, payload = load_student(args.student, args.device)
        if payload["controller_sha256"] != file_sha256(args.controller):
            raise ValueError("Student and decoder checkpoint do not match")
    rows = [r for r in pilot_index(args.dataset) if checkpoint["split"][r["episode_id"]] == "test"]
    rows.sort(key=lambda row: row["ball_count"])
    if args.episodes:
        rows = rows[:args.episodes]
    paths = [args.references / f"{r['episode_id']}.npz" for r in rows]
    options = SuperMimicEnvCfgArgs(
        npz_files=[str(p) for p in paths], robot_name="m1_piper", num_envs=len(rows),
        future_frames=1, history_length=policy.cfg.history, m1_pose_profile="dataset_carry",
        obs_noise=False, reset_noise=False, domain_randomization=False, action_noise_std=0,
        episode_length_s=60., sampling_mode="start", record_transitions=False, seed=0,
    )
    env = make_wbc_env(options, args.device)
    try:
        return run_comparison(env, rows, args, policy, student)
    finally:
        env.close()


def make_wbc_env(options, device):
    """Attach the new normalized action interface without altering the model."""
    configuration = make_env_cfg(options)
    spec = spec_for_wbc()
    configuration.actions["mixed"].action_scales = spec.action_scales
    configuration.actions["mixed"].position_target_bounds = spec.position_target_bounds
    # The reference archive already observes the URDF limits. Use the same
    # limits in this simulation-specific action contract and reset profile.
    configuration.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = 1.
    configure_torch_backends()
    return ManagerBasedRlEnv(configuration, device=device)


def run_comparison(env, rows, args, policy, student):
    from supermimic.sugarv2.online import tracking

    command = env.command_manager.get_term("motion")
    robot = env.scene["robot"]
    arm_ids = [robot.joint_names.index(joint) for joint in M1_ARM_JOINTS]
    tcp_index = robot.body_names.index("piper_x_gripper_base")
    origins = env.scene.env_origins
    window_end = []
    target_ball = []
    target_basket = []
    tcp_offsets = []
    command_sequences = []
    reference_tcp_sequences = []
    for row in rows:
        with np.load(args.dataset / row["npz_path"], allow_pickle=False) as clip:
            windows = command_window(commands_from_reference(clip), torch.arange(len(clip["time"])))
            command_sequences.append(windows.to(args.device))
            reference_tcp_sequences.append(torch.tensor(clip["ee_pose_reference_world"][:, :3], dtype=torch.float32))
        operation = min(row["operations"], key=lambda item: item["prepare_start_frame"])
        scene_path = args.dataset / row["scene_path"]
        scene = json.loads(scene_path.read_text())
        target_ball.append(scene["balls"][operation["ball_id"]]["position"])
        target_basket.append(scene["basket_pose"][:3])
        event_name = "grasp_start_frame" if args.window == "approach" else "release_frame"
        window_end.append(operation[event_name])
        template = json.loads(scene_path.with_name("grasp_template.json").read_text())["template"]
        tcp_offsets.append(template["tcp_in_gripper_m"])
    offsets = torch.tensor(tcp_offsets, device=args.device)
    ball = torch.tensor(target_ball, device=args.device) + origins
    basket = torch.tensor(target_basket, device=args.device) + origins
    holding = torch.zeros(len(rows), dtype=torch.bool, device=args.device)
    results = {}
    commands = torch.cat(command_sequences)
    reference_tcp = torch.cat(reference_tcp_sequences).to(args.device)
    spec = spec_for_wbc()
    lib = command.library
    modes = ["reference_setpoints", "reference_encoder"]
    if student is not None:
        modes.append("privileged_student")
    for mode in modes:
        # Initialize each rollout once, before the first intended grasp. The
        # tracker evolves in MuJoCo after reset and the student sees live robot state.
        local_frame = torch.tensor(window_end, device=args.device) - args.steps
        command.forced_frame.copy_(command.library.clip_start + local_frame.clamp_min(0))
        obs, _ = env.reset()
        active = torch.ones(len(rows), dtype=torch.bool, device=args.device)
        fall = torch.zeros_like(active)
        count = torch.zeros(len(rows), device=args.device)
        root_error = torch.zeros_like(count)
        closest = torch.full_like(count, float("inf"))
        jaw_open = torch.zeros_like(count)
        max_action = torch.zeros_like(count)
        accumulated = {}
        for _ in range(args.steps):
            d = robot.data
            tcp = d.body_link_pos_w[:, tcp_index] + quat_apply(d.body_link_quat_w[:, tcp_index], offsets)
            distance = torch.linalg.vector_norm(tcp - ball, dim=-1)
            closest = torch.where(active, torch.minimum(closest, distance), closest)
            error = torch.linalg.vector_norm(d.root_link_pos_w - command.root_pos_w, dim=-1)
            root_error += torch.where(active, error, 0)
            errors = tracking(env, command, commands[command.frame, :18], tcp_index, offsets,
                              reference_tcp[command.frame] + origins)
            for name, current in errors.items():
                previous = accumulated.get(name, 0.)
                accumulated[name] = previous + torch.where(active, current, 0.)
            count += active
            if mode == "reference_setpoints":
                state = lib.ref(torch.minimum(command.frame + 1, lib.last_frame_of(command.frame)))
                action = reference_actions({"joint_pos": state.joint_pos, "joint_vel": state.joint_vel}, spec)
            elif mode == "reference_encoder":
                action = policy(obs["policy"], commands[command.frame])
            else:
                state = privileged_features(
                    d.root_link_pos_w - origins, d.root_link_quat_w,
                    d.root_link_lin_vel_w, d.root_link_ang_vel_w,
                    d.joint_pos[:, arm_ids], d.joint_vel[:, arm_ids],
                    tcp - origins, ball - origins, basket - origins, holding,
                )
                latent, jaw = student(state)
                jaw_open += torch.where(active, jaw, 0)
                action = policy.decoder(latent, obs["policy"])
            max_action = torch.maximum(max_action, action.abs().max(dim=1).values)
            obs, _, terminated, timed_out, _ = env.step(action)
            fall |= active & terminated
            active &= ~(terminated | timed_out)
            if not active.any():
                break
        results[mode] = {
            row["episode_id"]: {
                "steps": int(count[i]),
                "max_abs_normalized_action": float(max_action[i]),
                "early_termination": bool(fall[i]),
                "base_error_mean_m": float(root_error[i] / count[i]),
                **{f"{name}_mean": float(total[i] / count[i]) for name, total in accumulated.items()},
                "min_tcp_to_ball_m": float(closest[i]),
                "jaw_open_fraction_mean": float(jaw_open[i] / count[i]) if mode == "privileged_student" else None,
            }
            for i, row in enumerate(rows)
        }
    return {"window": args.window, "ball_is_static_target_only": True, "actuated_gripper": False,
            "steps_requested": args.steps, "device": args.device, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--window", choices=("approach", "place"), default="approach")
    args = parser.parse_args()
    if args.student is not None and args.window == "place":
        parser.error("Student can only be probed before attachment until the plant has a dynamic ball")
    if args.steps < 1 or (args.episodes is not None and args.episodes < 1):
        parser.error("steps and episodes must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    result = evaluate(args)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.write_text(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
