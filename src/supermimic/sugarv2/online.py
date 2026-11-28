"""Train the new M1 WBC in MuJoCo with explicit TCP/velocity command rewards."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs
from supermimic.kinematics.rotations import (
    matrix_from_quat, quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_quat,
)
from supermimic.sugarv2.evaluate import make_wbc_env
from supermimic.sugarv2.references import pilot_index
from supermimic.sugarv2.wbc import (
    command_window, commands_from_reference, load_wbc,
    reference_actions, relative_tcp_velocity, spec_for_wbc,
)


def tracking(env, command, desired, tcp_id, tcp_offset, reference_tcp_w):
    data = env.scene["robot"].data
    root, quat = data.root_link_pos_w, data.root_link_quat_w
    linear, angular = data.root_link_lin_vel_w, data.root_link_ang_vel_w
    tool_quat = data.body_link_quat_w[:, tcp_id]
    lever = quat_apply(tool_quat, tcp_offset)
    tcp = data.body_link_pos_w[:, tcp_id] + lever
    tcp_linear = data.body_link_lin_vel_w[:, tcp_id] + torch.cross(
        data.body_link_ang_vel_w[:, tcp_id], lever, dim=-1,
    )
    relative = quat_apply_inverse(quat, tcp - root)
    tcp_velocity = relative_tcp_velocity(root, quat, linear, angular, tcp, tcp_linear)
    heading_velocity = quat_apply_inverse(yaw_quat(quat), linear)
    angle = matrix_from_quat(quat_mul(quat_inv(command.root_quat_w), quat))
    # Rotation error component along roll/pitch axes avoids double penalizing yaw.
    tilt = torch.linalg.vector_norm(angle[:, 2, :2], dim=-1)
    tcp_rotation = matrix_from_quat(quat_mul(quat_inv(quat), tool_quat))[..., :2].flatten(-2)
    return {
        "tcp_pos_m": (relative - desired[:, 6:9]).norm(dim=-1),
        "tcp_vel_m_s": (tcp_velocity - desired[:, 9:12]).norm(dim=-1),
        "tcp_rot": (tcp_rotation - desired[:, 12:18]).norm(dim=-1),
        "base_xy_vel_m_s": (heading_velocity[:, :2] - desired[:, :2]).norm(dim=-1),
        "yaw_rate_rad_s": (angular[:, 2] - desired[:, 2]).abs(),
        "base_height_m": (root[:, 2] - desired[:, 3]).abs(),
        "base_tilt_sin": tilt,
        "base_pos_m": (root - command.root_pos_w).norm(dim=-1),
        "tcp_world_pos_m": (tcp - reference_tcp_w).norm(dim=-1),
    }


def rewards(error, action, previous_action, fallen):
    scales = {
        "tcp_pos_m": (.075, 2.4), "tcp_vel_m_s": (.25, .7), "tcp_rot": (.55, .45),
        "base_xy_vel_m_s": (.16, 2.), "yaw_rate_rad_s": (.22, .5),
        "base_height_m": (.06, .65), "base_tilt_sin": (.16, .6),
        "base_pos_m": (.22, .35),
    }
    reward = sum(weight * torch.exp(-(error[key] / sigma).square())
                 for key, (sigma, weight) in scales.items())
    return reward - .08 * (action - previous_action).square().mean(dim=-1) - 4. * fallen


def gaussian_mean(policy, obs, goal):
    return torch.atanh(policy(obs, goal).clamp(-.985, .985))


def advantages(reward, values, done, final_value):
    carry = torch.zeros_like(final_value)
    result = torch.empty_like(reward)
    next_value = final_value
    for timestep in reversed(range(len(reward))):
        continuing = (~done[timestep]).to(reward.dtype)
        delta = reward[timestep] + .99 * continuing * next_value - values[timestep]
        carry = delta + .99 * .95 * continuing * carry
        result[timestep] = carry
        next_value = values[timestep]
    return result


def checkpoint(path, payload, policy, critic, optimizer, iteration):
    temporary = path.with_suffix(".tmp")
    torch.save({**payload, "policy": policy.state_dict(), "value": critic.state_dict(),
                "optimizer": optimizer.state_dict(), "iteration": iteration}, temporary)
    temporary.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    policy, payload = load_wbc(args.initial_wbc, args.device)
    policy.train()
    spec = spec_for_wbc()
    rows = [row for row in pilot_index(args.dataset) if payload["split"][row["episode_id"]] == "train"]
    options = SuperMimicEnvCfgArgs(
        npz_files=[str(args.references / f"{row['episode_id']}.npz") for row in rows],
        robot_name="m1_piper", num_envs=args.num_envs, future_frames=1, history_length=policy.cfg.history,
        m1_pose_profile="dataset_carry", obs_noise=False, reset_noise=False, domain_randomization=False,
        action_noise_std=0., episode_length_s=60., sampling_mode="uniform", record_transitions=False,
        seed=args.seed,
    )
    parts = []
    tcp_targets = []
    offsets = []
    for row in rows:
        with np.load(args.dataset / row["npz_path"], allow_pickle=False) as clip:
            parts.append(commands_from_reference(clip))
            tcp_targets.append(torch.tensor(clip["ee_pose_reference_world"][:, :3], dtype=torch.float32))
        template_path = (args.dataset / row["scene_path"]).with_name("grasp_template.json")
        offsets.append(json.loads(template_path.read_text())["template"]["tcp_in_gripper_m"])
    commands = torch.cat([command_window(chunk, torch.arange(len(chunk))) for chunk in parts]).to(args.device)
    tcp_targets = torch.cat(tcp_targets).to(args.device)
    offsets = torch.tensor(offsets, dtype=torch.float32, device=args.device)
    env = make_wbc_env(options, args.device)
    try:
        command = env.command_manager.get_term("motion")
        tcp_id = env.scene["robot"].body_names.index("piper_x_gripper_base")
        critic = nn.Sequential(nn.Linear(policy.input_contract.obs_dim + policy.cfg.goal_dim, 256),
                               nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).to(args.device)
        optimizer = torch.optim.AdamW([
            {"params": policy.parameters(), "lr": args.actor_lr},
            {"params": critic.parameters(), "lr": .0007},
        ])
        args.output_dir.mkdir(parents=True, exist_ok=False)
        started = datetime.now().astimezone()
        job = {"start": started.isoformat(),
               "estimated_finish": (started + timedelta(minutes=args.minutes)).isoformat(),
               "minutes": args.minutes, "num_envs": args.num_envs, "rollout_steps": args.steps,
               "action_std": args.action_std,
               "initializer": str(args.initial_wbc.resolve()), "algorithm": "PPO with reference setpoint loss",
               "command_version": payload["command_version"], "status": "running"}
        meta = args.output_dir / "run.json"
        meta.write_text(json.dumps(job, indent=2) + "\n")
        status = "failed"
        try:
            rollouts(args, env, command, policy, critic, optimizer, commands, tcp_targets, offsets,
                     tcp_id, payload, spec)
            status = "complete"
        finally:
            job.update(status=status, end=datetime.now().astimezone().isoformat())
            meta.write_text(json.dumps(job, indent=2) + "\n")
    finally:
        env.close()


def rollouts(args, env, command, policy, critic, optimizer, commands, tcp_targets, offsets,
             tcp_id, payload, spec):
    lib = command.library
    start = monotonic()
    latest = args.output_dir / "wbc_latest.pt"
    iteration = 0
    std = args.action_std
    next_snapshot_minute = 20
    while iteration == 0 or monotonic() - start < args.minutes * 60:
        records = defaultdict(list)
        error_sums = defaultdict(float)
        falls = 0
        with torch.no_grad():
            command.forced_frame.copy_(torch.randint(lib.num_frames, (env.num_envs,), device=args.device))
            obs, _ = env.reset()
            previous_action = torch.zeros(env.num_envs, spec.num_joints, device=args.device)
            for _ in range(args.steps):
                frame = command.frame.clone()
                goal = commands[frame]
                proprio = obs["policy"].clone()
                state = lib.ref(torch.minimum(frame + 1, lib.last_frame_of(frame)))
                reference = reference_actions({"joint_pos": state.joint_pos, "joint_vel": state.joint_vel}, spec)
                value = critic(torch.cat((proprio, goal), dim=-1)).squeeze(-1)
                distribution = torch.distributions.Normal(gaussian_mean(policy, proprio, goal), std)
                sample = distribution.sample()
                action = sample.tanh()
                target_tcp = tcp_targets[frame] + env.scene.env_origins
                error = tracking(env, command, goal[:, :18], tcp_id, offsets[lib.frame_clip[frame]], target_tcp)
                for name, value_error in error.items():
                    error_sums[name] += float(value_error.mean())
                obs, _, terminated, timeout, _ = env.step(action)
                falls += int(terminated.sum())
                reward = rewards(error, action, previous_action, terminated)
                previous_action = action * (~(terminated | timeout))[:, None]
                for name, tensor in (("proprio", proprio), ("goal", goal), ("sample", sample),
                                     ("log_prob", distribution.log_prob(sample).sum(-1)),
                                     ("reward", reward), ("value", value), ("done", terminated | timeout),
                                     ("reference", reference)):
                    records[name].append(tensor)
            next_value = critic(torch.cat((obs["policy"], commands[command.frame]), dim=-1)).squeeze(-1)
            batch = {key: torch.stack(items) for key, items in records.items()}
            raw_advantage = advantages(batch["reward"], batch["value"], batch["done"], next_value)
            returns = (raw_advantage + batch["value"]).flatten()
            adv = (raw_advantage.flatten() - raw_advantage.mean()) / raw_advantage.std().clamp_min(1e-6)
            batch = {key: value.flatten(0, 1) for key, value in batch.items()}
        for _ in range(4):
            for ids in torch.randperm(len(adv), device=args.device).split(1024):
                hist, goal = batch["proprio"][ids], batch["goal"][ids]
                mean = gaussian_mean(policy, hist, goal)
                distribution = torch.distributions.Normal(mean, std)
                ratio = torch.exp((distribution.log_prob(batch["sample"][ids]).sum(-1)
                                   - batch["log_prob"][ids]).clamp(-15., 15.))
                surrogate = torch.minimum(ratio * adv[ids], ratio.clamp(.8, 1.2) * adv[ids])
                value = critic(torch.cat((hist, goal), dim=-1)).squeeze(-1)
                imitation = F.smooth_l1_loss(mean.tanh(), batch["reference"][ids], beta=.10)
                value_loss = F.mse_loss(value, returns[ids])
                loss = -surrogate.mean() + .025 * value_loss + args.reference_weight * imitation
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 1.)
                optimizer.step()
        iteration += 1
        result = {"iteration": iteration, "elapsed_s": round(monotonic() - start, 2),
                  "mean_reward": float(batch["reward"].mean()),
                  "terminations": falls, "reference_loss": float(imitation.detach()),
                  **{name: value / args.steps for name, value in error_sums.items()}}
        line = json.dumps(result, allow_nan=False)
        with (args.output_dir / "progress.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
        if iteration == 1 or iteration % 10 == 0:
            checkpoint(latest, payload, policy, critic, optimizer, iteration)
        if monotonic() - start >= next_snapshot_minute * 60:
            checkpoint(args.output_dir / f"wbc_{next_snapshot_minute:03d}m.pt",
                       payload, policy, critic, optimizer, iteration)
            next_snapshot_minute += 20
    checkpoint(latest, payload, policy, critic, optimizer, iteration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "references", "initial-wbc", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=180)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--actor-lr", type=float, default=0.00010)
    parser.add_argument("--action-std", type=float, default=.05)
    parser.add_argument("--reference-weight", type=float, default=1.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=842)
    args = parser.parse_args()
    if min(args.minutes, args.num_envs, args.steps, args.actor_lr, args.action_std) <= 0 or args.num_envs * args.steps < 2:
        parser.error("Training budget, batch, and learning rate must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    torch.set_num_threads(1)
    train(args)


if __name__ == "__main__":
    main()
