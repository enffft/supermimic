"""Refine WBC tracking with labels at states visited in MuJoCo."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs
from supermimic.sugarv2.evaluate import make_wbc_env
from supermimic.sugarv2.references import pilot_index
from supermimic.sugarv2.wbc import (
    command_window, commands_from_reference, load_wbc, reference_actions, spec_for_wbc,
)


def refine(args):
    torch.manual_seed(args.seed)
    policy, payload = load_wbc(args.initial_wbc, args.device)
    encoder = policy.encoders[policy.cfg.goal_interface].requires_grad_(False)
    rows = [row for row in pilot_index(args.dataset) if payload["split"][row["episode_id"]] == "train"]
    options = SuperMimicEnvCfgArgs(
        npz_files=[str(args.references / f"{row['episode_id']}.npz") for row in rows],
        robot_name="m1_piper", num_envs=args.num_envs, future_frames=1, history_length=policy.cfg.history,
        m1_pose_profile="dataset_carry", obs_noise=False, reset_noise=False, domain_randomization=False,
        action_noise_std=0., episode_length_s=60., sampling_mode="uniform", record_transitions=False,
        seed=args.seed,
    )
    with torch.no_grad():
        chunks = []
        for row in rows:
            with np.load(args.dataset / row["npz_path"], allow_pickle=False) as clip:
                goals = command_window(commands_from_reference(clip), torch.arange(len(clip["time"])))
                chunks.append(torch.cat([encoder(batch.to(args.device)) for batch in goals.split(1024)]))
        latent = torch.cat(chunks)
    env = make_wbc_env(options, args.device)
    try:
        rounds = train_on_states(args, env, rows, policy, latent)
    finally:
        env.close()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload["policy"] = {name: value.cpu() for name, value in policy.state_dict().items()}
    payload["physics_refinement"] = {
        "method": "reference setpoint imitation on mixed policy and reference visits",
        "encoder_frozen": True, "num_envs": args.num_envs, "steps_per_round": args.steps,
        "rounds": rounds,
    }
    torch.save(payload, args.output_dir / "wbc.pt")
    (args.output_dir / "refinement_metrics.json").write_text(json.dumps(payload["physics_refinement"], indent=2) + "\n")


def train_on_states(args, env, rows, policy, latent):
    command = env.command_manager.get_term("motion")
    library = command.library
    spec = spec_for_wbc()
    optimizer = torch.optim.AdamW(policy.decoder.parameters(), lr=.0005)
    device = args.device
    # Include floor approach windows in every round without excluding general motion.
    approaches = torch.tensor([
        int(library.clip_start[i]) + operation["grasp_start_frame"]
        for i, row in enumerate(rows) for operation in row["operations"]
    ], device=device)
    replay = []
    rounds = []
    for round_idx in range(args.rounds):
        with torch.no_grad():
            uniform = torch.randint(library.num_frames, (args.num_envs,), device=device)
            chosen = approaches[torch.randint(len(approaches), (args.num_envs,), device=device)]
            approach = torch.maximum(chosen - torch.randint(75, 125, chosen.shape, device=device),
                                     library.clip_start[library.frame_clip[chosen]])
            indices = torch.arange(args.num_envs, device=device)
            frame = torch.where(indices % 2 == 0, uniform, approach)
            command.forced_frame.copy_(frame)
            obs, _ = env.reset()
            # Keep teacher and student action excursions temporally coherent.
            expert_fraction = .75 * .7 ** round_idx
            expert = (indices % 100) / args.num_envs < expert_fraction
            batch = []
            termination_count = 0
            for _ in range(args.steps):
                z = latent[command.frame]
                state = library.ref(torch.minimum(command.frame + 1, library.last_frame_of(command.frame)))
                target = reference_actions({"joint_pos": state.joint_pos, "joint_vel": state.joint_vel}, spec)
                prediction = policy.decoder(z, obs["policy"]).clamp(-1., 1.)
                action = torch.where(expert[:, None], target, prediction)
                batch.append((obs["policy"].clone(), z, target))
                obs, _, terminated, _, _ = env.step(action)
                termination_count += int(terminated.sum())
            replay.append(tuple(torch.cat(items) for items in zip(*batch)))
        history, codes, actions = (torch.cat(items) for items in zip(*replay))
        errors = []
        for _ in range(8):
            for index in torch.randperm(len(history), device=device).split(512):
                prediction = policy.decoder(codes[index], history[index])
                loss = F.smooth_l1_loss(prediction, actions[index], beta=.08)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                errors.append(float(loss.detach()))
        record = {"round": round_idx + 1, "reference_action_environment_fraction": float(expert.float().mean()),
                  "training_samples": len(history), "early_terminations": termination_count,
                  "mean_training_loss": float(np.mean(errors))}
        rounds.append(record)
        print(json.dumps(record), flush=True)
    return rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--initial-wbc", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=48)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if min(args.num_envs, args.steps, args.rounds) < 1:
        parser.error("num-envs, steps and rounds must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    torch.set_num_threads(1)
    refine(args)


if __name__ == "__main__":
    main()
