"""Isolate Actor gradient paths while preserving the training rewards and targets."""

import argparse
import json
from pathlib import Path

import torch
from tools.go2w_had import shac
from tools.go2w_had.env import Environment
from tools.go2w_had.train import restore, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument(
        "--mode", required=True, choices=("standard", "detach_bootstrap", "amplify_motion_grad")
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    cfg = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)["config"]
    args.output.mkdir(parents=True)
    original = shac.actor_objective
    if args.mode == "detach_bootstrap":

        def objective(reward, values, failed, truncated, gamma):
            return original(reward, values.detach(), failed, truncated, gamma)

        shac.actor_objective = objective
    env = Environment(cfg, args.bank, "cuda:0")
    if args.mode == "amplify_motion_grad":
        match = env.reference.match

        def amplified(*inputs):
            cost, target, valid = match(*inputs)
            ratio = (valid.sum(-1, keepdim=True) / cfg["horizon"]).clamp(1.0, 8.0)
            return cost + (ratio - 1.0) * (cost - cost.detach()), target, valid

        env.reference.match = amplified
    try:
        learner = shac.SHAC(env, cfg)
        elapsed = restore(args.checkpoint, learner, cfg)
        initial_updates = learner.actor_updates
        with (args.output / "metrics.jsonl").open("w") as stream:
            for t in range(args.updates):
                row = learner.update()
                row["branch_update"] = t + 1
                row["actor_updates"] = learner.actor_updates
                row["physical_steps"] = learner.physical_steps
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(
                    json.dumps(
                        {
                            "updates": t + 1,
                            "reward": row["reward"],
                            "bootstrap_mode": args.mode,
                            "samples": row["physical_steps"],
                        }
                    ),
                    flush=True,
                )
        save(args.output / "last.pt", learner, cfg, elapsed, None)
        (args.output / "probe.json").write_text(
            json.dumps(
                dict(
                    intervention=args.mode,
                    checkpoint=str(args.checkpoint),
                    initial_updates=initial_updates,
                    final_updates=learner.actor_updates,
                    training_budget_continued=False,
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
