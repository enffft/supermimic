#!/usr/bin/env python3
"""Train and diagnose the Go2W-aligned M1 SuperMimic learner."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.tracking_model_learning import ACTOR_BATCH, WM_BATCH


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    train, diagnose = (sub.add_parser(name) for name in ("train", "diagnose"))
    for command in (train, diagnose):
        for path in ("controller", "dynamics", "clean", "output"):
            command.add_argument("--" + path, type=Path, required=True)
        command.add_argument("--snapshots", type=Path)
        command.add_argument("--device", default="cuda")
        command.add_argument("--seed", type=int, default=731)
        command.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
        command.add_argument("--per-count", type=int)
    source = train.add_mutually_exclusive_group()
    source.add_argument("--initialize", type=Path)
    source.add_argument("--resume", type=Path)
    train.add_argument("--envs", type=int, default=2048)
    train.add_argument("--steps-per-env", type=int, default=1)
    train.add_argument("--replay-frames", type=int, default=512)
    train.add_argument("--episode-limit", type=int, default=11100)
    train.add_argument("--warmup", type=int, default=300)
    train.add_argument("--actor-lr", type=float, default=6e-5)
    train.add_argument("--actor-ramp", type=int, default=1000)
    train.add_argument("--actor-hold", type=int, default=20000)
    train.add_argument(
        "--actor-decay",
        type=int,
        default=0,
        help="Cosine length in Actor updates, zero holds the base LR",
    )
    train.add_argument(
        "--noise", type=float, default=0.15, help="Stationary OU std in Teacher raw logits"
    )
    train.add_argument("--max-minutes", type=float, required=True)
    train.add_argument("--iterations", type=int, default=80_000)
    train.add_argument("--checkpoint-every", type=int, default=1000)
    train.add_argument("--eval-every-steps", type=int, default=3_000_000)
    train.add_argument("--eval-steps", type=int, default=11100)
    train.add_argument("--wm-micro", type=int, default=WM_BATCH)
    train.add_argument("--actor-micro", type=int, default=1024)
    train.add_argument("--wm-batch", type=int, default=WM_BATCH)
    train.add_argument("--actor-batch", type=int, default=ACTOR_BATCH)
    train.add_argument("--gradient-diagnostics", action="store_true")
    train.add_argument(
        "--compile", action="store_true", help="Compile the full differentiable imagined step"
    )
    diagnose.add_argument("--checkpoint", type=Path)
    diagnose.add_argument("--probes", type=int, default=12)
    args = parser.parse_args(argv)
    if args.per_count is not None and args.per_count < 1:
        parser.error("--per-count must be positive")
    if args.mode == "train":
        if any(
            getattr(args, name) < 1
            for name in (
                "envs",
                "steps_per_env",
                "iterations",
                "episode_limit",
                "checkpoint_every",
                "eval_steps",
                "wm_micro",
                "actor_micro",
                "wm_batch",
                "actor_batch",
            )
        ):
            parser.error("Training sizes must be positive")
        if (
            args.replay_frames < 10
            or min(
                args.warmup,
                args.actor_hold,
                args.actor_ramp,
                args.actor_decay,
                args.eval_every_steps,
            )
            < 0
        ):
            parser.error(
                "Replay requires at least ten frames and schedule counts must be nonnegative"
            )
        if any(not math.isfinite(x) or x <= 0 for x in (args.max_minutes, args.actor_lr)) or (
            not math.isfinite(args.noise) or args.noise < 0
        ):
            parser.error("Invalid wall-clock budget, learning rate or exploration scale")
        if args.actor_batch < 4:
            parser.error("Critic requires at least four minibatches")
    elif args.probes < 1:
        parser.error("--probes must be positive")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.mode == "train":
        from supermimic.sugarv2.tracking_model_train import train

        return train(args)
    from supermimic.sugarv2.tracking_model_diagnostics import diagnose

    return diagnose(args)


if __name__ == "__main__":
    main()
