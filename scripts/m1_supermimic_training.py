#!/usr/bin/env python3
"""Train, evaluate and play the Go2W-aligned M1 SuperMimic learner."""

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
    train, diagnose, evaluate, play = (
        sub.add_parser(name) for name in ("train", "diagnose", "evaluate", "play")
    )
    for command in (train, diagnose, evaluate, play):
        for path in ("controller", "clean"):
            command.add_argument("--" + path, type=Path, required=True)
        if command is not play:
            command.add_argument("--output", type=Path, required=True)
        command.add_argument("--snapshots", type=Path)
        command.add_argument("--device", default="cpu" if command is play else "cuda")
        command.add_argument("--seed", type=int, default=731)
        command.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
        command.add_argument("--per-count", type=int)
    source = train.add_mutually_exclusive_group()
    source.add_argument("--initialize", type=Path)
    source.add_argument("--resume", type=Path)
    source.add_argument("--bank-warm-start", type=Path)
    source.add_argument("--cvae-transfer", type=Path, help="Copy a compatible final Teacher's WM into a fresh new-bank run")
    train.add_argument("--envs", type=int, default=2048)
    train.add_argument("--steps-per-env", type=int, default=1)
    train.add_argument("--replay-frames", type=int, default=512)
    train.add_argument("--episode-limit", type=int, default=11100)
    train.add_argument("--warmup", type=int, default=300)
    train.add_argument("--actor-lr", type=float, default=6e-5)
    train.add_argument(
        "--actor-architecture", choices=("deterministic", "cvae"), default="deterministic",
        help="Select the explicitly versioned Teacher actor architecture",
    )
    train.add_argument(
        "--cvae-init", type=Path,
        help="CVAE representation pretraining checkpoint used to initialize a CVAE actor",
    )
    train.add_argument("--actor-ramp", type=int, default=1000)
    train.add_argument("--cvae-reconstruction-weight", type=float)
    train.add_argument("--cvae-kl-start", type=float, default=1e-4)
    train.add_argument("--cvae-kl-end", type=float, default=1e-3)
    train.add_argument("--cvae-kl-warmup-updates", type=int, default=2000)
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
    train.add_argument(
        "--noise-si",
        nargs=4,
        type=float,
        metavar=("LEG_RAD", "WHEEL_RAD_S", "ARM_RAD", "JAW_M"),
        help="Use these stationary OU standard deviations on the SI motion target",
    )
    train.add_argument("--noise-correlation", type=float, default=0.95)
    train.add_argument("--max-minutes", type=float, required=True)
    train.add_argument("--iterations", type=int, default=80_000)
    train.add_argument("--checkpoint-every", type=int, default=1000)
    train.add_argument("--checkpoint-at", nargs="+", type=int, default=[],
                       help="Explicit cycles to save and evaluate (including cycle zero)")
    train.add_argument(
        "--checkpoint-every-minutes",
        type=float,
        help="Save at elapsed training time boundaries instead of iteration intervals",
    )
    train.add_argument("--eval-every-steps", type=int, default=3_000_000)
    train.add_argument("--eval-steps", type=int, default=11100)
    train.add_argument("--wm-micro", type=int, default=WM_BATCH)
    train.add_argument("--actor-micro", type=int, default=1024)
    train.add_argument("--wm-batch", type=int, default=WM_BATCH)
    train.add_argument("--actor-batch", type=int, default=ACTOR_BATCH)
    train.add_argument("--gradient-diagnostics", action="store_true")
    train.add_argument("--gradient-diagnostics-every", type=int, default=0)
    train.add_argument("--reward-version", choices=("baseline", "tracking_only_v1"), default="baseline")
    train.add_argument("--actor-bootstrap-weight", type=float, choices=(0., 1.), default=1.)
    train.add_argument("--selection", choices=("task", "tracking"))
    train.add_argument("--eval-every-minutes", type=float)
    train.add_argument("--eval-at-start", action="store_true")
    train.add_argument("--eval-at-end", action="store_true")
    train.add_argument("--checkpoint-keep", type=int, default=3)
    train.add_argument(
        "--compile",
        nargs="?",
        const="actor",
        choices=("off", "actor", "all"),
        default="off",
        help="Compile Actor imagination alone or together with the WM step and TD(lambda)",
    )
    train.add_argument("--transfer", choices=("pageable", "pinned"), default="pageable")
    diagnose.add_argument("--checkpoint", type=Path)
    diagnose.add_argument(
        "--historical-protocol", action="store_true",
        help="Measure the prior pure-PD World Model with its recorded gripper and integration contract",
    )
    for command in (evaluate, play):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--split", choices=("train", "validation", "test") if command is evaluate else ("validation", "test"), default="test")
        command.add_argument("--steps", type=int, default=11100)
    evaluate.add_argument("--batch", type=int, default=20)
    evaluate.add_argument("--prior-policy", action="store_true")
    evaluate.add_argument("--cvae-diagnostics", action="store_true")
    evaluate.add_argument("--traces", action="store_true")
    evaluate.add_argument("--episode-id", type=int)
    play.add_argument("--episode-id", type=int, help="Play this episode ID from the selected split")
    diagnose.add_argument("--probes", type=int, default=12)
    diagnose.add_argument("--amplitudes", type=float, nargs=4,
                          metavar=("LEG_RAD", "WHEEL_RAD_S", "ARM_RAD", "JAW_M"),
                          help="SI amplitudes for diagnostic positive/negative Motor23 pulses")
    diagnose.add_argument("--unprojected-diagnostic", action="store_true",
                          help="Audit learned response without hinge-stop projection, never used in training")
    args = parser.parse_args(argv)
    if args.per_count is not None and args.per_count < 1:
        parser.error("--per-count must be positive")
    if args.mode == "train":
        args.selection = args.selection or ("tracking" if args.reward_version == "tracking_only_v1" else "task")
        args.cvae_auxiliary = None
        if args.cvae_reconstruction_weight is not None:
            if (args.actor_architecture != "cvae" or args.cvae_kl_warmup_updates < 1
                    or not all(math.isfinite(v) and v > 0 for v in (
                        args.cvae_reconstruction_weight, args.cvae_kl_start, args.cvae_kl_end))
                    or args.cvae_kl_start > args.cvae_kl_end):
                parser.error("CVAE auxiliary training requires a CVAE actor and positive finite weights and warmup")
            args.cvae_auxiliary = dict(reconstruction=args.cvae_reconstruction_weight, kl_start=args.cvae_kl_start,
                                       kl_end=args.cvae_kl_end, kl_warmup_updates=args.cvae_kl_warmup_updates)
        for key in ("cvae_reconstruction_weight", "cvae_kl_start", "cvae_kl_end", "cvae_kl_warmup_updates"):
            delattr(args, key)
        if args.cvae_transfer is not None and (args.cvae_init is None or args.snapshots is not None
                                                or not args.cvae_auxiliary
                                                or args.reward_version != "tracking_only_v1"
                                                or args.actor_bootstrap_weight != 0.):
            parser.error("CVAE transfer requires the repaired actor, auxiliary losses, tracking-only reward, and fresh RSI")
        if args.cvae_init is not None and args.actor_architecture != "cvae":
            parser.error("--cvae-init requires --actor-architecture cvae")
        if args.initialize is not None and args.reward_version == "baseline":
            parser.error("--initialize requires a new reward contract and a complete compatible checkpoint")
        if args.checkpoint_keep < 1:
            parser.error("--checkpoint-keep must be positive")
        if args.eval_every_minutes is not None and (not math.isfinite(args.eval_every_minutes) or args.eval_every_minutes <= 0):
            parser.error("--eval-every-minutes must be finite and positive")
        if any(cycle < 0 for cycle in args.checkpoint_at):
            parser.error("Checkpoint cycles must be nonnegative")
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
                args.gradient_diagnostics_every,
            )
            < 0
        ):
            parser.error(
                "Replay requires at least ten frames and schedule counts must be nonnegative"
            )
        if any(not math.isfinite(x) or x <= 0 for x in (args.max_minutes, args.actor_lr)) or (
            not math.isfinite(args.noise) or args.noise < 0 or not 0 <= args.noise_correlation < 1
        ):
            parser.error("Invalid wall-clock budget, learning rate or exploration scale")
        interval = args.checkpoint_every_minutes
        if interval is not None and (not math.isfinite(interval) or interval <= 0):
            parser.error("--checkpoint-every-minutes must be finite and positive")
        if args.noise_si is not None and any(not math.isfinite(x) or x < 0 for x in args.noise_si):
            parser.error("--noise-si requires four finite nonnegative standard deviations")
        if args.actor_batch < 4:
            parser.error("Critic requires at least four minibatches")
    elif args.mode == "diagnose" and args.probes < 1:
        parser.error("--probes must be positive")
    elif args.mode == "diagnose" and args.amplitudes is not None and any(
        not math.isfinite(x) or x <= 0 for x in args.amplitudes
    ):
        parser.error("Diagnostic amplitudes must be finite and positive")
    elif args.mode == "evaluate" and min(args.steps, args.batch) < 1:
        parser.error("--steps and --batch must be positive")
    elif args.mode == "play" and args.steps < 1:
        parser.error("--steps must be positive")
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
    if args.mode == "evaluate":
        from supermimic.sugarv2.tracking_model_train import evaluate

        return evaluate(args)
    if args.mode == "play":
        from supermimic.sugarv2.tracking_model_train import play

        return play(args)
    from supermimic.sugarv2.tracking_model_diagnostics import diagnose

    return diagnose(args)


if __name__ == "__main__":
    main()
