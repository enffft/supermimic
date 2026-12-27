#!/usr/bin/env python3
"""Generate physical RSI, train online DAgger, and evaluate/play M1 Student."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.student_dagger_train import (
    evaluate_student, generate_expert, generate_pool, train,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    pool, expert, align, training, evaluate, play = (
        sub.add_parser(name) for name in ("pool", "expert", "align", "train", "evaluate", "play")
    )
    for command in (pool, expert, align, training, evaluate, play):
        command.add_argument("--controller", type=Path, required=True)
        command.add_argument("--clean", type=Path, required=True)
        command.add_argument("--device", default="cpu" if command in (evaluate, play) else "cuda")
        command.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
        command.add_argument("--seed", type=int, default=731)
        if command is not align:
            command.add_argument("--per-count", type=int)
        if command is not play:
            command.add_argument("--output", type=Path, required=True)
    for command in (pool, expert, align, training):
        command.add_argument("--teacher", type=Path, required=True)
    pool.add_argument("--envs", type=int, default=128)
    pool.add_argument("--steps", type=int, default=11100)
    pool.add_argument("--alignment-stride", type=int, default=0,
                      help="Save CVAE Teacher labels every N control steps for Prior alignment")
    pool.add_argument("--alignment-validation-per-count", type=int, default=5)
    expert.add_argument("--envs", type=int, default=128)
    expert.add_argument("--steps", type=int, default=11100)
    expert.add_argument("--alignment-stride", type=int, default=8)
    expert.add_argument("--alignment-validation-per-count", type=int, default=5)
    align.add_argument("--data", type=Path, required=True)
    align.add_argument("--steps", type=int, default=2000)
    align.add_argument("--batch", type=int, default=2048)
    align.add_argument("--lr", type=float, default=1e-4)
    align.add_argument("--eval-every", type=int, default=100)
    align.add_argument("--eval-steps", type=int, default=11100)
    align.add_argument("--warm-start", type=Path)
    align.add_argument("--replay-checkpoint", type=Path,
                       help="Mix verified corrective labels into half of each alignment batch")
    training.add_argument("--pool", type=Path, required=True)
    source = training.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--warm-start", type=Path)
    training.add_argument("--migration-check-minutes", type=float, default=0.)
    training.add_argument(
        "--max-minutes",
        type=float,
        required=True,
        help="Cumulative training time, including checkpoint evaluations",
    )
    training.add_argument("--dev-per-count", type=int, default=1)
    training.add_argument("--additional-blocks", type=int)
    training.add_argument("--diagnostic-latent-ablation", action="store_true",
                          help="Explicitly resume a 0.1-latent-loss checkpoint with zero latent weight for a short diagnostic")
    training.add_argument("--anchor-fraction", type=float, default=0.)
    training.add_argument("--anchor-init-from-resume", action="store_true")
    training.add_argument("--expert-pool", type=Path)
    training.add_argument("--expert-fraction", type=float, default=0.)
    training.add_argument("--expert-init-from-resume", action="store_true",
                          help="Add verified Expert Replay to a complete checkpoint without Expert Replay")
    training.add_argument("--grasp-fraction", type=float, default=0.)
    training.add_argument("--lift-release-fraction", type=float, default=0.)
    training.add_argument("--envs", type=int, default=1024)
    training.add_argument("--collect-steps", type=int, default=8)
    training.add_argument("--updates", type=int, default=4)
    training.add_argument("--batch", type=int, default=2048)
    training.add_argument("--replay-capacity", type=int, default=131072)
    training.add_argument("--recent-fraction", type=float, default=0.5)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--teacher-probability", type=float, default=0.0)
    training.add_argument("--teacher-decay-steps", type=int, default=2_000_000)
    training.add_argument("--episode-limit", type=int, default=11100)
    training.add_argument("--severe-steps", type=int, default=20)
    training.add_argument("--severe-xy", type=float, default=0.35)
    training.add_argument("--severe-orientation", type=float, default=0.75)
    training.add_argument("--severe-tcp", type=float, default=0.30)
    training.add_argument("--online-pool", action=argparse.BooleanOptionalAction, default=True)
    training.add_argument("--eval-every-minutes", type=float, default=5.0)
    training.add_argument("--eval-steps", type=int, default=11100)
    for command in (evaluate, play):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--split", choices=("validation", "test"), default="test")
        command.add_argument("--episode-id", type=int, required=command is play)
        command.add_argument("--steps", type=int, default=11100)
        command.add_argument("--batch", type=int, default=20 if command is evaluate else 1)
        command.add_argument("--oracle-gripper", action="store_true")
        command.add_argument("--traces", action="store_true")
    evaluate.add_argument(
        "--rsi-pool",
        type=Path,
        help="Diagnostic only: one physical training snapshot per available phase",
    )
    play.set_defaults(rsi_pool=None)
    args = parser.parse_args(argv)
    if args.mode == "evaluate" and args.rsi_pool and args.episode_id is not None:
        parser.error("RSI phase diagnostics select snapshots from the verified pool automatically")
    for name in (
        "envs",
        "steps",
        "collect_steps",
        "updates",
        "batch",
        "replay_capacity",
        "teacher_decay_steps",
        "episode_limit",
        "severe_steps",
        "eval_steps",
        "eval_every",
        "per_count",
        "alignment_validation_per_count",
    ):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.mode == "pool" and args.alignment_stride < 0:
        parser.error("--alignment-stride must be nonnegative")
    if args.mode == "expert" and args.alignment_stride < 1:
        parser.error("Expert collection needs a positive stride")
    if args.mode == "align" and (
        args.steps > 5000 or not math.isfinite(args.lr) or args.lr <= 0
    ):
        parser.error("Alignment requires at most 5000 steps and a finite positive learning rate")
    if args.mode == "align" and args.replay_checkpoint and (not args.warm_start or args.batch < 2):
        parser.error("Corrective alignment requires --warm-start and a batch of at least two")
    if args.mode == "train":
        for name in (
            "max_minutes",
            "lr",
            "severe_xy",
            "severe_orientation",
            "severe_tcp",
            "eval_every_minutes",
        ):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
                parser.error(f"Invalid {name}")
        if not (0 <= args.anchor_fraction and 0 <= args.grasp_fraction and 0 <= args.lift_release_fraction and args.anchor_fraction + args.grasp_fraction + args.lift_release_fraction <= 1):
            parser.error("Invalid replay sampling fractions")
        if args.anchor_fraction and not args.resume:
            parser.error("Anchor sampling requires a complete resume checkpoint")
        if args.anchor_init_from_resume and (not args.resume or not args.anchor_fraction):
            parser.error("Anchor initialization requires a resume and positive fraction")
        if args.expert_pool is not None:
            if not (0 < args.expert_fraction < 1 and
                    0 < round(args.batch * args.expert_fraction) < args.batch):
                parser.error("Expert Replay requires both expert and online rows in each batch")
            if (not args.resume or args.anchor_fraction or args.grasp_fraction
                    or args.lift_release_fraction or args.teacher_probability
                    or args.diagnostic_latent_ablation):
                parser.error("Expert Replay requires a complete resume, ordinary online sampling, "
                             "the standard loss, and Student-only execution")
        elif args.expert_fraction or args.expert_init_from_resume:
            parser.error("Expert Replay initialization and sampling require --expert-pool")
        if sum(round(args.batch * f) for f in (args.anchor_fraction, args.grasp_fraction, args.lift_release_fraction)) > args.batch:
            parser.error("Rounded sampling quotas exceed batch size")
        if not math.isfinite(args.migration_check_minutes) or args.migration_check_minutes < 0 or args.migration_check_minutes >= args.max_minutes:
            parser.error("Invalid migration check duration")
        if args.dev_per_count < 1:
            parser.error("--dev-per-count must be positive")
        if args.diagnostic_latent_ablation and (args.resume is None or args.additional_blocks != 131):
            parser.error("Latent ablation requires a complete resume checkpoint and 131 additional blocks")
        if args.additional_blocks is not None and args.additional_blocks < 1:
            parser.error("Additional blocks must be positive")
        if not 0 <= args.recent_fraction <= 1 or not 0 <= args.teacher_probability <= 1:
            parser.error("Invalid sampling/mixing probability")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.mode == "pool":
        generate_pool(args)
    elif args.mode == "expert":
        generate_expert(args)
    elif args.mode == "align":
        from supermimic.sugarv2.student_dagger_alignment import align

        align(args)
    elif args.mode == "train":
        train(args)
    else:
        evaluate_student(args)


if __name__ == "__main__":
    main()
