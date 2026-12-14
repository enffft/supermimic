"""Prepare and train the M1 Command–Latent Teacher, or run bounded smoke tests."""

import argparse
from math import isfinite
from pathlib import Path

from supermimic.sugarv2.command_latent_data import prepare
from supermimic.sugarv2.command_latent_rollout import dagger, evaluate
from supermimic.sugarv2.command_latent_train import MAX_PHYSICAL_STEPS, fit, ppo


def common(parser, *, training=False):
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--dynamics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if training else "cpu")
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18])


def development(parser):
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--dev-per-count", type=int, default=2)
    parser.add_argument("--eval-steps", type=int, default=11100)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--online", type=Path, nargs="*", default=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    common(prep, training=True)
    prep.add_argument("--labels", type=Path, required=True)
    prep.add_argument("--smoke", action="store_true")
    prep.set_defaults(run=prepare)
    bc = sub.add_parser("fit")
    common(bc, training=True)
    development(bc)
    bc.add_argument("--initialize", type=Path)
    bc.add_argument("--warm-encoder", action="store_true")
    bc.add_argument("--epochs", type=int, default=25)
    bc.add_argument("--batch", type=int, default=4096)
    bc.add_argument("--samples", type=int, default=2_000_000)
    bc.add_argument("--validation-samples", type=int, default=160_000)
    bc.add_argument("--eval-every", type=int, default=5)
    bc.add_argument("--learning-rate", type=float, default=3e-4)
    bc.set_defaults(run=fit)
    correction = sub.add_parser("dagger")
    common(correction)
    correction.add_argument("--weights", type=Path, required=True)
    correction.add_argument("--clean", type=Path, required=True)
    correction.add_argument("--per-count", type=int, default=6)
    correction.add_argument("--steps", type=int, default=150)
    correction.add_argument("--query-every", type=int, default=4)
    correction.add_argument("--recovery-steps", type=int, default=12)
    correction.add_argument("--seed", type=int, default=731)
    correction.add_argument("--smoke", action="store_true")
    correction.set_defaults(run=dagger)
    rl = sub.add_parser("ppo")
    common(rl, training=True)
    development(rl)
    start = rl.add_mutually_exclusive_group(required=True)
    start.add_argument("--initialize", type=Path)
    start.add_argument("--resume", type=Path)
    rl.add_argument("--envs", type=int)
    rl.add_argument("--max-steps", type=int, default=MAX_PHYSICAL_STEPS)
    rl.add_argument("--max-minutes", type=float, help="Wall-clock budget after initial evaluation")
    rl.add_argument("--episode-limit", type=int, default=11100)
    rl.add_argument("--rsi", type=Path, nargs="*", default=[])
    rl.add_argument("--bc-weight", type=float, default=0.01)
    rl.add_argument("--aux-batch", type=int, default=1024)
    rl.add_argument(
        "--benchmark", action="store_true", help="One 1024-lane collection block, no optimizer"
    )
    rl.set_defaults(run=ppo)
    play = sub.add_parser("evaluate")
    common(play)
    play.add_argument("--weights", type=Path, required=True)
    select = play.add_mutually_exclusive_group(required=True)
    select.add_argument("--bank", type=Path, action="append")
    select.add_argument("--demo-test", type=Path)
    play.add_argument("--reference")
    play.add_argument("--steps", type=int, default=11100)
    play.add_argument("--batch", type=int, default=40)
    play.add_argument("--save-traces", action="store_true")
    play.add_argument("--video", action="store_true")
    play.set_defaults(run=evaluate)
    args = parser.parse_args()
    for option in (
        "epochs",
        "batch",
        "eval_every",
        "samples",
        "validation_samples",
        "eval_steps",
        "dev_per_count",
        "per_count",
        "steps",
        "query_every",
        "recovery_steps",
        "envs",
        "max_steps",
        "max_minutes",
        "episode_limit",
        "aux_batch",
    ):
        if (value := getattr(args, option, None)) is not None and (value <= 0 or not isfinite(value)):
            parser.error(f"--{option.replace('_', '-')} must be positive and finite")
    if getattr(args, "smoke", False) and args.command == "fit":
        args.epochs, args.samples, args.validation_samples, args.eval_steps = 1, 128, 128, 16
        args.batch = min(args.batch, 64)
    if args.command == "dagger" and args.smoke:
        args.per_count, args.steps, args.query_every, args.recovery_steps = 1, 8, 2, 3
    if args.command == "ppo":
        if args.smoke:
            args.eval_steps = min(args.eval_steps, 16)
        if args.benchmark and (args.smoke or args.resume or args.envs not in (None, 1024)):
            parser.error("--benchmark uses one fresh 1024-lane rollout")
    args.run(args)


if __name__ == "__main__":
    main()
