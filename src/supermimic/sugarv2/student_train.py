"""Command-line entry point for M1 recurrent Student distillation."""

import argparse
import os
from pathlib import Path


def physical_args(parser, batch):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpus", nargs="+", type=int, default=sorted(os.sched_getaffinity(0)))
    parser.add_argument("--batch", type=int, default=batch)
    parser.add_argument("--steps", type=int, default=11100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect")
    physical_args(collection, 125)
    collection.add_argument("--teacher", required=True, type=Path)
    collection.add_argument("--output", required=True, type=Path)
    collection.add_argument("--limit", type=int)
    collection.add_argument("--seed", type=int, default=1300)
    collection.add_argument("--disturbance", choices=("light", "standard"))
    collection.add_argument("--clean-data", type=Path)
    collection.add_argument("--disturbance-scale", type=float, default=1.0)
    collection.add_argument("--split", choices=("train", "validation"), default="train")
    collection.add_argument("--per-count", type=int)

    training = commands.add_parser("fit")
    training.add_argument("--data", required=True, type=Path)
    training.add_argument("--output", required=True, type=Path)
    training.add_argument("--device", default="cuda:0")
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--sequence", type=int, default=32)
    training.add_argument("--batch", type=int, default=512)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=1300)
    training.add_argument("--save-every", type=int, default=5)
    training.add_argument("--initialize", type=Path)
    training.add_argument("--light-data", nargs="+", type=Path, metavar="DATA")
    training.add_argument("--standard-data", nargs="+", type=Path, metavar="DATA")

    sensitivity = commands.add_parser("diagnose-inputs")
    sensitivity.add_argument("--checkpoint", required=True, type=Path)
    sensitivity.add_argument("--data", required=True, type=Path)
    sensitivity.add_argument("--output", required=True, type=Path)

    for name in ("evaluate", "play"):
        evaluation = commands.add_parser(name)
        physical_args(evaluation, 25)
        evaluation.add_argument("--checkpoint", required=True, type=Path)
        teacher = evaluation.add_mutually_exclusive_group()
        teacher.add_argument("--teacher", type=Path)
        teacher.add_argument("--teacher-results", type=Path)
        evaluation.add_argument("--bank", action="append", type=Path, default=[])
        evaluation.add_argument("--demo-test", type=Path)
        evaluation.add_argument("--reference")
        evaluation.add_argument("--output", required=True, type=Path)
        evaluation.add_argument("--save-traces", action="store_true")
        evaluation.set_defaults(viewer=name == "play")

    args = parser.parse_args()
    if getattr(args, "batch", 1) <= 0 or getattr(args, "steps", 1) <= 0:
        parser.error("Batch and step limits must be positive")
    if args.command == "collect":
        from supermimic.sugarv2.student_rollout import collect

        if args.disturbance and (not args.clean_data or not 0.0 < args.disturbance_scale <= 1.0):
            parser.error(
                "Disturbance collection needs --clean-data and an amplitude multiplier in (0, 1]"
            )
        collect(args)
    elif args.command == "fit":
        from supermimic.sugarv2.student_fit import fit

        if min(args.epochs, args.sequence, args.save_every) <= 0 or args.learning_rate <= 0:
            parser.error(
                "Epochs, sequence length, saving interval and learning rate must be positive"
            )
        if args.initialize or args.light_data or args.standard_data:
            from supermimic.sugarv2.student_augmented_fit import fit_augmented

            if (
                not all((args.initialize, args.light_data, args.standard_data))
                or max(len(args.light_data), len(args.standard_data)) > 2
                or args.sequence != 32
                or args.batch < 4
            ):
                parser.error(
                    "Augmented BC needs an initialization, both sources, 32-frame sequences and batch >= 4"
                )
            fit_augmented(args)
        else:
            fit(args)
    elif args.command == "diagnose-inputs":
        from supermimic.sugarv2.student_diagnostics import sensitivity

        sensitivity(args)
    else:
        from supermimic.sugarv2.student_evaluate import evaluate

        evaluate(args)


if __name__ == "__main__":
    main()
