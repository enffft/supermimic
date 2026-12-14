"""Prepare, fit and replay M1 proprioceptive feedforward."""

import argparse
from pathlib import Path

from supermimic.sugarv2.learned_dynamics_benchmark import benchmark
from supermimic.sugarv2.learned_dynamics_data import prepare
from supermimic.sugarv2.learned_dynamics_eval import MODES, evaluate
from supermimic.sugarv2.learned_dynamics_fit import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    labels = commands.add_parser("prepare")
    labels.add_argument("--controller", type=Path, required=True)
    labels.add_argument("--data", type=Path, nargs="+", required=True)
    labels.add_argument("--output", type=Path, required=True)
    labels.add_argument("--batch", type=int, default=80)
    labels.add_argument("--limit", type=int)
    labels.add_argument("--device", default="cuda")
    labels.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6])
    labels.set_defaults(run=prepare)
    train = commands.add_parser("fit")
    train.add_argument("--labels", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--frames", type=int, nargs="+", default=[1, 4], choices=[1, 4])
    train.add_argument("--device", default="cuda")
    train.add_argument("--batch", type=int, default=4096)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=731)
    train.set_defaults(run=fit)
    replay = commands.add_parser("evaluate")
    replay.add_argument("--controller", type=Path, required=True)
    replay.add_argument("--mode", choices=MODES, required=True)
    replay.add_argument("--weights", type=Path)
    replay.add_argument("--bank", type=Path, action="append", required=True)
    replay.add_argument("--reference")
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--device", default="cpu")
    replay.add_argument("--steps", type=int, default=11100)
    replay.add_argument("--batch", type=int, default=40)
    replay.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6, 8])
    replay.add_argument("--disturbance", choices=("light", "standard"))
    replay.add_argument("--per-count", type=int)
    replay.add_argument("--seed", type=int, default=832)
    replay.add_argument("--save-traces", action="store_true")
    replay.add_argument("--video", action="store_true")
    replay.set_defaults(run=evaluate)
    timing = commands.add_parser("benchmark")
    timing.add_argument("--controller", type=Path, required=True)
    timing.add_argument("--weights", type=Path, nargs="+", required=True)
    timing.add_argument("--bank", type=Path, action="append", required=True)
    timing.add_argument("--output", type=Path, required=True)
    timing.add_argument("--envs", type=int, default=1024)
    timing.add_argument("--steps", type=int, default=64)
    timing.add_argument("--repeats", type=int, default=3)
    timing.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6, 8])
    timing.add_argument("--seed", type=int, default=832)
    timing.set_defaults(run=benchmark)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
