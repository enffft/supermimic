"""Seed real-physics RSI and run bounded M1 Teacher/Dynamics alternation."""

import argparse
from math import isfinite
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent_data import identity_for, load_dynamics
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_rollout import Demonstrations
from supermimic.sugarv2.tracking_rollout import seed_pool


def seed(args):
    args.output.mkdir(parents=True, exist_ok=False)
    expert = Demonstrations(args.controller, "cpu")
    rows = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    lane = expert.open([Path(row["path"]) for row in rows], args.output / "scene.xml",
                       args.cpus, with_tables=False, seed=args.seed)
    try:
        control = lane.bank.prior_identity["control"]
        identity = identity_for(args.controller, args.dynamics, control)
        dynamics = load_dynamics(args.dynamics, control, lane.bank.execution_spec, "cpu")
        result = seed_pool(expert, lane, dynamics, args.output / "snapshots.pt", args.steps, identity)
        write_json(args.output / "summary.json", result)
        print(result, flush=True)
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "train"):
        cmd = sub.add_parser(name)
        for key in ("controller", "dynamics", "clean", "output"):
            cmd.add_argument("--" + key, type=Path, required=True)
        cmd.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
        cmd.add_argument("--seed", type=int, default=731)
        cmd.add_argument("--per-count", type=int, default=4)
    prepare = sub.choices["seed"]
    prepare.add_argument("--steps", type=int, default=11100)
    train = sub.choices["train"]
    train.add_argument("--labels", type=Path)
    train.add_argument("--snapshots", type=Path, required=True)
    train.add_argument("--initialize", type=Path)
    train.add_argument("--device", default="cuda")
    train.add_argument("--envs", type=int, default=1024)
    train.add_argument("--rollout-steps", type=int, default=64)
    train.add_argument("--blocks", type=int, default=4)
    train.add_argument("--minibatches", type=int, default=8)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--episode-limit", type=int, default=11100)
    train.add_argument("--actor-lr", type=float, default=3e-6)
    train.add_argument("--dynamics-lr", type=float, default=2e-5)
    train.add_argument("--target-kl", type=float, default=.01)
    train.add_argument("--hard-kl", type=float, default=.02)
    train.add_argument("--label-count", type=int, default=1024)
    train.add_argument("--dynamics-batch", type=int, default=2048)
    train.add_argument("--dynamics-updates", type=int, default=4)
    train.add_argument("--replay-capacity", type=int, default=65536)
    train.add_argument("--online-fraction", type=float, default=.5)
    train.add_argument("--rsi", type=float, nargs=3, default=(.3, .3, .4),
                       metavar=("BIRTH", "UNIFORM", "DIFFICULT"))
    train.add_argument("--velocity-weights", type=float, nargs=3, default=(.15, .15, .10))
    train.add_argument("--velocity-sigmas", type=float, nargs=3, default=(1.5, 1.2, .60))
    train.add_argument("--aux-weight", type=float, default=0.)
    train.add_argument("--aux-samples", type=int, default=1024)
    train.add_argument("--paired-every", type=int, default=4)
    train.add_argument("--paired-steps", type=int, default=384)
    train.add_argument("--fixed-dynamics", action="store_true")
    train.add_argument("--disable-early-termination", action="store_true")
    args = parser.parse_args()
    if args.per_count < 1:
        parser.error("--per-count must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    if args.command == "seed":
        if args.steps < 1:
            parser.error("--steps must be positive")
        return seed(args)
    if not args.fixed_dynamics and args.labels is None:
        parser.error("--labels is required for alternating dynamics")
    if any(getattr(args, key) < 1 for key in (
        "envs", "rollout_steps", "blocks", "minibatches", "epochs", "episode_limit", "label_count",
        "dynamics_batch", "dynamics_updates", "replay_capacity", "aux_samples", "paired_every", "paired_steps"
    )):
        parser.error("Train sizes and intervals must be positive")
    if not args.minibatches <= args.envs * args.rollout_steps <= 2_000_000 / args.blocks:
        parser.error("Pilot uses at most 2,000,000 transitions and a complete minibatch split")
    values = (args.actor_lr, args.dynamics_lr, args.target_kl, args.hard_kl, *args.velocity_sigmas)
    if any(not isfinite(x) or x <= 0 for x in values) or args.target_kl > args.hard_kl:
        parser.error("Invalid learning rate, KL target or tracking scale")
    weights = (args.aux_weight, *args.velocity_weights, *args.rsi)
    if any(not isfinite(x) or x < 0 for x in weights) or abs(sum(args.rsi) - 1) > 1e-6:
        parser.error("Invalid reward/auxiliary weight or initial state probabilities")
    if not 0 <= args.online_fraction <= 1:
        parser.error("Invalid online replay fraction")
    from supermimic.sugarv2.tracking_train import train_tracking
    train_tracking(args)


if __name__ == "__main__":
    main()
