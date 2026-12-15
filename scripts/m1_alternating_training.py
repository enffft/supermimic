"""Seed real-physics RSI and run M1 Teacher/Dynamics alternation."""

import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch

from supermimic.sugarv2.command_latent_data import identity_for, load_dynamics
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_rollout import Demonstrations
from supermimic.sugarv2.tracking_rollout import seed_pool

DEFAULT_AUX_WEIGHT = 12.0
PILOT_STEP_LIMIT = 2_000_000


def seed(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    expert = Demonstrations(args.controller, "cpu")
    rows = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    files, coverage = [], []
    successful = snapshots = 0
    for offset in range(0, len(rows), args.seed_batch):
        batch = rows[offset:offset + args.seed_batch]
        lane = expert.open([Path(row["path"]) for row in batch], args.output / "scene.xml",
                           args.cpus, with_tables=False, seed=args.seed)
        try:
            control = lane.bank.prior_identity["control"]
            identity = identity_for(args.controller, args.dynamics, control)
            dynamics = load_dynamics(args.dynamics, control, lane.bank.execution_spec, "cpu")
            file = f"chunk_{offset:04d}.pt"
            result = seed_pool(expert, lane, dynamics, args.output / file, args.steps, identity,
                               require_success=False)
            if result["snapshots"]:
                files.append(file)
            snapshots += result["snapshots"]
            successful += result["success"]
            coverage.append(result)
            print(result, flush=True)
        finally:
            lane.close()
    if not files:
        raise ValueError("Old Controller produced no successful training snapshot trajectories")
    write_json(args.output / "manifest.json", {"snapshot_chunks": files, "identity": identity})
    write_json(args.output / "summary.json", {
        "layouts": len(rows), "successful": successful, "snapshots": snapshots,
        "batches": coverage, "preparation_s": perf_counter() - started,
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "train"):
        command = sub.add_parser(name)
        for key in ("controller", "dynamics", "clean", "output"):
            command.add_argument("--" + key, type=Path, required=True)
        command.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
        command.add_argument("--seed", type=int, default=731)
        command.add_argument("--per-count", type=int, help="Use this many layouts per ball count; default uses all")
    prepare = sub.choices["seed"]
    prepare.add_argument("--steps", type=int, default=11100)
    prepare.add_argument("--seed-batch", type=int, default=128)
    train = sub.choices["train"]
    train.add_argument("--labels", type=Path)
    train.add_argument("--snapshots", type=Path, required=True)
    source = train.add_mutually_exclusive_group()
    source.add_argument("--initialize", type=Path)
    source.add_argument("--resume", type=Path, help="Full checkpoint file or directory; use a fresh output directory")
    train.add_argument("--device", default="cuda")
    train.add_argument("--envs", type=int, default=1024)
    train.add_argument("--rollout-steps", type=int, default=64)
    train.add_argument("--pilot", action="store_true", help="Use a bounded correctness or pilot run")
    train.add_argument("--blocks", type=int, help="Total rollout block cap; pilot defaults to four")
    train.add_argument("--max-minutes", type=float, default=180.)
    train.add_argument("--max-steps", type=int, help="Optional total real-step cap, enforced at block boundaries")
    train.add_argument("--checkpoint-every", type=int, default=25, help="Save a full checkpoint every N blocks")
    train.add_argument("--eval-every-steps", type=int, default=3_000_000)
    train.add_argument("--development-steps", type=int, default=11100)
    train.add_argument("--minibatches", type=int, default=8)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--episode-limit", type=int, default=11100)
    train.add_argument("--actor-lr", type=float, default=8e-6)
    train.add_argument("--dynamics-lr", type=float, default=2e-5)
    train.add_argument("--target-kl", type=float, default=.01)
    train.add_argument("--hard-kl", type=float, default=.02)
    train.add_argument("--label-count", type=int, default=1024)
    train.add_argument("--dynamics-batch", type=int, default=2048)
    train.add_argument("--dynamics-updates", type=int, default=4)
    train.add_argument("--replay-capacity", type=int, default=65536)
    train.add_argument("--online-fraction", type=float, default=.25)
    train.add_argument("--rsi", type=float, nargs=3, default=(.3, .3, .4),
                       metavar=("BIRTH", "UNIFORM", "DIFFICULT"))
    train.add_argument("--velocity-weights", type=float, nargs=3, default=(.15, .15, .10))
    train.add_argument("--velocity-sigmas", type=float, nargs=3, default=(1.5, 1.2, .60))
    train.add_argument("--aux-weight", type=float, default=DEFAULT_AUX_WEIGHT, help="Use zero for the RL-only ablation")
    train.add_argument("--aux-samples", type=int, default=1024)
    train.add_argument("--paired-every", type=int, default=25)
    train.add_argument("--paired-steps", type=int, default=384)
    train.add_argument("--fixed-dynamics", action="store_true")
    early = train.add_mutually_exclusive_group()
    early.add_argument("--early-termination", action="store_true")
    early.add_argument("--disable-early-termination", action="store_false", dest="early_termination")
    train.set_defaults(early_termination=False)
    args = parser.parse_args(argv)
    if args.per_count is not None and args.per_count < 1:
        parser.error("--per-count must be positive")
    if args.command == "seed":
        if args.steps < 1 or args.seed_batch < 1:
            parser.error("--steps and --seed-batch must be positive")
        return args
    if not args.fixed_dynamics and args.labels is None:
        parser.error("--labels is required for alternating dynamics")
    if args.pilot and args.blocks is None:
        args.blocks = 4
    if any(getattr(args, key) < 1 for key in (
        "envs", "rollout_steps", "minibatches", "epochs", "episode_limit", "label_count",
        "dynamics_batch", "dynamics_updates", "replay_capacity", "aux_samples", "paired_every",
        "paired_steps", "checkpoint_every", "eval_every_steps", "development_steps",
    )) or (args.blocks is not None and args.blocks < 1):
        parser.error("Train sizes and intervals must be positive")
    block_steps = args.envs * args.rollout_steps
    if args.minibatches > block_steps or (args.max_steps is not None and args.max_steps < block_steps):
        parser.error("Step budget and minibatches require at least one complete rollout")
    if args.pilot and min(args.blocks * block_steps, args.max_steps or float("inf")) > PILOT_STEP_LIMIT:
        parser.error("Explicit pilot mode supports at most 2,000,000 transitions")
    values = (args.max_minutes, args.actor_lr, args.dynamics_lr, args.target_kl, args.hard_kl, *args.velocity_sigmas)
    if any(not isfinite(x) or x <= 0 for x in values) or args.target_kl > args.hard_kl:
        parser.error("Invalid training budget, learning rate, KL target or tracking scale")
    weights = (args.aux_weight, *args.velocity_weights, *args.rsi)
    if any(not isfinite(x) or x < 0 for x in weights) or abs(sum(args.rsi) - 1) > 1e-6:
        parser.error("Invalid reward/auxiliary weight or initial state probabilities")
    if not 0 <= args.online_fraction <= 1:
        parser.error("Invalid online replay fraction")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    if args.command == "seed":
        return seed(args)
    from supermimic.sugarv2.tracking_train import train_tracking
    train_tracking(args)


if __name__ == "__main__":
    main()
