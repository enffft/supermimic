"""Go2LocoMani command line. Run from the existing go2_unilab environment."""

import argparse
import json
from pathlib import Path

import torch

from ..configuration_bank import TaskKey
from .benchmark import benchmark
from .env import DEFAULT_BANK, RslGo2Env, make_env
from .evaluate import VELOCITIES, evaluate, play
from .train import smoke, train, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)

    def common(name, default_backend="mjwarp"):
        item = sub.add_parser(name)
        item.add_argument(
            "--phase",
            choices=("loco", "brace", "button", "auto")
            if name == "train"
            else ("loco", "brace", "button"),
            default="loco",
        )
        item.add_argument("--backend", choices=("mujoco", "mjwarp"), default=default_backend)
        item.add_argument("--envs", type=int, default=32)
        item.add_argument("--bank", type=Path, default=DEFAULT_BANK)
        item.add_argument("--slope", type=int, default=30)
        item.add_argument("--distance", type=float)
        item.add_argument("--lateral", type=float, default=0.0)
        item.add_argument("--leg", choices=("FL", "FR"), default="FL")
        item.add_argument("--seed", type=int, default=2026)
        return item

    training = common("train")
    training.add_argument("--iterations", type=int, required=True)
    training.add_argument("--minutes", type=float, required=True)
    training.add_argument("--log-dir", type=Path, required=True)
    training.add_argument("--stage", choices="ABC", default="A")
    training.add_argument("--pause-promotion", action="store_true")
    training.add_argument("--skip-final-eval", action="store_true")
    training.add_argument("--settings", type=Path)
    resume = training.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path)
    resume.add_argument("--init-actor", type=Path)

    check = common("smoke")
    check.add_argument("--updates", type=int, choices=(1, 2, 3), default=1)
    check.add_argument("--steps", type=int, default=8)
    check.add_argument("--output", type=Path, required=True)
    performance = common("bench")
    performance.add_argument("--steps", type=int, default=64)
    performance.add_argument("--output", type=Path, required=True)

    evaluation = common("eval", "mujoco")
    evaluation.set_defaults(envs=8)
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--seconds", type=float)
    evaluation.add_argument("--command", choices=VELOCITIES)
    evaluation.add_argument("--video-dir", type=Path)
    evaluation.add_argument("--comparison-worlds", type=int, choices=(1, 2, 3, 4), default=1)
    evaluation.add_argument("--output", type=Path, required=True)

    viewer = sub.add_parser("play")
    viewer.add_argument("checkpoint", type=Path)
    viewer.add_argument("--phase", choices=("loco", "brace", "button"), default="loco")
    viewer.add_argument("--slope", type=int, default=90)
    viewer.add_argument("--distance", type=float, default=1.0)
    viewer.add_argument("--lateral", type=float, default=0.0)
    viewer.add_argument("--leg", choices=("FL", "FR"), default="FL")
    viewer.add_argument("--command", type=float, nargs=3, default=(0.5, 0.0, 0.0))
    viewer.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    viewer.add_argument("--frames", type=int, default=0)

    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.operation == "play":
        play(
            args.checkpoint,
            args.phase,
            TaskKey(args.slope, args.distance, args.lateral, args.leg),
            args.command,
            args.bank,
            max_frames=args.frames,
        )
        return

    torch.manual_seed(args.seed)
    if args.envs <= 0:
        parser.error("--envs must be positive")
    fixed_key = (
        TaskKey(args.slope, args.distance, args.lateral, args.leg)
        if args.distance is not None
        else None
    )

    def build(phase):
        return RslGo2Env(
            make_env(
                backend_type=args.backend,
                num_envs=args.envs,
                phase=phase,
                seed=args.seed,
                stage="ABC".index(getattr(args, "stage", "A")),
                slope=args.slope,
                fixed_key=fixed_key if phase != "loco" else None,
                bank_path=args.bank,
                pause=getattr(args, "pause_promotion", False),
                settings_path=getattr(args, "settings", None),
            )
        )

    if args.operation == "train":
        if args.phase == "auto" and fixed_key is not None:
            parser.error("Use the full slope grid with --phase auto")
        try:
            train(
                args,
                build,
                lambda ckpt, phase: evaluate(
                    ckpt, phase, seconds=5.0 if phase == "loco" else 10.0, bank_path=args.bank
                ),
            )
        except Exception as exc:
            write_json(
                args.log_dir / "failure.json",
                {"state": "failed", "error": type(exc).__name__, "message": str(exc)},
            )
            raise
        return
    if args.operation == "eval":
        data = evaluate(
            args.checkpoint,
            args.phase,
            backend=args.backend,
            num_envs=args.envs,
            seconds=args.seconds or (5.0 if args.phase == "loco" else 10.0),
            video_dir=args.video_dir,
            comparisons=args.comparison_worlds,
            selected=args.command if args.phase == "loco" else fixed_key,
            bank_path=args.bank,
        )
        write_json(args.output, data)
    else:
        env = build(args.phase)
        try:
            if args.operation == "smoke":
                data = smoke(env, args.output, updates=args.updates, steps=args.steps)
            else:
                data = benchmark(env, args.steps)
                write_json(args.output, data)
        finally:
            env.unilab.close()
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
