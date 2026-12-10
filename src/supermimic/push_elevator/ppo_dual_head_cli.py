"""Train, resume, evaluate and play Go2 dual-head PPO from scratch."""

import argparse
import math
from functools import partial
from pathlib import Path

from . import ppo_dual_head as ppo
from .dual_head_task import DualHeadTask
from .ppo_climbing_cli import add_inference_commands, add_train_options, evaluate, run_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--resume", type=Path)
    add_train_options(train)
    add_inference_commands(commands)
    playback = commands.choices["play"]
    playback.add_argument("--envs", type=int, default=1)
    playback.add_argument("--world", type=int, default=0)
    playback.add_argument("--until-done", action="store_true")
    commands.choices["evaluate"].add_argument("--include-worlds", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        cfg = ppo.read_checkpoint(args.resume)["run_config"] if args.resume else ppo.settings()
        if args.envs is not None:
            cfg["num_envs"] = args.envs
        if args.minutes is not None:
            cfg["training_minutes"] = args.minutes
        if (
            cfg["num_envs"] < 2
            or cfg["num_envs"] % 2
            or not math.isfinite(cfg["training_minutes"])
            or cfg["training_minutes"] <= 0
            or (args.updates is not None and args.updates < 1)
        ):
            parser.error("Training requires an even number of worlds and a positive budget")
        ppo.train(args, cfg)
    else:
        if args.command == "play" and not 0 <= args.world < args.envs <= 64:
            parser.error("Playback needs an existing world index and at most 64 worlds")
        from .ppo_dual_head_viewer import play

        payload = ppo.read_checkpoint(args.checkpoint)
        evaluate_policy = partial(
            evaluate,
            build_env=ppo.build_env,
            load_policy=ppo.load_policy,
            vector_cls=ppo.DualHeadVector,
            summarize=DualHeadTask.outcome_metrics,
        )
        run_inference(
            parser, args, payload["run_config"], payload, play=play, evaluate_policy=evaluate_policy
        )


if __name__ == "__main__":
    main()
