"""Train, resume, evaluate and play Go2 dual-head PPO from scratch."""

import argparse
import math
from functools import partial
from pathlib import Path

from . import ppo_dual_head as ppo
from .ppo_climbing_cli import add_inference_commands, add_train_options, evaluate, run_inference
from .wall_brace import configure_wall_brace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    source = train.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument(
        "--init-model", type=Path, help="Full-Mani fine-tuning with fresh PPO state"
    )
    add_train_options(train)
    mode = train.add_mutually_exclusive_group()
    mode.add_argument(
        "--wall-brace", action="store_true", help="Train sustained wall support from standing"
    )
    mode.add_argument(
        "--button-sequence",
        action="store_true",
        help="Initialize protected walking + bracing + guided foot press",
    )
    train.add_argument(
        "--wall-foot-friction", type=float, help="override for a new fine-tuning run"
    )
    add_inference_commands(commands, reset_choices=("standing", "wall_front", "medium", "near"))
    playback = commands.choices["play"]
    playback.add_argument("--envs", type=int, default=1)
    playback.add_argument("--world", type=int, default=0)
    playback.add_argument("--until-done", action="store_true")
    evaluation = commands.choices["evaluate"]
    evaluation.add_argument("--include-worlds", action="store_true")
    evaluation.add_argument("--sample-actions", action="store_true")
    evaluation.add_argument("--seed", type=int, default=2026, help="policy sampling seed")
    for inference in (playback, evaluation):
        inference.add_argument("--head-routing", choices=("task_fixed", "precontact"))
        inference.add_argument("--mani-starts", choices=("local", "legacy"))
        inference.add_argument("--wall-foot-friction", type=float)
    args = parser.parse_args()
    if args.wall_foot_friction is not None and (
        not math.isfinite(args.wall_foot_friction) or args.wall_foot_friction <= 0
    ):
        parser.error("Wall foot friction must be positive and finite")
    if args.command == "train":
        cfg = (
            ppo.read_checkpoint(args.resume)["run_config"]
            if args.resume
            else ppo.settings(full_mani=args.init_model is not None)
        )
        if args.wall_brace:
            if not args.init_model:
                parser.error("--wall-brace requires --init-model; resume reads saved config")
            configure_wall_brace(cfg)
        if args.button_sequence:
            if not args.init_model:
                parser.error("--button-sequence requires --init-model, resume reads saved config")
            cfg["head_routing"] = "precontact"
            cfg["climbing"]["button_sequence"] = True
            cfg["ppo"].update(
                learning_rate=2e-6,
                schedule="fixed",
                learning_epochs=3,
                minibatch_size=4096,
                entropy_coef=0.0005,
                save_interval=10,
            )
            cfg["loco_command_curriculum"]["initial_scale"] = 1.0
        if args.envs is not None:
            cfg["num_envs"] = args.envs
        if args.minutes is not None:
            cfg["training_minutes"] = args.minutes
        if args.wall_foot_friction is not None:
            if args.init_model is None:
                parser.error("Training friction overrides require --init-model")
            cfg["front_foot_ramp_friction"] = args.wall_foot_friction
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
        cfg = dict(payload["run_config"])
        if args.head_routing:
            cfg["head_routing"] = args.head_routing
        if args.mani_starts == "local":
            cfg["mani_spawn"] = ppo.settings(full_mani=True)["mani_spawn"]
        elif args.mani_starts == "legacy":
            cfg.pop("mani_spawn", None)
        if args.wall_foot_friction is not None:
            cfg["front_foot_ramp_friction"] = args.wall_foot_friction
        starts = (
            (("medium", 0), ("near", 1))
            if cfg.get("mani_spawn")
            else (("standing", 0), ("wall_front", 1))
        )
        if cfg["climbing"].get("wall_brace"):
            if args.mani_starts:
                parser.error("Wall brace uses a single fixed standing start")
            starts = (("standing", 0),)
        evaluate_policy = partial(
            evaluate,
            build_env=ppo.build_env,
            load_policy=ppo.load_policy,
            vector_cls=ppo.DualHeadVector,
            summarize=ppo.task_class(cfg).outcome_metrics,
            starts=starts,
        )
        run_inference(parser, args, cfg, payload, play=play, evaluate_policy=evaluate_policy)


if __name__ == "__main__":
    main()
