"""Train, resume, evaluate and play Go2 dual-head PPO from scratch."""

import argparse
import math
from functools import partial
from pathlib import Path

from . import ppo_dual_head as ppo
from .mani_rsi import BRACE_REWARD_DEFAULTS, RESET_NAMES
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
    add_train_options(train, backends=("mjwarp", "mujoco"))
    mode = train.add_mutually_exclusive_group()
    mode.add_argument(
        "--wall-brace", action="store_true", help="Train sustained wall support from standing"
    )
    mode.add_argument(
        "--button-sequence",
        action="store_true",
        help="Initialize protected walking + bracing + guided foot press",
    )
    mode.add_argument("--mani-rsi", choices=("brace", "press"))
    mode.add_argument(
        "--independent-mani",
        action="store_true",
        help="Train a randomly initialized Mani Actor and Critic on the RSI brace task",
    )
    train.add_argument(
        "--mani-course",
        choices=("low", "full"),
        help="Initial slope mix for a new independent Mani run (default: low)",
    )
    mode.add_argument("--loco-only", action="store_true", help="Stage 0 flat locomotion")
    train.add_argument("--mani-head-init", choices=("inherit", "loco"), default="inherit")
    train.add_argument("--no-rsi-resets", action="store_true")
    train.add_argument(
        "--approach-progress-weight",
        type=float,
        help="reward units per meter of wallward progress from a standing start",
    )
    train.add_argument(
        "--wall-foot-friction", type=float, help="override for a new fine-tuning run"
    )
    train.add_argument("--near-tracking-scale", type=float)
    train.add_argument("--progress-mode", choices=("worst-foot", "independent-mean"))
    train.add_argument("--reach-mode", choices=("worst-foot", "independent-mean"))
    train.add_argument("--reach-sigma", type=float)
    train.add_argument("--progress-weight", type=float)
    add_inference_commands(
        commands,
        reset_choices=("standing", "wall_front", "medium", "near", "pre_contact", "braced"),
    )
    playback = commands.choices["play"]
    playback.add_argument("--envs", type=int, default=1)
    playback.add_argument("--world", type=int, default=0)
    playback.add_argument("--seed", type=int, help="Mani RSI spawn seed")
    playback.add_argument("--until-done", action="store_true")
    evaluation = commands.choices["evaluate"]
    evaluation.add_argument("--start", choices=RESET_NAMES, default="standing")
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
        if args.independent_mani:
            if args.resume or args.init_model:
                parser.error("--independent-mani starts fresh; --resume alone reads the saved mode")
            ppo.configure_independent_mani(cfg, args.mani_course or "low")
        elif args.mani_course:
            parser.error("--mani-course applies to a new --independent-mani run")
        brace_run = args.independent_mani or args.mani_rsi == "brace"
        if args.loco_only:
            if not args.init_model:
                parser.error("--loco-only needs --init-model; resume reads the saved mode")
            ppo.configure_loco_only(cfg)
        if args.mani_head_init == "loco" and args.mani_rsi != "brace":
            parser.error("--mani-head-init loco applies to a new --mani-rsi brace run")
        if args.mani_rsi:
            if not args.init_model:
                parser.error("--mani-rsi needs --init-model or an RSI checkpoint via --resume")
            ppo.configure_mani_rsi(cfg, args.mani_rsi, use_rsi=not args.no_rsi_resets)
            if ppo.read_checkpoint(args.init_model)["run_config"].get("historical_loco"):
                if args.mani_head_init == "loco":
                    parser.error("Historical Loco and Mani have different physical action mappings")
                cfg["historical_loco"] = True
        if args.approach_progress_weight is not None:
            weight = args.approach_progress_weight
            if not brace_run or not math.isfinite(weight) or weight <= 0:
                parser.error(
                    "--approach-progress-weight requires a positive value and a new RSI brace run"
                )
            cfg["climbing"]["mani_rsi"]["approach_progress_weight"] = weight
        brace_reward = {
            name: getattr(args, name)
            for name in BRACE_REWARD_DEFAULTS
            if getattr(args, name) is not None
        }
        if brace_reward:
            if not brace_run:
                parser.error("Brace reward overrides apply to a new brace run")
            options = cfg["climbing"]["mani_rsi"]
            settings = {**BRACE_REWARD_DEFAULTS, **options.get("brace_reward", {}), **brace_reward}
            for name in ("near_tracking_scale", "reach_sigma", "progress_weight"):
                value = settings[name]
                if not math.isfinite(value) or (
                    not 0 <= value <= 1 if name == "near_tracking_scale" else value <= 0
                ):
                    parser.error(f"Invalid {name}: {value}")
            options["brace_reward"] = settings
        if args.no_rsi_resets and not args.mani_rsi:
            parser.error("--no-rsi-resets applies to a new --mani-rsi run")
        if args.backend == "mujoco" and not (
            cfg["climbing"].get("mani_rsi") or cfg.get("loco_only")
        ):
            parser.error("CPU training is available for Mani RSI validation")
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
            if cfg.get("loco_only"):
                parser.error("Stage 0 has no wall contact")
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
        if cfg.get("loco_only") and args.command == "evaluate":
            args.loco = True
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
        if cfg["climbing"].get("mani_rsi"):
            if args.head_routing or args.mani_starts or args.wall_foot_friction:
                parser.error("Mani RSI inference uses the checkpoint routing and physics")
            if args.command == "evaluate":
                cfg["seed"] = args.seed
                starts = ((args.start, RESET_NAMES.index(args.start)),)
            elif args.reset == "wall_front":
                args.reset = "standing"
            elif args.reset not in RESET_NAMES:
                parser.error("Mani RSI playback supports standing, pre_contact or braced")
            if args.command == "play" and args.seed is not None:
                cfg["seed"] = args.seed
        elif cfg["climbing"].get("wall_brace"):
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
