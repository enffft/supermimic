"""Terrain-Grounded SuperMimic CLI, with the PPO baseline on its original CLI."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from .configuration_bank import TaskKey
from .scene import CONFIGS, SPEC, load_config
from .terrain_training import OnlineTraining, restore_actor
from .unilab.env import read_settings
from .unilab.evaluate import VELOCITIES, evaluate


def policy_loader(legacy):
    def load(vector, checkpoint):
        actor, _, alpha = restore_actor(checkpoint, vector.device, SPEC.joint_names, legacy=legacy)
        vector.unilab.task.mani_action_alpha = alpha
        actor.eval()
        return lambda obs: actor(obs["proprio"], obs["task"])

    return load


def main():
    terrain = load_config()["curriculum"]
    slopes = terrain["slopes"]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train", help="bounded online collection, WM fitting, and BPTT")
    run.add_argument("--backend", choices=("mjwarp", "mujoco"), default="mjwarp")
    run.add_argument("--settings", type=Path, default=CONFIGS / "supermimic.yaml")
    run.add_argument("--envs", type=int)
    run.add_argument("--updates", type=int, help="optional cap on updates in this invocation")
    run.add_argument("--phase", choices=("loco", "mixed", "approach_brace"), default="loco")
    run.add_argument(
        "--slope", type=int, choices=slopes, help="fixed slope for collection or WM diagnostics"
    )
    run.add_argument("--bank", type=Path)
    run.add_argument(
        "--low-buttons", action="store_true", help="train with 0.75 m along-surface button placement"
    )
    run.add_argument("--log-dir", type=Path, required=True)
    run.add_argument("--loco-pretrain-minutes", type=float)
    run.add_argument("--total-training-minutes", type=float)
    run.add_argument("--wm-only", action="store_true")
    run.add_argument(
        "--diagnostic-brace-reset",
        action="store_true",
        help="collect a fixed 1 m warm-start slope for model calibration",
    )
    run.add_argument(
        "--collect-only", action="store_true", help="save a bounded actual transition dataset"
    )
    run.add_argument("--action-source", choices=("actor", "zero", "random"), default="actor")
    init = run.add_mutually_exclusive_group()
    init.add_argument("--historical-actor", type=Path, help="import the Go2 213-D SuperMimic Actor")
    init.add_argument(
        "--actor-only", type=Path, help="import Actor weights from a terrain checkpoint"
    )
    init.add_argument("--resume", type=Path)
    init.add_argument("--brace-from-loco", type=Path, help="initialize a fresh approach-brace run")
    run.add_argument("--init-model", type=Path)

    ev = commands.add_parser("evaluate", help="closed-loop replay of actual MuJoCo or MJWarp")
    ev.add_argument("checkpoint", type=Path)
    ev.add_argument("--legacy", action="store_true")
    ev.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
    ev.add_argument("--phase", choices=("loco", "button", "approach_brace"), default="loco")
    ev.add_argument("--case", choices=tuple(VELOCITIES))
    ev.add_argument("--slope", type=int, choices=slopes)
    ev.add_argument("--distance", type=float, default=terrain["nominal_surface_distance"])
    ev.add_argument("--lateral", type=float, default=0.0)
    ev.add_argument("--bank", type=Path)
    ev.add_argument("--reset", choices=("standing", "wall_front", "brace"), default="standing")
    ev.add_argument("--envs", type=int, default=4)
    ev.add_argument("--seconds", type=float, default=5.0)
    ev.add_argument("--video-dir", type=Path)
    ev.add_argument(
        "--video-world", type=int, default=0, help="record this deterministic evaluation world"
    )
    ev.add_argument("--output", type=Path)

    compare = commands.add_parser(
        "compare", aliases=["play"], help="compare true and model trajectories"
    )
    compare.add_argument("checkpoint", type=Path)
    compare.add_argument("--slope", type=int, choices=slopes)
    compare.add_argument("--distance", type=float, default=terrain["nominal_surface_distance"])
    compare.add_argument("--lateral", type=float, default=0.0)
    compare.add_argument("--bank", type=Path)
    compare.add_argument("--case", choices=tuple(VELOCITIES), default="forward_05")
    compare.add_argument(
        "--reset", choices=("standing", "wall_front", "brace", "button-contact"), default="standing"
    )
    compare.add_argument(
        "--guided", action="store_true", help="use approach-brace with a locomotion checkpoint"
    )
    compare.add_argument("--steps", type=int, default=32)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--video", type=Path)
    compare.add_argument("--screenshot", type=Path, help="save the first rendered comparison frame")
    compare.add_argument("--viewer", action="store_true")

    args = parser.parse_args()
    if args.command == "evaluate":
        if not (0 <= args.video_world < args.envs) or args.seconds <= 0:
            parser.error("Evaluation requires a positive duration and a valid video world index")
        selected = args.case
        if args.phase == "approach_brace":
            selected = TaskKey(args.slope or slopes[0], args.distance, args.lateral, "FL")
        elif args.phase == "button" and args.slope:
            selected = TaskKey(args.slope, args.distance, args.lateral, "FL")
        result = evaluate(
            args.checkpoint,
            args.phase,
            backend=args.backend,
            num_envs=args.envs,
            seconds=args.seconds,
            video_dir=args.video_dir,
            video_world=args.video_world,
            selected=selected,
            bank_path=args.bank,
            policy_loader=policy_loader(args.legacy),
            reset_kind={"standing": 0, "wall_front": 1, "brace": 2}[args.reset],
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    if args.command in ("compare", "play"):
        args.viewer = args.viewer or args.command == "play"
        if args.steps < 1 or (args.reset == "button-contact" and args.slope != 90):
            parser.error(
                "Comparison needs positive steps and --slope 90 for --reset button-contact"
            )
        from .terrain_viewer import compare_prediction

        compare_prediction(args)
        return

    cfg = yaml.safe_load(args.settings.read_text())
    for name in ("loco_pretrain_minutes", "total_training_minutes"):
        if getattr(args, name) is not None:
            cfg["teacher"][name] = getattr(args, name)
    if args.phase == "approach_brace":
        cfg["teacher"]["loco_pretrain_minutes"] = 0
        if not (args.brace_from_loco or args.resume) or args.init_model:
            parser.error("Approach-brace requires --brace-from-loco or --resume")
        diagnostic = args.collect_only or args.wm_only
        if not diagnostic and (
            args.backend != "mjwarp" or not read_settings()["approach"]["slope_promotion"]
        ):
            parser.error("Approach-brace training requires mjwarp with the full slope curriculum")
        schedule = cfg["approach_brace"]
        if not (
            0 <= schedule["initial_alpha"] <= 1
            and schedule["ramp_actor_updates"] > 0
            and schedule["min_completed_episodes"] > 0
            and 0 <= schedule["max_preapproach_fall_rate"] <= 1
            and 0 <= schedule["max_climb_fall_rate"] <= 1
        ):
            parser.error("Invalid approach-brace action range schedule")
    elif args.brace_from_loco:
        parser.error("Bracing checkpoint initialization requires --phase approach_brace")
    if args.low_buttons and args.phase != "approach_brace":
        parser.error("--low-buttons requires --phase approach_brace")
    if args.slope is not None and not (args.collect_only or args.wm_only):
        parser.error("--slope is only available for fixed-slope diagnostics and evaluation")
    args.envs = cfg["num_envs"] if args.envs is None else args.envs
    total, warm = (cfg["teacher"][k] for k in ("total_training_minutes", "loco_pretrain_minutes"))
    if not (0 <= warm < total and args.envs >= 2):
        parser.error("Require 0 <= Loco minutes < total minutes and at least two worlds")
    if args.backend == "mujoco" and args.envs > 64:
        parser.error("Use at most 64 worlds for the CPU reference run")
    if not (1 <= cfg["wm_window"] <= cfg["collect_steps"] <= cfg["replay_steps"]):
        parser.error("Require wm_window <= collect_steps <= replay_steps")
    for name in (
        "wm_batch_size",
        "wm_micro_batch",
        "actor_batch_size",
        "actor_micro_batch",
        "validation_interval",
        "save_interval",
        "wm_updates",
        "critic_epochs",
        "imagination_horizon",
    ):
        if cfg[name] < 1:
            parser.error(f"{name} must be positive")
    if args.updates is not None and args.updates < 1:
        parser.error("--updates must be positive")
    if args.diagnostic_brace_reset and not (
        args.phase == "mixed" and (args.collect_only or args.wm_only)
    ):
        parser.error("Fixed brace resets require a mixed data collection or WM-only diagnostic")
    if args.resume and (args.init_model or args.collect_only):
        parser.error("Resume restores its own model and optimizers")
    if not args.log_dir.is_absolute():
        args.log_dir = args.log_dir.resolve()
    torch.manual_seed(cfg["seed"])
    if args.backend == "mujoco":
        torch.set_num_threads(2)
    OnlineTraining(args, cfg).run()


if __name__ == "__main__":
    main()
