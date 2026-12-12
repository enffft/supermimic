"""Train, evaluate, and play the Go2 PPO climbing policy."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

import torch

from . import ppo_climbing as ppo
from .configuration_bank import TaskKey
from .scene import load_config
from .unilab.env import make_env, read_settings
from .unilab.evaluate import VELOCITIES, run_case
from .unilab.train import write_json


@torch.inference_mode()
def verify_migration(source, cfg, count, seconds, sim_dt):
    historical, origin = ppo.load_locomotion(source, "cpu")
    cases = {}
    for name, command in VELOCITIES.items():
        baseline = make_env(
            backend_type="mujoco",
            num_envs=count,
            fixed_command=command,
            full_start=True,
            sim_dt=sim_dt,
        )
        try:
            target = ppo.build_env(
                cfg, backend="mujoco", num_envs=count, command=command, sim_dt=sim_dt
            )
            try:
                baseline.reset()
                new_actor = ppo.build_actor(target, cfg)
                new_actor.inherit(historical)
                vector = ppo.ClimbingVector(target)
                maxima = torch.zeros(4)
                # Branching trajectories measure differences over a long closed loop.
                squares = torch.zeros(2, 2)
                falls = torch.zeros(2, count, dtype=torch.bool)
                for _ in range(round(seconds / target.step_dt)):
                    old_obs = baseline.get_teacher_observation()
                    obs = vector.get_observations()
                    old_action = historical(old_obs["proprio"], old_obs["task"])
                    action = new_actor(obs)
                    old_pos, new_pos = baseline.task.pose_state(), target.task.pose_state()
                    old_goal = (
                        baseline.task.default
                        + old_action * baseline.task.velocity_params.action_scales
                    )
                    # Same-input command check also applies when the float32 trajectories have diverged.
                    obs["proprio"], obs["task"] = old_obs["proprio"], old_obs["task"]
                    same_goal = target.task.targets.decode(new_actor(obs))
                    maxima = maxima.maximum(
                        torch.stack(
                            (
                                (old_goal - same_goal).abs().max(),
                                (old_obs["proprio"] - vector.get_observations()["proprio"])
                                .abs()
                                .max(),
                                (old_pos[:, :3] - new_pos[:, :3]).norm(dim=-1).max(),
                                (old_goal - target.task.targets.decode(action)).abs().max(),
                            )
                        )
                    )
                    baseline.step(old_action)
                    vector.step(action)
                    for i, env in enumerate((baseline, target)):
                        stats = env.task.last_stats
                        squares[i, 0] += stats["velocity_xy_sq"].mean()
                        squares[i, 1] += stats["yaw_sq"].mean()
                        falls[i] |= stats["fall"]
                rmse = (squares / round(seconds / target.step_dt)).sqrt().tolist()
                cases[name] = {
                    "command": command,
                    "same_input_target_error_rad": float(maxima[0]),
                    "closed_loop_history_max_error": float(maxima[1]),
                    "closed_loop_root_max_error_m": float(maxima[2]),
                    "closed_loop_target_max_error_rad": float(maxima[3]),
                    "baseline_rmse_xy_yaw": rmse[0],
                    "migrated_rmse_xy_yaw": rmse[1],
                    "baseline_falls": int(falls[0].sum()),
                    "migrated_falls": int(falls[1].sum()),
                }
            finally:
                target.close()
        finally:
            baseline.close()
    passed = all(
        row["same_input_target_error_rad"] < 3e-6
        and row["migrated_falls"] == row["baseline_falls"]
        and max(
            abs(a - b)
            for a, b in zip(row["baseline_rmse_xy_yaw"], row["migrated_rmse_xy_yaw"], strict=True)
        )
        <= 0.025
        for row in cases.values()
    )
    return {
        "source": origin,
        "envs_per_case": count,
        "seconds": seconds,
        "physics_dt": sim_dt,
        "passed": passed,
        "cases": cases,
    }


@torch.inference_mode()
def evaluate(
    args,
    cfg,
    payload,
    *,
    build_env=ppo.build_env,
    load_policy=ppo.load_policy,
    vector_cls=ppo.ClimbingVector,
    summarize=None,
    starts=(("standing", 0), ("wall_front", 1)),
):
    sampled = getattr(args, "sample_actions", False)
    if sampled:
        torch.manual_seed(args.seed)
    if args.loco:
        results = {}
        cmds = {args.case: VELOCITIES[args.case]} if args.case else VELOCITIES
        for name, command in cmds.items():
            env = build_env(cfg, num_envs=args.envs, backend=args.backend, command=command)
            try:
                actor = load_policy(env, cfg, payload)
                extended = getattr(args, "include_worlds", False)
                results[name] = run_case(
                    partial(actor, stochastic_output=True) if sampled else actor,
                    vector_cls(env),
                    args.seconds,
                    measure_gait=extended,
                )
                if extended:
                    results[name]["command"] = list(command)
                if int(env.overflow):
                    raise RuntimeError(f"MJWarp buffer overflow mask {int(env.overflow):#x}")
            finally:
                env.close()
        return {"evaluation": "locomotion", "cases": results}
    key = TaskKey(args.slope, args.distance, args.lateral, "FL")
    results = {}
    for start, number in starts:
        env = build_env(cfg, num_envs=args.envs, backend=args.backend, key=key, reset=number)
        try:
            task = env.task
            vector = vector_cls(env)
            actor = load_policy(env, cfg, payload)
            obs = vector.get_observations()
            finished = torch.zeros_like(task.mode)
            result = torch.zeros_like(task.episode_outcomes())
            for _ in range(round(args.seconds / task.dt)):
                obs, _, done, _ = vector.step(
                    actor(obs, stochastic_output=True) if sampled else actor(obs)
                )
                result = torch.where(finished[:, None], result, task.last_stats["climb_outcomes"])
                finished |= done
                if finished.all():
                    break
            mean = result.mean(0).tolist()
            results[start] = (
                dict(zip(task.OUTCOMES[1:], mean[1:], strict=True))
                if summarize is None
                else summarize(result.sum(0).tolist())
            )
            results[start].update(worlds=args.envs, completed=int(finished.sum()))
            if getattr(args, "include_worlds", False):
                results[start]["per_world"] = [
                    dict(zip(task.OUTCOMES, row, strict=True)) for row in result.tolist()
                ]
            if int(env.overflow):
                raise RuntimeError(f"MJWarp buffer overflow mask {int(env.overflow):#x}")
        finally:
            env.close()
    return {
        "evaluation": "climbing",
        "slope": args.slope,
        "distance": args.distance,
        "cases": results,
    }


def add_train_options(run, *, backends=("mjwarp",)):
    run.add_argument("--envs", type=int)
    run.add_argument("--minutes", type=float)
    run.add_argument("--updates", type=int, help="optional short-run cap for this invocation")
    run.add_argument("--log-dir", type=Path, required=True)
    run.add_argument("--backend", choices=backends, default="mjwarp")


def add_inference_commands(commands, *, reset_choices=("standing", "wall_front")):
    course = load_config()["curriculum"]
    for name in ("play", "evaluate"):
        action = commands.add_parser(name)
        action.add_argument("checkpoint", type=Path)
        action.add_argument(
            "--slope", type=int, choices=course["slopes"], default=course["slopes"][0]
        )
        action.add_argument("--distance", type=float, default=0.75)
        action.add_argument("--lateral", type=float, default=0.0)
        action.add_argument("--output", type=Path)
    ev = commands.choices["evaluate"]
    ev.add_argument("--loco", action="store_true")
    ev.add_argument("--case", choices=VELOCITIES)
    ev.add_argument("--backend", choices=["mujoco", "mjwarp"], default="mujoco")
    ev.add_argument("--envs", type=int, default=8)
    ev.add_argument("--seconds", type=float, default=10)
    play = commands.choices["play"]
    play.add_argument("--reset", choices=reset_choices, default="wall_front")
    play.add_argument("--steps", type=int, default=500)
    play.add_argument("--headless", action="store_true")
    play.add_argument("--screenshot", type=Path)
    play.add_argument("--video", type=Path)


def run_inference(parser, args, cfg, payload, *, play, evaluate_policy=evaluate):
    if args.command == "play":
        if args.steps < 1:
            parser.error("Playback needs at least one control step")
        result = play(args, cfg, payload)
    else:
        if (
            not math.isfinite(args.seconds)
            or args.seconds < 0.02
            or not 1 <= args.envs
            or (args.backend == "mujoco" and args.envs > 64)
            or (args.case and not args.loco)
        ):
            parser.error(
                "Set valid duration, environments, and --loco for a fixed velocity command"
            )
        result = evaluate_policy(args, cfg, payload)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if args.output:
        write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train")
    initial = run.add_mutually_exclusive_group(required=True)
    initial.add_argument("--init-loco", type=Path)
    initial.add_argument("--resume", type=Path)
    add_train_options(run)
    migration = commands.add_parser("verify-migration")
    migration.add_argument("source", type=Path)
    migration.add_argument("--envs", type=int, default=8)
    migration.add_argument("--seconds", type=float, default=5)
    migration.add_argument("--mixed-physics", action="store_true")
    migration.add_argument("--output", type=Path, required=True)
    add_inference_commands(commands)
    args = parser.parse_args()

    cfg = ppo.settings()
    if args.command == "train":
        if args.resume:
            cfg = ppo.read_checkpoint(args.resume)["run_config"]
        if args.envs is not None:
            cfg["num_envs"] = args.envs
        if args.minutes is not None:
            cfg["training_minutes"] = args.minutes
        if not (
            cfg["num_envs"] >= 2
            and math.isfinite(cfg["training_minutes"])
            and cfg["training_minutes"] > 0
            and (args.updates is None or args.updates > 0)
        ):
            parser.error("Training needs at least two worlds and a positive budget")
        ppo.train(args, cfg)
    elif args.command == "verify-migration":
        if not 1 <= args.envs <= 64 or not math.isfinite(args.seconds) or args.seconds < 0.02:
            parser.error("Verification needs 1–64 environments and at least one control period")
        sim_dt = read_settings()["mani_sim_dt" if args.mixed_physics else "sim_dt"]
        result = verify_migration(args.source, cfg, args.envs, args.seconds, sim_dt)
        write_json(args.output, result)
        print(f"Migration {'passed' if result['passed'] else 'failed'} · {args.output}")
        if not result["passed"]:
            raise SystemExit(1)
    else:
        from .ppo_climbing_viewer import play_policy

        payload = ppo.read_checkpoint(args.checkpoint)
        run_inference(parser, args, payload["run_config"], payload, play=play_policy)


if __name__ == "__main__":
    main()
