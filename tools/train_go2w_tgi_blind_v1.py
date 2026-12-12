"""Run a fresh Go2W TGI Hydra profile through the shared SuperMimic learner."""

import argparse
import json
import os
import signal
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from unilab.base.process_device import configure_backend_process_device

from unisupermimic.rl.algos.supermimic.learner import SuperMimicLearner
from unisupermimic.scripts.train_supermimic import build_learner_config
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.env import make_go2w_env

PROFILE = "go2w_tgi_blind_v1"
ROOT = Path(__file__).resolve().parents[1]


def owner_config(overrides, profile=PROFILE):
    with initialize_config_dir(
        config_dir=str(ROOT / "src/unisupermimic/conf/supermimic"), version_base="1.3"
    ):
        return compose("config", overrides=[f"task=go2w_velocity/{profile}", *overrides])


def save_actor(learner, output, env_overrides):
    actor = learner.pi_avg.module if learner.pi_avg is not None else learner.pi
    path = output.with_suffix(".tmp")
    torch.save(
        dict(
            pi=actor.state_dict(),
            args=asdict(learner.cfg),
            iteration=learner.iteration,
            task_contract=learner.env.supermimic_contract,
            env_overrides=env_overrides,
        ),
        path,
    )
    os.replace(path, output)


def review_rank(metrics):
    """Break score ties by case-normalized survival without rewarding early failures."""
    cases = metrics["cases"]
    survival = mean(1.0 if case["passed"] else case["steps"] / case["budget_steps"] for case in cases)
    return metrics["score"], survival


def run(args):
    owner = owner_config(args.overrides, args.profile)
    if owner.motion_prior.enabled or owner.algo.resume:
        raise ValueError("TGI fresh launch cannot load a Motion Prior or resume weights")
    cfg = build_learner_config(owner)
    if cfg.init_actor_from or cfg.init_wm_from:
        raise ValueError("TGI requires fresh network initialization")
    if args.seconds is not None and args.seconds <= 0:
        raise ValueError("Training seconds must be positive")
    if args.transitions is not None and args.transitions <= 0:
        raise ValueError("Transition budget must be positive")
    if args.eval_every < 0:
        raise ValueError("Evaluation interval must be nonnegative")
    backend = str(owner.training.sim_backend)
    env_overrides = [arg for arg in args.overrides if arg.lstrip("+").startswith("env.")]
    env_cfg = load_config(args.profile, env_overrides)
    device = configure_backend_process_device(backend, "cuda:0") or "cuda:0"
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(owner, args.output / "resolved_config.yaml", resolve=True)
    (args.output / "env_overrides.json").write_text(json.dumps(env_overrides) + "\n")
    env = make_go2w_env(env_cfg, int(owner.algo.num_envs), backend)
    env.tgi_env_overrides = env_overrides
    try:
        learner = SuperMimicLearner(env, cfg, args.output, device=device, backend=backend)
        last_eval = 0.0
        best = (-1.0, -1.0)

        def assess():
            nonlocal best, last_eval
            from tools.evaluate_go2w_tgi_blind_v1 import evaluate

            last_eval = learner.wall_time
            candidate = args.output / "latest_actor.pt"
            save_actor(learner, candidate, env_overrides)
            report = args.output / f"fixed_{learner.iteration:06d}.json"
            try:
                with torch.random.fork_rng(devices=[]):
                    metrics = evaluate(candidate, report, seeds=(2026,), compact=True)
            except (RuntimeError, ValueError, OSError) as exc:
                (args.output / "evaluation_errors.log").open("a").write(
                    f"iteration {learner.iteration}: {exc}\n"
                )
                return
            rank = review_rank(metrics)
            if rank > best:
                best = rank
                save_actor(learner, args.output / "best.pt", env_overrides)

        def budget(current):
            if args.seconds is not None and current.wall_time >= args.seconds:
                current.stop_requested = True
            if args.transitions is not None and current.sim_steps >= args.transitions:
                current.stop_requested = True
            if args.eval_every and current.wall_time - last_eval >= args.eval_every:
                assess()

        learner.on_iteration = budget

        def stop(_signum, _frame):
            learner.stop_requested = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        summary = learner.train()
        summary["transitions_per_active_second"] = summary["timed_sim_steps"] / max(learner.wall_time, 1e-9)
        if learner.device.type == "cuda":
            summary["torch_peak_allocated_mib"] = (
                torch.cuda.max_memory_allocated(learner.device) / 2**20
            )
            summary["torch_peak_reserved_mib"] = (
                torch.cuda.max_memory_reserved(learner.device) / 2**20
            )
        summary["updates"] = learner.update_counts.copy()
        summary["checkpoint_bytes"] = (args.output / "last.pt").stat().st_size
        summary["budget_reached"] = (
            (args.seconds is not None and learner.wall_time >= args.seconds)
            or (args.transitions is not None and learner.sim_steps >= args.transitions)
        )
        if cfg.profile:
            summary["profiler_mean_ms"] = {
                section: mean(samples) for section, samples in learner.profile_ms.items() if samples
            }
        if args.eval_every and last_eval != learner.wall_time:
            assess()
        save_actor(learner, args.output / "latest_actor.pt", env_overrides)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    finally:
        env.close()
        env.backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", default=PROFILE,
        choices=(PROFILE, "go2w_tgi_blind_v2_actions", "go2w_tgi_blind_v2"),
    )
    parser.add_argument("--output", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--seconds", type=float, help="Active training time budget")
    budget.add_argument("--transitions", type=int, help="Real transition budget, including warmup")
    parser.add_argument(
        "--eval-every", type=float, default=0.0, help="Active seconds between fixed reviews"
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. algo.horizon=16")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
