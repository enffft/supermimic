"""RSL-RL PPO post-training with the frozen Go2W torque prior."""

import argparse
import contextlib
import io
import json
import math
import os
import signal
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from tools.train_go2w_apt import MIXED, cases, evaluate
from tools.train_go2w_apt_prior import save_atomic
from unisupermimic.tasks.velocity.go2w.apt_control import make_apt_env
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.experiment import write_json
from unisupermimic.tasks.velocity.go2w.ppo import Go2WPpoEnv, training_config


class TrainingFinishedError(Exception):
    """Exit the native runner at a completed update."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--seconds", type=float, default=28800.0)
    parser.add_argument("--flat-seconds", type=float, default=7200.0)
    parser.add_argument("--assessment-seconds", type=float, default=1800.0)
    parser.add_argument("--iterations", type=int, default=2**31 - 1)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--rollout", type=int, default=24)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--skip-final-assessment", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.envs,
            args.iterations,
            args.seconds,
            args.flat_seconds,
            args.assessment_seconds,
            args.rollout,
            args.minibatch,
            args.epochs,
            args.checkpoint_every,
        )
        <= 0
    ):
        parser.error("Training sizes and budgets must be positive")
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cfg = training_config(args.envs, args.rollout, args.minibatch, args.epochs)
    cfg["actor"]["distribution_cfg"]["init_std"] = 0.04
    env = make_apt_env(load_config("apt_motion_prior"), args.bundle, 1 if args.eval else args.envs)
    runner = None
    try:
        env.reset()
        bridge = Go2WPpoEnv(env)
        runner = OnPolicyRunner(
            bridge, cfg, log_dir=str(args.output / "tensorboard"), device="cuda:0"
        )
        policy = runner.alg.actor.mlp.policy
        command = env.command_manager.get_term("velocity")
        action = env.action_manager.get_term("mixed")
        contract = env.supermimic_contract
        seconds = 0.0
        completed = 0
        stop_requested = False
        best_flat = float("inf")
        if args.eval or args.resume:
            source = args.eval or args.resume
            saved = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
            if saved["task_contract"] != contract:
                raise ValueError("Checkpoint action prior or task contract differs")
            policy.load_state_dict(saved["pi"])
            if args.eval:
                evaluate(
                    args.bundle, policy, "cuda:0", args.output / "evaluation.json", terrain=True
                )
                return
            if saved["algorithm"] != "PPO" or saved["ppo_config"] != cfg:
                raise ValueError("PPO checkpoint configuration differs")
            runner.alg.load(saved, load_cfg=None, strict=True)
            command.curriculum.load_state_dict(saved["curriculum"])
            command.sampler.load_state_dict(saved["command_sampler"])
            seconds, completed = saved["training_seconds"], saved["iteration"]
            best_flat = saved.get("best_flat", float("inf"))
            bridge.transitions = saved["transitions"]
            runner.current_learning_iteration = completed
            command.curriculum.episode_ended.zero_()
            env.reset()
            bridge._observation = bridge._observe()
            torch.set_rng_state(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
        if completed >= args.iterations or seconds >= args.seconds:
            raise ValueError("Requested budget already consumed by checkpoint")
        write_json(
            args.output / f"launch_{os.getpid()}.json",
            dict(
                pid=os.getpid(),
                algorithm="PPO",
                arguments={
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                ppo=cfg,
                task=contract,
            ),
        )

        def stop(*_):
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        assess_after = (seconds // args.assessment_seconds + 1) * args.assessment_seconds

        def save(name, full=False):
            result = dict(
                pi=policy.state_dict(),
                task_contract=contract,
                algorithm="PPO",
                iteration=completed,
                training_seconds=seconds,
                transitions=bridge.transitions,
            )
            if full:
                result |= runner.alg.save() | dict(
                    ppo_config=cfg,
                    curriculum=command.curriculum.state_dict(),
                    command_sampler=command.sampler.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                    best_flat=best_flat,
                )
            save_atomic(result, args.output / name)

        def update_reward():
            command.mdp.fine_sigma.copy_(
                torch.tensor([0.08, 0.08, 0.12]).lerp(
                    torch.tensor([0.02, 0.02, 0.04]), command.sampler.expansion
                )
            )

        native_log = runner.logger.log

        def log(**metrics):
            nonlocal seconds, completed, assess_after, best_flat
            completed = metrics["it"] + 1
            elapsed = metrics["collect_time"] + metrics["learn_time"]
            seconds += elapsed
            losses = metrics["loss_dict"]
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError(f"Nonfinite PPO loss at iteration {completed}")
            row = dict(
                iteration=completed,
                training_seconds=seconds,
                transitions=bridge.transitions,
                steps_per_second=args.envs * args.rollout / elapsed,
                loss=losses,
                learning_rate=metrics["learning_rate"],
                expansion=command.sampler.expansion,
                peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20,
                **action.report_effort(),
            )
            with (args.output / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                native_log(**metrics, print_minimal=True)
            if completed % 10 == 0 or completed == 1:
                print(json.dumps(row), flush=True)
                write_json(args.output / "progress.json", row)
            if completed == 1 or completed % args.checkpoint_every == 0:
                save("last.pt", full=True)
            if stop_requested or seconds >= args.seconds:
                raise TrainingFinishedError
            if seconds >= assess_after:
                terrain = bool((command.command_domain != 0).any())
                result = evaluate(
                    args.bundle,
                    policy,
                    "cuda:0",
                    args.output / f"eval_{completed:06d}.json",
                    terrain,
                )
                base = [
                    r
                    for r in result
                    if r["name"] in ("0:0.2", "0:-0.2", "1:0.1", "1:-0.1", "2:0.3", "2:-0.3")
                ]
                useful = len(base) == 6 and all(
                    not r["fall"]
                    and r["steady_state_mae"][int(r["name"][0])]
                    < 0.7 * abs(r["command"][0][int(r["name"][0])])
                    for r in base
                )
                if len(base) == 6:
                    score = sum(
                        r["steady_state_mae"][int(r["name"][0])]
                        / abs(r["command"][0][int(r["name"][0])])
                        + int(r["fall"])
                        for r in base
                    )
                    if score < best_flat:
                        best_flat = score
                        save("best_flat.pt")
                if useful:
                    command.sampler.expansion = min(1.0, command.sampler.expansion + 0.20)
                    update_reward()
                    if not terrain and seconds >= args.flat_seconds:
                        command.curriculum.reassign_domains(MIXED, coverage_fraction=0.0)
                        env.reset()
                        # The native runner retains the last rollout observation.
                        with torch.inference_mode():
                            bridge.get_observations().update_(bridge._observe())
                        runner.logger.cur_reward_sum.zero_()
                        runner.logger.cur_episode_length.zero_()
                        write_json(
                            args.output / "terrain_entry.json",
                            dict(iteration=completed, training_seconds=seconds, allocations=MIXED),
                        )
                assess_after = seconds + args.assessment_seconds
                save("last.pt", full=True)

        update_reward()
        runner.logger.log = log
        try:
            runner.learn(args.iterations - completed)
        except TrainingFinishedError:
            pass
        save("last.pt", full=True)
        save("policy.pt")
        write_json(
            args.output / "summary.json",
            dict(
                pid=os.getpid(),
                iteration=completed,
                training_seconds=seconds,
                transitions=bridge.transitions,
                peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20,
                phase="terrain" if (command.command_domain != 0).any() else "flat",
                stop_requested=stop_requested,
            ),
        )
    finally:
        if runner is not None and runner.logger.writer is not None:
            runner.logger.stop_logging_writer()
        env.close()
        env.backend.close()
    if not args.skip_final_assessment and not stop_requested:
        evaluate(args.bundle, policy, "cuda:0", args.output / "final_evaluation.json", terrain=True)
        evaluate(
            args.bundle,
            policy,
            "cuda:0",
            args.output / "ff_off_diagnostic.json",
            use_ff=False,
            selection=cases()[::6],
        )


if __name__ == "__main__":
    main()
