"""Train or evaluate the Go2W APT action prior with SuperMimic and MuJoCo."""

import argparse
import json
import os
import signal
from dataclasses import asdict, fields
from pathlib import Path

import torch
from omegaconf import OmegaConf

from tools.train_go2w_motion_prior import owner_config
from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig, SuperMimicLearner
from unisupermimic.tasks.velocity.go2w.apt_control import make_apt_env
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.curriculum import DOMAINS
from unisupermimic.tasks.velocity.go2w.experiment import write_json

MIXED = (0.40, 0.14, 0.07, 0.07, 0.10, 0.07, 0.09, 0.06)


def cases(terrain=False):
    values = (
        (
            -0.50,
            -0.30,
            -0.20,
            -0.10,
            -0.05,
            -0.02,
            -0.01,
            0.01,
            0.02,
            0.05,
            0.075,
            0.10,
            0.20,
            0.30,
            0.50,
            0.75,
            1.0,
        ),
        (
            -0.50,
            -0.30,
            -0.20,
            -0.10,
            -0.05,
            -0.02,
            -0.01,
            0.01,
            0.02,
            0.05,
            0.075,
            0.10,
            0.20,
            0.30,
            0.50,
        ),
        (-1.20, -0.80, -0.50, -0.30, -0.10, -0.05, -0.01, 0.01, 0.05, 0.10, 0.30, 0.50, 0.80, 1.20),
    )
    commands = [("standing", [(0.0, 0.0, 0.0)])]
    for axis, series in enumerate(values):
        for value in series:
            goal = [0.0, 0.0, 0.0]
            goal[axis] = value
            commands.append((f"{axis}:{value:g}", [goal]))
    commands.extend(
        (name, seq)
        for name, seq in (
            ("two_axes", [(0.15, -0.075, 0.0)]),
            ("three_axes", [(0.2, 0.10, 0.25)]),
            ("start_stop", [(0.0, 0.0, 0.0), (0.20, 0.0, 0.0), (0.0, 0.0, 0.0)]),
        )
    )
    rows = [(name, 0, 0, seq) for name, seq in commands]
    if terrain:
        rows += [
            (f"{domain}:{level + 1}", i, level, [(0.30, 0.0, 0.0)])
            for i, domain in enumerate(DOMAINS)
            if i > 0
            for level in (0, 3, 6, 8)
        ]
    return rows


@torch.no_grad()
def evaluate(bundle, policy, device, output, terrain=False, use_ff=True, selection=None):
    rows = cases(terrain) if selection is None else selection
    n = len(rows)
    env = make_apt_env(load_config("apt_motion_prior"), bundle, n)
    try:
        c = env.command_manager.get_term("velocity")
        action_term = env.action_manager.get_term("mixed")
        action_term.use_ff = use_ff
        env.apt_continue_after_crossing = True
        c.curriculum.enabled = False
        c.command_domain[:] = torch.tensor([r[1] for r in rows])
        c.curriculum.terrain_type[:] = (c.command_domain - 1).clamp_min(0)
        c.curriculum.terrain_level[:] = torch.tensor([r[2] for r in rows])
        # Bootstrap staggers episode counters for training. Explicitly reset
        # again to evaluate every command from the start of an episode.
        env.reset()
        env.reset()
        history = torch.zeros(n, 5, 50, device=device)
        goals = torch.tensor(
            [[seq[min(i, len(seq) - 1)] for _, _, _, seq in rows] for i in range(3)]
        )
        duration = torch.tensor(
            [
                900
                if dom >= 2
                else 300
                if dom
                else min(350, 100 * len(seq))
                if len(seq) > 1
                else 140
                for _, dom, _, seq in rows
            ]
        )
        rollout = torch.zeros(int(duration.max()), n, 3)
        requests = goals[(torch.arange(len(rollout)) // 100).clamp_max(2)]
        alive = torch.ones(n, dtype=bool)
        fall = torch.zeros_like(alive)
        success = torch.zeros_like(alive)
        crossing_at = torch.full((n,), -1, dtype=torch.long)
        recorded = torch.zeros(rollout.shape[:2], dtype=bool)
        for step in range(len(rollout)):
            goals_step = requests[step]
            c.g.copy_(goals_step)
            obs = c.mdp.obs(c.state(), c.a_prev, c.xi, c.f).to(device)
            history = (
                obs[:, None].expand(-1, 5, -1).clone()
                if step == 0
                else torch.cat((history[:, 1:], obs[:, None]), dim=1)
            )
            raw = policy(history, goals_step.to(device)).cpu()
            result = env.step(raw)
            seen = c.mdp.velocity(env.velocity_next_state)
            recorded[step] = alive
            rollout[step] = torch.where(alive[:, None], seen, 0.0)
            tags = env.termination_manager
            fall |= alive & tags.get_term("fallen")
            crossed = alive & c.success_event & ~success
            crossing_at[crossed] = step
            success |= crossed
            alive &= ~(result.terminated | result.truncated) & (step + 1 < duration)
            if not alive.any():
                break
        summary = []
        for i, (name, domain, level, goal_sequence) in enumerate(rows):
            count = int(duration[i])
            velocity, goal = rollout[:count, i], requests[:count, i]
            error = velocity - goal
            settled = (
                torch.arange(count) % 100 >= 50
                if len(goal_sequence) > 1
                else torch.arange(count) >= 50
            )
            idx = torch.zeros(count, dtype=torch.bool)
            idx[1:] = (goal[1:] != goal[:-1]).any(-1)
            changes = [0, *idx.nonzero(as_tuple=True)[0].tolist(), count]
            responses, overshoot = [], []
            threshold = goal.new_tensor([0.02, 0.02, 0.04])
            for start, end in zip(changes[:-1], changes[1:]):
                segment = error[start:end]
                target = goal[start].abs()
                tolerance = torch.where(
                    target != 0, torch.minimum(threshold, 0.5 * target), threshold
                )
                within = (segment.abs() <= tolerance).all(-1) & recorded[start:end, i]
                if len(within) >= 10:
                    steady_runs = within.unfold(0, 10, 1).all(-1).nonzero(as_tuple=True)[0]
                else:
                    steady_runs = torch.empty(0)
                responses.append(None if len(steady_runs) == 0 else 0.02 * int(steady_runs[0]))
                sign = (goal[start] - (goal[start - 1] if start else 0)).sign()
                overshoot.append((sign * segment).clamp_min(0).amax(0).tolist())
            crossed_at = int(crossing_at[i])
            recovery = None
            if crossed_at >= 0:
                close = (error[crossed_at:].abs() <= threshold).all(-1) & recorded[
                    crossed_at:count, i
                ]
                sustained = close.unfold(0, 10, 1).all(-1).nonzero() if len(close) >= 10 else ()
                recovery = 0.02 * int(sustained[0, 0]) if len(sustained) else None
            summary.append(
                dict(
                    name=name,
                    domain=DOMAINS[domain],
                    level=level + 1,
                    command=goal_sequence,
                    fall=bool(fall[i]),
                    traversal_success=bool(success[i]),
                    mae=error.abs().mean(0).tolist(),
                    rmse=error.square().mean(0).sqrt().tolist(),
                    steady_state_mae=error[settled].abs().mean(0).tolist(),
                    steady_state_rmse=error[settled].square().mean(0).sqrt().tolist(),
                    steady_state_bias=error[settled].mean(0).tolist(),
                    velocity_std=velocity[settled].std(0, unbiased=False).tolist(),
                    response_time=responses,
                    overshoot=overshoot,
                    velocity_recovery_s=recovery,
                    crossing_seconds=0.02 * crossed_at if crossed_at >= 0 else None,
                    observed_steps=int(recorded[:count, i].sum()),
                )
            )
        write_json(output, summary)
        import numpy as np

        np.savez_compressed(
            output.with_suffix(".npz"),
            command=requests.numpy(),
            velocity=rollout.numpy(),
            observed=recorded.numpy(),
            duration_steps=duration.numpy(),
        )
        return summary
    finally:
        env.close()
        env.backend.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--seconds", type=float, default=28800)
    p.add_argument("--flat-seconds", type=float, default=7200)
    p.add_argument("--assessment-seconds", type=float, default=1800)
    p.add_argument("--iterations", type=int)
    p.add_argument(
        "--production-buffers",
        action="store_true",
        help="Keep production replay capacity during a short resource test",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    raw = OmegaConf.to_container(owner_config().algo, resolve=True)
    params = {f.name: raw[f.name] for f in fields(SuperMimicConfig) if f.name in raw}
    cfg = SuperMimicConfig(**params)
    cfg.amp, cfg.compile = "none", False
    cfg.iterations = args.iterations or (2**31 - 1)
    cfg.log_backend = "none"
    cfg.strict_finite = True
    if args.iterations is not None:
        cfg.warmup_steps, cfg.wm_only_iters, cfg.wm_batches = 10, 1, 2
        if not args.production_buffers:
            cfg.buffer_steps, cfg.history_capacity = 32, 0
        cfg.wm_batch = cfg.pi_batch = min(512, args.envs * 2)
        cfg.critic_minibatches, cfg.critic_epochs = 2, 1
        cfg.log_every = 1
    env = make_apt_env(load_config("apt_motion_prior"), args.bundle, 1 if args.eval else args.envs)
    try:
        env.reset()
        c = env.command_manager.get_term("velocity")
        learner = SuperMimicLearner(env, cfg, args.output, device=args.device, backend="mujoco")
        if args.eval:
            saved = torch.load(args.eval, weights_only=True, map_location="cpu", mmap=True)
            if saved["task_contract"] != env.supermimic_contract:
                raise ValueError("Evaluation action prior or task contract differs")
            learner.pi.load_state_dict(saved["pi"])
            evaluate(
                args.bundle, learner.pi, args.device, args.output / "evaluation.json", terrain=True
            )
            return
        learner.cfg.actor_domain_weights = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        write_json(
            args.output / f"launch_{os.getpid()}.json",
            dict(
                pid=os.getpid(),
                argv=vars(args)
                | {
                    "bundle": str(args.bundle),
                    "output": str(args.output),
                    "resume": str(args.resume) if args.resume else None,
                },
                learner=asdict(cfg),
                task=env.supermimic_contract,
            ),
        )
        deadline = args.seconds
        assess_after = args.assessment_seconds
        if args.resume:
            learner.load(args.resume)
            assess_after = (
                learner.wall_time // args.assessment_seconds + 1
            ) * args.assessment_seconds

        def stop(*_):
            learner.stop_requested = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)

        def progress(loop):
            nonlocal assess_after
            expansion = c.sampler.expansion
            sigma = torch.tensor([0.08, 0.08, 0.12]).lerp(
                torch.tensor([0.02, 0.02, 0.04]), expansion
            )
            c.mdp.fine_sigma.copy_(sigma)
            loop.mdp.fine_sigma.copy_(sigma)
            terrain = bool((c.command_domain != 0).any())
            if terrain:
                loop.cfg.actor_domain_weights = MIXED
            if loop.iteration % cfg.log_every == 0:
                effort = env.action_manager.get_term("mixed").report_effort()
                with (args.output / "effort.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                iteration=loop.iteration,
                                wall_time=loop.wall_time,
                                expansion=expansion,
                                **effort,
                            )
                        )
                        + "\n"
                    )
            if args.iterations is None and loop.wall_time >= assess_after:
                evaluated = evaluate(
                    args.bundle,
                    loop.pi,
                    args.device,
                    args.output / f"eval_{loop.iteration:06d}.json",
                    terrain,
                )
                base = [
                    r
                    for r in evaluated
                    if r["name"] in ("0:0.2", "0:-0.2", "1:0.1", "1:-0.1", "2:0.3", "2:-0.3")
                ]
                useful = len(base) == 6 and all(
                    not r["fall"]
                    and r["steady_state_mae"][int(r["name"][0])]
                    < 0.7 * abs(r["command"][0][int(r["name"][0])])
                    for r in base
                )
                if useful:
                    c.sampler.expansion = min(1.0, expansion + 0.20)
                    if not terrain and loop.wall_time >= args.flat_seconds:
                        c.curriculum.reassign_domains(MIXED, coverage_fraction=0.0)
                        env.reset()
                        loop.obs_hist.zero_()
                        loop.buffer.mark_reset_boundary(
                            torch.ones(args.envs, dtype=torch.bool, device=loop.device)
                        )
                        loop.cfg.actor_domain_weights = MIXED
                    loop.save(args.output / "qualified_flat.pt", include_optimizers=False)
                assess_after = loop.wall_time + args.assessment_seconds
            if loop.wall_time >= deadline:
                loop.stop_requested = True

        learner.on_iteration = progress
        result = learner.train()
        if learner.device.type == "cuda":
            result["peak_cuda_mib"] = torch.cuda.max_memory_allocated(learner.device) / 2**20
        write_json(args.output / "summary.json", result)
        learner.save(args.output / "policy.pt", include_optimizers=False)
        if args.iterations is None:
            evaluate(
                args.bundle,
                learner.pi,
                args.device,
                args.output / "final_evaluation.json",
                terrain=True,
            )
            evaluate(
                args.bundle,
                learner.pi,
                args.device,
                args.output / "ff_off_diagnostic.json",
                use_ff=False,
                selection=cases()[::6],
            )
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
