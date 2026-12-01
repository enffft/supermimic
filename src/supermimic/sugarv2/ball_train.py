"""Joint PPO for the M1 Planner and Tracker on UniLab CPU MuJoCo."""

import argparse
import json
import os
import resource
import subprocess
from copy import deepcopy
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.sugarv2.artifacts import file_sha256
from supermimic.sugarv2.ball_manipulation import CRITIC_SIZE, INIT_SOURCES, BallManipulation
from supermimic.sugarv2.ball_reference import DT, EVENTS, load_split
from supermimic.sugarv2.ball_reset import POOL_PHASES
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES
from supermimic.sugarv2.ball_teacher import motor_envelope
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.hierarchical import CommandSpace, HierarchicalActor, command_errors
from supermimic.world_model.dynamics import MLP

GROUP_NAMES = ("velocity", "body", "tcp_position", "tcp_rotation", "jaw")
TRACKING_NAMES = ("vx_m_s", "vy_m_s", "yaw_rad_s", "tcp_pos_normalized", "tcp_rot_6d")


class Metrics:
    def __init__(self):
        self.transitions = 0
        self.rate = torch.zeros(1)
        self.pause = torch.zeros(2)
        self.events = torch.zeros(len(EVENTS), 3)
        self.groups = torch.zeros(4)
        self.tracking = torch.zeros(5)
        self.episodes = torch.zeros(3, 13)
        self.latent = []
        self.names = (
            "episodes",
            "first_contact",
            "grasp",
            "lift",
            "hold_1s",
            "hold_2s",
            "transport",
            "placed",
            "dropped",
            "fallen",
            "collision",
            "success",
            "timeout",
        )
        self.success_time = torch.zeros(2)
        self.restored = torch.zeros(2)
        self.lag = torch.zeros(1)

    def record(self, task, terminated, timeout, info, latent, active=None):
        clock = task.clock
        if active is None:
            active = torch.ones_like(terminated)
        end = (terminated | timeout) & active
        self.transitions += int(active.sum())
        self.rate += info["rate"][active].sum()
        self.lag += (clock.elapsed + task.start - clock.progress)[active].sum() * DT
        self.pause += torch.stack(
            ((info["wait_start"] & active).sum(), (info["waiting"] & active).sum())
        )
        stage = F.one_hot(info["wait_event"], len(EVENTS) + 1)[:, :-1].float()
        flags = (
            torch.stack((info["wait_start"], info["waiting"], info["event_timeout"]), -1)
            & active[:, None]
        )
        self.events += stage.T @ flags.float()
        self.groups += info["reward_groups"][active].sum(0)
        self.tracking += info["command_tracking"][active].sum(0)
        if latent.shape[1]:
            self.latent.append(
                torch.stack(
                    (
                        latent[active].sum(),
                        latent[active].square().sum(),
                        active.sum() * latent.shape[1],
                    )
                )
            )
        terminal = torch.stack(
            (
                torch.ones_like(end),
                task.flag["first_contact"],
                task.flag["grasp"],
                task.flag["lift"],
                task.flag["hold_1s"],
                task.flag["hold_2s"],
                task.flag["ready"],
                task.flag["placed"],
                info["dropped"],
                info["fallen"],
                task.flag["collision"],
                info["success"],
                timeout,
            ),
            -1,
        )
        self.episodes.index_add_(0, task.init_source[end], terminal[end].float())
        completed = end & info["success"]
        self.success_time += torch.stack(
            (task.env.episode_length_buf[completed].sum() * DT, completed.sum())
        )
        restored = (task.env.episode_length_buf == 10) & task.flag["restored_hold"] & active
        self.restored += torch.stack(
            (restored.sum(), (restored & task.flag["restored_stable"]).sum())
        )

    def report(self):
        n = max(1, self.transitions)
        total = self.episodes.sum(0)

        def cases(row):
            return {
                "episodes": int(row[0]),
                **{
                    key + "_rate": (float(value / row[0]) if row[0] else None)
                    for key, value in zip(self.names[1:], row[1:])
                },
            }

        result = {
            "transitions": self.transitions,
            "task": cases(total),
            "by_start": {key: cases(row) for key, row in zip(INIT_SOURCES, self.episodes)},
            "reference_rate": float(self.rate[0] / n),
            "time_lag_s": float(self.lag[0] / n),
            "pauses": int(self.pause[0]),
            "pause_seconds": float(self.pause[1] * DT),
            "events": {
                key: {
                    "pauses": int(row[0]),
                    "wait_seconds": float(row[1] * DT),
                    "timeouts": int(row[2]),
                    "timeout_rate": float(row[2] / row[0]) if row[0] else None,
                }
                for key, row in zip(EVENTS, self.events)
            },
            "reward_groups": dict(
                zip(
                    ("motion", "command", "interaction", "regularization"),
                    (self.groups / n).tolist(),
                )
            ),
            "command_tracking": dict(zip(TRACKING_NAMES, (self.tracking / n).tolist())),
            "success_time_s": float(self.success_time[0] / self.success_time[1])
            if self.success_time[1]
            else None,
            "pspi_hold_after_200ms": (
                float(self.restored[1] / self.restored[0]) if self.restored[0] else None
            ),
            "pspi_hold_restorations": int(self.restored[0]),
        }
        if self.latent:
            total, square, count = torch.stack(self.latent).sum(dim=0).tolist()
            if count:
                result.update(
                    latent_mean=total / count,
                    latent_variance=max(0.0, square / count - (total / count) ** 2),
                )
        return result


@torch.no_grad()
def collect(task, actor, critic, steps, std, planner_drift=0.0, command_drift=0.0):
    fields = (
        "planner",
        "tracker",
        "critic",
        "raw",
        "action",
        "logp",
        "value",
        "target",
        "target_weight",
        "drift",
        "reward",
        "terminated",
        "timeout",
        "timeout_value",
    )
    block = {name: [] for name in fields}
    metrics = Metrics()
    for _ in range(steps):
        task.drift(planner_drift, command_drift)
        planner, tracker, critic_obs, target, weight = task.observations()
        drift = task.history["command_drift"].clone()
        mean, _, used, latent = actor(planner, tracker, drift)
        distribution = torch.distributions.Normal(mean, std)
        raw = distribution.sample()
        action = raw.tanh()
        value = critic(critic_obs).squeeze(-1)
        _, reward, terminated, timeout, info = task.step(action, used)
        timeout_value = torch.zeros_like(value)
        if timeout.any():
            # This observation still belongs to the timed-out world.
            timeout_value[timeout] = critic(task.observations()[2][timeout]).squeeze(-1)
        for name, item in zip(
            fields,
            (
                planner,
                tracker,
                critic_obs,
                raw,
                action,
                distribution.log_prob(raw).sum(-1),
                value,
                target,
                weight,
                drift,
                reward,
                terminated,
                timeout,
                timeout_value,
            ),
        ):
            block[name].append(item)
        metrics.record(task, terminated, timeout, info, latent)
        done = terminated | timeout
        if done.any():
            task.env.reset(done.nonzero(as_tuple=True)[0])
    bootstrap = critic(task.observations()[2]).squeeze(-1)
    return (
        {name: torch.stack(tensors) for name, tensors in block.items()},
        bootstrap,
        metrics.report(),
    )


def returns(block, bootstrap):
    reward = block["reward"] + 0.99 * torch.where(
        block["timeout"] & ~block["terminated"], block["timeout_value"], 0.0
    )
    gae = advantages(reward, block["value"], block["terminated"] | block["timeout"], bootstrap)
    return gae, gae + block["value"]


def minibatch_loss(actor, batch, gain, std, command_weight):
    mean, clean, used, latent = actor(batch["planner"], batch["tracker"], batch["drift"])
    logp = torch.distributions.Normal(mean, std).log_prob(batch["raw"]).sum(-1)
    ratio = (logp - batch["logp"]).clamp(-12.0, 12.0).exp()
    ppo = -torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
    groups = command_errors(clean, batch["target"])
    command = (groups.mean(-1) * batch["target_weight"]).mean()
    return ppo + command_weight * command, ppo, groups.mean(dim=0), used, latent, logp


def update(actor, critic, actor_opt, critic_opt, block, bootstrap, std, command_weight):
    gae, targets = returns(block, bootstrap)
    gain = (gae.flatten() - gae.mean()) / gae.std(unbiased=False).clamp_min(1e-6)
    targets = targets.flatten()
    batch = {name: tensor.flatten(0, 1) for name, tensor in block.items()}
    minibatch = max(1, (len(targets) + 7) // 8)
    totals = targets.new_zeros(10)
    updates = 0
    for _ in range(3):
        for ids in torch.randperm(len(targets), device=targets.device).split(minibatch):
            critic_loss = F.mse_loss(critic(batch["critic"][ids]).squeeze(-1), targets[ids])
            critic_opt.zero_grad(set_to_none=True)
            (0.04 * critic_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            critic_opt.step()

            subset = {
                name: batch[name][ids]
                for name in (
                    "planner",
                    "tracker",
                    "drift",
                    "raw",
                    "logp",
                    "target",
                    "target_weight",
                )
            }
            loss, ppo, groups, used, latent, _ = minibatch_loss(
                actor, subset, gain[ids], std, command_weight
            )
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                latent_grad = targets.new_zeros(())
                sensitivity = latent_grad
                if actor.planner.latent_head is not None:
                    params = actor.planner.latent_head.parameters()
                    latent_grad = torch.stack([p.grad.norm() for p in params]).norm()
                    a = actor.tracker(subset["tracker"], used, latent)
                    z = actor.tracker(subset["tracker"], used, torch.zeros_like(latent))
                    sensitivity = (a.tanh() - z.tanh()).square().mean().sqrt()
                totals += torch.cat(
                    (torch.stack((loss, ppo, critic_loss, latent_grad, sensitivity)), groups)
                )
                updates += 1
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            actor_opt.step()
    loss, ppo, value, grad, sensitivity, *groups = (totals / updates).tolist()
    return {
        "actor_loss": loss,
        "ppo_loss": ppo,
        "critic_loss": value,
        "latent_grad_norm": grad,
        "latent_action_rms": sensitivity,
        "command_mse": dict(zip(GROUP_NAMES, groups)),
    }


def checkpoint(path, actor, critic, args, envelope, manifest, iteration, actor_opt, critic_opt):
    metadata = {
        "schema": "m1_hierarchical",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config": {
            key: (str(value.resolve()) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "engine": {name: version(name) for name in ("mujoco", "unilab", "unisim-core", "torch")},
        "command_size": 16,
        "action_size": 23,
        "collector_device": "cpu",
        "control_hz": 50,
        "assist_hold": False,
        "motor_center": envelope[0],
        "motor_scale": envelope[1],
        "split_seed": manifest["seed"],
        "split_sha256": file_sha256(args.dataset / "hierarchical_splits.json"),
        "scene_sha256": file_sha256(args.scene),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "metadata": metadata,
            "iteration": iteration,
            "actor_opt": actor_opt.state_dict(),
            "critic_opt": critic_opt.state_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def train(args):
    refs, scene, manifest = load_split(args.dataset, "train")
    commands = CommandSpace.from_training(refs)
    envelope = motor_envelope(refs)
    task = BallManipulation(
        refs,
        scene,
        args.scene,
        commands,
        envelope,
        count=args.envs,
        seed=args.seed,
        cpu_ids=args.cpu_ids,
        pickup=args.task == "pickup",
        adaptive=args.adaptive_reference,
        pspi=args.pspi,
        wait_seconds=args.wait_seconds,
    )
    try:
        device = torch.device(args.device)
        actor = HierarchicalActor(deepcopy(commands), args.latent_dim).to(device)
        critic = MLP(CRITIC_SIZE, (256, 192, 128), 1).to(device)
        collector, baseline = deepcopy(actor).cpu().eval(), deepcopy(critic).cpu().eval()
        actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
        task.env.reset()
        args.output.mkdir(parents=True, exist_ok=False)
        run_start = perf_counter()
        deadline = run_start + args.hours * 3600.0 if args.hours is not None else None
        first_hold = 0 if args.drift_warmup == 0 else None
        iteration = 0
        with (args.output / "metrics.jsonl").open("x") as log:
            while True:
                iteration += 1
                clock = perf_counter()
                cpu = process_time()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                strength = 0.0
                if first_hold is not None:
                    strength = min(
                        1.0,
                        max(
                            0.0,
                            (iteration - 1 - max(first_hold, args.drift_warmup)) / args.drift_ramp,
                        ),
                    )
                block, bootstrap, metrics = collect(
                    task,
                    collector,
                    baseline,
                    args.steps,
                    args.std,
                    strength if args.planner_drift else 0.0,
                    strength if args.command_drift else 0.0,
                )
                rollout_time = perf_counter() - clock
                cpu_rollout = process_time() - cpu
                start = perf_counter()
                losses = update(
                    actor,
                    critic,
                    actor_opt,
                    critic_opt,
                    {k: v.to(device) for k, v in block.items()},
                    bootstrap.to(device),
                    args.std,
                    args.command_loss_weight,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                learner_time = perf_counter() - start
                collector.load_state_dict(actor.state_dict())
                baseline.load_state_dict(critic.state_dict())
                if first_hold is None and any(
                    metrics["by_start"][origin]["hold_1s_rate"] for origin in ("full", "rsi")
                ):
                    first_hold = iteration
                init = task.init_counts.tolist()
                elapsed = perf_counter() - run_start
                metrics.update(
                    losses,
                    iteration=iteration,
                    drift_strength=strength,
                    rollout_seconds=rollout_time,
                    learner_seconds=learner_time,
                    rollout_cpu_seconds=cpu_rollout,
                    elapsed_seconds=elapsed,
                    steps_per_second=metrics["transitions"] / rollout_time,
                    end_to_end_steps_per_second=metrics["transitions"] / (perf_counter() - clock),
                    peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    peak_cuda_mb=(
                        torch.cuda.max_memory_allocated(device) / 2**20
                        if device.type == "cuda"
                        else 0.0
                    ),
                    init_counts=dict(zip(INIT_SOURCES, init)),
                    init_fractions={
                        key: value / sum(init) for key, value in zip(INIT_SOURCES, init)
                    },
                    pspi_size=len(task.pool) if task.pool is not None else 0,
                    pspi_phases=dict(zip(POOL_PHASES, task.pool.sizes.tolist()))
                    if task.pool is not None
                    else {},
                )
                row = json.dumps(metrics, allow_nan=False)
                log.write(row + "\n")
                log.flush()
                print(row, flush=True)
                finished = iteration == args.iterations or (
                    deadline is not None and perf_counter() >= deadline
                )
                if finished or iteration % args.save_every == 0:
                    checkpoint(
                        args.output / "latest.pt",
                        actor,
                        critic,
                        args,
                        envelope,
                        manifest,
                        iteration,
                        actor_opt,
                        critic_opt,
                    )
                if finished:
                    break
        (args.output / "completed.json").write_text(
            json.dumps(
                {
                    "iteration": iteration,
                    "elapsed_seconds": perf_counter() - run_start,
                    "checkpoint": "latest.pt",
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        task.env.close()


def trace_frame(task, lane, command, action, info):
    env = task.env
    target = task.target(task.clock.progress)
    robot, ball = env.scene["robot"], env.scene["ball"]
    qref = env.qpos0.clone()
    qref[robot.qadr : robot.qadr + 7] = target["root"][lane, :7]
    qref[robot.joint_q] = target["joints"][lane]
    qref[ball.qadr : ball.qadr + 3] = target["ball"][lane]
    actual = task.measure(env)
    clock = task.clock
    names = {
        "qpos": env.sim.data.qpos[lane],
        "reference_qpos": qref,
        "tcp": actual.tcp[lane],
        "reference_tcp": target["tcp"][lane, :3],
        "ball": actual.ball[lane],
        "reference_ball": target["ball"][lane],
        "progress": clock.progress[lane],
        "rate": clock.rate[lane],
        "elapsed": env.episode_length_buf[lane] * DT,
        "phase": clock.phase[lane],
        "event": torch.where(info["waiting"][lane], info["wait_event"][lane], -1),
        "contacts": actual.contacts[lane],
        "stable": (task.counter["grip"][lane] >= GRASP_HOLD_FRAMES),
        "command": task.commands.physical(command)[lane],
        "motion": actual.motion[lane],
        "action": action[lane],
    }
    return {name: value.numpy().copy() for name, value in names.items()}


@torch.no_grad()
def evaluate(args):
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    meta = saved["metadata"]
    config = meta["config"]
    refs, scene, _ = load_split(args.dataset, args.split)
    if file_sha256(args.dataset / "hierarchical_splits.json") != meta["split_sha256"]:
        raise ValueError("Dataset split differs from checkpoint")
    if file_sha256(args.scene) != meta["scene_sha256"]:
        raise ValueError("Physical scene differs from checkpoint")
    actor_state = saved["actor"]
    center, scale = actor_state["commands.center"], actor_state["commands.scale"]
    commands = CommandSpace(center - scale, center + scale)
    actor = HierarchicalActor(commands, config["latent_dim"]).eval()
    actor.load_state_dict(actor_state)
    if args.episode:
        refs = [ref for ref in refs if ref.episode == args.episode]
        if not refs:
            raise ValueError("Episode does not belong to the requested split")
    envelope = meta["motor_center"], meta["motor_scale"]
    task = BallManipulation(
        refs,
        scene,
        args.scene,
        commands,
        envelope,
        count=len(refs),
        seed=config["seed"],
        cpu_ids=args.cpu_ids,
        training=False,
        pickup=config["task"] == "pickup",
        adaptive=config["adaptive_reference"],
        wait_seconds=config["wait_seconds"],
    )
    metrics = Metrics()
    cases, records = {}, []
    try:
        task.env.reset()
        active = torch.ones(len(refs), dtype=torch.bool)
        max_steps = int(task.clock.timeout.max()) if args.max_steps is None else args.max_steps
        for _ in range(max_steps):
            planner, tracker, *_ = task.observations()
            mean, clean, _, latent = actor(planner, tracker, zero_latent=args.zero_latent)
            action = mean.tanh()
            _, _, terminated, timeout, info = task.step(action, clean)
            metrics.record(task, terminated, timeout, info, latent, active)
            if args.record and active[0]:
                records.append(trace_frame(task, 0, clean, action, info))
            for lane in (active & (terminated | timeout)).nonzero(as_tuple=True)[0].tolist():
                cases[refs[lane].episode] = dict(
                    elapsed_s=float(task.env.episode_length_buf[lane]) * DT,
                    **{
                        name: bool(info[name][lane])
                        for name in ("success", "fallen", "dropped", "event_timeout")
                    },
                    timeout=bool(timeout[lane]),
                    **{name: bool(field[lane]) for name, field in task.flag.items()},
                )
            active &= ~(terminated | timeout)
            if not active.any():
                break
        result = {
            "split": args.split,
            "checkpoint": str(args.checkpoint),
            "zero_latent": args.zero_latent,
            "max_steps": args.max_steps,
            "unfinished": [r.episode for r, live in zip(refs, active) if live],
            "metrics": metrics.report(),
            "episodes": cases,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
        if args.record:
            with args.record.open("xb") as output:
                np.savez_compressed(
                    output,
                    dt=DT,
                    episode=refs[0].episode,
                    **{key: np.stack([row[key] for row in records]) for key in records[0]},
                )
        print(json.dumps(result["metrics"], allow_nan=False))
    finally:
        task.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)
    learn = subcommands.add_parser("train")
    assess = subcommands.add_parser("evaluate")
    for mode in (learn, assess):
        mode.add_argument("--dataset", type=Path, required=True)
        mode.add_argument(
            "--scene",
            type=Path,
            required=True,
            help="Existing pure-physics UniLab-compatible scene XML",
        )
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--cpu-ids", type=int, nargs="+")
    learn.add_argument("--task", choices=("pickup", "place"), default="pickup")
    learn.add_argument("--envs", type=int, default=1024)
    learn.add_argument("--steps", type=int, default=64)
    budget = learn.add_mutually_exclusive_group(required=True)
    budget.add_argument("--iterations", type=int)
    budget.add_argument(
        "--hours", type=float, help="Train for this wall-clock budget, finishing the final update"
    )
    learn.add_argument("--save-every", type=int, default=25)
    learn.add_argument("--device", default="cuda:0")
    learn.add_argument("--seed", type=int, default=42)
    learn.add_argument("--latent-dim", type=int, choices=(0, 8), default=8)
    learn.add_argument("--adaptive-reference", action=argparse.BooleanOptionalAction, default=True)
    learn.add_argument("--pspi", action=argparse.BooleanOptionalAction, default=True)
    learn.add_argument("--planner-drift", action=argparse.BooleanOptionalAction, default=True)
    learn.add_argument("--command-drift", action=argparse.BooleanOptionalAction, default=True)
    learn.add_argument("--drift-warmup", type=int, default=25)
    learn.add_argument("--drift-ramp", type=int, default=50)
    learn.add_argument("--command-loss-weight", type=float, default=0.5)
    learn.add_argument("--wait-seconds", type=float, default=2.0)
    learn.add_argument("--std", type=float, default=0.30)
    assess.add_argument("--checkpoint", type=Path, required=True)
    assess.add_argument("--split", choices=("validation", "test"), default="validation")
    assess.add_argument("--episode", help="Evaluate one source episode in the chosen split")
    assess.add_argument("--record", type=Path, help="Write a trace for the first evaluated episode")
    assess.add_argument(
        "--max-steps", type=int, help="Limit debug rollouts. Reports unfinished episodes separately"
    )
    assess.add_argument("--zero-latent", action="store_true")
    args = parser.parse_args()
    if args.mode == "train":
        budget = args.iterations if args.iterations is not None else args.hours
        positive = (
            args.envs,
            args.steps,
            budget,
            args.save_every,
            args.wait_seconds,
            args.std,
            args.drift_ramp,
        )
        nonnegative = (args.command_loss_weight, args.drift_warmup)
        if any(not isfinite(value) or value <= 0 for value in positive) or any(
            not isfinite(value) or value < 0 for value in nonnegative
        ):
            parser.error("Training counts, exploration scale and wait must be finite and positive")
    if args.mode == "evaluate" and args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    torch.set_num_threads(1)
    if args.cpu_ids is None:
        args.cpu_ids = sorted(os.sched_getaffinity(0))[: min(8, getattr(args, "envs", 8))]
    if args.mode == "train":
        torch.manual_seed(args.seed)
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
