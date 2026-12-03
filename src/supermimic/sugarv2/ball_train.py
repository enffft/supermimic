"""Staged Tracker and Planner PPO on UniLab CPU MuJoCo."""

import argparse
import json
import os
import resource
import subprocess
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi
from supermimic.sugarv2.artifacts import file_sha256
from supermimic.sugarv2.ball_manipulation import (
    APPROACH_RADIUS,
    INIT_SOURCES,
    STAGED_CRITIC_SIZE,
    BallManipulation,
)
from supermimic.sugarv2.ball_reference import DT, EVENTS, load_split
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES, JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import motor_envelope
from supermimic.sugarv2.ball_tracker_config import (
    GAIT_SIZE,
    JAW_ABSOLUTE,
    JAW_RESIDUAL,
    TRACKER_TUNING,
    checkpoint_gait,
)
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.hierarchical import (
    CommandSpace,
    HierarchicalActor,
    StagedActor,
    command_errors,
    warm_start_tracker,
)
from supermimic.world_model.dynamics import MLP

GROUP_NAMES = ("velocity", "body", "tcp_position", "tcp_rotation", "jaw")
STAGED_SCHEMA = "m1_staged_manipulation"
EXPLORATION = (0.085, 0.085, 0.085, 0.11) * 4 + (0.09,) * 6 + (0.14,)
TRACKING_NAMES = ("vx_m_s", "vy_m_s", "yaw_rad_s", "tcp_pos_normalized", "tcp_rot_6d")


class Metrics:
    def __init__(self, *, follow_hold=False):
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
        self.source_transitions = torch.zeros(3, dtype=torch.long)
        self.phase_steps = torch.zeros(6, dtype=torch.long)
        self.assist = torch.zeros(2)
        self.follow = torch.zeros(3, dtype=torch.long) if follow_hold else None
        self.approach = torch.zeros(1)
        self.tracker_metrics = {}

    def record(self, task, terminated, timeout, info, latent, active=None):
        clock = task.clock
        if active is None:
            active = torch.ones_like(terminated)
        end = (terminated | timeout) & active
        self.transitions += int(active.sum())
        self.source_transitions += torch.bincount(task.init_source[active], minlength=3)
        self.phase_steps += torch.bincount(clock.phase[active], minlength=6)
        if "assist_force" in info:
            forces = info["assist_force"][active]
            self.assist += torch.stack(((forces > 1e-5).sum(), forces.sum()))
            self.approach += info["approach_progress"][active].sum()
        if self.follow is not None:
            assisted = end & task.flag["assisted"]
            self.follow += torch.stack((
                (active & task.history["assist_active"]).sum(),
                assisted.sum(),
                (assisted & info["success"]).sum(),
            ))
        self.rate += info["rate"][active].sum()
        self.lag += (clock.elapsed + task.start - clock.progress)[active].sum() * DT
        self.pause += torch.stack(((info["wait_start"] & active).sum(), (info["waiting"] & active).sum()))
        stage = F.one_hot(info["wait_event"], len(EVENTS) + 1)[:, :-1].float()
        flags = (
            torch.stack((info["wait_start"], info["waiting"], info["event_timeout"]), -1) & active[:, None]
        )
        self.events += stage.T @ flags.float()
        self.groups += info["reward_groups"][active].sum(0)
        self.tracking += info["command_tracking"][active].sum(0)
        for name, (values, eligible) in info.get("tracker_metrics", {}).items():
            mask = eligible & active
            total = torch.where(mask, values, 0.0).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).sum()
            self.tracker_metrics[name] = self.tracker_metrics.get(name, 0) + torch.stack((total, mask.sum()))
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
        self.success_time += torch.stack((task.env.episode_length_buf[completed].sum() * DT, completed.sum()))
        restored = (task.env.episode_length_buf == 10) & task.flag["restored_hold"] & active
        self.restored += torch.stack((restored.sum(), (restored & task.flag["restored_stable"]).sum()))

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
            "transitions_by_start": dict(zip(INIT_SOURCES, self.source_transitions.tolist())),
            "phase_steps": self.phase_steps.tolist(),
            "assist_steps": int(self.assist[0]),
            "mean_active_assist_n": float(self.assist[1] / self.assist[0]) if self.assist[0] else 0.0,
            "approach_progress_m": float(self.approach[0]),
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
        if self.follow is not None:
            steps, episodes, successes = self.follow.tolist()
            result.update(
                assist_steps=steps,
                mean_active_assist_n=None,
                follow_assist={"steps": steps, "assisted_episodes": episodes, "assisted_successes": successes},
            )
        if self.latent:
            total, square, count = torch.stack(self.latent).sum(dim=0).tolist()
            if count:
                result.update(
                    latent_mean=total / count,
                    latent_variance=max(0.0, square / count - (total / count) ** 2),
                )
        result.update(
            (name, float(total / count) if count else None)
            for name, (total, count) in self.tracker_metrics.items()
        )
        return result


def policy_output(actor, planner, tracker, target, drift=None, *, gait=None, zero_latent=False):
    if isinstance(actor, StagedActor):
        return actor(planner, tracker, drift, reference=target, gait=gait, zero_latent=zero_latent)
    return actor(planner, tracker, drift, zero_latent=zero_latent)


def critic_input(actor, critic_obs, command, gait=None):
    if not isinstance(actor, StagedActor):
        return critic_obs
    inputs = (critic_obs, command) if gait is None else (critic_obs, command, gait)
    return torch.cat(inputs, dim=-1)


@torch.no_grad()
def value_at_current_state(task, actor, critic):
    planner, tracker, privileged, label, _ = task.observations()
    drift = task.history["command_drift"]
    gait = task.gait_condition()
    _, _, used, _ = policy_output(actor, planner, tracker, label, drift, gait=gait)
    return critic(critic_input(actor, privileged, used, gait)).squeeze(-1)


@torch.no_grad()
def collect(task, actor, critic, steps, std, planner_drift=0.0, command_drift=0.0):
    fields = (
        "planner",
        "tracker",
        "critic",
        "raw",
        "action",
        "used_command",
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
    if task.contact_gait:
        block["gait"] = []
    metrics = Metrics(follow_hold=task.follow_hold)
    for _ in range(steps):
        task.drift(planner_drift, command_drift)
        planner, tracker, critic_obs, target, weight = task.observations()
        drift = task.history["command_drift"].clone()
        gait = task.gait_condition()
        mean, _, used, latent = policy_output(actor, planner, tracker, target, drift, gait=gait)
        critic_obs = critic_input(actor, critic_obs, used, gait)
        if gait is not None:
            block["gait"].append(gait)
        distribution = torch.distributions.Normal(mean, std)
        raw = distribution.sample()
        action = raw.tanh()
        value = critic(critic_obs).squeeze(-1)
        _, reward, terminated, timeout, info = task.step(action, used)
        timeout_value = torch.zeros_like(value)
        if timeout.any():
            # This observation still belongs to the timed-out world.
            timeout_value[timeout] = value_at_current_state(task, actor, critic)[timeout]
        for name, item in zip(
            fields,
            (
                planner,
                tracker,
                critic_obs,
                raw,
                action,
                used,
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
    bootstrap = value_at_current_state(task, actor, critic)
    return (
        {name: torch.stack(tensors) for name, tensors in block.items()},
        bootstrap,
        metrics.report(),
    )


def returns(block, bootstrap, gamma=0.99, gae_lambda=0.95):
    reward = block["reward"] + gamma * torch.where(
        block["timeout"] & ~block["terminated"], block["timeout_value"], 0.0
    )
    gae = advantages(
        reward, block["value"], block["terminated"] | block["timeout"], bootstrap, gamma, gae_lambda
    )
    return gae, gae + block["value"]


def minibatch_loss(actor, batch, gain, std, command_weight):
    mean, clean, used, latent = policy_output(
        actor, batch["planner"], batch["tracker"], batch["target"], batch["drift"], gait=batch.get("gait")
    )
    logp = torch.distributions.Normal(mean, std).log_prob(batch["raw"]).sum(-1)
    ratio = (logp - batch["logp"]).clamp(-12.0, 12.0).exp()
    ppo = -torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
    groups = command_errors(clean, batch["target"])
    command = (groups.mean(-1) * batch["target_weight"]).mean()
    return ppo + command_weight * command, ppo, groups.mean(dim=0), used, latent, logp


def update(
    actor, critic, actor_opt, critic_opt, block, bootstrap, std, command_weight, gamma=0.99, gae_lambda=0.95
):
    gae, targets = returns(block, bootstrap, gamma, gae_lambda)
    gain = (gae.flatten() - gae.mean()) / gae.std(unbiased=False).clamp_min(1e-6)
    targets = targets.flatten()
    batch = {name: tensor.flatten(0, 1) for name, tensor in block.items()}
    minibatch = max(1, (len(targets) + 7) // 8)
    totals = targets.new_zeros(13)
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
            if "gait" in batch:
                subset["gait"] = batch["gait"][ids]
            loss, ppo, groups, used, latent, new_logp = minibatch_loss(
                actor, subset, gain[ids], std, command_weight
            )
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                latent_grad = targets.new_zeros(())
                sensitivity = latent_grad
                encoder = (
                    actor.tracker.encoder if isinstance(actor, StagedActor) else actor.planner.latent_head
                )
                if encoder is not None:
                    grads = [p.grad.norm() for p in encoder.parameters() if p.grad is not None]
                    if grads:
                        latent_grad = torch.stack(grads).norm()
                    if isinstance(actor, StagedActor):
                        a, _ = actor.tracker(subset["tracker"], used, subset.get("gait"))
                        z, _ = actor.tracker(subset["tracker"], used, subset.get("gait"), zero_latent=True)
                    else:
                        a = actor.tracker(subset["tracker"], used, latent)
                        z = actor.tracker(subset["tracker"], used, torch.zeros_like(latent))
                    sensitivity = (a.tanh() - z.tanh()).square().mean().sqrt()
                log_ratio = (new_logp - subset["logp"]).clamp(-12.0, 12.0)
                ratio = log_ratio.exp()
                kl = (ratio - 1.0 - log_ratio).mean()
                clipped = ((ratio - 1.0).abs() > 0.2).float().mean()
                grad = nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                totals += torch.cat(
                    (
                        torch.stack((loss, ppo, critic_loss, latent_grad, sensitivity, kl, clipped, grad)),
                        groups,
                    )
                )
                updates += 1
            actor_opt.step()
    loss, ppo, value, grad, sensitivity, kl, clipped, actor_grad, *groups = (totals / updates).tolist()
    return {
        "actor_loss": loss,
        "ppo_loss": ppo,
        "critic_loss": value,
        "latent_grad_norm": grad,
        "latent_action_rms": sensitivity,
        "command_mse": dict(zip(GROUP_NAMES, groups)) if command_weight else None,
        "ppo_kl": kl,
        "clip_fraction": clipped,
        "actor_grad_norm": actor_grad,
        "action_saturation": float((block["action"].abs() > 0.98).float().mean()),
    }


def checkpoint(path, actor, critic, metadata, iteration, transitions, actor_opt, critic_opt, validation=None):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "actor": actor.state_dict(),
            "tracker": actor.tracker.state_dict(),
            "planner": actor.planner.state_dict() if actor.planner is not None else None,
            "critic": critic.state_dict(),
            "metadata": metadata,
            "iteration": iteration,
            "transitions": transitions,
            "validation": validation,
            "actor_opt": actor_opt.state_dict(),
            "critic_opt": critic_opt.state_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def checkpoint_space(saved):
    state = saved["actor"]
    center, scale = state["commands.center"], state["commands.scale"]
    space = CommandSpace(center - scale, center + scale)
    space.load_state_dict({"center": center, "scale": scale})
    return space


def verify_inputs(meta, dataset, scene):
    if file_sha256(dataset / "hierarchical_splits.json") != meta["split_sha256"]:
        raise ValueError("Dataset split differs from checkpoint")
    if file_sha256(scene) != meta["scene_sha256"]:
        raise ValueError("Physical scene differs from checkpoint")


def make_task(args, refs, scene, commands, envelope, *, validation=False, contact_gait=False):
    return BallManipulation(
        refs,
        scene,
        args.scene,
        commands,
        envelope,
        count=len(refs) if validation else args.envs,
        seed=args.seed,
        cpu_ids=args.cpu_ids,
        training=not validation,
        pickup=args.task == "pickup",
        stage=args.stage,
        clock_mode=args.reference_clock,
        pspi=not validation and args.pspi,
        wait_seconds=args.wait_seconds,
        assist_hold=not validation and args.hold_assist_mode == "force",
        follow_hold=not validation and args.hold_assist_mode == "follow",
        contact_gait=contact_gait,
    )


def standing_bias(actor, refs, envelope):
    """Initialize the final bias near the average open-jaw standing reference."""
    joints = torch.as_tensor(np.median(np.stack([ref.joints[0] for ref in refs]), axis=0)).float()
    motor = (joints[:22] - torch.tensor(envelope[0])) / torch.tensor(envelope[1])
    motor[[3, 7, 11, 15]] = 0.0
    jaw = (joints[-2:].mean() * 2.0 / JAW_TRAVEL - 1.0).clamp(-0.8, 0.8)
    if actor.tracker.contact_gait:
        jaw.zero_()
    standing = torch.cat((motor, jaw[None])).clamp(-0.95, 0.95)
    with torch.no_grad():
        actor.tracker.network.net[-1].bias.copy_(standing.atanh())


def validation_rank(result):
    cases = list(result["episodes"].values())
    return (
        sum(case["success"] for case in cases),
        sum(case["hold_1s"] for case in cases),
        sum(case["lift"] for case in cases),
        sum(case["first_contact"] for case in cases),
        sum(case["approached"] for case in cases),
        sum(case["approach_fraction"] for case in cases) / max(1, len(cases)),
    )


def train(args):
    refs, scene, manifest = load_split(args.dataset, "train")
    val_refs, val_scene, _ = load_split(args.dataset, "validation")
    source_path = args.resume or args.warm_start or args.tracker_checkpoint
    saved = torch.load(source_path, weights_only=True, map_location="cpu") if source_path else None
    contact_gait = args.stage == "tracker"
    provenance = None
    if saved:
        source_meta = saved["metadata"]
        if source_meta["schema"] != STAGED_SCHEMA:
            raise ValueError("Staged training requires a local-latent Tracker checkpoint")
        verify_inputs(source_meta, args.dataset, args.scene)
        expected_stage = args.stage if args.resume else "tracker"
        if (
            source_meta["stage"] != expected_stage
            or source_meta["config"]["task"] != args.task
            or source_meta["config"]["latent_dim"] != args.latent_dim
        ):
            raise ValueError("Checkpoint stage, task or latent dimension differs from this run")
        if args.resume and source_meta["config"]["reference_clock"] != args.reference_clock:
            raise ValueError("Resume requires the same reference clock")
        source_gait = checkpoint_gait(source_meta)
        if args.stage == "planner" and source_gait:
            raise ValueError("Planner training requires a gait-condition provider for this Tracker")
        if args.warm_start:
            if source_gait:
                raise ValueError("--warm-start migrates an absolute-jaw Tracker. Use --resume for contact gait.")
            provenance = {
                "path": str(args.warm_start.resolve()),
                "sha256": file_sha256(args.warm_start),
                "iteration": saved["iteration"],
                "transitions": saved["transitions"],
                "commit": source_meta["commit"],
            }
        else:
            contact_gait = source_gait
            provenance = source_meta.get("warm_start_source")
        commands = checkpoint_space(saved)
        envelope = source_meta["motor_center"], source_meta["motor_scale"]
    else:
        commands = CommandSpace.from_training(refs)
        envelope = motor_envelope(refs)

    device = torch.device(args.device)
    actor = StagedActor(deepcopy(commands), args.latent_dim, args.stage, contact_gait=contact_gait)
    critic_size = STAGED_CRITIC_SIZE + (GAIT_SIZE if contact_gait else 0)
    critic = MLP(critic_size, (256, 192, 128), 1).to(device)
    if args.warm_start:
        warm_start_tracker(actor.tracker, saved["tracker"])
    actor.to(device)
    actor_opt = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    iteration, transitions = 0, 0
    if args.resume:
        actor.load_state_dict(saved["actor"])
        critic.load_state_dict(saved["critic"])
        actor_opt.load_state_dict(saved["actor_opt"])
        critic_opt.load_state_dict(saved["critic_opt"])
        iteration, transitions = saved["iteration"], saved["transitions"]
    elif args.tracker_checkpoint:
        actor.tracker.load_state_dict(saved["tracker"])
    elif saved is None:
        standing_bias(actor, refs, envelope)

    collector, baseline = deepcopy(actor).cpu().eval(), deepcopy(critic).cpu().eval()
    exploration = saved["metadata"]["raw_action_std"] if args.warm_start else EXPLORATION
    std = torch.tensor(exploration if args.std is None else [args.std] * 23)
    device_std = std.to(device)
    metadata = {
        "schema": STAGED_SCHEMA,
        "stage": args.stage,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "config": {
            **{
                key: (str(value.resolve()) if isinstance(value, Path) else value)
                for key, value in vars(args).items()
            },
            "assist_hold": args.hold_assist_mode != "off",
        },
        "engine": {name: version(name) for name in ("mujoco", "unilab", "unisim-core", "torch")},
        "observation_sizes": {"tracker": 95, "planner": 117, "critic": critic_size},
        "latent_source": "tracker_local",
        "command_size": 16,
        "action_size": 23,
        "gait_condition_size": GAIT_SIZE if contact_gait else 0,
        "jaw_action": JAW_RESIDUAL if contact_gait else JAW_ABSOLUTE,
        "tracker_tuning": asdict(TRACKER_TUNING) if contact_gait else None,
        "warm_start_source": provenance,
        "collector_device": "cpu",
        "control_hz": 50,
        "assist_hold": args.hold_assist_mode != "off",
        "hold_assist_mode": args.hold_assist_mode,
        "raw_action_std": std.tolist(),
        "motor_center": envelope[0],
        "motor_scale": envelope[1],
        "split_seed": manifest["seed"],
        "split_sha256": file_sha256(args.dataset / "hierarchical_splits.json"),
        "scene_sha256": file_sha256(args.scene),
        "tracker_source_sha256": (
            file_sha256(args.tracker_checkpoint)
            if args.tracker_checkpoint
            else saved["metadata"].get("tracker_source_sha256")
            if saved
            else None
        ),
    }
    task = make_task(args, refs, scene, commands, envelope, contact_gait=contact_gait)
    val_task = None
    try:
        val_task = make_task(
            args, val_refs, val_scene, commands, envelope, validation=True, contact_gait=contact_gait
        )
        task.env.reset()
        args.output.mkdir(parents=True, exist_ok=False)
        latest, best = [args.output / f"{args.stage}_{kind}.pt" for kind in ("latest", "best")]
        run_start = perf_counter()
        evaluation_seconds = 0.0
        local_iteration = 0
        best_rank = None
        with (args.output / "metrics.jsonl").open("x") as log:
            while True:
                iteration += 1
                local_iteration += 1
                clock = perf_counter()
                cpu = process_time()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                block, bootstrap, metrics = collect(
                    task,
                    collector,
                    baseline,
                    args.steps,
                    std,
                    float(args.planner_drift),
                    float(args.command_drift),
                )
                rollout_time = perf_counter() - clock
                cpu_rollout = process_time() - cpu
                learn_start = perf_counter()
                losses = update(
                    actor,
                    critic,
                    actor_opt,
                    critic_opt,
                    {k: v.to(device) for k, v in block.items()},
                    bootstrap.to(device),
                    device_std,
                    args.command_loss_weight if args.stage == "planner" else 0.0,
                    args.gamma,
                    args.gae_lambda,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                learner_time = perf_counter() - learn_start
                collector.load_state_dict(actor.state_dict())
                baseline.load_state_dict(critic.state_dict())
                init = task.init_counts.tolist()
                transitions += metrics["transitions"]
                elapsed = perf_counter() - run_start - evaluation_seconds
                metrics.update(
                    losses,
                    iteration=iteration,
                    elapsed_seconds=elapsed,
                    total_transitions=transitions,
                    rollout_seconds=rollout_time,
                    learner_seconds=learner_time,
                    rollout_cpu_seconds=cpu_rollout,
                    steps_per_second=metrics["transitions"] / rollout_time,
                    end_to_end_steps_per_second=metrics["transitions"] / (perf_counter() - clock),
                    peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    peak_cuda_mb=torch.cuda.max_memory_allocated(device) / 2**20
                    if device.type == "cuda"
                    else 0.0,
                    init_counts=dict(zip(INIT_SOURCES, init)),
                    init_fractions={key: value / sum(init) for key, value in zip(INIT_SOURCES, init)},
                    pspi_size=len(task.pool) if task.pool is not None else 0,
                    pspi_phases=dict(zip(task.pool.phases, task.pool.sizes.tolist()))
                    if task.pool is not None
                    else {},
                )
                row = json.dumps(metrics, allow_nan=False)
                log.write(row + "\n")
                log.flush()
                print(row, flush=True)
                finished = local_iteration == args.iterations or (
                    args.hours is not None and elapsed >= 3600.0 * args.hours
                )
                validation = None
                if finished or local_iteration % args.validate_every == 0:
                    evaluation_start = perf_counter()
                    result, _ = evaluate_policy(val_task, collector)
                    validation = {"iteration": iteration, "rank": validation_rank(result), **result}
                    output = args.output / f"validation_{iteration:05d}.json"
                    output.write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")
                    if best_rank is None or tuple(validation["rank"]) > best_rank:
                        best_rank = tuple(validation["rank"])
                        checkpoint(
                            best,
                            actor,
                            critic,
                            metadata,
                            iteration,
                            transitions,
                            actor_opt,
                            critic_opt,
                            validation,
                        )
                    evaluation_seconds += perf_counter() - evaluation_start
                if finished or local_iteration % args.save_every == 0:
                    checkpoint(
                        latest,
                        actor,
                        critic,
                        metadata,
                        iteration,
                        transitions,
                        actor_opt,
                        critic_opt,
                        validation,
                    )
                if finished:
                    break
        (args.output / "completed.json").write_text(
            json.dumps(
                {
                    "iteration": iteration,
                    "transitions": transitions,
                    "elapsed_seconds": elapsed,
                    "validation_seconds": evaluation_seconds,
                    "checkpoint": latest.name,
                    "best": best.name,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        if val_task is not None:
            val_task.env.close()
        task.env.close()


def trace_frame(task, lane, command, action, info, *, label=None, gait=None, reward=None):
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
        "goal_mode": task.goal_mode()[lane],
        "assist_force": task.assist_force[lane],
        "reward_groups": info["reward_groups"][lane],
    }
    if label is not None:
        names["reference_command"] = task.commands.physical(label)[lane]
    if gait is not None:
        names["gait_condition"] = gait[lane]
        names["jaw_motor_target"] = env.ctrl[lane, env.actuators[-2]]
    if task.follow_hold:
        names["follow_assist_active"] = task.history["assist_active"][lane]
    if reward is not None:
        names["reward"] = reward[lane]
    return {name: value.numpy().copy() for name, value in names.items()}


@torch.no_grad()
def evaluate_policy(task, actor, *, max_steps=None, record=False, zero_latent=False):
    refs, env = task.refs, task.env
    metrics = Metrics(follow_hold=task.follow_hold)
    cases, records = {}, []
    env.reset()
    count = len(refs)
    active = torch.ones(count, dtype=torch.bool)
    initial = task.measure(env)
    initial_root = initial.root.clone()
    delta = initial.ball[:, :2] - initial.root[:, :2]
    bearing = wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - heading_yaw(initial.quat))
    distance = delta.norm(dim=-1)
    min_tcp = torch.full((count,), torch.inf)
    min_root = torch.full((count,), torch.inf)
    errors = torch.zeros(count, 2)
    peak_command = torch.zeros(count, 3)
    peak_motion = torch.zeros(count, 3)
    command_sum = torch.zeros(count, 3, 2)
    response_sum = torch.zeros_like(command_sum)
    command_steps = torch.zeros_like(command_sum)
    horizon = task.clock.deadline.max() if task.stage else task.clock.timeout.max()
    max_steps = int(horizon) if max_steps is None else max_steps
    for _ in range(max_steps):
        planner, tracker, _, label, _ = task.observations()
        gait = task.gait_condition()
        mean, _, used, latent = policy_output(
            actor, planner, tracker, label, gait=gait, zero_latent=zero_latent
        )
        target_root = task.target(task.clock.progress)["root"]
        action = mean.tanh()
        _, reward, terminated, timeout, info = task.step(action, used)
        metrics.record(task, terminated, timeout, info, latent, active)
        state = task.measure(env)
        tcp = state.local.norm(dim=-1)
        root_dist = (state.ball[:, :2] - state.root[:, :2]).norm(dim=-1)
        min_tcp = torch.minimum(min_tcp, torch.where(active, tcp, torch.inf))
        min_root = torch.minimum(min_root, torch.where(active, root_dist, torch.inf))
        errors += active[:, None] * torch.stack(
            (
                (state.root[:, :2] - target_root[:, :2]).norm(dim=-1),
                wrap_to_pi(heading_yaw(state.quat) - heading_yaw(target_root[:, 3:7])).abs(),
            ),
            dim=-1,
        )
        command = task.commands.physical(used)[:, :3]
        actual = state.motion[:, :3]
        peak_command = torch.maximum(peak_command, active[:, None] * command.abs())
        peak_motion = torch.maximum(peak_motion, active[:, None] * actual.abs())
        mask = torch.stack((command >= 0.05, command <= -0.05), dim=-1) & active[:, None, None]
        command_sum += command[..., None] * mask
        response_sum += actual[..., None] * mask
        command_steps += mask
        if record and active[0]:
            records.append(trace_frame(task, 0, used, action, info, label=label, gait=gait, reward=reward))
        for lane in (active & (terminated | timeout)).nonzero(as_tuple=True)[0].tolist():
            steps = int(env.episode_length_buf[lane])
            initial_gap = max(float(distance[lane]) - APPROACH_RADIUS, 0.01)
            gap = max(float(min_root[lane]) - APPROACH_RADIUS, 0.0)
            pairs = {}
            for j, channel in enumerate(("vx", "vy", "yaw_rate")):
                pairs[channel] = {}
                for k, direction in enumerate(("positive", "negative")):
                    n = int(command_steps[lane, j, k])
                    pairs[channel][direction] = {
                        "steps": n,
                        "command_mean": float(command_sum[lane, j, k] / n) if n else None,
                        "actual_mean": float(response_sum[lane, j, k] / n) if n else None,
                    }
            cases[refs[lane].episode] = {
                "elapsed_s": steps * DT,
                "bearing_deg": float(torch.rad2deg(bearing[lane])),
                "initial_ball_distance_m": float(distance[lane]),
                "min_tcp_ball_m": float(min_tcp[lane]),
                "min_root_ball_m": float(min_root[lane]),
                "root_displacement_m": float((state.root[lane, :2] - initial_root[lane, :2]).norm()),
                "approach_fraction": max(0.0, min(1.0, 1.0 - gap / initial_gap)),
                "approached": bool(min_tcp[lane] < 0.15),
                "root_xy_error_m": float(errors[lane, 0] / steps),
                "root_yaw_error_rad": float(errors[lane, 1] / steps),
                "peak_abs_command": peak_command[lane].tolist(),
                "peak_abs_motion": peak_motion[lane].tolist(),
                "command_response": pairs,
                "timeout": bool(timeout[lane]),
                **{
                    name: bool(info[name][lane]) for name in ("success", "fallen", "dropped", "event_timeout")
                },
                **{name: bool(field[lane]) for name, field in task.flag.items()},
            }
        active &= ~(terminated | timeout)
        if not active.any():
            break
    command_source = "reference" if task.stage == "tracker" else "planner"
    return {
        "command_source": command_source,
        "assist_hold": task.assist_hold,
        "hold_assist_mode": "follow" if task.follow_hold else "force" if task.assist_hold else "off",
        "zero_latent": zero_latent,
        "unfinished": [r.episode for r, live in zip(refs, active) if live],
        "metrics": metrics.report(),
        "episodes": cases,
    }, records


def evaluate(args):
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    meta, stage = saved["metadata"], saved["metadata"].get("stage")
    contact_gait = checkpoint_gait(meta)
    config = meta["config"]
    verify_inputs(meta, args.dataset, args.scene)
    refs, scene, _ = load_split(args.dataset, args.split)
    if args.episode:
        refs = [ref for ref in refs if ref.episode == args.episode]
        if not refs:
            raise ValueError("Episode does not belong to the requested split")
    commands = checkpoint_space(saved)
    if meta["schema"] == STAGED_SCHEMA:
        actor = StagedActor(commands, config["latent_dim"], stage, contact_gait=contact_gait)
    elif meta["schema"] == "m1_hierarchical":
        actor = HierarchicalActor(commands, config["latent_dim"])
    else:
        raise ValueError(f"Unknown checkpoint schema {meta['schema']}")
    actor.load_state_dict(saved["actor"])
    actor.eval()
    task = BallManipulation(
        refs,
        scene,
        args.scene,
        commands,
        (meta["motor_center"], meta["motor_scale"]),
        count=len(refs),
        seed=config["seed"],
        cpu_ids=args.cpu_ids,
        training=False,
        pickup=config["task"] == "pickup",
        adaptive=config.get("adaptive_reference", True),
        clock_mode=config.get("reference_clock", "events"),
        stage=stage,
        wait_seconds=config["wait_seconds"],
        assist_hold=args.hold_assist_mode == "force",
        follow_hold=args.hold_assist_mode == "follow",
        contact_gait=contact_gait,
    )
    try:
        result, records = evaluate_policy(
            task,
            actor,
            max_steps=args.max_steps,
            record=args.record is not None,
            zero_latent=args.zero_latent,
        )
        result.update(split=args.split, checkpoint=str(args.checkpoint), iteration=saved["iteration"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
        if args.record:
            with args.record.open("xb") as output:
                np.savez_compressed(
                    output,
                    dt=DT,
                    episode=refs[0].episode,
                    command_source=result["command_source"],
                    jaw_action=meta.get("jaw_action", JAW_ABSOLUTE),
                    **{key: np.stack([row[key] for row in records]) for key in records[0]},
                )
        print(json.dumps(result["metrics"], allow_nan=False))
    finally:
        task.env.close()


def add_hold_assist_options(parser):
    assist = parser.add_mutually_exclusive_group()
    assist.add_argument(
        "--assist-hold", dest="hold_assist_mode", action="store_const", const="force", default="off",
        help="Apply bounded force stabilization after real airborne grasp",
    )
    assist.add_argument(
        "--assist-hold-follow", dest="hold_assist_mode", action="store_const", const="follow",
        help="After real airborne grasp, constrain the ball to follow the TCP until the jaws open",
    )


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
        add_hold_assist_options(mode)
    learn.add_argument("--stage", choices=("tracker", "planner"), default="tracker")
    learn.add_argument("--task", choices=("pickup", "place"), default="pickup")
    learn.add_argument("--envs", type=int, default=1024)
    learn.add_argument("--steps", type=int, default=64)
    budget = learn.add_mutually_exclusive_group(required=True)
    budget.add_argument("--iterations", type=int)
    budget.add_argument(
        "--hours", type=float, help="Train for this wall-clock budget, finishing the final update"
    )
    learn.add_argument("--save-every", type=int, default=25)
    learn.add_argument("--validate-every", type=int, default=125)
    continuation = learn.add_mutually_exclusive_group()
    continuation.add_argument(
        "--resume", type=Path, help="Continue same-stage optimization from a checkpoint"
    )
    continuation.add_argument(
        "--warm-start", type=Path, help="Migrate a legacy staged Tracker to gait inputs and residual jaw"
    )
    continuation.add_argument(
        "--tracker-checkpoint", type=Path, help="Load the fixed Stage 1 tracker for Planner training"
    )
    learn.add_argument("--device", default="cuda:0")
    learn.add_argument("--seed", type=int, default=42)
    learn.add_argument("--latent-dim", type=int, choices=(0, 8), default=8)
    learn.add_argument("--reference-clock", choices=("events", "continuous", "fixed"), default="events")
    learn.add_argument("--pspi", action=argparse.BooleanOptionalAction, default=True)
    learn.add_argument("--planner-drift", action="store_true")
    learn.add_argument("--command-drift", action="store_true")
    learn.add_argument("--gamma", type=float, default=0.99)
    learn.add_argument("--gae-lambda", type=float, default=0.95)
    learn.add_argument("--command-loss-weight", type=float, default=0.5)
    learn.add_argument("--wait-seconds", type=float, default=2.0)
    learn.add_argument(
        "--std", type=float, help="Scalar raw-action exploration override (default: joint groups)"
    )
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
            args.validate_every,
            args.wait_seconds,
            0.085 if args.std is None else args.std,
        )
        nonnegative = (args.command_loss_weight,)
        if any(not isfinite(value) or value <= 0 for value in positive) or any(
            not isfinite(value) or value < 0 for value in nonnegative
        ):
            parser.error("Training counts, exploration scale and wait must be finite and positive")
        if not 0.0 < args.gamma <= 1.0 or not 0.0 <= args.gae_lambda <= 1.0:
            parser.error("gamma and GAE lambda must be valid discounts")
        if args.stage == "planner" and not (args.tracker_checkpoint or args.resume):
            parser.error("Planner training requires --tracker-checkpoint or --resume")
        if args.stage == "tracker" and (args.tracker_checkpoint or args.planner_drift or args.command_drift):
            parser.error("Tracker training uses its unperturbed reference command")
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
