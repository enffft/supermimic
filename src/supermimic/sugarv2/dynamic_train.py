"""Bounded SuperMimic training and physical playback for the M1 ball collection Teacher."""

import argparse
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import os
import signal
from time import perf_counter, process_time, sleep

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse
from supermimic.sugarv2.ball_teacher import ACTIONS, BALL, FUTURE, GOAL_FRAME_SIZE, GOAL_SIZE, Q, TCP, fit_model, motor_envelope
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.dynamic_reference import (
    COMMAND, CONTEXT_SIZE, DYNAMIC_SIZE, LATENT_SIZE, MAX_BALLS, OBS_SIZE, PLACE, REF_TCP, RELEASED, TASK,
    CommandTeacher, MotionBank, Reference, SingleBallWorldModel,
)
from supermimic.sugarv2.dynamic_unilab import BallCollectionLane
from supermimic.sugarv2.interaction_reference import DT
from supermimic.sugarv2.interaction_train import CPU_IDS, save_checkpoint
from supermimic.world_model.dynamics import MLP

SCHEMA = "m1_dynamic_command_latent_v2"
LEGACY = "m1_dynamic_command_latent_v1"
EPISODE_FIELDS = ("steps", "episodes", "falls", "targets", "grasps", "hold_2s", "placements",
                  "retained_placements", "required_balls", "successes", "switches")
TRACKING_FIELDS = ("vx_mae", "vy_mae", "wz_mae", "root_position_m", "root_rotation_rad",
                   "leg_rad", "arm_rad", "tcp_m", "jaw_m")



def from_index(path):
    return [path / key for key in json.loads((path / "index.json").read_text())]


def tracking_error(state, ref, positions):
    velocity = quat_apply_inverse(heading_quat(state[:, 3:7]), state[:, 7:10])
    command = torch.column_stack((velocity[:, :2], state[:, 12]))
    error = (state[:, Q] - ref[:, Q]).abs()
    orientation = (state[:, 3:7] * ref[:, 3:7]).sum(-1).abs().clamp_max(1.)
    return torch.cat((
        (command - ref[:, COMMAND]).abs(),
        (state[:, :3] - ref[:, :3]).norm(dim=-1, keepdim=True),
        2. * orientation.acos()[:, None],
        error[:, positions[:12]].mean(-1, keepdim=True), error[:, 16:22].mean(-1, keepdim=True),
        (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1, keepdim=True),
        error[:, -2:].mean(-1, keepdim=True),
    ), dim=-1)


def summarize_episodes(metrics):
    summary = {}
    for count, values in enumerate(metrics.tolist(), 1):
        row = dict(zip(EPISODE_FIELDS, values, strict=True))
        for key, numerator, denominator in (
            ("fall_rate", "falls", "episodes"), ("grasp_rate", "grasps", "targets"),
            ("hold_2s_rate", "hold_2s", "targets"), ("placement_rate", "placements", "targets"),
            ("mean_completed_balls", "retained_placements", "episodes"),
            ("completion_ratio", "retained_placements", "required_balls"),
            ("full_success_rate", "successes", "episodes"),
        ):
            row[key] = row[numerator] / row[denominator] if row[denominator] else None
        summary[str(count)] = row
    return summary


@torch.no_grad()
def collect(lane, actor, critic, steps, std):
    start = perf_counter()
    block = {key: [] for key in ("state", "next", "clip", "frame", "gate", "last", "action", "done", "value", "reward",
                                "ball_id", "mode", "target_switch", "model_valid")}
    timing = {key: 0. for key in ("gather_s", "forward_s", "physics_s", "critic_forward_s")}
    resets, samples = [], []
    metrics = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
    tracking = torch.zeros(len(TRACKING_FIELDS) + 4, dtype=torch.float64)
    bank = lane.bank
    state = lane.state()
    for _ in range(steps):
        clip, frame, gate, last = lane.reference.clone(), lane.frame, lane.gate, lane.last.clone()
        ball = bank.target(clip, gate)
        tick = perf_counter()
        condition = bank.condition(state, last, clip, frame, gate)
        timing["gather_s"] += perf_counter() - tick
        tick = perf_counter()
        mean = actor(*condition)
        timing["forward_s"] += perf_counter() - tick
        action = (mean + std * torch.randn_like(mean)).tanh()
        tick = perf_counter()
        value = critic(torch.cat(condition, dim=-1)).squeeze(-1)
        timing["critic_forward_s"] += perf_counter() - tick
        tick = perf_counter()
        following, reward_frame, done, switch, events, long_hold = lane.step(action)
        timing["physics_s"] += perf_counter() - tick
        fall, grasp, _, placed, success = events
        reward = bank.dense_reward(following, clip, reward_frame, gate, action, last, events)
        for key, value_at_step in zip(block, (
            state, following, clip, frame, gate, last, action, done, value, reward, ball, gate[:, PLACE], switch, ~switch,
        ), strict=True):
            block[key].append(value_at_step)
        ids = done.nonzero(as_tuple=True)[0]
        category = bank.ball_count[clip] - 1
        retained = torch.zeros_like(category)
        if ids.numel():
            basket = bank.inside_basket(lane.qpos[ids][:, lane.ball_q], lane.qvel[ids][:, lane.ball_v])
            retained[ids] = (lane.completed_balls[ids] & basket & lane.basket_support[ids]).sum(-1)
        metrics.index_add_(0, category, torch.stack((
            torch.ones_like(done), done, fall, switch, grasp, long_hold, placed,
            retained, done * (category + 1), success, switch,
        ), dim=1).long())
        tracking[:-4] += tracking_error(state, bank.at(clip, frame), bank.positions).sum(0)
        tracking[-4] += ((following[:, BALL] - following[:, TCP]).norm(dim=-1) * grasp).sum()
        tracking[-3] += grasp.sum()
        release = (lane.gate[:, RELEASED] > 0) & (gate[:, RELEASED] == 0)
        release_error = (following[:, BALL] - bank.release_points[clip, gate[:, TASK]]).norm(dim=-1)
        tracking[-2] += (release_error * release).sum()
        tracking[-1] += release.sum()
        if ids.numel():
            tick = perf_counter()
            lane.reset(ids)
            resets.append(perf_counter() - tick)
            samples.append(lane.reference[ids])
        state = lane.state() if ids.numel() or switch.any() else following
        if ids.numel():
            metrics[:, EPISODE_FIELDS.index("targets")] += (bank.ball_count[lane.reference[ids]] - 1).bincount(minlength=MAX_BALLS)
    condition = bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
    bootstrap = critic(torch.cat(condition, dim=-1)).squeeze(-1)
    timing["collect_s"] = perf_counter() - start
    return {key: torch.stack(values) for key, values in block.items()}, bootstrap, metrics, tracking, timing, resets, samples


def update_critic(bank, critic, optimizer, block, bootstrap):
    target = (advantages(block["reward"], block["value"], block["done"], bootstrap) + block["value"]).flatten()
    data = {key: block[key].flatten(0, 1) for key in ("state", "last", "clip", "frame", "gate")}
    loss = target.new_zeros(())
    batches = torch.randperm(len(target), device=bank.device).split(2048)
    for index in batches:
        features = bank.condition(*(data[key][index] for key in data))
        prediction = critic(torch.cat(features, dim=-1)).squeeze(-1)
        error = F.mse_loss(prediction, target[index])
        optimizer.zero_grad(set_to_none=True)
        (.04 * error).backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        loss += error.detach() / len(batches)
    return float(loss)


def imagine(bank, actor, critic, model, optimizer, block, batch_size, horizon):
    time = torch.randint(len(block["state"]), (batch_size,), device=bank.device)
    env = torch.randint(bank.count, (batch_size,), device=bank.device)
    state, last, clip, frame, gate = (block[key][time, env] for key in ("state", "last", "clip", "frame", "gate"))
    survival = torch.ones_like(time, dtype=torch.bool)
    returns = state.new_zeros(batch_size)
    model.requires_grad_(False)
    critic.requires_grad_(False)
    try:
        for step in range(horizon):
            action = actor(*bank.condition(state, last, clip, frame, gate)).tanh()
            state = model(bank, state, action)
            frame, gate, done, switch, events = bank.interaction(state, action, clip, frame, gate)
            reward = bank.dense_reward(state, clip, frame, gate, action, last, events)
            returns = returns + (.99**step) * survival * reward
            survival = survival & ~(done | switch)
            last = action
        features = bank.condition(state, last, clip, frame, gate)
        returns = returns + (.99**horizon) * survival * critic(torch.cat(features, dim=-1)).squeeze(-1).clamp(-30., 30.)
        optimizer.zero_grad(set_to_none=True)
        (-returns.mean() / horizon).backward()
        grad = nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        metrics = dict(actor_grad=float(grad), encoder_grad=float(actor.encoder.net[0].weight.grad.norm()),
                       command_grad=float(actor.actor.net[0].weight.grad[:, OBS_SIZE + 4:CONTEXT_SIZE].norm()),
                       gripper_grad=float(actor.actor.net[-1].weight.grad[-1].norm()),
                       imagined_return=float(returns.detach().mean()),
                       actor_loss=float(-returns.detach().mean() / horizon))
        optimizer.step()
    finally:
        model.requires_grad_(True)
        critic.requires_grad_(True)
    return metrics


def process_resources():
    # Linux RSS captures native physics allocations that the Torch counters omit.
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    return {key: int(status[field].split()[0]) / 1024 for key, field in (("rss_mib", "VmRSS"), ("peak_rss_mib", "VmHWM"))}


def checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") not in (SCHEMA, LEGACY):
        raise ValueError("Expected a command–latent Teacher checkpoint")
    return saved


def train(args):
    from concurrent.futures.process import BrokenProcessPool
    from tools.ball_collection.batch_generate import atomic_json
    from tools.ball_collection.dynamic_bank import DEFAULT_CONFIG, MULTIBALL_CONFIG, WorkerPool, count_probabilities, read_config

    device = torch.device(args.device)
    torch.set_num_threads(args.torch_threads)
    saved = checkpoint(args.resume) if args.resume else None
    metadata = saved["metadata"] if saved else None
    paths = [Path(path) for path in metadata["references"]] if saved else []
    paths.extend(path for source in args.bank for path in from_index(source))
    journal = args.resume.parent / "online" if saved else None
    if journal is not None and journal.is_dir():
        # Retain the checkpoint's handle order. Include qualified shutdown artifacts when capacity allows.
        known = set(path.resolve() for path in paths)
        drained = sorted(path.parent for path in journal.glob("*/record.json") if path.parent.resolve() not in known)
        paths.extend(drained[:max(0, args.bank_capacity - len(known))])
    refs = [Reference.load(path) for path in dict.fromkeys(path.resolve() for path in paths)]
    if not refs:
        raise ValueError("At least one audited reference is required")
    center, scale = ((metadata["center"], metadata["scale"]) if saved else
                     motor_envelope(refs))
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    online_seed = args.online_seed
    base_count = metadata["initial_bank"] if saved else len(refs)
    if saved:
        online_seed = max(online_seed, metadata["next_seed"])
    if args.config is None:
        previous_config = metadata.get("configuration", {}).get("config") if saved else None
        args.config = (Path(previous_config) if previous_config else
                       MULTIBALL_CONFIG if any(len(ref.order) > 1 for ref in refs) else DEFAULT_CONFIG)
    probabilities = count_probabilities(read_config(args.config)).tolist()
    cpu_bank = MotionBank(refs, center, scale, "cpu", probabilities)
    bank = cpu_bank if device.type == "cpu" else MotionBank(refs, center, scale, device, probabilities)
    if not args.allow_missing_counts and any(weight > 0 and not len(group)
                                             for weight, group in zip(probabilities, cpu_bank.classes, strict=True)):
        raise ValueError("An enabled ball-count stratum has no audited references")
    if len(cpu_bank.records) > args.bank_capacity:
        raise ValueError("Initial bank exceeds --bank-capacity")
    bank.count = args.envs
    del refs
    actor = CommandTeacher().to(device)
    model = SingleBallWorldModel().to(device)
    critic = MLP(CONTEXT_SIZE + GOAL_SIZE, (256, 192, 128), 1).to(device)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    model_opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    networks = dict(teacher=actor, model=model, critic=critic, actor_opt=actor_opt, model_opt=model_opt, critic_opt=critic_opt)
    iteration = prior_steps = prior_attempts = 0
    if saved:
        for key, obj in networks.items():
            obj.load_state_dict(saved[key])
        iteration = saved["iteration"]
        prior_steps = saved.get("steps", 0)
        prior_attempts = metadata.get("online_attempted", 0)
        logged = args.resume.parent / "online" / "attempts.jsonl"
        if logged.is_file():
            seeds = [json.loads(line)["seed"] for line in logged.read_text().splitlines()]
            if seeds:
                online_seed = max(online_seed, max(seeds) + 1)
        torch.set_rng_state(saved["torch_rng"])
        rng.set_state(saved["reset_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    actors = (deepcopy(actor).cpu().eval(), deepcopy(critic).cpu().eval())
    scene = args.scene or Path(metadata["source_scene"])
    lane = BallCollectionLane(cpu_bank, scene, args.output / "scene.xml", args.envs, args.cpu_ids, center, scale, rng)
    pool = None
    replay = deque(maxlen=3)
    timings, reset_times = [], []
    counts = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
    tracking_totals = torch.zeros(len(TRACKING_FIELDS) + 4, dtype=torch.float64)
    sampled, new_samples, reset_count = set(), 0, 0
    new_by_count = torch.zeros(MAX_BALLS, dtype=torch.long)
    reset_by_count = torch.zeros_like(new_by_count)
    attempts, accepted, added = 0, 0, 0
    generator_cpu = 0.
    generator_rss = {}
    generator_live_rss = {}
    minimum_available_mib = float("inf")
    online_ids = []
    initial = len(cpu_bank.records)
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    old_signals = {name: signal.signal(name, request_stop) for name in (signal.SIGINT, signal.SIGTERM)}

    def save(iterations):
        metadata = dict(center=center, scale=scale, references=[str(path) for path in cpu_bank.paths],
                        reference_ids=list(cpu_bank.ids), initial_bank=base_count, next_seed=online_seed,
                        source_scene=str(scene.resolve()), online_attempted=prior_attempts + attempts,
                        configuration={key: str(value) if isinstance(value, Path) else value
                                       for key, value in vars(args).items() if key != "bank"},
                        probabilities=probabilities)
        latest = args.output / "teacher.pt"
        save_checkpoint(latest, schema=SCHEMA, metadata=metadata,
                        iteration=iteration + iterations, steps=prior_steps + iterations * args.steps * args.envs,
                        torch_rng=torch.get_rng_state(), reset_rng=rng.get_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        **{key: obj.state_dict() for key, obj in networks.items()})
        if iterations and iterations % args.checkpoint_every == 0:
            archive = args.output / f"teacher_{iteration + iterations:06d}.pt"
            if not archive.exists():
                os.link(latest, archive)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    contract = dict(observation=OBS_SIZE, goal=4, command=3, offsets=FUTURE, reference_frames=len(FUTURE),
                    frame_features=GOAL_FRAME_SIZE, horizon_seconds=DT * max(FUTURE), encoder_input=GOAL_SIZE,
                    latent=LATENT_SIZE, action=ACTIONS, model_state=DYNAMIC_SIZE)
    try:
        diagnostics = lane.verify_reset()
        handoff = lane.verify_handoff()
        print(json.dumps(dict(contract=contract, reset_check=diagnostics, handoff_check=handoff)), flush=True)
        lane.reset(lane.rows)
        counts[:, EPISODE_FIELDS.index("targets")] = (cpu_bank.ball_count[lane.reference] - 1).bincount(minlength=MAX_BALLS)
        if args.online_workers:
            pool = WorkerPool(args.output / "online", args.config, args.online_workers, online_seed,
                              attempts=args.online_attempts or None, cpu_ids=args.worker_cpus, budget=args.attempt_timeout)
            atomic_json(pool.directory / "index.json", online_ids)
        start = perf_counter()
        start_cpu = process_time()
        budget_s = args.minutes * 60. if args.minutes is not None else None
        last_report_s = -10.
        while not stopping:
            index = len(timings)
            if args.iterations is not None and index >= args.iterations:
                break
            tick = perf_counter()
            if budget_s is not None and tick - start >= budget_s:
                break
            if pool is not None and pool.active:
                try:
                    incoming = []
                    for row in pool.poll():
                        attempts += 1
                        accepted += row["accepted"]
                        generator_cpu += row["cpu_s"]
                        generator_rss[row["worker_pid"]] = row["worker_peak_rss_kib"] / 1024
                        generator_live_rss[row["worker_pid"]] = row.get("worker_rss_kib", 0) / 1024
                        if row["accepted"]:
                            online_ids.append(row["id"])
                            if len(cpu_bank.records) + len(incoming) < args.bank_capacity:
                                incoming.append(Reference.load(pool.directory / row["id"]))
                    if online_ids:
                        atomic_json(pool.directory / "index.json", online_ids)
                    if incoming:
                        added += cpu_bank.add(incoming)
                        if bank is not cpu_bank:
                            bank.add(incoming)
                    if len(cpu_bank.records) >= args.bank_capacity:
                        pool.stop_submitting()
                    online_seed = pool.next_seed
                except (BrokenProcessPool, OSError, ValueError) as exc:
                    print(f"Online generation unavailable: {exc}", flush=True)
                    pool.stop_submitting()
            update_bank_s = perf_counter() - tick
            for dest, source in zip(actors, (actor, critic), strict=True):
                dest.load_state_dict(source.state_dict())
            block, bootstrap, metrics, tracking, row, resets, samples = collect(lane, *actors, args.steps, args.std)
            counts += metrics
            tracking_totals += tracking
            reset_times.extend(resets)
            if samples:
                ids = torch.cat(samples)
                reset_count += len(ids)
                reset_by_count += (cpu_bank.ball_count[ids] - 1).bincount(minlength=MAX_BALLS)
                new_ids = ids[ids >= initial]
                new_by_count += (cpu_bank.ball_count[new_ids] - 1).bincount(minlength=MAX_BALLS)
                new_samples += len(new_ids)
                sampled.update(new_ids.tolist())
            block = {key: value.to(device) for key, value in block.items()}
            bootstrap = bootstrap.to(device)
            replay.append(block)
            model_start = perf_counter()
            model_loss, model_error = fit_model(bank, model, model_opt, replay[index % len(replay)], args.batch_size)
            row["model_s"] = perf_counter() - model_start
            row["critic_loss"] = update_critic(bank, critic, critic_opt, block, bootstrap)
            row.update(imagine(bank, actor, critic, model, actor_opt, block, args.batch_size, args.horizon))
            memory = Path("/proc/meminfo").read_text()
            available = next(int(line.split()[1]) / 1024 for line in memory.splitlines() if line.startswith("MemAvailable:"))
            minimum_available_mib = min(minimum_available_mib, available)
            row.update(available_mib=available, model_loss=model_loss, model_error=model_error, reward=float(block["reward"].mean()),
                       update_bank_s=update_bank_s, bank=len(cpu_bank.records), iteration=iteration + index + 1,
                       resets=reset_count, new_samples=new_samples, **process_resources())
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            timings.append(row)
            elapsed = perf_counter() - start
            steps = len(timings) * args.steps * args.envs
            remaining = max(0., budget_s - elapsed) if budget_s is not None else None
            row.update(ball_counts=summarize_episodes(counts), bank_frames=cpu_bank.used,
                       cpu_bank_bytes=cpu_bank.frames.nbytes, gpu_bank_bytes=bank.frames.nbytes if device.type == "cuda" else 0,
                       elapsed_s=elapsed, remaining_s=remaining, cumulative_steps=prior_steps + steps)
            with (args.output / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if elapsed - last_report_s >= 10.:
                remaining_text = f" | {remaining / 60.:.2f} min remaining" if remaining is not None else ""
                print(f"Training {elapsed / 60.:.2f} min{remaining_text} | {steps:,} env steps | "
                      f"reward {row['reward']:.3f} | bank {row['bank']}", flush=True)
                last_report_s = elapsed
            if len(timings) % args.checkpoint_every == 0:
                save(len(timings))
        elapsed = perf_counter() - start
        stop_reason = "signal" if stopping else "time_budget" if budget_s is not None else "iteration_budget"
        save(len(timings))
        total = len(timings) * args.steps * args.envs
        print(f"Training ended after {elapsed / 60.:.2f} min | {total:,} env steps | "
              f"checkpoint {args.output / 'teacher.pt'}", flush=True)
        if not timings:
            return
        iterations = len(timings)
        sum_per_run = {key: sum(row[key] for row in timings) for key in (
            "collect_s", "physics_s", "gather_s", "forward_s", "model_s", "update_bank_s",
        )}
        frames = iterations * args.steps
        unique_by_count = (cpu_bank.ball_count[sorted(sampled)] - 1).bincount(minlength=MAX_BALLS)
        summary = dict(contract=contract, reset_check=diagnostics, handoff_check=handoff,
                       iterations=iterations, steps=total, cumulative_steps=prior_steps + total,
                       elapsed_s=elapsed, budget_minutes=args.minutes, stop_reason=stop_reason, envs=args.envs,
                       physics_steps_s=total / sum_per_run["physics_s"], collection_steps_s=total / sum_per_run["collect_s"],
                       train_steps_s=total / elapsed, gather_ms=1000 * sum_per_run["gather_s"] / frames,
                       teacher_forward_ms=1000 * sum_per_run["forward_s"] / frames,
                       model_update_ms=1000 * sum_per_run["model_s"] / iterations,
                       reset_mean_ms=1000 * float(np.mean(reset_times)) if reset_times else 0.,
                       reset_p95_ms=1000 * float(np.percentile(reset_times, 95)) if reset_times else 0.,
                       cpu_cores=(process_time() - start_cpu) / elapsed, generation_cpu_cores=generator_cpu / elapsed,
                       peak_worker_rss_mib=sum(generator_rss.values()), worker_rss_mib=sum(generator_live_rss.values()),
                       **process_resources(), min_host_available_mib=minimum_available_mib,
                       gpu_peak_mib=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.,
                       bank=len(cpu_bank.records), bank_frame_bytes=cpu_bank.used * cpu_bank.frames.shape[1] * 4,
                       reset_count=reset_count, resets_s=reset_count / elapsed,
                       ref_reuse_mean=reset_count / len(cpu_bank.records),
                       online_attempted=attempts, online_qualified=accepted, online_qualified_s=accepted / elapsed,
                       online_added=added, unique_new_sampled=len(sampled), new_sampled=new_samples,
                       new_sampling_ratio=new_samples / max(1, reset_count),
                       reset_samples_by_count=reset_by_count.tolist(), new_samples_by_count=new_by_count.tolist(),
                       new_unique_by_count=unique_by_count.tolist(),
                       ball_counts=summarize_episodes(counts), bank_frames=cpu_bank.used,
                       cpu_bank_bytes=cpu_bank.frames.nbytes, gpu_bank_bytes=bank.frames.nbytes if device.type == "cuda" else 0,
                       tracking=dict(zip(TRACKING_FIELDS, (tracking_totals[:-4] / total).tolist(), strict=True)),
                       grasp_error_m=float(tracking_totals[-4] / tracking_totals[-3]) if tracking_totals[-3] else None,
                       release_error_m=float(tracking_totals[-2] / tracking_totals[-1]) if tracking_totals[-1] else None)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        lane.close()
        if pool is not None:
            for row in pool.close():
                if row["accepted"] and row["id"] not in online_ids:
                    online_ids.append(row["id"])
            atomic_json(pool.directory / "index.json", online_ids)
        for name, handler in old_signals.items():
            signal.signal(name, handler)


def evaluation_references(saved, sources):
    from tools.ball_collection.batch_generate import scene_fingerprint

    refs = [Reference.load(path) for source in sources for path in from_index(source)]
    if not refs:
        raise ValueError("Evaluation requires at least one reference")
    training = [json.loads((Path(path) / "record.json").read_text())
                for path in saved["metadata"]["references"]]
    training_seeds = {row["seed"] for row in training}
    training_layouts = {scene_fingerprint(row["scene"]) for row in training}
    for ref in refs:
        if ref.record["seed"] in training_seeds or scene_fingerprint(ref.record["scene"]) in training_layouts:
            raise ValueError(f"Evaluation overlaps training: {ref.path}")
    return refs


@torch.no_grad()
def run_policy(args):
    saved = checkpoint(args.checkpoint)
    meta = saved["metadata"]
    is_eval = args.command == "evaluate"
    if is_eval:
        refs = evaluation_references(saved, args.bank)
    else:
        paths = [Path(path) for path in meta["references"]] if args.bank is None else from_index(args.bank)
        if args.reference is not None:
            paths = [path for path in paths if path.name == args.reference]
        if args.ball_count is not None:
            paths = [path for path in paths if len(json.loads((path / "record.json").read_text())["scene"]["balls"])
                     == args.ball_count]
        if not paths:
            raise ValueError("No matching reference")
        refs = [Reference.load(paths[0])]
    center, scale = meta["center"], meta["scale"]
    bank = MotionBank(refs, center, scale, "cpu")
    model = CommandTeacher().eval()
    model.load_state_dict(saved["teacher"])
    torch.set_num_threads(1)
    lane = BallCollectionLane(bank, Path(meta["source_scene"]), args.output.with_suffix(".xml"), len(refs),
                              [min(os.sched_getaffinity(0))], center, scale, torch.Generator().manual_seed(0),
                              evaluation=True)
    try:
        lane.reset(lane.rows, reference=lane.rows, frame=torch.full_like(lane.rows, getattr(args, "frame", 0)))
        display = mujoco.MjData(lane.model)
        if getattr(args, "viewer", False):
            from mujoco import viewer
            window = viewer.launch_passive(lane.model, display)
        else:
            window = nullcontext()
        alive = torch.ones(len(refs), dtype=torch.bool)
        stats = torch.zeros(len(refs), len(EPISODE_FIELDS), dtype=torch.long)
        stats[:, EPISODE_FIELDS.index("targets")] = 1
        states, actions, modes, frames, balls, qpos = [], [], [], [], [], []
        steps = args.steps or int(bank.length.max()) + 2 * 50 * MAX_BALLS
        with window as view:
            if view is not None:
                with view.lock():
                    view.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    view.cam.trackbodyid = lane.model.body("robot/BASE_LINK").id
                    view.cam.distance = 3.
            for _ in range(steps):
                if view is not None and not view.is_running():
                    break
                state = lane.state()
                inputs = bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
                action = model(*inputs).tanh()
                if not is_eval:
                    states.append(state[0].numpy())
                    actions.append(action[0].numpy())
                    modes.append(int(lane.gate[0, PLACE]))
                    frames.append(int(lane.frame[0]))
                    balls.append(int(bank.target(lane.reference, lane.gate)[0]))
                    qpos.append(lane.qpos[0].numpy().copy())
                _, _, done, switch, events, long_hold = lane.step(action)
                done &= alive
                fall, grasp, _, placed, success = events
                basket = bank.inside_basket(lane.qpos[:, lane.ball_q], lane.qvel[:, lane.ball_v])
                retained = (lane.completed_balls & basket & lane.basket_support).sum(-1)
                stats += torch.stack((
                    alive, done, fall, switch, grasp, long_hold, placed,
                    done * retained, done * bank.ball_count, success, switch,
                ), dim=-1) * alive[:, None]
                alive &= ~done
                if view is not None:
                    with view.lock():
                        display.qpos[:] = lane.qpos[0].numpy()
                        display.qvel[:] = lane.qvel[0].numpy()
                        mujoco.mj_forward(lane.model, display)
                    view.sync()
                    sleep(DT)
                if not alive.any():
                    break
        rows = [dict(reference=ref.record["id"], seed=ref.record["seed"], ball_count=len(ref.order),
                     **dict(zip(EPISODE_FIELDS, result, strict=True)))
                for ref, result in zip(refs, stats.tolist(), strict=True)]
        if is_eval:
            counts = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
            counts.index_add_(0, bank.ball_count - 1, stats)
            output = dict(iteration=saved["iteration"], ball_counts=summarize_episodes(counts), episodes=rows)
            args.output.write_text(json.dumps(output, indent=2) + "\n")
        else:
            np.savez(args.output, state=states, action=actions, mode=modes, frame=frames, ball_id=balls, qpos=qpos)
            output = rows[0]
        print(json.dumps(output), flush=True)
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    learning = sub.add_parser("train")
    learning.add_argument("--bank", type=Path, action="append", default=[])
    learning.add_argument("--scene", type=Path)
    learning.add_argument("--output", type=Path, required=True)
    learning.add_argument("--resume", type=Path)
    learning.add_argument("--config", type=Path)
    learning.add_argument("--allow-missing-counts", action="store_true")
    learning.add_argument("--bank-capacity", type=int, default=500)
    learning.add_argument("--checkpoint-every", type=int, default=25)
    learning.add_argument("--attempt-timeout", type=float, default=120.)
    learning.add_argument("--online-workers", type=int, default=0)
    learning.add_argument("--online-attempts", type=int, default=64, help="Zero generates for the full run")
    learning.add_argument("--online-seed", type=int, default=100000)
    learning.add_argument("--worker-cpus", type=int, nargs="+")
    learning.add_argument("--seed", type=int, default=42)
    learning.add_argument("--envs", type=int, default=128)
    budget = learning.add_mutually_exclusive_group(required=True)
    budget.add_argument("--minutes", type=float, help="Wall-clock training minutes for this invocation, including on resume")
    budget.add_argument("--iterations", type=int, help="Rollout and update cycles for reproducible benchmarks")
    learning.add_argument("--steps", type=int, default=32)
    learning.add_argument("--batch-size", type=int, default=256)
    learning.add_argument("--horizon", type=int, default=5)
    learning.add_argument("--std", type=float, default=.12)
    learning.add_argument("--device", default="cuda:0")
    learning.add_argument("--torch-threads", type=int, default=1)
    learning.add_argument("--cpu-ids", type=int, nargs="+", default=CPU_IDS)
    play = sub.add_parser("replay")
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--reference")
    play.add_argument("--bank", type=Path)
    play.add_argument("--ball-count", type=int, choices=range(1, MAX_BALLS + 1))
    play.add_argument("--frame", type=int, default=0)
    play.add_argument("--steps", type=int)
    play.add_argument("--output", type=Path, required=True)
    play.add_argument("--viewer", action="store_true")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--bank", type=Path, action="append", required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.command in ("replay", "evaluate"):
        suffix = ".npz" if args.command == "replay" else ".json"
        if (args.steps is not None and args.steps < 1) or args.output.suffix != suffix:
            parser.error(f"Expected positive --steps (if specified) and an {suffix} output")
        run_policy(args)
    else:
        if args.resume is None and (not args.bank or args.scene is None):
            parser.error("Fresh training requires --bank and --scene")
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}. Use a new --output directory for this run.")
        if args.minutes is not None and (not np.isfinite(args.minutes * 60.) or args.minutes <= 0.):
            parser.error("--minutes must be positive and finite")
        if args.iterations is not None and args.iterations < 1:
            parser.error("--iterations must be positive")
        if min(args.envs, args.batch_size, args.horizon, args.torch_threads, args.checkpoint_every, args.bank_capacity, args.attempt_timeout) < 1 or args.steps < 5:
            parser.error("Expected positive training sizes and at least five collection steps")
        if min(args.online_workers, args.online_attempts, args.online_seed, args.seed, args.std) < 0:
            parser.error("Expected non-negative worker counts, seeds and action noise")
        train(args)


if __name__ == "__main__":
    main()
