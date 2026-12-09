"""Bounded SuperMimic training and physical playback for the M1 single-ball Teacher."""

import argparse
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import os
from time import perf_counter, process_time, sleep

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.sugarv2.ball_teacher import ACTIONS, FUTURE, GOAL_FRAME_SIZE, GOAL_SIZE, fit_model, motor_envelope
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.dynamic_reference import (
    CONTEXT_SIZE, DYNAMIC_SIZE, LATENT_SIZE, OBS_SIZE,
    CommandTeacher, MotionBank, Reference, SingleBallWorldModel,
)
from supermimic.sugarv2.dynamic_unilab import SingleBallLane
from supermimic.sugarv2.interaction_reference import DT
from supermimic.sugarv2.interaction_train import CPU_IDS, save_checkpoint
from supermimic.world_model.dynamics import MLP

SCHEMA = "m1_dynamic_command_latent_v1"


def from_index(path):
    return [path / key for key in json.loads((path / "index.json").read_text())]


@torch.no_grad()
def collect(lane, actor, critic, steps, std):
    start = perf_counter()
    block = {key: [] for key in ("state", "next", "clip", "frame", "gate", "last", "action", "done", "value", "reward")}
    timing = {key: 0. for key in ("gather_s", "forward_s", "physics_s", "critic_forward_s")}
    resets, samples = [], []
    metrics = torch.zeros(5, dtype=torch.long)
    bank = lane.bank
    state = lane.state()
    for _ in range(steps):
        clip, frame, gate, last = lane.reference.clone(), lane.frame, lane.gate, lane.last.clone()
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
        following, done, events = lane.step(action)
        timing["physics_s"] += perf_counter() - tick
        reward = bank.dense_reward(following, clip, lane.frame, action, last, events)
        for key, value_at_step in zip(block, (state, following, clip, frame, gate, last, action, done, value, reward), strict=True):
            block[key].append(value_at_step)
        metrics[:4] += torch.stack([event.sum() for event in events])
        metrics[4] += (lane.stable_frames == round(2 / DT)).logical_and(events[2]).sum()
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel():
            tick = perf_counter()
            lane.reset(ids)
            resets.append(perf_counter() - tick)
            samples.append(lane.reference[ids])
            state = lane.state()
        else:
            state = following
    condition = bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
    bootstrap = critic(torch.cat(condition, dim=-1)).squeeze(-1)
    timing["collect_s"] = perf_counter() - start
    return {key: torch.stack(values) for key, values in block.items()}, bootstrap, metrics.tolist(), timing, resets, samples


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
            frame, gate, done, events = bank.interaction(state, action, clip, frame, gate)
            reward = bank.dense_reward(state, clip, frame, action, last, events)
            returns = returns + (.99**step) * survival * reward
            survival = survival & ~done
            last = action
        features = bank.condition(state, last, clip, frame, gate)
        returns = returns + (.99**horizon) * survival * critic(torch.cat(features, dim=-1)).squeeze(-1).clamp(-30., 30.)
        optimizer.zero_grad(set_to_none=True)
        (-returns.mean() / horizon).backward()
        grad = nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        metrics = dict(actor_grad=float(grad), encoder_grad=float(actor.encoder.net[0].weight.grad.norm()),
                       command_grad=float(actor.actor.net[0].weight.grad[:, OBS_SIZE + 4:CONTEXT_SIZE].norm()),
                       gripper_grad=float(actor.actor.net[-1].weight.grad[-1].norm()),
                       imagined_return=float(returns.detach().mean()))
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
    if saved.get("schema") != SCHEMA:
        raise ValueError("Expected a command–latent Teacher checkpoint")
    return saved


def train(args):
    from concurrent.futures.process import BrokenProcessPool
    from tools.ball_collection.batch_generate import atomic_json
    from tools.ball_collection.dynamic_bank import WorkerPool

    device = torch.device(args.device)
    torch.set_num_threads(args.torch_threads)
    saved = checkpoint(args.resume) if args.resume else None
    metadata = saved["metadata"] if saved else None
    paths = [Path(path) for path in metadata["references"]] if saved else []
    paths.extend(path for source in args.bank for path in from_index(source))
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
    cpu_bank = MotionBank(refs, center, scale, "cpu")
    bank = cpu_bank if device.type == "cpu" else MotionBank(refs, center, scale, device)
    bank.count = args.envs
    del refs
    actor = CommandTeacher().to(device)
    model = SingleBallWorldModel().to(device)
    critic = MLP(CONTEXT_SIZE + GOAL_SIZE, (256, 192, 128), 1).to(device)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    model_opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    networks = dict(teacher=actor, model=model, critic=critic, actor_opt=actor_opt, model_opt=model_opt, critic_opt=critic_opt)
    iteration = 0
    if saved:
        for key, obj in networks.items():
            obj.load_state_dict(saved[key])
        iteration = saved["iteration"]
        torch.set_rng_state(saved["torch_rng"])
        rng.set_state(saved["reset_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    actors = (deepcopy(actor).cpu().eval(), deepcopy(critic).cpu().eval())
    scene = args.scene or Path(metadata["source_scene"])
    lane = SingleBallLane(cpu_bank, scene, args.output / "scene.xml", args.envs, args.cpu_ids, center, scale, rng)
    pool = None
    replay = deque(maxlen=3)
    timings, reset_times = [], []
    counts = np.zeros(5, dtype=int)
    sampled, new_samples, reset_count = set(), 0, 0
    attempts, accepted, added = 0, 0, 0
    generator_cpu = 0.
    generator_rss = {}
    online_ids = []
    initial = len(cpu_bank.records)
    start = perf_counter()
    start_cpu = process_time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    contract = dict(observation=OBS_SIZE, goal=4, command=3, offsets=FUTURE, reference_frames=len(FUTURE),
                    frame_features=GOAL_FRAME_SIZE, horizon_seconds=DT * max(FUTURE), encoder_input=GOAL_SIZE,
                    latent=LATENT_SIZE, action=ACTIONS, model_state=DYNAMIC_SIZE)
    try:
        diagnostics = lane.verify_reset()
        print(json.dumps(dict(contract=contract, reset_check=diagnostics)), flush=True)
        lane.reset(lane.rows)
        if args.online_workers:
            pool = WorkerPool(args.output / "online", args.config, args.online_workers, online_seed,
                              attempts=args.online_attempts or None, cpu_ids=args.worker_cpus)
            atomic_json(pool.directory / "index.json", online_ids)
        for index in range(args.iterations):
            tick = perf_counter()
            if pool is not None and pool.active:
                try:
                    incoming = []
                    for row in pool.poll():
                        attempts += 1
                        accepted += row["accepted"]
                        generator_cpu += row["cpu_s"]
                        generator_rss[row["worker_pid"]] = row["worker_peak_rss_kib"] / 1024
                        if row["accepted"]:
                            incoming.append(Reference.load(pool.directory / row["id"]))
                    if incoming:
                        added += cpu_bank.add(incoming)
                        if bank is not cpu_bank:
                            bank.add(incoming)
                        online_ids.extend(ref.record["id"] for ref in incoming)
                        atomic_json(pool.directory / "index.json", online_ids)
                    online_seed = pool.next_seed
                except (BrokenProcessPool, OSError, ValueError) as exc:
                    print(f"Online generation unavailable: {exc}", flush=True)
                    pool.stop_submitting()
            update_bank_s = perf_counter() - tick
            for dest, source in zip(actors, (actor, critic), strict=True):
                dest.load_state_dict(source.state_dict())
            block, bootstrap, metrics, row, resets, samples = collect(lane, *actors, args.steps, args.std)
            counts += metrics
            reset_times.extend(resets)
            if samples:
                ids = torch.cat(samples)
                reset_count += len(ids)
                new_ids = ids[ids >= initial]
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
            row.update(model_loss=model_loss, model_error=model_error, reward=float(block["reward"].mean()),
                       update_bank_s=update_bank_s, bank=len(cpu_bank.records), iteration=iteration + index + 1,
                       resets=reset_count, new_samples=new_samples, **process_resources())
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            timings.append(row)
            with (args.output / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        elapsed = perf_counter() - start
        metadata = dict(center=center, scale=scale, references=[str(path) for path in cpu_bank.paths],
                        initial_bank=base_count, next_seed=online_seed, source_scene=str(scene.resolve()))
        save_checkpoint(args.output / "teacher.pt", schema=SCHEMA, metadata=metadata,
                        iteration=iteration + args.iterations, torch_rng=torch.get_rng_state(),
                        reset_rng=rng.get_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        **{key: obj.state_dict() for key, obj in networks.items()})
        total = args.iterations * args.steps * args.envs
        sum_per_run = {key: sum(row[key] for row in timings) for key in (
            "collect_s", "physics_s", "gather_s", "forward_s", "model_s", "update_bank_s",
        )}
        frames = args.iterations * args.steps
        summary = dict(contract=contract, reset_check=diagnostics, steps=total, elapsed_s=elapsed, envs=args.envs,
                       physics_steps_s=total / sum_per_run["physics_s"], collection_steps_s=total / sum_per_run["collect_s"],
                       train_steps_s=total / elapsed, gather_ms=1000 * sum_per_run["gather_s"] / frames,
                       teacher_forward_ms=1000 * sum_per_run["forward_s"] / frames,
                       model_update_ms=1000 * sum_per_run["model_s"] / args.iterations,
                       reset_mean_ms=1000 * float(np.mean(reset_times)) if reset_times else 0.,
                       reset_p95_ms=1000 * float(np.percentile(reset_times, 95)) if reset_times else 0.,
                       cpu_cores=(process_time() - start_cpu) / elapsed, generation_cpu_cores=generator_cpu / elapsed,
                       peak_worker_rss_mib=sum(generator_rss.values()), **process_resources(),
                       gpu_peak_mib=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.,
                       bank=len(cpu_bank.records), bank_frame_bytes=cpu_bank.used * cpu_bank.frames.shape[1] * 4,
                       reset_count=reset_count, resets_s=reset_count / elapsed,
                       ref_reuse_mean=reset_count / len(cpu_bank.records),
                       online_attempted=attempts, online_qualified=accepted, online_qualified_s=accepted / elapsed,
                       online_added=added, unique_new_sampled=len(sampled), new_sampled=new_samples,
                       new_sampling_ratio=new_samples / max(1, reset_count),
                       falls=int(counts[0]), grasps=int(counts[1]), stable_hold_frames=int(counts[2]),
                       placements=int(counts[3]), hold_for_2s=int(counts[4]))
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        lane.close()
        if pool is not None:
            pool.close()


@torch.no_grad()
def replay(args):
    saved = checkpoint(args.checkpoint)
    meta = saved["metadata"]
    paths = [Path(path) for path in meta["references"]]
    if args.reference is not None:
        paths = [path for path in paths if path.name == args.reference]
        if not paths:
            raise ValueError(f"Unknown reference {args.reference}")
    ref = Reference.load(paths[0])
    center, scale = meta["center"], meta["scale"]
    bank = MotionBank([ref], center, scale, "cpu")
    model = CommandTeacher().eval()
    model.load_state_dict(saved["teacher"])
    torch.set_num_threads(1)
    lane = SingleBallLane(bank, Path(meta["source_scene"]), args.output.with_suffix(".xml"), 1,
                          [min(os.sched_getaffinity(0))], center, scale, torch.Generator().manual_seed(0), evaluation=True)
    try:
        lane.reset(lane.rows, frame=torch.tensor([args.frame]))
        display = mujoco.MjData(lane.model)
        if args.viewer:
            from mujoco import viewer
            window = viewer.launch_passive(lane.model, display)
        else:
            window = nullcontext()
        states, actions, modes, frames = [], [], [], []
        with window as view:
            state = lane.state()
            for _ in range(args.steps):
                if view is not None and not view.is_running():
                    break
                inputs = bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
                action = model(*inputs).tanh()
                actions.append(action[0].numpy())
                state, done, events = lane.step(action)
                states.append(state[0].numpy())
                modes.append(int(lane.gate[0, 0]))
                frames.append(int(lane.frame[0]))
                if view is not None:
                    with view.lock():
                        display.qpos[:] = lane.qpos[0].numpy()
                        display.qvel[:] = lane.qvel[0].numpy()
                        mujoco.mj_forward(lane.model, display)
                    view.sync()
                    sleep(DT)
                if done.item():
                    break
        np.savez(args.output, state=states, action=actions, mode=modes, frame=frames)
        print(json.dumps(dict(reference=ref.record["id"], steps=len(states), stable_frames=int(lane.stable_frames[0]),
                              place=bool(lane.gate[0, 5] >= 12))), flush=True)
    finally:
        lane.close()


def main():
    from tools.ball_collection.dynamic_bank import DEFAULT_CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    learning = sub.add_parser("train")
    learning.add_argument("--bank", type=Path, action="append", default=[])
    learning.add_argument("--scene", type=Path)
    learning.add_argument("--output", type=Path, required=True)
    learning.add_argument("--resume", type=Path)
    learning.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    learning.add_argument("--online-workers", type=int, default=0)
    learning.add_argument("--online-attempts", type=int, default=64, help="Zero generates for the full run")
    learning.add_argument("--online-seed", type=int, default=100000)
    learning.add_argument("--worker-cpus", type=int, nargs="+")
    learning.add_argument("--seed", type=int, default=42)
    learning.add_argument("--envs", type=int, default=128)
    learning.add_argument("--iterations", type=int, required=True)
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
    play.add_argument("--frame", type=int, default=0)
    play.add_argument("--steps", type=int, default=1500)
    play.add_argument("--output", type=Path, required=True)
    play.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    if args.command == "replay":
        if args.steps < 1 or args.output.suffix != ".npz":
            parser.error("Replay requires positive steps and an .npz output")
        replay(args)
    else:
        if args.resume is None and (not args.bank or args.scene is None):
            parser.error("Fresh training requires --bank and --scene")
        if min(args.envs, args.iterations, args.batch_size, args.horizon, args.torch_threads) < 1 or args.steps < 5:
            parser.error("Expected positive training sizes and at least five collection steps")
        if min(args.online_workers, args.online_attempts, args.online_seed, args.seed, args.std) < 0:
            parser.error("Expected non-negative worker counts, seeds and action noise")
        train(args)


if __name__ == "__main__":
    main()
