"""Run and profile the original or pinned aligned Go2W Blind trainer."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

from reference_source import REFERENCE_SHA, TOOL_DIR, aligned_source


class BudgetReachedError(Exception):
    pass


def config_flags(path):
    flags = []
    for key, value in json.loads(path.read_text()).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                flags.append(flag)
            elif key == "prioritized_replay":
                flags.append("--no-prioritized-replay")
        elif isinstance(value, list):
            flags.extend([flag, *map(str, value)])
        else:
            flags.extend([flag, str(value)])
    return flags


def run(args, training_args):
    sys.path.insert(0, str(args.reference.resolve()))
    import torch
    from go2w_supermimic.core import train
    from mjlab.envs import ManagerBasedRlEnv

    sizes = train.parser().parse_args(training_args)
    if not sizes.output or not args.profile.parent.is_dir():
        raise ValueError("Use an explicit --output and an existing directory for --profile")
    if args.lateral_cap is not None:
        from go2w_supermimic.core.mixed_commands import MixedVelocityCommand

        original_resample = MixedVelocityCommand._resample_command

        def resample(command, env_ids):
            original_resample(command, env_ids)
            env = command._env
            terrain = env.scene.terrain
            flat = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains).index("flat")
            v = command.vel_command_b[env_ids]
            pure = (v[:, 0] == 0) & (v[:, 2] == 0) & (v[:, 1] != 0)
            selected = env_ids[(terrain.terrain_types[env_ids] == flat) & pure]
            limit = max(map(abs, command.cfg.ranges.lin_vel_y))
            if limit > args.lateral_cap:
                command.vel_command_b[selected, 1] *= args.lateral_cap / limit

        MixedVelocityCommand._resample_command = resample
    output = Path(sizes.output)
    if args.profile.exists() or (output / "metrics.jsonl").exists() or (args.aligned and output.exists()):
        raise FileExistsError("Use new paths for the run and profile")
    if args.aligned:
        torch.set_float32_matmul_precision("highest")
        output.mkdir(parents=True, exist_ok=False)
        source_sha = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
        ).strip()
        fingerprint_files = ("train.py", "reference_source.py", "aligned_training.patch",
                             "training_accumulation.py", "blind_training_config.json")
        metadata = {
            "reference_sha": REFERENCE_SHA, "project_base_sha": source_sha,
            "resolved_config": vars(sizes),
            "input_file_sha256": {name: hashlib.sha256((TOOL_DIR / name).read_bytes()).hexdigest()
                                  for name in fingerprint_files},
            "dependency_versions": {name: version(name) for name in
                                    ("torch", "mjlab", "mujoco", "mujoco-warp", "warp-lang")},
            "replay_resume": "Replay is rebuilt during warmup. Simulator state is reset.",
            "precision": "float32", "target_critic_tau": 0.02,
        }
        (output / "resolved_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    cuda = sizes.device.startswith("cuda")
    supported = {"physical_step", "wm_update", "imagination_rollout", "actor_optimizer",
                 "actor_rollout_backward", "critic_minibatch", "policy_update"}
    timings = defaultdict(list)
    updates = defaultdict(int)
    lateral_samples = []
    watched = {}
    started = None
    first_policy = None
    first_policy_s = None
    step = 0
    save_count = 0
    iteration_start = None
    peak_device = {}
    peak_process_non_torch = 0.
    sampler_stop = Event()

    def timed(name, function, *call_args, **call_kwargs):
        updates[name] += 1
        sample = args.profile_every > 0 and (
            step % args.profile_every == 0 or step <= sizes.warmup + 2
        )
        if not sample:
            return function(*call_args, **call_kwargs)
        if cuda:
            torch.cuda.synchronize(sizes.device)
        began = perf_counter()
        result = function(*call_args, **call_kwargs)
        if cuda:
            torch.cuda.synchronize(sizes.device)
        timings[name].append((step, perf_counter() - began))
        return result

    def wrap(name, function):
        @wraps(function)
        def measured(*call_args, **call_kwargs):
            return timed(name, function, *call_args, **call_kwargs)
        return measured

    def sample_device():
        query = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ], text=True).splitlines()[0]
        used, free = (int(value.strip()) for value in query.split(","))
        return {"host_gpu_used_mib": used, "host_gpu_free_mib": free}

    def sample_memory():
        nonlocal peak_device, peak_process_non_torch
        while not sampler_stop.is_set():
            point = sample_device()
            if point["host_gpu_used_mib"] > peak_device.get("host_gpu_used_mib", 0):
                peak_device = point
            query = subprocess.check_output([
                "nvidia-smi", "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ], text=True)
            for line in query.splitlines():
                pid, used = (part.strip() for part in line.split(",", maxsplit=1))
                if pid == str(os.getpid()) and used.isdecimal():
                    peak_process_non_torch = max(peak_process_non_torch,
                                                 int(used) - torch.cuda.memory_reserved(sizes.device) / 2**20)
            sampler_stop.wait(1.)

    def snapshot(final):
        elapsed = 0. if started is None else perf_counter() - started
        sample_stats = {}
        for name in sorted(supported):
            values = [duration for iteration, duration in timings[name]
                      if iteration >= max(sizes.warmup + 3, 12)]
            sample_stats[name] = {"samples": len(values),
                                  "median_ms": median(values) * 1000 if values else None}
        actor_times = dict(timings["actor_rollout_backward"])
        if not actor_times:
            actor_times = dict(timings["imagination_rollout"])
            for iteration, duration in timings["actor_optimizer"]:
                if iteration in actor_times:
                    actor_times[iteration] += duration
        critic_phase = [duration - actor_times[iteration] for iteration, duration in timings["policy_update"]
                        if iteration in actor_times and iteration >= max(sizes.warmup + 3, 12)]
        stable_iterations = [duration for iteration, duration in timings["full_iteration"]
                             if iteration >= max(sizes.warmup + 3, 12)]
        stable = median(stable_iterations) if stable_iterations else None
        warp_pool_peak = None
        if args.aligned and cuda and started is not None:
            import warp as wp

            if wp.is_mempool_enabled(sizes.device):
                warp_pool_peak = wp.get_mempool_used_mem_high(sizes.device) / 2**20
        record = {
            "complete": final, "steady_iteration_ms": stable * 1e3 if stable else None,
            "steady_real_transitions_s": sizes.num_envs * sizes.num_steps_per_env / stable if stable else None,
            "steady_imagined_transitions_s": sizes.imag_batch * sizes.horizon / stable if stable else None,
            "first_policy_overhead_s": (first_policy_s - sample_stats["policy_update"]["median_ms"] / 1e3
                                        if first_policy_s and sample_stats["policy_update"]["median_ms"] else None),
            "critic_phase_ms_including_batch_preparation": median(critic_phase) * 1000 if critic_phase else None,
            "sampled_host_gpu_peak": peak_device if cuda else None,
            "warp_cuda_pool_high_water_mib": warp_pool_peak,
            "sampled_process_non_torch_peak_mib": peak_process_non_torch if cuda else None,
            "iteration": step, "checkpoint_count": save_count,
            "elapsed_s_since_first_physics_step": elapsed, "first_policy_s": first_policy_s,
            "profile_every": args.profile_every, "calls": dict(updates),
            "pure_flat_lateral_cap_m_s": args.lateral_cap,
            "flat_pure_lateral_samples_m_s": lateral_samples,
            "medians": sample_stats, "timings_s": dict(timings),
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(sizes.device) / 2**20 if cuda else None,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(sizes.device) / 2**20 if cuda else None,
            "last_device_sample": sample_device() if cuda else None, "train_config": vars(sizes),
        }
        pending = args.profile.with_suffix(".tmp")
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        pending.replace(args.profile)

    original_step = ManagerBasedRlEnv.step
    original_fit = train.Learner.fit
    original_improve = train.Learner.improve
    original_update = train.update
    original_save = train.Learner.save

    def physical_step(env, action):
        nonlocal started, step, iteration_start
        now = perf_counter()
        if started is None:
            started = now
        if step % sizes.num_steps_per_env == 0:
            if iteration_start is not None:
                timings["full_iteration"].append((step, now - iteration_start))
            iteration_start = now
        step += 1
        if sizes.terrain and step % 25 == 0 and not args.aligned:
            v = env.command_manager.get_command("twist")
            flat = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains).index("flat")
            pure = (v[:, 0] == 0) & (v[:, 2] == 0) & (v[:, 1] != 0)
            selected = v[(env.scene.terrain.terrain_types == flat) & pure, 1]
            lateral_samples.extend(selected.tolist())
        return timed("physical_step", original_step, env, action)

    def improve(learner, *call_args, **call_kwargs):
        nonlocal first_policy, first_policy_s
        watched.update(zip(learner.optimizers, ("wm_optimizer", "actor_optimizer", "critic_minibatch")))
        if first_policy is None:
            first_policy = perf_counter()
            result = timed("policy_update", original_improve, learner, *call_args, **call_kwargs)
            first_policy_s = perf_counter() - first_policy
            return result
        return timed("policy_update", original_improve, learner, *call_args, **call_kwargs)

    def update(optimizer, *call_args, **call_kwargs):
        name = watched.get(optimizer)
        if name in ("actor_optimizer", "critic_minibatch"):
            return timed(name, original_update, optimizer, *call_args, **call_kwargs)
        return original_update(optimizer, *call_args, **call_kwargs)

    def save(learner, *call_args, **call_kwargs):
        nonlocal save_count
        result = original_save(learner, *call_args, **call_kwargs)
        save_count += 1
        snapshot(False)
        if args.seconds is not None:
            measured = perf_counter() - started
            if first_policy_s is not None:
                measured -= first_policy_s
            if measured >= args.seconds:
                raise BudgetReachedError
        return result

    ManagerBasedRlEnv.step = physical_step
    train.Learner.fit = wrap("wm_update", original_fit)
    train.Learner.improve = improve
    train.Learner.save = save
    train.rollout = wrap("imagination_rollout", train.rollout)
    train.update = update
    if args.aligned:
        train.accumulated_actor = wrap("actor_rollout_backward", train.accumulated_actor)
        original_finish = train.finish_update

        def finish_update(optimizer, *call_args, **call_kwargs):
            if watched.get(optimizer) == "actor_optimizer" and sizes.imag_micro_batch:
                return timed("actor_optimizer", original_finish, optimizer, *call_args, **call_kwargs)
            return original_finish(optimizer, *call_args, **call_kwargs)

        train.finish_update = finish_update
    sampler = None
    if args.aligned and cuda:
        sampler = Thread(target=sample_memory, name="gpu-memory", daemon=True)
        sampler.start()
    try:
        train.main(training_args)
    except BudgetReachedError:
        print(f"Budget reached at checkpoint {step}.", flush=True)
    except BaseException:
        snapshot(False)
        raise
    finally:
        if sampler is not None:
            sampler_stop.set()
            sampler.join()
    snapshot(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--aligned", action="store_true", help="Use the pinned Blind training package")
    parser.add_argument("--config", type=Path, help="Load a JSON config before applying CLI overrides")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-every", type=int, default=1,
                        help="One profiled iteration per N, 0 disables sync timing")
    parser.add_argument("--seconds", type=float, help="Stop at the first checkpoint after this time")
    parser.add_argument("--lateral-cap", type=float,
                        help="Rescale only pure lateral commands on flat terrain to this range")
    split = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    options = parser.parse_args(sys.argv[1:split])
    if split == len(sys.argv):
        parser.error("Add -- followed by arguments for the author's trainer")
    if (options.profile_every < 0 or options.seconds is not None and options.seconds <= 0
            or options.lateral_cap is not None and options.lateral_cap <= 0):
        parser.error("Invalid timing interval or budget")
    training_args = config_flags(options.config) if options.config else []
    training_args.extend(sys.argv[split + 1:])
    if options.aligned:
        if options.lateral_cap is not None:
            parser.error("The aligned baseline uses the reference command distribution")
        with aligned_source(options.reference) as source:
            options.reference = source
            run(options, training_args)
    else:
        run(options, training_args)


if __name__ == "__main__":
    main()
