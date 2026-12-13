"""Instrument the public Go2W trainer without changing its updates or source tree."""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from functools import wraps
from pathlib import Path
from statistics import median
from time import perf_counter


class BudgetReachedError(Exception):
    pass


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
    if (Path(sizes.output) / "metrics.jsonl").exists() or args.profile.exists():
        raise FileExistsError("Use new paths for the run and profile")
    if not sizes.device.startswith("cuda"):
        raise ValueError("CUDA timing requires a CUDA training device")
    supported = {"physical_step", "wm_update", "imagination_rollout", "actor_optimizer", "critic_minibatch"}
    timings = defaultdict(list)
    updates = defaultdict(int)
    lateral_samples = []
    watched = {}
    started = None
    first_policy = None
    first_policy_s = None
    step = 0
    save_count = 0

    def timed(name, function, *call_args, **call_kwargs):
        updates[name] += 1
        sample = args.profile_every > 0 and (
            step % args.profile_every == 0 or step <= sizes.warmup + 2
        )
        if not sample:
            return function(*call_args, **call_kwargs)
        torch.cuda.synchronize()
        began = perf_counter()
        result = function(*call_args, **call_kwargs)
        torch.cuda.synchronize()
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

    def snapshot(final):
        elapsed = 0. if started is None else perf_counter() - started
        sample_stats = {}
        for name in sorted(supported):
            values = [duration for iteration, duration in timings[name]
                      if iteration >= max(sizes.warmup + 3, 12)]
            sample_stats[name] = {"samples": len(values),
                                  "median_ms": median(values) * 1000 if values else None}
        record = {
            "complete": final, "iteration": step, "checkpoint_count": save_count,
            "elapsed_s_since_first_physics_step": elapsed, "first_policy_s": first_policy_s,
            "profile_every": args.profile_every, "calls": dict(updates),
            "pure_flat_lateral_cap_m_s": args.lateral_cap,
            "flat_pure_lateral_samples_m_s": lateral_samples,
            "medians": sample_stats, "timings_s": dict(timings),
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
            "last_device_sample": sample_device(), "train_config": vars(sizes),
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
        nonlocal started, step
        if started is None:
            started = perf_counter()
        step += 1
        if sizes.terrain and step % 25 == 0:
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
            result = original_improve(learner, *call_args, **call_kwargs)
            first_policy_s = perf_counter() - first_policy
            return result
        return original_improve(learner, *call_args, **call_kwargs)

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
    try:
        train.main(training_args)
    except BudgetReachedError:
        print(f"Budget reached at checkpoint {step}.", flush=True)
    except BaseException:
        snapshot(False)
        raise
    snapshot(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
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
    run(options, sys.argv[split + 1:])


if __name__ == "__main__":
    main()
