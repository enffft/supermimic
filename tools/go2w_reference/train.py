"""Run and profile the original or pinned aligned Go2W Blind trainer."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
from collections import defaultdict
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter, process_time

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
            elif key in ("prioritized_replay", "compile_critic_loss", "compile_lambda_returns"):
                flags.append("--no-" + key.replace("_", "-"))
        elif isinstance(value, list):
            flags.extend([flag, *map(str, value)])
        else:
            if key in ("reference_tracking_config", "motion_bank"):
                value = str((TOOL_DIR.parent.parent / str(value)).resolve())
            flags.extend([flag, str(value)])
    return flags


def run(args, training_args):
    sys.path.insert(0, str(args.reference.resolve()))
    import torch
    from go2w_supermimic.core import train
    from mjlab.envs import ManagerBasedRlEnv

    sizes = train.parser().parse_args(training_args)
    if args.accelerated:
        from go2w_supermimic.core.training_acceleration import learner_execution_modes

        wm_execution, compile_critic_loss, compile_lambda_returns = learner_execution_modes(sizes)
    else:
        wm_execution, compile_critic_loss, compile_lambda_returns = "dynamic_eager", False, False
    sizes.value_diagnostics = False
    if args.optimization_config is not None:
        sizes.precision_optimization_config = str(args.optimization_config)
    if not sizes.output:
        raise ValueError("Use an explicit --output directory")
    if not args.profile.parent.is_dir() and args.profile.parent.resolve() != Path(sizes.output).resolve():
        raise ValueError("Place --profile in the run output or an existing directory")
    cuda = torch.device(sizes.device).type == "cuda"
    if args.sync_after and not cuda:
        raise ValueError("--sync-after is a CUDA diagnostic")
    diagnostic_revision = (sizes.terrain_revision == 7
                           or args.optimization_config is not None and sizes.terrain_revision == 8)
    if (args.debug_wm or args.capture_wm_batches) and (
        not sizes.terrain or not diagnostic_revision or sizes.teacher_task
    ):
        raise ValueError("WM diagnostics require the aligned Blind terrain task")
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
        if args.accelerated:
            from training_acceleration import set_precision

            set_precision(args.precision, sizes.device)
        output.mkdir(parents=True, exist_ok=False)
        source_sha = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
        ).strip()
        fingerprint_files = ("train.py", "reference_source.py", "aligned_training.patch",
                             "training_accumulation.py", "blind_training_config.json")
        if args.accelerated:
            fingerprint_files += ("accelerated_training.patch", "training_acceleration.py")
        if args.debug_wm or args.capture_wm_batches:
            fingerprint_files += ("wm_diagnostics.py",)
        if args.optimization_config is not None:
            fingerprint_files += ("post_training.patch", "actor_observation.patch", "precision_post_training_config.json")
        if args.motion_estimation_config is not None:
            fingerprint_files += ("motion_estimation.patch", "reference_tracking.patch", "phase_invariant_tracking.py",
                                  "expert_reference_training.patch", "expert_bank_admission.py", "checkpoint_clock.py")
        if args.dynamics_backend == "had" or args.lateral_wm_control:
            fingerprint_files += ("had_rollout.patch", "had_training.patch", "had_gradient.patch",
                                  "had_physics.py", "had_training.py")
        audit_versions = {}
        for name in ("unilab", "unisim-core", "mjbatch-uni"):
            try:
                audit_versions[name] = version(name)
            except PackageNotFoundError:
                pass
        metadata = {
            "reference_sha": REFERENCE_SHA, "project_base_sha": source_sha,
            "resolved_config": vars(sizes),
            "input_file_sha256": {name: hashlib.sha256((TOOL_DIR / name).read_bytes()).hexdigest()
                                  for name in fingerprint_files},
            "dependency_versions": {name: version(name) for name in
                                    ("torch", "mjlab", "mujoco", "mujoco-warp", "warp-lang")},
            "audited_package_versions": audit_versions,
            "replay_resume": "Replay is rebuilt during warmup. Simulator state is reset.",
            "performance": {"environment_backend": "mjlab", "execution": args.execution,
                            "precision": args.precision, "compile_learning": args.compile_learning,
                            "wm_execution": wm_execution,
                            "compile_critic_loss": compile_critic_loss,
                            "compile_lambda_returns": compile_lambda_returns,
                            "compile_imagination": sizes.compile_imagination,
                            "compiled_geometry_preserves_eager_rounding": (
                                args.optimization_config is not None
                                and (wm_execution == "fixed_shape_compiled" or sizes.compile_imagination)),
                            "profile_every": args.profile_every, "profile_stages": args.profile_stages,
                            "debug_wm": args.debug_wm, "capture_wm_batches": args.capture_wm_batches,
                            "sync_after": args.sync_after,
                            "precision_optimization": args.optimization_config is not None},
            "precision_optimization_config_sha256": (
                hashlib.sha256(args.optimization_config.read_bytes()).hexdigest()
                if args.optimization_config is not None else None),
            "motion_estimation_config_sha256": (hashlib.sha256(args.motion_estimation_config.read_bytes()).hexdigest()
                                                if args.motion_estimation_config is not None else None),
            "training_config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest() if args.config else None,
            "precision": args.precision, "target_critic_tau": 0.02,
        }
        if getattr(sizes, "reference_tracking_config", ""):
            bank = Path(sizes.motion_bank)
            manifest = bank / "manifest.json" if bank.is_dir() else bank
            asset = args.reference / "go2w_supermimic/robot/model/go2w.xml"
            metadata["reference_tracking_inputs"] = {
                "config_sha256": hashlib.sha256(Path(sizes.reference_tracking_config).read_bytes()).hexdigest(),
                "motion_bank_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "go2w_mjcf_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
            }
        if getattr(sizes, "effective_joint_iterations", None):
            resume = torch.load(sizes.resume, map_location="cpu", weights_only=True)
            actor_start = int(resume["step"]) + sizes.warmup
            origin_updates = resume.get("joint_actor_origin_updates", resume["optimizer_steps"]["actor"])
            metadata["joint_training"] = {
                "resume_global_iteration": int(resume["step"]),
                "actor_schedule_start": actor_start if sizes.actor_schedule_start < 0 else sizes.actor_schedule_start,
                "actor_optimizer_origin": origin_updates,
                "nominal_global_end": sizes.iterations,
                "effective_actor_target": sizes.effective_joint_iterations,
                "logical_actor_start": sizes.logical_actor_start,
                "logical_actor_target": sizes.logical_actor_start + sizes.effective_joint_iterations,
            }
        (output / "resolved_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    wm_diagnostics = None
    if args.debug_wm or args.capture_wm_batches:
        from wm_diagnostics import WMDiagnostics

        wm_diagnostics = WMDiagnostics(output, args.capture_wm_batches)
    supported = {"physical_step", "wm_update", "imagination_rollout", "actor_optimizer",
                 "actor_rollout_backward", "critic_minibatch", "policy_update"}
    timings = defaultdict(list)
    updates = defaultdict(int)
    optimizer_steps = defaultdict(int)
    lateral_samples = []
    watched = {}
    started = None
    cpu_started = None
    first_policy = None
    first_policy_s = None
    step = 0
    save_count = 0
    iteration_start = None
    active_backward_phase = None
    peak_device = {}
    peak_process_non_torch = 0.
    gpu_utilization = []
    resource_samples = []
    min_steady_iteration = max(sizes.warmup + 3, 12) * sizes.num_steps_per_env
    sampler_stop = Event()
    profiler = None
    trace_summary = None
    imagination_counts = defaultdict(int)
    physics_graph = None

    def timed(name, function, *call_args, **call_kwargs):
        updates[name] += 1
        sample = args.profile_every > 0 and step > 0 and step % args.profile_every == 0
        if not sample:
            result = function(*call_args, **call_kwargs)
            sync_after(name)
            return result
        if cuda:
            torch.cuda.synchronize(sizes.device)
        began = perf_counter()
        result = function(*call_args, **call_kwargs)
        if cuda:
            torch.cuda.synchronize(sizes.device)
        timings[name].append((step, perf_counter() - began))
        return result

    def sync_after(name):
        if args.sync_after == name:
            try:
                torch.cuda.synchronize(sizes.device)
            except RuntimeError as error:
                raise RuntimeError(f"Diagnostic boundary {name} at local step {step}") from error

    def wrap(name, function):
        @wraps(function)
        def measured(*call_args, **call_kwargs):
            return timed(name, function, *call_args, **call_kwargs)
        return measured

    def sample_device():
        query = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ], text=True).splitlines()
        # Translate CUDA's visible index to the nvidia-smi device ordering.
        index = torch.device(sizes.device).index or 0
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if index < len(visible) and visible[index].isdecimal():
            index = int(visible[index])
        used, free, util, driver = (value.strip() for value in query[index].split(","))
        return {"host_gpu_used_mib": int(used), "host_gpu_free_mib": int(free),
                "gpu_utilization_percent": int(util) if util.isdecimal() else None,
                "driver_version": driver}

    def sample_memory():
        nonlocal peak_device, peak_process_non_torch
        while not sampler_stop.is_set():
            point = sample_device()
            reserved = torch.cuda.memory_reserved(sizes.device) / 2**20
            resource_samples.append({"physical_step": step, **point, "torch_reserved_mib": reserved,
                                     "torch_allocated_mib": torch.cuda.memory_allocated(sizes.device) / 2**20})
            if point["host_gpu_used_mib"] > peak_device.get("host_gpu_used_mib", 0):
                peak_device = point
            if step >= min_steady_iteration and point["gpu_utilization_percent"] is not None:
                gpu_utilization.append(point["gpu_utilization_percent"])
            query = subprocess.check_output([
                "nvidia-smi", "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ], text=True)
            for line in query.splitlines():
                pid, used = (part.strip() for part in line.split(",", maxsplit=1))
                if pid == str(os.getpid()) and used.isdecimal():
                    peak_process_non_torch = max(peak_process_non_torch, int(used) - reserved)
            sampler_stop.wait(1.)

    def snapshot(final):
        elapsed = 0. if started is None else perf_counter() - started
        sample_stats = {}
        for name in sorted(supported):
            values = [duration for iteration, duration in timings[name]
                      if iteration >= min_steady_iteration]
            sample_stats[name] = {"samples": len(values),
                                  "median_ms": median(values) * 1000 if values else None}
        actor_times = dict(timings["actor_rollout_backward"])
        if not actor_times:
            actor_times = dict(timings["imagination_rollout"])
            for iteration, duration in timings["actor_optimizer"]:
                if iteration in actor_times:
                    actor_times[iteration] += duration
        critic_phase = [duration - actor_times[iteration] for iteration, duration in timings["policy_update"]
                        if iteration in actor_times and iteration >= min_steady_iteration]
        stable_iterations = [duration for iteration, duration in timings["full_iteration"]
                             if iteration >= min_steady_iteration]
        stable = median(stable_iterations) if stable_iterations else None
        steady_elapsed = sum(stable_iterations)
        steady_throughput = len(stable_iterations) / steady_elapsed if stable_iterations else None
        steady_imagined = sum(imagination_counts[iteration] for iteration, _ in timings["full_iteration"]
                              if iteration >= min_steady_iteration)
        warp_pool_peak = None
        if args.aligned and cuda and started is not None:
            import warp as wp

            if wp.is_mempool_enabled(sizes.device):
                warp_pool_peak = wp.get_mempool_used_mem_high(sizes.device) / 2**20
        compiler = {}
        if (sizes.compile_imagination or wm_execution == "fixed_shape_compiled"
                or compile_critic_loss or compile_lambda_returns):
            from torch._dynamo.utils import compilation_time_metrics, counters, guard_failures

            compiler = {
                "counters": {key: dict(values) for key, values in counters.items()},
                "guard_failure_count": sum(map(len, guard_failures.values())),
                "timing_totals_s": {key: sum(values) for key, values in compilation_time_metrics.items()},
            }
        record = {
            "complete": final, "steady_iteration_ms": stable * 1e3 if stable else None,
            "steady_real_transitions_s": sizes.num_envs * sizes.num_steps_per_env / stable if stable else None,
            "steady_imagined_transitions_s": sizes.imag_batch * sizes.horizon / stable if stable else None,
            "steady_samples": len(stable_iterations),
            "steady_iterations_s_mean": steady_throughput,
            "steady_real_transitions_s_mean": (sizes.num_envs * sizes.num_steps_per_env * steady_throughput
                                               if steady_throughput else None),
            "steady_imagined_transitions_s_mean": steady_imagined / steady_elapsed if steady_elapsed else None,
            "observed_imagined_transitions": sum(imagination_counts.values()),
            "actual_optimizer_steps": dict(optimizer_steps),
            "compiler": compiler, "trace_summary": trace_summary,
            "physics_cuda_graph": physics_graph, "resource_samples": resource_samples.copy(),
            "mean_sampled_steady_gpu_utilization_percent": (
                sum(gpu_utilization) / len(gpu_utilization) if gpu_utilization else None),
            "mean_process_cpu_percent": 100 * (process_time() - cpu_started) / elapsed if elapsed else None,
            "host_process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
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
    original_init = train.Learner.__init__
    original_fit = train.Learner.fit
    original_improve = train.Learner.improve
    original_update = train.update
    original_save = train.Learner.save
    original_rollout = train.rollout

    def improve_with_value_diagnostics(learner, *call_args, **call_kwargs):
        nonlocal first_policy, first_policy_s, active_backward_phase
        watched.update(zip(learner.optimizers, ("wm_optimizer", "actor_optimizer", "critic_minibatch")))
        diagnostic = args.value_diagnostics and step % max(1, sizes.log_interval) == 0
        sizes.value_diagnostics = diagnostic
        learner.args.value_diagnostics = diagnostic
        active_backward_phase = "actor_backward"
        try:
            first_call = first_policy is None
            if first_call:
                first_policy = perf_counter()
            result = timed("policy_update", original_improve, learner, *call_args, **call_kwargs)
            if first_call:
                first_policy_s = perf_counter() - first_policy
            if diagnostic:
                values = getattr(learner, "last_value_diagnostics", None)
                if values is not None:
                    with (output / "value_diagnostics.jsonl").open("a") as stream:
                        stream.write(json.dumps({"iteration": step, **values}, allow_nan=False) + "\n")
            return result
        finally:
            active_backward_phase = None
            sizes.value_diagnostics = False
            learner.args.value_diagnostics = False

    def finish_trace():
        nonlocal profiler, trace_summary
        if profiler is None:
            return
        active, profiler = profiler, None
        active.stop()
        active.export_chrome_trace(str(args.trace))
        events = active.events()
        activities = defaultdict(int)
        for event in events:
            activities[str(event.device_type)] += 1
        trace_summary = {"path": str(args.trace), "local_iteration": args.trace_iteration,
                         "events_by_device": dict(activities),
                         "top_operators": active.key_averages().table(
                             sort_by="self_device_time_total" if cuda else "self_cpu_time_total",
                             row_limit=20)}

    def physical_step(env, action):
        nonlocal started, cpu_started, step, iteration_start, profiler, physics_graph
        if wm_diagnostics is not None and step % sizes.num_steps_per_env == 0:
            wm_diagnostics.iteration(step // sizes.num_steps_per_env, optimizer_steps["wm"])
        if args.trace is not None and step % sizes.num_steps_per_env == 0:
            iteration = step // sizes.num_steps_per_env + 1
            if iteration == args.trace_iteration + 1:
                finish_trace()
            if iteration == args.trace_iteration:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if cuda:
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                profiler = torch.profiler.profile(activities=activities)
                profiler.start()
        now = perf_counter()
        if started is None:
            started = now
            cpu_started = process_time()
            physics_graph = env.sim.use_cuda_graph
        if step % sizes.num_steps_per_env == 0:
            if iteration_start is not None:
                timings["full_iteration"].append((step, now - iteration_start))
            iteration_start = now
        step += 1
        if args.profile_snapshot_iteration == step:
            snapshot(False)
        if sizes.terrain and step % 25 == 0 and not args.aligned:
            v = env.command_manager.get_command("twist")
            flat = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains).index("flat")
            pure = (v[:, 0] == 0) & (v[:, 2] == 0) & (v[:, 1] != 0)
            selected = v[(env.scene.terrain.terrain_types == flat) & pure, 1]
            lateral_samples.extend(selected.tolist())
        return timed("physical_step", original_step, env, action)

    def learner_init(learner, *call_args, **call_kwargs):
        original_init(learner, *call_args, **call_kwargs)
        if wm_diagnostics is not None:
            wm_diagnostics.learner = learner
        if args.profile_stages:
            from go2w_supermimic.core import imagine

            learner.target._lambda_returns = wrap(
                "lambda_returns", getattr(learner.target, "_lambda_returns", imagine.lambda_returns))
        for name, optimizer in zip(("wm", "actor", "critic"), learner.optimizers):
            optimizer_steps[name] = 0

            def count_step(*_, key=name):
                optimizer_steps[key] += 1

            optimizer.register_step_post_hook(count_step)

    improve = improve_with_value_diagnostics

    def update(optimizer, *call_args, **call_kwargs):
        nonlocal active_backward_phase
        name = watched.get(optimizer)
        if name == "actor_optimizer":
            return timed(name, original_update, optimizer, *call_args, **call_kwargs)
        if name == "critic_minibatch":
            previous_phase = active_backward_phase
            active_backward_phase = None
            try:
                return timed(name, original_update, optimizer, *call_args, **call_kwargs)
            finally:
                active_backward_phase = previous_phase
        return original_update(optimizer, *call_args, **call_kwargs)

    def rollout(model, actor, target, seed, *call_args, **call_kwargs):
        result = timed("imagination_rollout", original_rollout, model, actor, target, seed, *call_args, **call_kwargs)
        imagination_counts[step] += len(seed["state"]) * call_kwargs.get("horizon", 16)
        return result

    def save(learner, *call_args, **call_kwargs):
        nonlocal save_count
        if wm_diagnostics is not None:
            wm_diagnostics.iteration(step // sizes.num_steps_per_env, optimizer_steps["wm"])
            wm_diagnostics.verify_actor_frozen(learner, step // sizes.num_steps_per_env)
        result = original_save(learner, *call_args, **call_kwargs)
        save_count += 1
        snapshot(False)
        if args.seconds is not None and args.checkpoint_seconds is None:
            measured = perf_counter() - started
            if first_policy_s is not None:
                measured -= first_policy_s
            if measured >= args.seconds:
                raise BudgetReachedError
        return result

    ManagerBasedRlEnv.step = physical_step
    train.Learner.__init__ = learner_init
    measured_fit = wrap("wm_update", original_fit)

    def fit(learner, batch):
        nonlocal active_backward_phase
        watched[learner.optimizers[0]] = "wm_optimizer"
        active_backward_phase = "wm_backward"
        try:
            if wm_diagnostics is not None:
                return wm_diagnostics.fit(measured_fit, learner, batch, step // sizes.num_steps_per_env)
            return measured_fit(learner, batch)
        finally:
            active_backward_phase = None

    if args.motion_estimation_config is not None:
        from go2w_supermimic.core.motion_estimator import MotionReplay
        train.Learner.fit_estimator = wrap("estimator_update", train.Learner.fit_estimator)
        MotionReplay.seed = wrap("estimator_seed", MotionReplay.seed)
    train.Learner.fit = fit
    train.Learner.improve = improve
    train.Learner.save = save
    train.rollout = rollout
    train.update = update
    if args.aligned:
        train.accumulated_actor = wrap("actor_rollout_backward", train.accumulated_actor)
        original_finish = train.finish_update

        def finish_update(optimizer, parameters, *call_args, **call_kwargs):
            name = watched.get(optimizer)
            if name == "wm_optimizer":
                sync_after("wm_backward")
                if wm_diagnostics is not None:
                    wm_diagnostics.gradients(parameters, step // sizes.num_steps_per_env)
            if name == "actor_optimizer":
                sync_after("actor_backward")
            if watched.get(optimizer) == "actor_optimizer" and sizes.imag_micro_batch:
                return timed("actor_optimizer", original_finish, optimizer, parameters, *call_args, **call_kwargs)
            result = (timed("critic_optimizer" if name == "critic_minibatch" else name,
                             original_finish, optimizer, parameters, *call_args, **call_kwargs)
                      if args.profile_stages and name in ("wm_optimizer", "critic_minibatch")
                      else original_finish(optimizer, parameters, *call_args, **call_kwargs))
            if name == "wm_optimizer":
                sync_after("wm_optimizer")
            return result

        train.finish_update = finish_update
    if args.profile_stages or args.sync_after == "wm_forward":
        from go2w_supermimic.core.terrain_world_model import TerrainWorldModel

        supported.add("wm_forward")
        TerrainWorldModel.terrain_loss_parts = wrap("wm_forward", TerrainWorldModel.terrain_loss_parts)
    if args.sync_after == "state_read":
        from go2w_supermimic.core.terrain import TerrainBridge

        TerrainBridge.state = wrap("state_read", TerrainBridge.state)
        TerrainBridge.contacts = wrap("state_read", TerrainBridge.contacts)
    if args.sync_after in ("replay_add", "replay_wm_sample") and not args.profile_stages:
        method = "add" if args.sync_after == "replay_add" else "sample_world_model"
        setattr(train.Replay, method, wrap(args.sync_after, getattr(train.Replay, method)))
    original_backward = torch.autograd.backward
    if args.profile_stages:
        supported.update(("wm_backward", "actor_backward", "wm_optimizer", "critic_optimizer", "lambda_returns"))

        def backward(*call_args, **call_kwargs):
            if active_backward_phase:
                return timed(active_backward_phase, original_backward, *call_args, **call_kwargs)
            return original_backward(*call_args, **call_kwargs)

        torch.autograd.backward = backward
        from mjlab.managers import ActionManager, ObservationManager, RewardManager, TerminationManager
        from mjlab.sim import Simulation

        for owner, methods in (
            (Simulation, {"step": "physics_substep", "forward": "physics_forward"}),
            (ManagerBasedRlEnv, {"_reset_idx": "environment_reset"}),
            (ActionManager, {"process_action": "process_action", "apply_action": "apply_action"}),
            (ObservationManager, {"compute": "observation"}),
            (RewardManager, {"compute": "reward"}),
            (TerminationManager, {"compute": "termination"}),
            (train.Replay, {"add": "replay_add", "sample_world_model": "replay_wm_sample",
                            "sample": "replay_sample", "sample_actor": "replay_actor_sample"}),
        ):
            for method, label in methods.items():
                if hasattr(owner, method):
                    supported.add(label)
                    setattr(owner, method, wrap(label, getattr(owner, method)))
    if wm_diagnostics is not None:
        original_sample = train.Replay.sample_world_model

        def sample(replay, *call_args, **call_kwargs):
            return wm_diagnostics.sample(original_sample, replay, *call_args, **call_kwargs)

        train.Replay.sample_world_model = sample
    sampler = None
    if args.aligned and cuda:
        sampler = Thread(target=sample_memory, name="gpu-memory", daemon=True)
        sampler.start()
    try:
        from training_acceleration import ordered_physics

        with ordered_physics(args.execution, sizes.device):
            train.main(training_args)
    except BudgetReachedError:
        print(f"Budget reached at checkpoint {step}.", flush=True)
    except BaseException:
        finish_trace()
        try:
            snapshot(False)
        except RuntimeError as diagnostic_error:
            # A failed CUDA context can also reject memory queries. Preserve
            # the original failure and its earliest available stack.
            print(f"Could not save the diagnostic profile: {diagnostic_error}", file=sys.stderr)
        raise
    finally:
        torch.autograd.backward = original_backward
        if sampler is not None:
            sampler_stop.set()
            sampler.join()
    finish_trace()
    snapshot(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--aligned", action="store_true", help="Use the pinned Blind training package")
    parser.add_argument("--config", type=Path, help="Load a JSON config before applying CLI overrides")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-every", type=int, default=1,
                        help="One profiled iteration per N, 0 disables sync timing")
    parser.add_argument("--profile-snapshot-iteration", type=int,
                        help="Write one live profile after this many local physical steps")
    parser.add_argument("--profile-stages", action="store_true",
                        help="Synchronize additional simulation, reset and replay diagnostics")
    parser.add_argument("--trace", type=Path, help="Write a diagnostic torch.profiler trace")
    parser.add_argument("--trace-iteration", type=int, help="Local iteration to trace, starting at one")
    parser.add_argument("--execution", choices=("reference", "queued"), default="reference")
    parser.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    parser.add_argument("--compile-learning", choices=("imagination", "wm", "all"), default="imagination")
    parser.add_argument("--optimization-config", type=Path,
                        help="Opt into the isolated V7-to-V8 precision post-training patch")
    parser.add_argument("--motion-estimation-config", type=Path)
    parser.add_argument("--dynamics-backend", choices=("world_model", "had"), default="world_model",
                        help="Use the existing WM or the isolated HAD build for Actor dynamics")
    parser.add_argument("--lateral-wm-control", action="store_true",
                        help="Use the HAD lateral distribution and fixed checkpoint WM for the control")
    parser.add_argument("--imagination", choices=("config", "eager", "compiled"), default="config")
    parser.add_argument("--debug-wm", action="store_true", help="Record early WM loss and normalizer diagnostics")
    parser.add_argument("--value-diagnostics", action="store_true",
                        help="Periodically log fixed-stride imagination value and TD metrics")
    parser.add_argument("--capture-wm-batches", type=int, default=0, help="Save first N real WM batches for replay")
    parser.add_argument("--sync-after", choices=("physical_step", "state_read", "replay_add", "replay_wm_sample", "wm_forward",
                        "wm_backward", "wm_optimizer", "imagination_rollout", "actor_backward",
                        "actor_optimizer", "critic_minibatch"), help="Synchronize one diagnostic phase only")
    parser.add_argument("--seconds", type=float, help="Training time budget in seconds")
    parser.add_argument("--checkpoint-seconds", type=float,
                        help="Save at iteration boundaries after each elapsed interval (V9)")
    parser.add_argument("--lateral-cap", type=float,
                        help="Rescale only pure lateral commands on flat terrain to this range")
    split = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    options = parser.parse_args(sys.argv[1:split])
    if split == len(sys.argv):
        parser.error("Add -- followed by arguments for the author's trainer")
    if (options.profile_every < 0 or options.seconds is not None and options.seconds <= 0
            or options.lateral_cap is not None and options.lateral_cap <= 0):
        parser.error("Invalid timing interval or budget")
    if options.profile_stages and options.profile_every == 0:
        parser.error("--profile-stages needs a positive --profile-every")
    if options.capture_wm_batches < 0 or ((options.debug_wm or options.capture_wm_batches or options.sync_after)
                                        and not options.aligned):
        parser.error("Diagnostic options require --aligned and a non-negative batch count")
    if options.sync_after and options.profile_every:
        parser.error("--sync-after requires --profile-every 0 to isolate the selected boundary")
    if (options.trace is None) != (options.trace_iteration is None):
        parser.error("--trace and --trace-iteration must be used together")
    if options.trace and (options.trace_iteration < 1 or options.trace.exists()
                          or not options.trace.parent.is_dir()
                          or options.trace.resolve() == options.profile.resolve()):
        parser.error("Use a new, distinct trace in an existing directory and a positive iteration")
    training_args = config_flags(options.config) if options.config else []
    if options.value_diagnostics:
        training_args.append("--value-diagnostics")
    training_args.extend(sys.argv[split + 1:])
    if options.lateral_wm_control:
        if options.dynamics_backend != "world_model" or not options.aligned or options.motion_estimation_config is None:
            parser.error("The lateral WM control requires the aligned V9 world_model backend")
        training_args.append("--lateral-wm-control")
    if options.dynamics_backend == "had":
        if not options.aligned or options.motion_estimation_config is None or options.imagination == "compiled":
            parser.error("HAD needs the aligned V9 stack and eager imagination")
        options.imagination = "eager"
        training_args.extend(("--dynamics-backend", "had"))
    if options.imagination != "config":
        training_args = [arg for arg in training_args if arg != "--compile-imagination"]
        if options.imagination == "compiled":
            training_args.append("--compile-imagination")
    options.accelerated = (options.execution != "reference" or options.precision != "fp32"
                           or options.compile_learning != "imagination"
                           or options.optimization_config is not None)
    if options.optimization_config is not None:
        options.optimization_config = options.optimization_config.resolve()
        if not options.optimization_config.is_file():
            parser.error("--optimization-config must name an existing JSON file")
        if (not options.aligned or options.execution != "queued"
                or options.compile_learning not in ("imagination", "all")
                or options.precision != "fp32"):
            parser.error(
                "Precision post-training requires --aligned, queued FP32 execution and "
                "compile-learning=imagination (eager WM/Critic) or all"
            )
    if options.motion_estimation_config is not None:
        options.motion_estimation_config = options.motion_estimation_config.resolve()
        if not options.motion_estimation_config.is_file() or options.optimization_config is None:
            parser.error("V9 requires an existing motion configuration and V8 optimization configuration")
        training_args.extend(("--motion-estimation-config", str(options.motion_estimation_config)))
    if options.checkpoint_seconds is not None:
        if (not options.aligned or options.motion_estimation_config is None or options.seconds is None
                or not 0 < options.checkpoint_seconds <= options.seconds):
            parser.error("--checkpoint-seconds requires aligned V9 and a positive interval within --seconds")
        training_args.extend(("--wall-seconds", str(options.seconds),
                              "--checkpoint-seconds", str(options.checkpoint_seconds)))
    if options.accelerated:
        if not options.aligned:
            parser.error("Acceleration options require --aligned")
        training_args.extend(("--execution", options.execution, "--precision", options.precision,
                              "--compile-learning", options.compile_learning))
    if options.aligned:
        if options.lateral_cap is not None:
            parser.error("The aligned baseline uses the reference command distribution")
        with aligned_source(options.reference, accelerated=options.accelerated,
                            optimization_config=options.optimization_config,
                            motion_estimation_config=options.motion_estimation_config,
                            dynamics_backend=options.dynamics_backend, lateral_wm_control=options.lateral_wm_control) as source:
            options.reference = source
            if options.optimization_config is not None:
                training_args.extend(("--precision-optimization-config",
                                      str(source / "precision_optimization_config.json")))
            run(options, training_args)
    else:
        run(options, training_args)


if __name__ == "__main__":
    main()
