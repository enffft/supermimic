"""Measure actual UniLab physics and RSL PPO independently."""

import resource
import statistics
import subprocess
import threading
import time
from copy import deepcopy

import torch

from ..ppo import SmokeRunner
from .train import ppo_config


def benchmark(env, steps):
    simulation = env.unilab
    gpu = env.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(env.device)
    gpu_samples = []
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            try:
                result = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                ).splitlines()[0]
                gpu_samples.append(tuple(int(v.strip()) for v in result.split(",")))
            except (OSError, subprocess.SubprocessError, ValueError):
                return
            stop.wait(0.25)

    sampler = threading.Thread(target=watch, daemon=True)
    if gpu:
        sampler.start()

    def sync():
        if gpu:
            torch.cuda.synchronize(env.device)

    obs = env.get_observations()
    shots = {
        "physics_steps": steps * simulation.cfg.sim_substeps,
        "envs": env.num_envs,
        "phase": simulation.phase,
    }
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    try:
        for _ in range(6):
            env.step(actions)
        controls = simulation._control.clone()
        sync()
        start = time.perf_counter()
        for _ in range(steps):
            simulation.backend.step_tensor(controls, nsteps=simulation.cfg.sim_substeps)
            simulation._record_overflow()
        sync()
        elapsed = time.perf_counter() - start
        shots["physics_steps_per_s"] = shots["physics_steps"] * env.num_envs / elapsed
        start = time.perf_counter()
        simulation.reset()
        sync()
        shots["full_reset_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        simulation.reset(torch.arange(max(1, env.num_envs // 16), device=env.device))
        sync()
        shots["selected_reset_ms"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        for _ in range(steps):
            obs, rew, _, _ = env.step(actions)
        sync()
        shots["environment_transitions_per_s"] = (
            steps * env.num_envs / (time.perf_counter() - start)
        )
        ppo = ppo_config(env)
        runner = SmokeRunner(env, deepcopy(ppo), device=str(env.device))
        sync()
        start = time.perf_counter()
        update = runner.update_once()
        sync()
        elapsed = time.perf_counter() - start
        shots.update(
            ppo_seconds=elapsed,
            ppo_transitions_per_s=update["transitions"] / elapsed,
            ppo_minibatches=ppo["algorithm"]["num_mini_batches"],
            ppo_losses=update["losses"],
            finite=all(bool(torch.isfinite(v).all()) for v in (*obs.values(), rew)),
            overflow=int(simulation.overflow),
            host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )
        if gpu:
            graph = simulation.backend.get_tensor_runtime_diagnostics()["cuda_graph"]
            shots.update(
                cuda_graph=graph.enabled,
                cuda_graph_disabled_reason=graph.disable_reason,
                gpu_torch_allocated_mib=torch.cuda.max_memory_allocated(env.device) / 2**20,
                gpu_torch_reserved_mib=torch.cuda.max_memory_reserved(env.device) / 2**20,
            )
    finally:
        stop.set()
        if gpu:
            sampler.join()
    if gpu_samples:
        shots.update(
            mean_gpu_pct=statistics.mean(v for v, _ in gpu_samples),
            gpu_driver_peak_mib=max(v for _, v in gpu_samples),
            gpu_samples=len(gpu_samples),
        )
    return shots
