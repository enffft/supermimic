"""Measure feedforward latency and frozen PPO collection throughput."""

from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from supermimic.sugarv2.dynamic_ppo import PPOConfig, PPOCritic, sample_action
from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward
from supermimic.sugarv2.dynamic_train import checkpoint, collect, from_index
from supermimic.sugarv2.learned_dynamics import (
    DynamicsNetwork,
    DynamicsRuntime,
    physical_proprioception,
)
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_rollout import Demonstrations


def latency(model, observation):
    device = observation.device
    repeats = 100 if device.type == "cuda" else 300
    for _ in range(10):
        model.limited(observation)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(repeats):
            model.limited(observation)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds.append((perf_counter() - start) / repeats)
    return median(seconds) * 1000


@torch.inference_mode()
def benchmark(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    controller = Demonstrations(args.controller, "cpu")
    saved = checkpoint(args.controller)
    critic = PPOCritic().eval()
    critic.load_state_dict(saved["critic"])
    ppo = PPOConfig(**saved["metadata"]["ppo"])
    paths = [path for bank in args.bank for path in from_index(bank)]
    lane = controller.open(paths, args.output / "scene.xml", args.cpus, replicas=args.envs)
    bank = lane.bank
    spec = bank.execution_spec
    state = lane.state()
    gate, clip, frame = lane.gate, lane.reference, lane.frame
    condition = bank.actor_condition(state, lane.last, clip, frame, gate)
    logits = controller.actor(*condition)
    standard = bank.execute(logits, clip, frame, gate=gate, state=state)
    torque, valid = bank.fixed_feedforward(clip, bank.command_frame(clip, frame, gate))
    supplied = bank.execute(
        logits,
        clip,
        frame,
        gate=gate,
        state=state,
        feedforward=torch.where(valid[:, None], torque, 0.0),
    )
    torch.testing.assert_close(supplied, standard, rtol=0, atol=0)

    obs = physical_proprioception(state)
    rows = args.envs * args.steps
    results = {"envs": args.envs, "steps": args.steps, "table_motor23_max_error": 0.0, "models": {}}
    try:
        for path in [None, *args.weights]:
            compensation = None
            if path is not None:
                model, _ = DynamicsNetwork.load(path, "cpu", kp=spec.kp)
                window = obs[:, None].expand(-1, model.frames, -1).contiguous()
                gpu, _ = DynamicsNetwork.load(path, "cuda", kp=spec.kp)
                gpu_input = window.cuda()
                difference = (gpu.limited(gpu_input)[0].cpu() - model.limited(window)[0]).abs()
                torch.testing.assert_close(
                    gpu.limited(gpu_input)[0].cpu(), model.limited(window)[0], rtol=2e-5, atol=2e-4
                )
                result = {
                    "single_env_cpu_ms": latency(model, window[:1]),
                    "batched_gpu_ms": latency(gpu, gpu_input),
                    "gpu_batch": len(window),
                    "cpu_gpu_max_nm": float(difference.max()),
                }

                key = Path(path).parent.name
            else:
                key, result = "table_b", {}
            times = []
            for trial in range(args.repeats + 1):
                if path is not None:
                    compensation = DynamicsRuntime(model)
                lane.rng.manual_seed(args.seed)
                lane.reset(
                    lane.rows,
                    reference=lane.rows % len(paths),
                    frame=torch.zeros_like(lane.rows),
                    jitter=False,
                )
                rng = torch.Generator().manual_seed(args.seed)
                std = ppo.exploration("cpu")
                reward = PhysicalTeacherReward(lane, controller.config.reward)

                def sampler(mean, std=std, rng=rng):
                    return sample_action(mean, std, rng)

                started = perf_counter()
                collect(
                    lane,
                    controller.actor,
                    critic,
                    args.steps,
                    None,
                    controller.config.reward,
                    ppo_sample=sampler,
                    physical_reward=reward,
                    feedforward=compensation,
                )
                if trial:
                    times.append(perf_counter() - started)
            result.update({"sampling_seconds": times, "steps_per_s": rows / median(times)})
            results["models"][key] = result
            print(key, result, flush=True)
    finally:
        lane.close()
    write_json(args.output / "benchmark.json", results)
