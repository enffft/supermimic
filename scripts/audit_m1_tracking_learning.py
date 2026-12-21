#!/usr/bin/env python3
"""Audit pure-PD SuperMimic numerical parity and profile a fixed real Replay sample."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.dynamic_priors import servo_parameters
from supermimic.sugarv2.tracking_control import new_pd_actor
from supermimic.sugarv2.tracking_imagination import ImaginationState, TrackingImagination
from supermimic.sugarv2.tracking_model_learning import TrackingLearner, fit_world_model
from supermimic.sugarv2.tracking_model_replay import TrackingReplay
from supermimic.sugarv2.tracking_model_train import MODEL_CONTRACT, bank_on, compile_kernel
from supermimic.sugarv2.tracking_reward import REWARD_CONFIGS, ReferenceTrackingReward
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel, world_model_step


def difference(a, b):
    if not a.is_floating_point():
        return {"different": int((a != b).sum())}
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    delta = (a - b).abs()
    return {
        "max_abs": float(delta.max()),
        "relative_l2": float(delta.norm() / a.norm().clamp_min(1e-15)),
    }


def vector(values):
    return torch.cat([x.detach().flatten() for x in values])


def compare_actor(learner, seed, compiled, horizon):
    actor, target, imagination = learner.actor, learner.target, learner.imagination
    params = list(actor.parameters())
    initial = {name: p.detach().clone() for name, p in actor.state_dict().items()}
    values = []
    for fn in (imagination.step, compiled):
        imagination.step_fn = fn
        o = torch.optim.Adam(params, lr=6e-5)
        reward, terminal, features, targets, survival = imagination.rollout(
            seed, target, horizon, 0.99, 0.95
        )
        loss = -(reward + terminal)
        loss.backward()
        gradient = vector(p.grad for p in params)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        torch.nn.utils.clip_grad_value_(params, 0.1)
        o.step()
        values.append(
            (
                torch.stack((reward, terminal)),
                features,
                targets,
                survival,
                gradient,
                vector(p - initial[n] for n, p in actor.named_parameters()),
                vector(s["exp_avg"] for s in o.state.values()),
                vector(s["exp_avg_sq"] for s in o.state.values()),
            )
        )
        actor.load_state_dict(initial)
        actor.zero_grad(set_to_none=True)
    return {
        name: difference(a, b)
        for name, a, b in zip(
            (
                "objective",
                "critic_features",
                "td_lambda",
                "survival",
                "gradient",
                "adam_delta",
                "adam_m",
                "adam_v",
            ),
            *values,
            strict=True,
        )
    }


def compare_steps(imagination, seed, compiled):
    initial = ImaginationState(*(seed[name] for name in ImaginationState._fields))
    baseline = candidate = initial
    eager_alive = compiled_alive = torch.ones_like(seed["clip"], dtype=torch.bool)
    rows = []
    for index in range(32):
        left = imagination.step(baseline, seed["clip"], eager_alive, initial)
        right = compiled(candidate, seed["clip"], compiled_alive, initial)
        same_input = compiled(baseline, seed["clip"], eager_alive, initial) if index == 0 else None
        values = {}
        for label, a, b in zip(
            ("reward", "continuation", "critic_input", "motor", "hard_alive"),
            left[1:], right[1:], strict=True
        ):
            values[label] = difference(a, b)
        row = {
            "step": index + 1,
            **values,
            **{
                label: difference(a, b)
                for label, a, b in zip(ImaginationState._fields, left[0], right[0], strict=True)
            },
        }
        if same_input is not None:
            row["same_input_reward"] = difference(left[1], same_input[1])
        # Match forward values without keeping graphs alive for this trace.
        baseline = ImaginationState(*(x.detach() for x in left[0]))
        candidate = ImaginationState(*(x.detach() for x in right[0]))
        eager_alive, compiled_alive = left[-1], right[-1]
        rows.append(row)
    return rows


def profiled(learner, seed, windows, micro):
    imagination = learner.imagination
    module = "supermimic.sugarv2.tracking_imagination"
    stages = (
        ("conditions", imagination, "condition"),
        ("encoder", learner.actor.encoder, "forward"),
        ("history_decoder", learner.actor.decoder, "logits"),
        ("motor_mapping", module, "execute_teacher"),
        ("world_model", learner.model, "forward"),
        ("velocity_integration", learner.model, "predict"),
        ("tcp_fk", type(learner.model.kinematics), "__call__"),
        ("wheel_kinematics", imagination.bank, "wheel_contact"),
        ("reward", imagination.reward, "evaluate"),
        ("phase_update", imagination.bank, "interaction"),
    )

    dispatch = {}

    def timed(fn, name):
        def wrapped(*args, **kwargs):
            started = perf_counter()
            with torch.profiler.record_function(name):
                result = fn(*args, **kwargs)
            dispatch[name] = dispatch.get(name, 0.0) + (perf_counter() - started) * 1000
            return result

        return wrapped

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with ExitStack() as hooks:
        for name, obj, method in stages:
            if isinstance(obj, str):
                import importlib

                obj = importlib.import_module(obj)
            hooks.enter_context(patch.object(obj, method, timed(getattr(obj, method), name)))
        # Capturing the full eager H32 operator trace can exhaust host RAM.
        # Profile attribution over one complete step, then stage-time H32/H8.
        learner.model.requires_grad_(False)
        current = ImaginationState(*(seed[name] for name in ImaginationState._fields))
        for _ in range(3):
            imagination.step(current, seed["clip"])[1].mean().backward()
            learner.actor.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dispatch.clear()
        with torch.profiler.profile(activities=activities) as profile:
            _, reward, _, _, _ = imagination.step(current, seed["clip"])
            with torch.profiler.record_function("single_step_backward"):
                reward.mean().backward()
        learner.actor.zero_grad(set_to_none=True)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    events[0].record()
    reward, final, *_ = imagination.rollout(seed, learner.target, 32, 0.99, 0.95)
    events[1].record()
    (reward + final).backward()
    events[2].record()
    torch.nn.utils.clip_grad_norm_(learner.actor.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(learner.actor.parameters(), 0.1)
    learner.optimizers["actor"].step()
    events[3].record()
    learner.model.requires_grad_(True)
    fit_world_model(learner.model, learner.optimizers["world_model"], windows, micro)
    events[4].record()
    events[-1].synchronize()
    phase_ms = {
        name: events[index].elapsed_time(events[index + 1])
        for index, name in enumerate(
            ("h32_forward", "h32_backward", "actor_optimizer", "h8_update")
        )
    }
    ranges = {
        e.key: {
            "cpu_dispatch_ms": dispatch.get(e.key),
            "cpu_self_ms": e.self_cpu_time_total / 1000,
            "cuda_total_ms": e.device_time_total / 1000,
            "calls": e.count,
        }
        for e in profile.key_averages()
        if e.key in {x[0] for x in stages} | {"single_step_backward"}
    }
    kernels = [e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return {
        "ranges": ranges,
        "phase_ms": phase_ms,
        "cuda_events": len(kernels),
        "cuda_event_ms_sum": sum(e.time_range.elapsed_us() for e in kernels) / 1000,
        "cuda_launches": sum(
            e.count for e in profile.key_averages() if e.key == "cudaLaunchKernel"
        ),
    }


def audit(args, lane, saved):
    device = torch.device("cuda")
    lane.bank.reference_gripper = True
    bank = bank_on(lane.bank, device)
    actor = new_pd_actor(bank.execution_spec, device)
    model = TrackingWorldModel(
        bank.execution_spec, lane.floor, TcpKinematics(lane, device), joint_limits=True
    ).to(device)
    reward = ReferenceTrackingReward(lane, REWARD_CONFIGS[args.reward_version])
    reward.bank = bank
    imagination = TrackingImagination(bank, actor, model, reward)
    learner = TrackingLearner(imagination, SimpleNamespace(actor_lr=6e-5), device)
    for name, nn in learner.models.items():
        nn.load_state_dict(saved["models"][name])
    replay = TrackingReplay(
        saved["configuration"]["replay_frames"],
        saved["configuration"]["envs"],
        model.motor_center.cpu(),
        model.motor_scale.cpu(),
        lane.floor,
    )
    replay.clock = saved["replay"]["clock"]
    replay.data = saved["replay"]["data"]
    generator = torch.Generator().manual_seed(73)
    count = args.micro
    tick = perf_counter()
    raw = replay.sample_actor(count, replay.actor_candidates(), generator)
    wm_count = args.wm_micro or count
    windows = replay.sample_world_model(wm_count, 8, generator)
    sampled = perf_counter()
    seed = {key: tensor.to(device) for key, tensor in raw.items()}
    batch = {key: tensor.to(device) for key, tensor in windows.items()}
    torch.cuda.synchronize()
    transfer = perf_counter() - sampled
    report = {"sample_ms": (sampled - tick) * 1000, "transfer_ms": transfer * 1000, "micro": count}
    servo = lane.model
    _, ids, kp, kd = servo_parameters(servo)
    report["actuators"] = {
        "names": [servo.actuator(int(i)).name for i in ids],
        "gainprm": servo.actuator_gainprm[ids].tolist(),
        "biasprm": servo.actuator_biasprm[ids].tolist(),
        "ctrlrange": servo.actuator_ctrlrange[ids].tolist(),
        "forcerange": servo.actuator_forcerange[ids].tolist(),
        "kp_or_kv": kp.tolist(),
        "kd_or_kv": kd.tolist(),
        "dt_physics": servo.opt.timestep,
        "substeps": lane.decimation,
        "finger_targets_symmetric": True,
    }
    if args.profile:
        report["profile"] = profiled(learner, seed, batch, wm_count)
        return report
    compiled = compile_kernel(imagination.step, preserve_rounding=True)
    model.requires_grad_(False)
    report["actor"] = {
        horizon: compare_actor(learner, seed, compiled, horizon) for horizon in (1, 8, 32)
    }
    report["trace"] = compare_steps(imagination, seed, compiled)
    model.requires_grad_(True)
    wm_results = []
    for step in (world_model_step, compile_kernel(world_model_step, preserve_rounding=True)):
        opt = torch.optim.Adam(model.parameters(), lr=2e-4)
        metrics, norm = fit_world_model(model, opt, batch, wm_count, step)
        wm_results.append(
            (
                metrics,
                norm,
                vector(p.grad for p in model.parameters()),
                vector(
                    p - saved["models"]["world_model"][n].to(device)
                    for n, p in model.named_parameters()
                ),
            )
        )
        model.load_state_dict(saved["models"]["world_model"])
    report["wm"] = {
        name: difference(a, b)
        for name, a, b in zip(
            ("losses_si", "gradient_before_clip_norm", "gradient_clipped", "adam_delta"),
            *wm_results,
            strict=True,
        )
    }
    from torch._dynamo.utils import counters

    report["dynamo"] = {key: dict(counters[key]) for key in ("stats", "graph_break", "inductor")}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--micro", type=int, default=1024)
    parser.add_argument("--wm-micro", type=int, help="Size of the fixed H8 sample")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--reward-version", choices=tuple(REWARD_CONFIGS), default="baseline")
    args = parser.parse_args()
    if args.micro < 1 or (args.wm_micro is not None and args.wm_micro < 1):
        parser.error("Microbatches must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    checkpoint = args.checkpoint / "state.pt" if args.checkpoint.is_dir() else args.checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if saved["contract"]["model_contract"] != MODEL_CONTRACT:
        raise ValueError("Audit requires a pure-PD checkpoint")
    cfg = saved["configuration"]
    scene = assets(Path(cfg["controller"]))
    from supermimic.sugarv2.command_latent_rollout import balanced_layouts

    paths = [
        Path(row["path"])
        for row in balanced_layouts(Path(cfg["clean"]), "train", cfg["per_count"], cfg["seed"])
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    lane = scene.open(paths, args.output / "scene.xml", cfg["cpus"], replicas=1, with_tables=False)
    try:
        report = audit(args, lane, saved)
        (args.output / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    finally:
        lane.close()


if __name__ == "__main__":
    main()
