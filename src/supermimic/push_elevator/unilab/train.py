"""Bounded RSL-RL PPO training, phase handover and checkpoint contract."""

import hashlib
import json
import math
import signal
import subprocess
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from ..ppo import SmokeRunner, runner_config
from ..scene import ROOT
from .env import OBS_WIDTHS
from .model import ASSET, JOINTS


def ppo_config(env, *, steps=None, epochs=5):
    task = env.unilab.task
    settings = task.cfg["ppo"]
    rollout = steps or settings["steps"]
    count = env.num_envs * rollout
    minibatch = min(settings["minibatch_size"], count)
    if count % minibatch:
        minibatch = math.gcd(count, minibatch)
    config = runner_config(rollout, learning_epochs=epochs, mini_batches=count // minibatch)
    config.update(save_interval=settings["save_interval"], check_for_nan=False)
    return config


def actor_contract():
    return {
        "observation": [[k, v] for k, v in OBS_WIDTHS.items()],
        "command": ["vx", "vy", "wz", "mode", "button_b_xyz", "normal_b_xyz", "distance", "leg"],
        "joints": list(JOINTS),
        "policy": "term-major-5x42-fixed-scale-silu-2048-1024-512-256-tanh12",
        "action": "loco-default-plus-0.25-softlimits; mani-asymmetric-joint-range-slew",
        "goal": "trigger-frame-student; current-frame-teacher; no-event-observation",
        "model": hashlib.sha256(ASSET.read_bytes()).hexdigest(),
    }


def training_contract(env, config):
    simulation = env.unilab
    task = simulation.task
    return {
        "actor": actor_contract(),
        "phase": simulation.phase,
        "backend": simulation.backend.backend_type,
        "worlds": env.num_envs,
        "step": simulation.physics_dt,
        "config": task.cfg,
        "scene": task.config["scene"],
        "training": task.config["training"],
        "grid": task.config["curriculum"],
        "reward": asdict(task.velocity_params.cfg),
        "bank": (
            hashlib.sha256(Path(simulation.bank_path).read_bytes()).hexdigest()
            if task.bank is not None
            else None
        ),
        "runtime": {
            "fixed_command": task.fixed_command,
            "full_start": task.full_start,
            "force_mani": task.force_mani,
            "fixed_reset": task.fixed_reset,
            "levels": list(task.mania.slopes),
        },
        "ppo": {"rollout": config["num_steps_per_env"], "algorithm": config["algorithm"]},
    }


def _phase_index(phase):
    return ("loco", "brace", "button").index(phase)


class CheckpointRunner(OnPolicyRunner):
    def __init__(self, env, config, log_dir=None):
        self.contract = training_contract(env, deepcopy(config))
        self.eval_gate = None
        super().__init__(
            env, config, log_dir=str(log_dir) if log_dir else None, device=str(env.device)
        )

    def save(self, path, infos=None):
        path = Path(path)
        task = self.env.unilab.task
        task.collect_curricula()
        metadata = {
            "contract": self.contract,
            "phase": self.env.unilab.phase,
            "velocity": task.velocity.state_dict(),
            "manipulation": task.mania.state_dict(),
            "next_iteration": self.current_learning_iteration + 1,
            "generator": task.generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.env.device)
            if self.env.device.type == "cuda"
            else None,
            "evaluation": self.eval_gate,
            "promotion_paused": task.velocity.paused,
            "infos": infos,
        }
        temp = path.with_suffix(path.suffix + ".tmp")
        super().save(str(temp), infos=metadata)
        temp.replace(path)

    def restore(self, path, *, actor_only=False, evaluation=False):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        meta = payload["infos"]
        saved = meta["contract"]
        if saved["actor"] != self.contract["actor"]:
            raise ValueError(
                "Actor contract mismatch. Historical weight mapping is explicit and unsupported here."
            )
        task = self.env.unilab.task
        if actor_only or evaluation:
            self.alg.load(payload, {"actor": True}, strict=True)
            if not evaluation:
                if _phase_index(saved["phase"]) > _phase_index(self.contract["phase"]):
                    raise ValueError("Phase inheritance must move forward")
                task.velocity.load_state_dict(meta["velocity"])
            return meta
        current = self.contract
        if saved["phase"] == current["phase"] == "loco":
            # Mani-only curriculum settings do not enter Phase I rollouts.
            saved, current = deepcopy(saved), deepcopy(current)
            saved["config"].pop("mani", None)
            current["config"].pop("mani", None)
        if saved != current:
            raise ValueError(
                "Resume requires identical phase, environment size and training contract"
            )
        self.alg.load(payload, None, strict=True)
        self.current_learning_iteration = meta["next_iteration"]
        task.velocity.load_state_dict(meta["velocity"])
        task.mania.load_state_dict(meta["manipulation"])
        task.generator.set_state(meta["generator"])
        torch.set_rng_state(meta["torch_rng"])
        if meta["cuda_rng"] is not None:
            torch.cuda.set_rng_state(meta["cuda_rng"], self.env.device)
        self.eval_gate = meta["evaluation"]
        # Curriculum windows and optimizer persist. Solver state is freshly
        # reset; previous per-world trajectories are deliberately not restored.
        self.env.unilab.reset()
        task.pending_loco.clear()
        task.pending_mani.clear()
        return meta


def smoke(env, output, *, updates=1, steps=8):
    ppo = ppo_config(env, steps=steps, epochs=1)
    runner = SmokeRunner(env, deepcopy(ppo), device=str(env.device))
    task = env.unilab.task
    actor = runner.alg.get_policy()
    initial = env.get_observations()
    with torch.inference_mode():
        action = actor(initial)
    results = {
        "phase": env.unilab.phase,
        "backend": env.cfg["backend"],
        "envs": env.num_envs,
        "observation": {name: list(x.shape) for name, x in initial.items()},
        "action_shape": list(action.shape),
        "updates": [runner.update_once() for _ in range(updates)],
    }
    if env.unilab.phase != "loco":
        results["button_max_displacement"] = float(task.displacement.abs().amax())
        results["button_triggers"] = int(task.target_triggered.sum())
    check = CheckpointRunner(env, deepcopy(ppo))
    check.alg.load(runner.alg.save(), None, strict=True)
    checkpoint = Path(output).with_suffix(".pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    check.save(checkpoint)
    reference = check.alg.get_policy()(env.get_observations())
    check.restore(checkpoint, evaluation=True)
    torch.testing.assert_close(check.alg.get_policy()(env.get_observations()), reference)
    results["checkpoint_reload"] = True
    results["overflow"] = int(env.unilab.overflow)
    if results["overflow"]:
        raise RuntimeError(f"Contact buffer overflow {results['overflow']:#x}")
    write_json(output, results)
    return results


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train(args, build, evaluate_gate):
    if args.iterations < 1 or args.minutes <= 0:
        raise ValueError("Specify positive iteration and wall time budgets")
    out = Path(args.log_dir)
    out.mkdir(parents=True, exist_ok=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write_json(out / "status.json", {"state": "running", "git_sha": git_sha, "phase": args.phase})
    started = time.monotonic()
    deadline = started + args.minutes * 60
    interrupted = False

    def stop(_signal, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    phase = "loco" if args.phase == "auto" else args.phase
    if args.resume and args.phase == "auto":
        phase = torch.load(args.resume, map_location="cpu", weights_only=True)["infos"]["phase"]
    remaining = args.iterations
    inherited = args.init_actor
    resume = args.resume
    previous = out / "progress.json"
    records = json.loads(previous.read_text()) if args.resume and previous.is_file() else []
    initial_records = len(records)

    while remaining > 0 and not interrupted and time.monotonic() < deadline:
        env = build(phase)
        work = out / phase
        work.mkdir(exist_ok=True)
        settings = ppo_config(env)
        runner = CheckpointRunner(env, settings, work)
        try:
            if resume:
                runner.restore(resume)
                resume = None
            elif inherited:
                runner.restore(inherited, actor_only=True)
                env.unilab.reset()
            write_json(work / "contract.json", {"git_sha": git_sha, **runner.contract})
            latest = work / "latest.pt"
            block = min(10, remaining)
            while remaining > 0 and not interrupted and time.monotonic() < deadline:
                block = min(block, remaining)
                runner.learn(block)
                runner.save(latest)
                runner.current_learning_iteration += 1
                remaining -= block
                task = env.unilab.task
                row = {
                    "phase": phase,
                    "completed_iteration": runner.current_learning_iteration,
                    "elapsed_seconds": time.monotonic() - started,
                    "stage": "ABC"[task.velocity.stage],
                    "loco_metrics": task.velocity.metrics,
                    "mani_metrics": task.mania.metrics,
                    "slope": task.mania.slopes[task.mania.level],
                    "checkpoint": str(latest),
                    "remaining_iterations": remaining,
                    "git_sha": git_sha,
                }
                records.append(row)
                write_json(out / "progress.json", records)
                ready = task.velocity.stage == 2 if phase == "loco" else task.mania.mastered
                if (
                    args.phase == "auto"
                    and phase != "button"
                    and ready
                    and not args.pause_promotion
                ):
                    gate = evaluate_gate(latest, phase)
                    runner.eval_gate = gate
                    write_json(work / "promotion_evaluation.json", gate)
                    if gate["passed"]:
                        inherited = latest
                        phase = ("loco", "brace", "button")[_phase_index(phase) + 1]
                        break
            else:
                break
        finally:
            env.unilab.close()

    if len(records) > initial_records:
        if not args.skip_final_eval:
            gate = evaluate_gate(records[-1]["checkpoint"], records[-1]["phase"])
            write_json(out / "final_evaluation.json", gate)
        write_json(
            out / "status.json",
            {
                "state": "stopped" if interrupted else "finished",
                "git_sha": git_sha,
                "last": records[-1],
            },
        )
