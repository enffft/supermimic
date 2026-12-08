"""Bounded RSL-RL PPO training, phase handover and checkpoint contract."""

import hashlib
import json
import math
import signal
import subprocess
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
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
        "schema": "teacher-per-world-v1",
        "actor": actor_contract(),
        "phase": simulation.phase,
        "backend": simulation.backend.backend_type,
        "worlds": env.num_envs,
        "step": simulation.physics_dt,
        "config": task.cfg,
        "seed": simulation.cfg.seed,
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
            "fixed_reset": task.fixed_reset,
            "levels": list(task.slopes),
            "mani_worlds": round(float(task.mode.sum())),
        },
        "ppo": {"rollout": config["num_steps_per_env"], "algorithm": config["algorithm"]},
    }


class CheckpointRunner(OnPolicyRunner):
    def __init__(self, env, config, log_dir=None):
        self.contract = training_contract(env, deepcopy(config))
        self.teacher_progress = None
        super().__init__(
            env, config, log_dir=str(log_dir) if log_dir else None, device=str(env.device)
        )

    def save(self, path, infos=None):
        path = Path(path)
        task = self.env.unilab.task
        metadata = {
            "contract": self.contract,
            "phase": self.env.unilab.phase,
            "curriculum": task.curriculum_state(),
            "teacher_progress": self.teacher_progress,
            "next_iteration": self.current_learning_iteration + 1,
            "generator": task.generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.env.device)
            if self.env.device.type == "cuda"
            else None,
            "infos": infos,
        }
        temp = path.with_suffix(path.suffix + ".tmp")
        super().save(str(temp), infos=metadata)
        temp.replace(path)

    def restore(self, path, *, actor_only=False, evaluation=False, loaded=None):
        payload = loaded if loaded is not None else read_checkpoint(path)
        meta = payload["infos"]
        saved = meta["contract"]
        if saved["actor"] != self.contract["actor"]:
            raise ValueError("Actor contract mismatch")
        if actor_only or evaluation:
            self.alg.load(payload, {"actor": True}, strict=True)
            return meta
        if saved.get("schema") != self.contract["schema"]:
            raise ValueError(
                "Old curriculum checkpoint. Use explicit --init-actor for inheritance."
            )
        if saved != self.contract:
            raise ValueError(
                "Resume requires identical phase, environment size and training contract"
            )
        self.alg.load(payload, None, strict=True)
        self.current_learning_iteration = meta["next_iteration"]
        self.teacher_progress = meta["teacher_progress"]
        task = self.env.unilab.task
        task.restore_curriculum(meta["curriculum"])
        task.generator.set_state(meta["generator"])
        torch.set_rng_state(meta["torch_rng"])
        if meta["cuda_rng"] is not None:
            torch.cuda.set_rng_state(meta["cuda_rng"], self.env.device)
        # Fresh physical worlds keep their saved assignment, slope and credit.
        self.env.unilab.reset()
        return meta


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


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


@dataclass
class TeacherProgress:
    pretrain_seconds: float
    budget_seconds: float
    loco_seconds: float = 0.0
    active_seconds: float = 0.0
    loco_updates: int = 0
    mani_updates: int = 0

    def __post_init__(self):
        if not (
            math.isfinite(self.budget_seconds) and 0 < self.pretrain_seconds < self.budget_seconds
        ):
            raise ValueError("Total training budget must be larger than the positive Loco budget")

    def next_phase(self):
        if self.loco_seconds < self.pretrain_seconds:
            return "loco"
        # The Loco budget can land inside an update. Reserve the first actual
        # mixed update even in deliberately tiny whole-update smoke budgets.
        if self.active_seconds < self.budget_seconds or self.mani_updates == 0:
            return "button"
        return None

    def update(self, phase, elapsed):
        self.active_seconds += elapsed
        if phase == "loco":
            self.loco_seconds += elapsed
            self.loco_updates += 1
        else:
            self.mani_updates += 1


class UpdateBoundary(Exception):
    """Leave the upstream learn loop after an update was fully applied."""


def run_stage(runner, phase, progress, on_update, stop_requested):
    started = time.monotonic()
    original_log = runner.logger.log

    def log_complete(**kwargs):
        nonlocal started
        if not all(math.isfinite(loss) for loss in kwargs["loss_dict"].values()):
            raise RuntimeError("PPO produced non-finite loss")
        approximate_update = max(time.monotonic() - started, 1e-6)
        remaining = (
            progress.pretrain_seconds - progress.loco_seconds
            if phase == "loco"
            else progress.budget_seconds - progress.active_seconds
        )
        kwargs["total_it"] = kwargs["it"] + max(1, math.ceil(remaining / approximate_update))
        original_log(**kwargs)
        elapsed = time.monotonic() - started
        started = time.monotonic()
        progress.update(phase, elapsed)
        runner.teacher_progress = asdict(progress)
        rate = runner.env.num_envs * runner.cfg["num_steps_per_env"] / elapsed
        writer = runner.logger.writer
        if writer is not None:
            writer.add_scalar("performance/transitions_per_second", rate, kwargs["it"])
        done = stop_requested() or progress.next_phase() != phase
        on_update(rate, done)
        if done:
            raise UpdateBoundary

    runner.logger.log = log_complete
    try:
        # Upstream RSL-RL owns rollouts, GAE, optimizer and loss logging.
        runner.learn(1_000_000)
    except UpdateBoundary:
        pass
    finally:
        runner.logger.log = original_log
        if runner.logger.writer is not None:
            runner.logger.stop_logging_writer()


def train(args, build, defaults):
    out = Path(args.log_dir)
    if not args.resume and (out / "status.json").exists():
        raise FileExistsError("Select a new run directory or explicitly resume its checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    saved = read_checkpoint(args.resume) if args.resume else None
    if saved is None:
        progress = TeacherProgress(
            60
            * (
                defaults["loco_pretrain_minutes"]
                if args.loco_pretrain_minutes is None
                else args.loco_pretrain_minutes
            ),
            60
            * (
                defaults["total_training_minutes"]
                if args.total_training_minutes is None
                else args.total_training_minutes
            ),
        )
    else:
        meta = saved["infos"]
        if (
            meta["contract"].get("schema") != "teacher-per-world-v1"
            or meta["teacher_progress"] is None
        ):
            raise ValueError("Checkpoint has no timed Teacher state. Use explicit --init-actor.")
        data = dict(meta["teacher_progress"])
        if args.loco_pretrain_minutes is not None and not math.isclose(
            args.loco_pretrain_minutes * 60, data["pretrain_seconds"]
        ):
            raise ValueError("Resuming cannot change the original Loco pretraining budget")
        if args.total_training_minutes is not None:
            data["budget_seconds"] = args.total_training_minutes * 60
        progress = TeacherProgress(**data)

    interrupted = False

    def stop(_signal, _frame):
        nonlocal interrupted
        interrupted = True

    old_int = signal.signal(signal.SIGINT, stop)
    old_term = signal.signal(signal.SIGTERM, stop)
    previous = out / "progress.json"
    records = json.loads(previous.read_text()) if args.resume and previous.is_file() else []
    inherited = args.init_actor
    try:
        while (phase := progress.next_phase()) is not None and not interrupted:
            work = out / phase
            work.mkdir(exist_ok=True)
            latest = work / "latest.pt"
            if saved is not None and saved["infos"]["phase"] != phase:
                # At the timed handover, reconstruct the same RNG boundary as
                # uninterrupted training before the new Critic is initialized.
                torch.set_rng_state(saved["infos"]["torch_rng"])
                if saved["infos"]["cuda_rng"] is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state(saved["infos"]["cuda_rng"])
            env = build(phase)
            try:
                runner = CheckpointRunner(env, ppo_config(env), work)
                if saved is not None:
                    runner.restore(
                        args.resume, actor_only=saved["infos"]["phase"] != phase, loaded=saved
                    )
                    saved = None
                elif inherited:
                    runner.restore(inherited, actor_only=True)
                runner.teacher_progress = asdict(progress)
                write_json(
                    work / "contract.json",
                    {"git_sha": git_sha, **runner.contract, "teacher_plan": asdict(progress)},
                )

                def record(rate, boundary):
                    update = runner.current_learning_iteration + 1
                    state = {
                        "phase": phase,
                        "stage_updates": update,
                        **asdict(progress),
                        "git_sha": git_sha,
                        "checkpoint": str(latest),
                        "performance/transitions_per_second": rate,
                        **env.unilab.task.metrics,
                    }
                    if boundary or update == 1 or update % runner.cfg["save_interval"] == 0:
                        runner.save(latest)
                        records.append(state)
                        write_json(previous, records)
                    write_json(out / "status.json", {"state": "running", **state})

                if not interrupted:
                    run_stage(runner, phase, progress, record, lambda: interrupted)
                inherited = latest
            finally:
                env.unilab.close()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    last = records[-1] if records else {"phase": saved["infos"]["phase"] if saved else None}
    result = {**last, **asdict(progress), "state": "stopped" if interrupted else "finished"}
    write_json(out / "status.json", result)
    return result
