"""Bounded SuperMimic training and reproducible checkpoint management."""

import hashlib
import json
import signal
import subprocess
import time
from copy import deepcopy
from pathlib import Path

import torch

from .configuration_bank import TaskKey
from .replay import Replay
from .scene import CONFIGS, load_config
from .teacher import load_historical_actor, make_actor
from .trainer import Learner, synchronize, validate_model
from .unilab.collector import Collector
from .unilab.env import DEFAULT_BANK, make_env, read_settings
from .unilab.model import ASSET
from .world_model import ImpulseWorldModel

SCHEMA = 1
ALGORITHM = "go2_terrain_grounded_impulse_bptt"
LOW_BUTTON_CONFIG = CONFIGS / "low_button_preview.yaml"
LOW_BUTTON_BANK = DEFAULT_BANK.parent / "low_button_preview" / DEFAULT_BANK.name


def source_revision():
    root = Path(__file__).resolve().parents[3]
    return {
        "commit": subprocess.check_output(
            ("git", "-C", str(root), "rev-parse", "HEAD"), text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(
                ("git", "-C", str(root), "status", "--porcelain"), text=True
            ).strip()
        ),
    }


def read_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != SCHEMA or payload.get("algorithm") != ALGORITHM:
        raise ValueError("Expected a compatible Terrain-Grounded Go2 checkpoint")
    payload["resolved"].setdefault("diagnostic_brace_reset", False)
    return payload


def restore_actor(path, device, joint_names, legacy=False):
    actor = make_actor().to(device)
    if legacy:
        provenance = load_historical_actor(actor, path, joint_names)
        return actor, provenance, 0.0
    checkpoint = read_checkpoint(path)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    return actor, checkpoint["provenance"], checkpoint["alpha"]


def _resolved(cfg, args, bank_path):
    with bank_path.open("rb") as handle:
        bank = hashlib.file_digest(handle, "sha256").hexdigest()
    environment = read_settings()
    guided = args.phase == "approach_brace"
    training = dict(cfg)
    if not guided:
        environment.pop("approach", None)
        training.pop("approach_brace", None)
    scene = load_config(LOW_BUTTON_CONFIG if getattr(args, "low_buttons", False) else None)
    result = {
        "training": training,
        "environment": environment,
        "scene": scene,
        "backend": args.backend,
        "worlds": args.envs,
        "initial_slope": args.slope if args.slope is not None else scene["curriculum"]["slopes"][0],
        "diagnostic_brace_reset": args.diagnostic_brace_reset,
        "robot_sha256": hashlib.sha256(ASSET.read_bytes()).hexdigest(),
        "bank_sha256": bank,
    }
    if guided:
        result["guided_brace"] = True
        result["fixed_slope"] = args.slope
    return result


def _write(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


class OnlineTraining:
    def __init__(self, args, cfg):
        self.cfg, self.args = cfg, args
        self.low_buttons = getattr(args, "low_buttons", False)
        self.bank_path = args.bank or (LOW_BUTTON_BANK if self.low_buttons else DEFAULT_BANK)
        self.resolved = _resolved(cfg, args, self.bank_path)
        self.env = self.collector = self.replay = self.learner = None
        self.phase = args.phase
        self.elapsed = self.loco_elapsed = self.mixed_elapsed = 0.0
        self.updates = self.phase_updates = self.fresh_updates = 0
        self.provenance = None
        self.pending_stop = False
        self.actor_ready = False
        self.ready_groups = {}
        self.heldout_nse = {}
        self.mani_actor_updates = self.ramp_updates = self.wm_skips = 0
        self.guide_counts = (0.0, 0.0, 0.0, 0.0)
        self.safe_to_expand = False
        self.dir = args.log_dir
        self.git = source_revision()
        self.resume = read_checkpoint(args.resume) if args.resume else None
        self.brace_init = getattr(args, "brace_from_loco", None)
        if self.resume is not None:
            if self.resume["resolved"] != self.resolved:
                raise ValueError(
                    "Resume requires the same resolved settings and environment contract"
                )
            for field in (
                "phase",
                "elapsed",
                "loco_elapsed",
                "mixed_elapsed",
                "updates",
                "phase_updates",
                "provenance",
            ):
                setattr(self, field, self.resume[field])

        if self.resume is not None and self.phase == "approach_brace":
            self.mani_actor_updates = self.resume["mani_actor_updates"]
            self.ramp_updates = self.resume["ramp_updates"]
            self.wm_skips = self.resume["wm_skips"]

    def _initialize_brace(self):
        path = self.brace_init
        source = read_checkpoint(path)
        if source["phase"] != "loco" or self.phase != "approach_brace":
            raise ValueError("Bracing finetune requires a locomotion checkpoint")
        old = source["resolved"]
        if old["robot_sha256"] != self.resolved["robot_sha256"]:
            raise ValueError("Incompatible bracing initialization robot")
        # A pure Loco source never looks up a bank row. Validate its scene
        # contract while allowing the current bank to add terrain levels.
        original, current = deepcopy(old["scene"]), deepcopy(self.resolved["scene"])
        old_course, new_course = original["curriculum"], current["curriculum"]
        old_slopes, new_slopes = old_course.pop("slopes"), new_course.pop("slopes")
        old_course.pop("successes_per_level", None)
        new_course.pop("successes_per_level")
        original["training"].pop("approach_brace_reward", None)
        current["training"].pop("approach_brace_reward")
        # Button placement is unused by pure locomotion and may change when
        # initializing the low-button course. Resume compares the full scene.
        if self.low_buttons:
            for scene in (original, current):
                scene["scene"].pop("button_surface_distance")
                for key in ("nominal_surface_distance", "button_surface_distances", "auxiliary_distances"):
                    scene["curriculum"].pop(key)
        if original != current or [s for s in new_slopes if s in old_slopes] != old_slopes:
            raise ValueError("Incompatible bracing initialization scene or terrain levels")
        for k in ("wm_widths", "response_rank"):
            if old["training"][k] != self.cfg[k]:
                raise ValueError(f"Incompatible model architecture field {k}")
        for k in ("sim_dt", "mani_sim_dt", "control_dt"):
            if old["environment"][k] != self.resolved["environment"][k]:
                raise ValueError(f"Incompatible timestep field {k}")
        for name in ("actor", "wm", "critic", "opt_actor", "opt_wm"):
            getattr(self.learner, name).load_state_dict(source[name])
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        self.provenance = {
            "kind": "bracing_finetune",
            "path": str(path.resolve()),
            "sha256": digest,
            "source_updates": source["updates"],
            "source_git": source["git"],
            "source_loco_elapsed": source["loco_elapsed"],
            "source_bank_sha256": old["bank_sha256"],
            "inherited": ["actor", "wm", "wm_normalization", "critic", "opt_actor", "opt_wm"],
            "reset": ["opt_critic", "replay", "curriculum", "elapsed", "action_ramp"],
        }

    def open(self):
        args, cfg = self.args, self.cfg
        env_kwargs = {}
        if args.diagnostic_brace_reset or (self.phase != "loco" and args.slope is not None):
            env_kwargs["fixed_key"] = TaskKey(
                self.resolved["initial_slope"],
                self.resolved["scene"]["curriculum"]["nominal_surface_distance"],
                0.0,
                "FL",
            )
        if args.diagnostic_brace_reset:
            env_kwargs.update(reset_kind=2, full_start=True)
        self.env = make_env(
            backend_type=args.backend,
            num_envs=args.envs,
            seed=cfg["seed"],
            phase="button" if self.phase == "mixed" else self.phase,
            slope=args.slope,
            impulse_sensors=True,
            config=self.resolved["scene"],
            bank_path=self.bank_path,
            **env_kwargs,
        )
        try:
            self._configure_backend()
        except BaseException:
            self.close()
            raise

    def _configure_backend(self):
        env, args, cfg = self.env, self.args, self.cfg
        if self.learner is None:
            policy = make_actor().to(env.device)
            if args.historical_actor:
                self.provenance = load_historical_actor(
                    policy, args.historical_actor, _joint_names()
                )
            elif args.actor_only:
                policy, self.provenance, _ = restore_actor(
                    args.actor_only, env.device, _joint_names()
                )
            wm = ImpulseWorldModel(env.device, env.step_dt, cfg["wm_widths"], cfg["response_rank"])
            if args.init_model:
                source = read_checkpoint(args.init_model)
                source_cfg = source["resolved"]["training"]
                if any(cfg[key] != source_cfg[key] for key in ("wm_widths", "response_rank")):
                    raise ValueError("World Model initialization requires compatible architecture")
                wm.load_state_dict(source["wm"], strict=True)
            self.learner = Learner(policy, wm, cfg, env.device)
            if self.brace_init is not None:
                self._initialize_brace()
        if self.resume is not None:
            self.env.task.restore_curriculum(self.resume["curriculum"])
            self.env.task.generator.set_state(self.resume["task_rng"])
            torch.set_rng_state(self.resume["torch_rng"])
            if env.device.type == "cuda":
                torch.cuda.set_rng_state(self.resume["cuda_rng"], device=env.device)
            for key in ("actor", "critic", "wm", "opt_actor", "opt_critic", "opt_wm"):
                getattr(self.learner, key).load_state_dict(self.resume[key])
        self.collector = Collector(
            env,
            self.learner.actor,
            cfg["execution"],
            randomization=cfg["execution"]["randomization"],
        )
        if self.resume is not None:
            self.collector.physical[:, 13:] = self.resume["com_offset"].to(env.device)
            self.resume = None
        self.replay = Replay(cfg["replay_steps"], args.envs, env.device)
        self.env.task.mani_action_alpha = self.alpha()
        env.reset()
        if env.task.guided:
            self.guide_counts = self._episode_counts()
        self.fresh_updates = 0
        self.actor_ready = False

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def alpha(self):
        if self.phase == "approach_brace":
            if not self.ramp_updates:
                return 0.0
            cfg = self.cfg["approach_brace"]
            portion = min(1.0, (self.ramp_updates - 1) / cfg["ramp_actor_updates"])
            return cfg["initial_alpha"] + (1.0 - cfg["initial_alpha"]) * portion
        minutes = self.cfg["teacher"]["mani_action_ramp_minutes"]
        if self.phase == "loco":
            return 0.0
        return min(1.0, self.mixed_elapsed / (minutes * 60)) if minutes else 1.0

    def request_stop(self, *_):
        self.pending_stop = True

    def checkpoint(self):
        env, learner = self.env, self.learner
        payload = {
            "schema": SCHEMA,
            "algorithm": ALGORITHM,
            "resolved": self.resolved,
            "git": self.git,
            "phase": self.phase,
            "elapsed": self.elapsed,
            "loco_elapsed": self.loco_elapsed,
            "mixed_elapsed": self.mixed_elapsed,
            "updates": self.updates,
            "phase_updates": self.phase_updates,
            "alpha": self.alpha(),
            "mani_actor_updates": self.mani_actor_updates,
            "ramp_updates": self.ramp_updates,
            "wm_skips": self.wm_skips,
            "curriculum": env.task.curriculum_state(),
            "torch_rng": torch.get_rng_state(),
            "task_rng": env.task.generator.get_state(),
            "cuda_rng": torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None,
            "com_offset": self.collector.physical[:, 13:].cpu(),
            "provenance": self.provenance,
            "replay_saved": False,
            "physics_state_saved": False,
        }
        for key in ("actor", "critic", "wm", "opt_actor", "opt_critic", "opt_wm"):
            payload[key] = getattr(learner, key).state_dict()
        _write(self.dir / "checkpoint.pt", payload)
        _write(self.dir / f"{self.phase}_checkpoint.pt", payload)

    def collect(self, count, *, mode="actor"):
        env, replay, learner = self.env, self.replay, self.learner
        synchronize(env.device)
        begin = time.monotonic()
        for _ in range(count):
            override = None
            if mode == "zero":
                override = torch.zeros_like(env.task.action)
            elif mode == "random":
                override = torch.rand_like(env.task.action) * 2 - 1
            transition = self.collector.step(noise=mode == "actor", override_action=override)
            replay.append(transition)
        synchronize(env.device)
        seconds = time.monotonic() - begin
        if int(env.overflow):
            raise RuntimeError(f"MJWarp contact capacity overflow mask {int(env.overflow):#x}")
        world_ids = self.replay.worlds[0]
        rows = world_ids[torch.randperm(world_ids.numel(), device=env.device)[:256]]
        one = {name: v[rows] for name, v in transition.items()}
        # Update moments once from this real control slice, never from WM
        # rollouts, validation worlds or replayed optimization windows.
        with torch.no_grad():
            learner.wm.observe_real(one, self.collector.context(one["context"], one["physical"]))
        if not all(
            torch.isfinite(transition[k]).all()
            for k in ("next_state", "force", "next_button", "reward")
        ):
            raise FloatingPointError("Non-finite simulator transition")
        return {
            "real_transitions_per_second": count * env.num_envs / seconds,
            "collection_seconds": seconds,
            "replay_bytes": replay.bytes,
            "real_reward_per_step": float(one["reward"].mean()),
            "contact_overflow": int(env.overflow),
        }

    def _episode_counts(self):
        totals = self.env.task.guide_totals[:2].sum(0).tolist()
        names = self.env.task.GUIDE_EVENTS
        return tuple(
            totals[names.index(name)]
            for name in (
                "episodes",
                "fall_before_approach",
                "climb_episodes",
                "climb_falls",
            )
        )

    def _check_approach_safety(self, metrics):
        fresh = tuple(
            metrics[f"mani/{name}_count"]
            for name in (
                "episodes",
                "fall_before_approach",
                "climb_episodes",
                "climb_falls",
            )
        )
        completed, early, climbed, climb_falls = (
            now - before for now, before in zip(fresh, self.guide_counts, strict=True)
        )
        cfg = self.cfg["approach_brace"]
        if completed >= cfg["min_completed_episodes"]:
            early_rate = early / completed
            climb_rate = climb_falls / climbed if climbed else 0.0
            self.safe_to_expand = (
                climbed >= cfg["min_completed_episodes"]
                and early_rate <= cfg["max_preapproach_fall_rate"]
                and climb_rate <= cfg["max_climb_fall_rate"]
            )
            metrics["mani/recent_fall_before_approach_rate"] = early_rate
            metrics["mani/recent_climb_outcomes"] = climbed
            if climbed:
                metrics["mani/recent_climb_fall_rate"] = climb_rate
            if climbed >= cfg["min_completed_episodes"]:
                self.guide_counts = fresh
        metrics["training/brace_range_safe_to_expand"] = float(self.safe_to_expand)

    def update(self):
        cfg, env, replay, learner = self.cfg, self.env, self.replay, self.learner
        env.task.mani_action_alpha = self.alpha()
        performance = self.collect(cfg["collect_steps"], mode=self.args.action_source)
        metrics = {f"performance/{k}": v for k, v in performance.items()}
        metrics.update(env.task.collect_metrics())
        metrics["training/mani_action_alpha"] = env.task.mani_action_alpha
        if env.task.guided:
            self._check_approach_safety(metrics)
        if not self.args.collect_only:
            wm_start = time.monotonic()
            wm_stats = {}
            for _ in range(cfg["wm_updates"]):
                window = replay.sample(
                    cfg["wm_batch_size"], cfg["wm_window"], stratify=self.phase != "loco"
                )
                stats = learner.model_update(window, self.collector.context)
                for k, v in stats.items():
                    wm_stats[k] = wm_stats.get(k, 0.0) + v / cfg["wm_updates"]
            synchronize(env.device)
            metrics.update({f"wm/{k}": v for k, v in wm_stats.items()})
            metrics["performance/wm_update_seconds"] = time.monotonic() - wm_start
            warm = cfg["wm_warmup_updates"] if self.phase == "loco" else cfg["mixed_warmup_updates"]
            ready_limit = cfg.get("actor_max_heldout_h8_nse")
            scheduled = (self.phase_updates + 1) % cfg["validation_interval"] == 0
            first_after_warmup = self.fresh_updates == warm and ready_limit is not None
            if scheduled or first_after_warmup:
                result = self.validate()
                metrics.update(
                    {
                        f"wm/heldout_h{h}/{k}": v
                        for h, data in result.items()
                        for k, v in data["metrics"].items()
                    }
                )
                if ready_limit is not None:
                    groups = ("loco",) if self.phase == "loco" else ("loco", "mani")
                    heldout = result.get("8", {})
                    self.heldout_nse = {
                        name: heldout.get(name, {}).get("robot_nse") for name in groups
                    }
                    self.ready_groups = {
                        name: value is not None and value <= ready_limit
                        for name, value in self.heldout_nse.items()
                    }
                    self.actor_ready = all(self.ready_groups.values())
            ready = self.fresh_updates >= warm and (ready_limit is None or self.actor_ready)
            metrics["training/actor_model_ready"] = float(ready)
            if env.task.guided:
                for name in ("loco", "mani"):
                    allowed = self.fresh_updates >= warm and (
                        ready_limit is None or self.ready_groups.get(name, False)
                    )
                    metrics[f"training/{name}_model_ready"] = float(allowed)
                    value = self.heldout_nse.get(name)
                    if value is not None:
                        metrics[f"wm/{name}_h8_nse"] = value
                if not ready and not self.args.wm_only and self.fresh_updates >= warm:
                    self.wm_skips += 1
            if ready and not self.args.wm_only:
                samples = replay.sample(cfg["actor_batch_size"], 1, stratify=self.phase != "loco")
                step = {name: v[:, 0] for name, v in samples.items()}
                stats = learner.actor_update(step, self.collector.context, env.task)
                timing = {"imagination_seconds", "backward_seconds", "critic_seconds"}
                metrics.update(
                    {
                        ("performance/" if key in timing else "actor/") + key: v
                        for key, v in stats.items()
                        if key != "critic_loss"
                    }
                )
                metrics["critic/loss"] = stats["critic_loss"]
                if env.task.guided and bool((step["context"] > 0).any()):
                    self.mani_actor_updates += 1
                    if self.safe_to_expand:
                        self.ramp_updates += 1
        if env.task.guided:
            metrics.update(
                {
                    "training/mani_actor_updates": self.mani_actor_updates,
                    "training/brace_range_updates": self.ramp_updates,
                    "training/wm_skipped_actor_updates": self.wm_skips,
                }
            )
        if env.device.type == "cuda":
            metrics["performance/gpu_allocated_bytes"] = torch.cuda.memory_allocated(env.device)
            metrics["performance/gpu_reserved_bytes"] = torch.cuda.memory_reserved(env.device)
            metrics["performance/gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                env.device
            )
        return metrics

    def validate(self):
        horizon = min(32, self.replay.count)
        data = self.replay.sample(min(self.cfg["wm_batch_size"], 256), horizon, validation=True)
        result = validate_model(self.learner.wm, data, self.collector.context)
        (self.dir / f"{self.phase}_heldout.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    def run(self):
        args = self.args
        if self.dir.exists() and any(self.dir.iterdir()) and not args.resume:
            raise FileExistsError(
                f"Choose an empty run directory or --resume {self.dir / 'checkpoint.pt'}"
            )
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "resolved.json").write_text(json.dumps(self.resolved, indent=2) + "\n")
        previous = {
            sig: signal.signal(sig, self.request_stop) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            from torch.utils.tensorboard import SummaryWriter

            with SummaryWriter(self.dir) as writer:
                self._run_updates(writer)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            self.close()

    def _run_updates(self, writer):
        args, cfg = self.args, self.cfg
        total_seconds = cfg["teacher"]["total_training_minutes"] * 60
        loco_seconds = cfg["teacher"]["loco_pretrain_minutes"] * 60
        self.open()
        if self.env.task.guided:
            task = self.env.task
            full = task.bank.fixed_key is None and task.cfg["approach"]["slope_promotion"]
            print(
                f"Full terrain curriculum: {'ENABLED' if full else 'DISABLED'}\n"
                f"Slope levels: {list(task.slopes)}\n"
                f"Initial slope: {self.resolved['initial_slope']}\n"
                f"Button surface distance: {task.config['curriculum']['nominal_surface_distance']:.2f} m\n"
                f"Successes per level: {task.successes_per_level}\n"
                "Demotion: disabled",
                flush=True,
            )
        if self.brace_init is not None:
            self.checkpoint()
        performed = 0
        while (
            not self.pending_stop
            and self.elapsed < total_seconds
            and (args.updates is None or performed < args.updates)
        ):
            if (
                self.phase == "loco"
                and not self.args.collect_only
                and not self.args.wm_only
                and self.loco_elapsed >= loco_seconds
            ):
                self.checkpoint()
                self.close()
                self.phase, self.phase_updates = "mixed", 0
                self.open()
            tick = time.monotonic()
            metrics = self.update()
            elapsed = time.monotonic() - tick
            self.elapsed += elapsed
            if self.phase == "loco":
                self.loco_elapsed += elapsed
            else:
                self.mixed_elapsed += elapsed
            performed += 1
            self.updates += 1
            self.phase_updates += 1
            self.fresh_updates += 1
            record = {
                "phase": self.phase,
                "update": self.updates,
                "phase_update": self.phase_updates,
                "elapsed": self.elapsed,
                **metrics,
            }
            for key, value in metrics.items():
                writer.add_scalar(key, value, self.updates)
            with (self.dir / "metrics.jsonl").open("a") as file:
                file.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(record, allow_nan=False), flush=True)
            if self.updates % cfg["save_interval"] == 0:
                self.checkpoint()
        if performed:
            if args.collect_only:
                chronological = (
                    torch.arange(self.replay.count, device=self.env.device)
                    + self.replay.index
                    - self.replay.count
                ) % self.replay.capacity
                torch.save(
                    {
                        "schema": SCHEMA,
                        "resolved": self.resolved,
                        "terrain": self.collector.terrain._asdict(),
                        "transitions": {
                            k: v[chronological].cpu() for k, v in self.replay.data.items()
                        },
                    },
                    self.dir / "replay.pt",
                )
            else:
                self.validate()
                self.checkpoint()


def _joint_names():
    from .scene import SPEC

    return SPEC.joint_names
