"""Run native HAD + SHAC on flat velocity commands."""

import argparse
import json
import shlex
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from .env import Environment, Episode
from .physics import PhysicsState
from .shac import SHAC

DEFAULT_CONFIG = Path(__file__).with_name("config") / "omni.json"
FORMAT = "go2w-native-shac"


def save(path, learner, cfg, elapsed, mark):
    env = learner.env
    episode = env.current._asdict()
    episode["physics"] = asdict(env.current.physics)
    checkpoint = {
        "format": FORMAT,
        "config": cfg,
        "actor": learner.actor.state_dict(),
        "critic": learner.critic.state_dict(),
        "target_critic": learner.target.state_dict(),
        "actor_optimizer": learner.actor_opt.state_dict(),
        "critic_optimizer": learner.critic_opt.state_dict(),
        "actor_updates": learner.actor_updates,
        "critic_updates": learner.critic_updates,
        "physical_steps": learner.physical_steps,
        "physics_substeps": learner.physical_steps * 4,
        "wall_seconds": elapsed,
        "milestone_seconds": mark,
        "current_episode": episode,
        "env_rng": env.rng.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(env.device),
        "motion_bank_sha256": env.reference.manifest_sha256,
    }
    part = path.with_suffix(".part")
    torch.save(checkpoint, part)
    part.replace(path)


def restore(path, learner, cfg):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    env = learner.env
    if (
        ckpt["format"] != FORMAT
        or ckpt["motion_bank_sha256"] != env.reference.manifest_sha256
        or any(
            cfg[key] != value
            for key, value in ckpt["config"].items()
            if key not in ("duration_seconds", "checkpoint_seconds")
        )
    ):
        raise ValueError(
            "Resume requires the matching native training configuration and expert bank"
        )
    for key, system in (
        ("actor", learner.actor),
        ("critic", learner.critic),
        ("target_critic", learner.target),
        ("actor_optimizer", learner.actor_opt),
        ("critic_optimizer", learner.critic_opt),
    ):
        system.load_state_dict(ckpt[key])
    for key in ("actor_updates", "critic_updates", "physical_steps"):
        setattr(learner, key, ckpt[key])
    episode = ckpt["current_episode"]
    episode.setdefault("next_reference_id", episode["reference_id"])
    episode.setdefault("switch_at", torch.full_like(episode["age"], cfg["episode_steps"] + 1))
    episode["physics"] = PhysicsState(
        **{k: v.to(env.device) for k, v in episode["physics"].items()}
    )
    env.current = Episode(
        **{k: v if k == "physics" else v.to(env.device) for k, v in episode.items()}
    )
    env.episode_starts.zero_()
    env.scheduled_episodes.zero_()
    env.rng.set_state(ckpt["env_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    torch.cuda.set_rng_state(ckpt["cuda_rng"], env.device)
    return ckpt["wall_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    for name in ("num_envs", "horizon", "duration_seconds", "checkpoint_seconds", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    parser.add_argument(
        "--updates", type=int, help="Stop after this many total updates for engineering runs"
    )
    parser.add_argument("--eager-search", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for key in cfg:
        if getattr(args, key, None) is not None:
            cfg[key] = getattr(args, key)
    if (
        not 0 <= cfg["stop_steps"] < cfg["episode_steps"]
        or not 0 <= cfg["rsi_fraction"] <= 1
        or not 0 <= cfg.get("switch_fraction", 0.0) <= 1
        or min(
            cfg[k]
            for k in (
                "num_envs",
                "horizon",
                "duration_seconds",
                "checkpoint_seconds",
                "critic_epochs",
                "critic_minibatches",
            )
        )
        < 1
        or cfg["num_envs"] * cfg["horizon"] < cfg["critic_minibatches"]
    ):
        raise ValueError("Invalid rollout, episode or update settings")
    args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    env = Environment(cfg, args.motion_bank, args.device, compile_search=not args.eager_search)
    try:
        learner = SHAC(env, cfg)
        elapsed_before = restore(args.resume, learner, cfg) if args.resume else 0.0
        metadata = {
            "config": cfg,
            "command": shlex.join([sys.executable, "-m", "tools.go2w_had.train", *sys.argv[1:]]),
            "motion_bank": str(args.motion_bank.resolve()),
            "manifest_sha256": env.reference.manifest_sha256,
            "reference_coverage": env.reference.coverage(),
            "planned_category_probability": env.reference.category_probability,
            "reference_history_frames": env.reference.history,
            "device": torch.cuda.get_device_name(args.device),
            "mujoco_warp": env.physics.backend.mjw.__file__,
            "warp": env.physics.backend.wp.__version__,
            "torch": torch.__version__,
            "mjlab": version("mjlab"),
        }
        (args.output / ("resume.json" if args.resume else "run.json")).write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        interval, budget = cfg["checkpoint_seconds"], cfg["duration_seconds"]
        next_mark = min((int(elapsed_before // interval) + 1) * interval, budget)
        train_start = perf_counter()

        def stamp():
            return elapsed_before + perf_counter() - train_start

        logs = args.output / "metrics.jsonl"
        with logs.open("a", buffering=1) as stream:
            while stamp() < budget and (
                args.updates is None or learner.actor_updates < args.updates
            ):
                update_start = perf_counter()
                values = learner.update()
                elapsed = stamp()
                update_seconds = perf_counter() - update_start
                free_bytes, total_bytes = torch.cuda.mem_get_info(env.device)
                row = dict(
                    values,
                    control_steps_per_second=cfg["num_envs"] * cfg["horizon"] / update_seconds,
                    wall_seconds=elapsed,
                    update_seconds=update_seconds,
                    actor_updates=learner.actor_updates,
                    critic_updates=learner.critic_updates,
                    physical_steps=learner.physical_steps,
                    physics_substeps=learner.physical_steps * 4,
                    gpu_device_used_mib=(total_bytes - free_bytes) / 2**20,
                    gpu_allocated_mib=torch.cuda.memory_allocated(env.device) / 2**20,
                    gpu_peak_mib=torch.cuda.max_memory_allocated(env.device) / 2**20,
                    gpu_reserved_mib=torch.cuda.max_memory_reserved(env.device) / 2**20,
                )
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if learner.actor_updates == 1 or learner.actor_updates % 20 == 0:
                    print(
                        json.dumps(
                            {key: value for key, value in row.items() if key != "categories"},
                            allow_nan=False,
                        ),
                        flush=True,
                    )
                if elapsed >= next_mark:
                    path = args.output / f"checkpoint_{next_mark:05d}s.pt"
                    save(path, learner, cfg, elapsed, next_mark)
                    print(f"Saved {path} at {elapsed:.2f} s", flush=True)
                    next_mark = min(next_mark + interval, budget)
        elapsed = stamp()
        # If the deadline passed while writing the last metrics row, use
        # that same completed update for the final wall-clock milestone.
        final_mark = args.output / f"checkpoint_{budget:05d}s.pt"
        if elapsed >= budget and not final_mark.exists():
            save(final_mark, learner, cfg, elapsed, budget)
        save(args.output / "last.pt", learner, cfg, elapsed, None)
        (args.output / "complete.json").write_text(
            json.dumps(
                {
                    "wall_seconds": elapsed,
                    "budget_complete": elapsed >= budget,
                    "actor_updates": learner.actor_updates,
                    "critic_updates": learner.critic_updates,
                    "physical_steps": learner.physical_steps,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
