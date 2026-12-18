"""RSL-RL PPO for mixed Go2 locomotion and climbing on real physics."""

import fcntl
import hashlib
import json
import math
import os
import signal
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version

import torch
import yaml
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
from torch import nn

from .climbing import ClimbingTask
from .ppo import FixedScale
from .scene import CONFIGS, load_config
from .teacher import make_actor
from .unilab.env import DEFAULT_BANK, RslGo2Env, make_env, read_settings
from .unilab.model import ASSET, JOINTS
from .unilab.train import write_json

SETTINGS = CONFIGS / "ppo_climbing.yaml"
BANK = DEFAULT_BANK.parent / "low_button_preview" / DEFAULT_BANK.name
SCHEMA = "go2-ppo-climbing/1"
GROUPS = ["proprio", "task", "teacher"]


def settings():
    return yaml.safe_load(SETTINGS.read_text())


def build_env(
    cfg,
    *,
    num_envs,
    backend="mjwarp",
    key=None,
    command=None,
    loco_only=False,
    reset=None,
    visual=False,
    sim_dt=None,
    task_type=ClimbingTask,
    task_options=None,
    settings_overrides=None,
    course_overrides=None,
    scene_overrides=None,
    audit_geoms=(),
):
    scene = load_config(CONFIGS / "low_button_preview.yaml")
    scene["curriculum"].update(course_overrides or {})
    scene["scene"].update(scene_overrides or {})
    env = make_env(
        backend_type=backend,
        audit_geoms=audit_geoms,
        num_envs=num_envs,
        phase="loco" if loco_only or command is not None else "approach_brace",
        fixed_key=key,
        force_mani=key is not None,
        fixed_command=command,
        reset_kind=reset,
        full_start=command is not None or key is not None,
        visual=visual,
        bank_path=BANK,
        config=scene,
        seed=cfg["seed"],
        sim_dt=sim_dt,
        settings_overrides=settings_overrides,
        task_type=task_type,
        task_kwargs={"climbing": cfg["climbing"], **(task_options or {})},
    )
    try:
        env.task.cfg["approach"]["climb_forward_speed"] = cfg["climbing"]["climb_forward_speed"]
        env.task.init_regions()
        env.reset()
        return env
    except BaseException:
        env.close()
        raise


class ClimbingActor(MLPModel):
    """Historical 222-D Actor with seven optional inputs and a trainable output adapter."""

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *,
        initial_gain,
        initial_bias,
        initial_std,
        **kwargs,
    ):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        source = make_actor().decoder
        inputs = source.mlp.net[0].in_features
        extra = self.obs_dim - inputs
        if extra != 7:
            raise ValueError("Expected 222 historical observations and seven Teacher inputs")
        scale = torch.cat((source.scale, source.goal_scale, torch.ones(extra)))
        layers = source.mlp.net
        layers[0] = nn.Linear(self.obs_dim, layers[0].out_features)
        adapter = nn.Linear(output_dim, output_dim)
        with torch.no_grad():
            layers[0].weight[:, inputs:] = 0
            adapter.weight.copy_(torch.diag(torch.tensor(initial_gain)))
            adapter.bias.copy_(torch.tensor(initial_bias))
            self.distribution.log_std_param.copy_(torch.tensor(initial_std).log())
        self.mlp = nn.Sequential(FixedScale(scale), layers, nn.Tanh(), adapter)

    @torch.no_grad()
    def inherit(self, source):
        layers = deepcopy(source.decoder.mlp.net.state_dict())
        weight = layers["0.weight"]
        layers["0.weight"] = torch.nn.functional.pad(weight, (0, 7))
        self.mlp[1].load_state_dict(layers, strict=True)
        torch.testing.assert_close(
            self.mlp[0].scale[:222], torch.cat((source.decoder.scale, source.decoder.goal_scale))
        )


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_locomotion(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    source = checkpoint.get("resolved", {})
    if (
        checkpoint.get("schema") != 1
        or checkpoint.get("algorithm") != "go2_terrain_grounded_impulse_bptt"
        or checkpoint.get("phase") != "loco"
        or checkpoint.get("alpha") != 0.0
        or checkpoint.get("mixed_elapsed") != 0.0
        or source.get("robot_sha256") != digest(ASSET)
        or any(
            source["environment"][key] != read_settings()[key]
            for key in ("sim_dt", "mani_sim_dt", "control_dt")
        )
    ):
        raise ValueError("Expected a compatible pure Locomotion Terrain-Grounded checkpoint")
    actor = make_actor().to(device)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    if not all(torch.isfinite(value).all() for value in actor.state_dict().values()):
        raise ValueError("Inherited Actor contains non-finite values")
    return actor.eval(), {
        "path": str(path.resolve()),
        "sha256": digest(path),
        "update": checkpoint["updates"],
    }


def actor_kwargs(task, exploration_rad):
    return {
        "initial_gain": (task.velocity_params.action_scales / task.targets.scale).tolist(),
        "initial_bias": ((task.default - task.targets.midpoint) / task.targets.scale).tolist(),
        "initial_std": (exploration_rad / task.targets.scale).tolist(),
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 0.3,
            "std_type": "log",
            "std_range": [0.005, 1.0],
        },
    }


def ppo_runner_config(vector, cfg):
    ppo = cfg["ppo"]
    count = vector.num_envs * ppo["rollout_steps"]
    size = min(ppo["minibatch_size"], count)
    if count % size:
        raise ValueError(f"{count} transitions must be divisible by minibatch size {size}")
    algo = {
        name: ppo[name]
        for name in (
            "learning_rate",
            "gamma",
            "clip_param",
            "desired_kl",
            "schedule",
            "entropy_coef",
            "value_loss_coef",
            "max_grad_norm",
        )
    }
    return {
        "num_steps_per_env": ppo["rollout_steps"],
        "algorithm": {
            "class_name": "PPO",
            **algo,
            "num_learning_epochs": ppo["learning_epochs"],
            "num_mini_batches": count // size,
            "lam": ppo["gae_lambda"],
        },
        "logger": "tensorboard",
        "save_interval": ppo["save_interval"],
    }


def runner_config(vector, cfg):
    return {
        **ppo_runner_config(vector, cfg),
        "obs_groups": {"actor": GROUPS.copy(), "critic": [*GROUPS, "privileged"]},
        "actor": {
            "class_name": "supermimic.push_elevator.ppo_climbing:ClimbingActor",
            **actor_kwargs(vector.unilab.task, cfg["ppo"]["exploration_rad"]),
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "swish"},
    }


def build_actor(env, cfg):
    obs = ClimbingVector(env).get_observations()
    return ClimbingActor(
        obs,
        {"actor": GROUPS},
        "actor",
        12,
        **actor_kwargs(env.task, cfg["ppo"]["exploration_rad"]),
    ).to(env.device)


class ClimbingVector(RslGo2Env):
    def _split_observations(self, flat):
        widths = self.unilab.obs_widths
        return TensorDict(
            dict(zip(widths, flat.split(tuple(widths.values()), -1), strict=True)),
            batch_size=[flat.shape[0]],
        )

    def _observations(self, flat):
        # UniLab reuses its observation buffer. Storage must see the pre-step rows.
        return self._split_observations(flat.clone())

    def step(self, actions):
        step = self.unilab.step(actions.contiguous())
        timeout = step.truncated & ~step.terminated
        terminal = None
        if timeout.any():
            if step.final_observation is None:
                raise RuntimeError("Timeout is missing the pre-reset terminal observation")
            terminal = self._split_observations(step.final_observation["obs"][timeout])
        obs = self._observations(step.obs["obs"])
        return (
            obs,
            step.reward,
            step.terminated | step.truncated,
            {"timeout": timeout, "terminal": terminal, **self._transition_info(step, obs)},
        )

    def _transition_info(self, step, obs):
        return {}


def read_checkpoint(path, *, schema=SCHEMA):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("schema") != schema:
        raise ValueError(f"Expected checkpoint schema {schema}")
    return payload


def actor_contract(task):
    return {
        "robot": digest(ASSET),
        "joints": list(JOINTS),
        "obs": dict(task.OBS_WIDTHS),
        "default": task.default.tolist(),
        "command_range": [task.targets.lower.tolist(), task.targets.upper.tolist()],
        "control_dt": task.dt,
    }


def resume_contract(env, cfg, runner_cfg):
    task = env.task
    return {
        "actor": actor_contract(task),
        "scene": task.config,
        "bank": digest(BANK),
        "backend": env.backend.backend_type,
        "envs": env.num_envs,
        "settings": task.cfg,
        "physics_dt": env.physics_dt,
        "climbing": cfg["climbing"],
        "ppo": runner_cfg,
        "rsl_rl": version("rsl-rl-lib"),
    }


def checkpoint_payload(env, runner, contract, cfg, update, elapsed, origin, *, schema=SCHEMA):
    return {
        "schema": schema,
        "contract": contract,
        "run_config": cfg,
        "update": update,
        "elapsed": elapsed,
        "origin": origin,
        "rsl": runner.alg.save(),
        "curriculum": env.task.curriculum_state(),
        "task_rng": env.task.generator.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None,
    }


def save_checkpoint(directory, payload):
    path = directory / f"checkpoint_{payload['update']:06d}.pt"
    if path.exists():
        raise FileExistsError(path)
    temp = directory / "checkpoint.tmp"
    torch.save(payload, temp)
    temp.replace(path)
    os.link(path, temp)
    temp.replace(directory / "checkpoint.pt")


def save_timed_checkpoint(
    directory, payload, previous_elapsed, minutes, *, numbered=False, prefer_previous=True
):
    """Save the current update and retain the available checkpoint closest to the milestone."""
    latest = directory / "checkpoint.pt"
    pending = directory / "checkpoint.tmp"
    torch.save(payload, pending)
    elapsed = payload["elapsed"]
    for minute in minutes:
        mark = 60 * minute
        milestone = directory / f"checkpoint_{minute:03d}min.pt"
        if previous_elapsed < mark <= elapsed and not milestone.exists():
            pick_previous = (
                prefer_previous and latest.exists() and mark - previous_elapsed < elapsed - mark
            )
            os.link(latest if pick_previous else pending, milestone)
    if numbered:
        os.link(pending, directory / f"checkpoint_{payload['update']:06d}.pt")
    pending.replace(latest)


def rewind_metrics(directory, update):
    path = directory / "metrics.jsonl"
    if not path.exists():
        return
    lines = path.read_bytes().splitlines(keepends=True)
    retained = []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise
            # A killed process can leave a partial final record. Archive it below.
            break
        if record["update"] <= update:
            retained.append(line if line.endswith(b"\n") else line + b"\n")
    if retained == lines:
        return
    pending = directory / "metrics.tmp"
    pending.write_bytes(b"".join(retained))
    os.link(path, directory / f"metrics.interrupted.{time.time_ns()}.jsonl")
    pending.replace(path)


def load_policy(env, cfg, payload):
    if payload["contract"]["actor"] != actor_contract(env.task) or payload["contract"][
        "bank"
    ] != digest(BANK):
        raise ValueError("PPO checkpoint Actor or bank contract differs")
    actor = build_actor(env, cfg)
    actor.load_state_dict(payload["rsl"]["actor_state_dict"], strict=True)
    return actor.eval()


def restore_training(env, runner, payload, contract):
    if payload.get("init_only"):
        raise ValueError("This is an initialization checkpoint. Use --init-model.")
    if payload["contract"] != contract:
        raise ValueError("Resume requires the original environment, bank, action and PPO settings")
    runner.alg.load(payload["rsl"], None, strict=True)
    env.task.restore_curriculum(payload["curriculum"])
    env.task.generator.set_state(payload["task_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if env.device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], env.device)
    # The observation buffer may have been allocated during an inference rollout.
    with torch.inference_mode():
        env.reset()  # Restart episodes at each world's saved level and credit.


def ppo_update(vector, runner, rollout_steps):
    alg = runner.alg
    obs = vector.get_observations()
    alg.train_mode()
    sums = torch.zeros(2, device=vector.device)
    with torch.inference_mode():
        probe = obs[: min(vector.num_envs, 1024)]
        for i in range(rollout_steps):
            action = alg.act(obs)
            if i == 0:
                old_params = tuple(
                    p[: len(probe)].clone() for p in alg.actor.output_distribution_params
                )
                old_critic = alg.transition.values[: len(probe)].clone()
                old_actor = alg.actor.output_mean[: len(probe)].clone()
            obs, reward, done, extra = vector.step(action)
            sums.add_(torch.stack((reward.sum(), (action.abs() >= 0.98).float().mean(-1).sum())))
            if extra["terminal"] is not None:
                reward = reward.clone()
                reward[extra["timeout"]] += alg.gamma * alg.critic(extra["terminal"]).flatten()
            alg.process_env_step(obs, reward, done, {})
        alg.compute_returns(obs)
        valid = torch.stack(
            [
                torch.isfinite(tensor).all()
                for tensor in (
                    alg.storage.actions,
                    alg.storage.actions_log_prob,
                    alg.storage.returns,
                    alg.storage.advantages,
                    *alg.storage.observations.values(),
                    *obs.values(),
                )
            ]
        ).all()
        if not valid:
            raise RuntimeError("Non-finite PPO rollout, old log probability, or GAE")
        if overflow := int(vector.unilab.overflow):
            raise RuntimeError(f"MJWarp buffer overflow mask {overflow:#x}")
    losses = alg.update()
    with torch.inference_mode():
        # Probe the policy before/after on the same rows, independently of adaptive-KL minibatches.
        alg.actor.distribution.update(alg.actor(probe))
        kl = alg.actor.get_kl_divergence(old_params, alg.actor.output_distribution_params).mean()
        std = alg.actor.output_std[0]
        if not torch.stack(
            [
                torch.isfinite(param).all()
                for model in (alg.actor, alg.critic)
                for param in model.parameters()
            ]
        ).all():
            raise RuntimeError("Non-finite PPO Actor or Critic weights")
        actor_change = (alg.actor.output_mean - old_actor).abs().max()
        critic_change = (alg.critic(probe) - old_critic).abs().max()
        transitions = vector.num_envs * rollout_steps
        result = {
            "ppo/value_loss": losses["value"],
            "ppo/policy_loss": losses["surrogate"],
            "ppo/entropy": losses["entropy"],
            "ppo/kl": float(kl),
            "ppo/action_std": float(std.mean()),
            "ppo/action_std_rad": float((std * vector.unilab.task.targets.scale).mean()),
            "ppo/mean_reward": float(sums[0] / transitions),
            "ppo/action_saturation": float(sums[1] / transitions),
            "ppo/actor_output_change": float(actor_change),
            "ppo/critic_output_change": float(critic_change),
            "ppo/learning_rate": alg.learning_rate,
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise RuntimeError("Non-finite PPO metrics")
        return result


def initialize_from_loco(args, runner, device):
    source, origin = load_locomotion(args.init_loco, device)
    runner.alg.actor.inherit(source)
    return origin


@dataclass(frozen=True)
class TrainingRecipe:
    schema: str = SCHEMA
    algorithm_name: str = "PPO"
    build: Callable = build_env
    vector: Callable = ClimbingVector
    configure: Callable = runner_config
    contract: Callable = resume_contract
    initialize: Callable = initialize_from_loco
    update: Callable = ppo_update
    checkpoint_minutes: tuple[int, ...] = ()
    checkpoint_interval_minutes: int | None = None
    recovery_interval_minutes: int | None = None
    retain_initial_checkpoint: bool = False
    flat_loco: bool = False
    validate: Callable | None = None
    best_checkpoints: Callable | None = None
    stop_reason: Callable | None = None


SINGLE_HEAD_TRAINING = TrainingRecipe()


def train(args, cfg, recipe=SINGLE_HEAD_TRAINING):
    out = args.log_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A training process already owns {out}") from exc
        train_in_directory(args, cfg, out, recipe)


def train_in_directory(args, cfg, out, recipe):
    from torch.utils.tensorboard import SummaryWriter

    ppo = cfg["ppo"]
    minutes = recipe.checkpoint_minutes
    interval = recipe.checkpoint_interval_minutes
    if interval is not None:
        minutes = tuple(range(interval, int(cfg["training_minutes"]) + 1, interval))
    has_latest = (out / "checkpoint.pt").exists()
    has_run_data = any(p.name != ".run.lock" for p in out.iterdir())
    if has_run_data and (not args.resume or not has_latest):
        raise FileExistsError("Choose an empty PPO run directory or explicitly resume")
    saved = read_checkpoint(args.resume, schema=recipe.schema) if args.resume else None
    if saved and has_latest and not os.path.samefile(out / "checkpoint.pt", args.resume):
        raise ValueError(
            "Resume the latest checkpoint here or use an empty directory for an earlier file"
        )

    torch.manual_seed(cfg["seed"])
    stop = False
    stop_reason = None

    def request_stop(*_):
        nonlocal stop
        stop = True

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    env = None
    update, elapsed = 0, 0.0
    attempted_updates = 0
    last_saved_update = saved["update"] if saved else None
    try:
        env = recipe.build(cfg, num_envs=cfg["num_envs"])
        task = env.task
        if recipe.validate is not None:
            recipe.validate(env)
            print(f"Algorithm: {recipe.algorithm_name} · {env.num_envs} worlds", flush=True)
        elif recipe.flat_loco:
            if env.phase != "loco" or task.mode.any() or task.active_head.any():
                raise RuntimeError("Stage 0 must start with all flat Loco worlds")
            print(
                f"Algorithm: {recipe.algorithm_name} · {env.num_envs} flat Loco worlds", flush=True
            )
        else:
            local_rsi = env.device.type == "cpu" and cfg["climbing"].get("mani_rsi")
            if not local_rsi and not (
                task.slopes == (15, 20, 30, 40, 50, 60, 70, 80, 90)
                and task.successes_per_level == 2
                and task.cfg["approach"]["slope_promotion"]
                and task.cfg["approach"]["reset_probabilities"] == [0.5, 0.5, 0.0]
                and task.config["curriculum"]["nominal_surface_distance"] == 0.75
            ):
                raise ValueError("Formal PPO requires the full 75 cm course and autonomous resets")
            start_levels = (
                cfg["climbing"].get("wall_brace", {}).get("initial_slopes", task.slopes[0])
            )
            if saved:
                start_levels = "restored from checkpoint"
            print(
                f"Algorithm: {recipe.algorithm_name}\nFull terrain curriculum: ENABLED\n"
                f"Slope levels: {list(task.slopes)}\nInitial slope: {start_levels}\n"
                f"Successes per level: {task.successes_per_level}\nDemotion: disabled\n"
                "Nominal button surface distance: 0.75 m",
                flush=True,
            )
        vector = recipe.vector(env)
        run_config = recipe.configure(vector, cfg)
        contract = recipe.contract(env, cfg, run_config)
        runner = OnPolicyRunner(vector, deepcopy(run_config), device=str(vector.device))
        if saved:
            update, elapsed, origin = saved["update"], saved["elapsed"], saved["origin"]
            attempted_updates = saved.get("attempted_updates", update)
            task.set_training_update(update)
            restore_training(env, runner, saved, contract)
            if recipe.recovery_interval_minutes is not None:
                rewind_metrics(out, update)
        else:
            origin = recipe.initialize(args, runner, vector.device)
        write_json(out / "resolved.json", {**contract, "run_config": cfg, "origin": origin})

        def payload():
            return checkpoint_payload(
                env, runner, contract, cfg, update, elapsed, origin, schema=recipe.schema
            ) | {"attempted_updates": attempted_updates}

        if (minutes or interval is not None) and not has_latest:
            save_timed_checkpoint(
                out,
                payload(),
                elapsed,
                minutes,
                numbered=recipe.retain_initial_checkpoint,
            )
            last_saved_update = update
            if recipe.flat_loco and update == 0:
                os.link(out / "checkpoint_000000.pt", out / "checkpoint_000min.pt")
        starting_update = update
        with (
            SummaryWriter(str(out), purge_step=update + 1 if saved else None) as writer,
            (out / "metrics.jsonl").open("a") as log,
        ):
            while (
                not stop
                and elapsed < 60 * cfg["training_minutes"]
                and (args.updates is None or update - starting_update < args.updates)
            ):
                since = time.monotonic()
                task.set_training_update(update)
                stats = recipe.update(vector, runner, ppo["rollout_steps"])
                attempted_updates += 1
                rejected = bool(stats.get("ppo/rejected_update"))
                update += int(not rejected)
                stats.update(task.climbing_metrics())
                elapsed_update = time.monotonic() - since
                previous_elapsed = elapsed
                elapsed += elapsed_update
                stats.update(
                    {
                        "performance/transitions_per_second": vector.num_envs
                        * ppo["rollout_steps"]
                        / elapsed_update,
                        "performance/contact_overflow": int(env.overflow),
                        "performance/gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(
                            env.device
                        )
                        if env.device.type == "cuda"
                        else 0,
                    }
                )
                if recipe.stop_reason is not None:
                    stop_reason = recipe.stop_reason(task, stats, elapsed)
                    stop = stop or stop_reason is not None
                if rejected:
                    stop = True
                    stop_reason = "PPO update rejected and rolled back"
                    # The saved robot state is post-rollout under the restored policy.
                    # Keep the accepted-update index and record the consumed attempt separately.
                    save_timed_checkpoint(out, payload(), previous_elapsed, (), numbered=False)
                    last_saved_update = update
                    record = {
                        "accepted_update": update,
                        "attempted_update": attempted_updates,
                        "elapsed_seconds": elapsed,
                        **stats,
                    }
                    write_json(out / f"rejected_attempt_{attempted_updates:06d}.json", record)
                    print(json.dumps(record, allow_nan=False), flush=True)
                    break
                boundary = (
                    stop
                    or elapsed >= 60 * cfg["training_minutes"]
                    or (args.updates is not None and update - starting_update >= args.updates)
                )
                numbered = boundary or (
                    interval is None and (update == 1 or update % ppo["save_interval"] == 0)
                )
                best = recipe.best_checkpoints(task, stats) if recipe.best_checkpoints else ()
                timed_save = bool(minutes)
                if interval is not None:
                    period = 60 * interval
                    timed_save = boundary or previous_elapsed // period < elapsed // period
                if recipe.recovery_interval_minutes is not None:
                    recovery_period = 60 * recipe.recovery_interval_minutes
                    timed_save |= (
                        update == 1
                        or previous_elapsed // recovery_period < elapsed // recovery_period
                    )
                if timed_save:
                    save_timed_checkpoint(
                        out,
                        payload(),
                        previous_elapsed,
                        minutes,
                        numbered=numbered,
                        prefer_previous=interval is None,
                    )
                    last_saved_update = update
                elif numbered:
                    save_checkpoint(out, payload())
                    last_saved_update = update
                for name in best:
                    temporary = out / f".checkpoint_best_{name}.tmp"
                    temporary.unlink(missing_ok=True)
                    os.link(out / "checkpoint.pt", temporary)
                    temporary.replace(out / f"checkpoint_best_{name}.pt")
                record = {"update": update, "elapsed_seconds": elapsed, **stats}
                for key, value in stats.items():
                    writer.add_scalar(key, value, update)
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record, allow_nan=False), flush=True)
            # A signal arriving during a periodic save or between updates still leaves the latest state.
            if (update > starting_update or (stop and not saved)) and not (
                out / f"checkpoint_{update:06d}.pt"
            ).exists():
                if last_saved_update == update:
                    os.link(out / "checkpoint.pt", out / f"checkpoint_{update:06d}.pt")
                else:
                    save_checkpoint(out, payload())
        write_json(
            out / "status.json",
            {
                "state": "stopped" if stop else "finished",
                "attempted_updates": attempted_updates,
                **({"reason": stop_reason} if stop_reason else {}),
                "update": update,
                "elapsed_seconds": elapsed,
            },
        )
    except Exception as error:
        write_json(
            out / "status.json",
            {
                "state": "failed",
                "update": update,
                "elapsed_seconds": elapsed,
                "last_saved_update": last_saved_update,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
    finally:
        if env is not None:
            env.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
