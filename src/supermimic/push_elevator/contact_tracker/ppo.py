"""Native RSL-RL PPO with unified contact commands and isolated promotion evaluation."""

import gc
import math
import random
import subprocess
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from torch import nn

from .. import ppo_climbing as shared
from ..configuration_bank import TaskKey
from ..dual_head_ppo import intermediate_layers, observation_scale
from ..scene import ROOT
from ..unilab.env import make_env
from .data import BANK, SETTINGS, SLOPES, scene_config
from .health import guarded_update
from .pspi import OUTCOMES, episode_rates
from .task import ACTOR_GROUPS, AUDIT_GEOMS, EXPLORATION_STAGES, ContactTrackerTask

SCHEMA = "go2-unified-contact-pspi/spatial-commands"
read_checkpoint = partial(shared.read_checkpoint, schema=SCHEMA)
OBS_GROUPS = {"actor": list(ACTOR_GROUPS), "critic": [*ACTOR_GROUPS, "privileged"]}


class ContactActor(MLPModel):
    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *,
        scale,
        initial_std_rad,
        minimum_std_rad,
        maximum_std_rad,
    ):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim),
            *intermediate_layers(self.obs_dim, 2048, 1024, 512, 256),
        )
        self.mean_head = nn.Linear(256, output_dim)
        self.log_std_head = nn.Linear(256, output_dim)
        scale = torch.tensor(scale)
        self.register_buffer("action_scale", scale)
        self.register_buffer("min_log_std", (minimum_std_rad / scale).log())
        self.register_buffer("max_log_std", (maximum_std_rad / scale).log())
        with torch.no_grad():
            nn.init.uniform_(self.mean_head.weight, -1e-3, 1e-3)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.zeros_(self.log_std_head.weight)
            self.log_std_head.bias.copy_((initial_std_rad / scale).log())
        self.distribution = HeteroscedasticGaussianDistribution(
            output_dim,
            std_type="log",
            std_range=(
                float((minimum_std_rad / scale).min()),
                float((maximum_std_rad / scale).max()),
            ),
        )

    def distribution_parameters(self, obs):
        features = self.mlp(torch.cat([obs[key] for key in ACTOR_GROUPS], -1))
        mean = self.mean_head(features).tanh()
        log_std = self.log_std_head(features).clamp(self.min_log_std, self.max_log_std)
        return mean, log_std.exp()

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        features = self.mlp(torch.cat([obs[key] for key in ACTOR_GROUPS], -1))
        mean = self.mean_head(features).tanh()
        if stochastic_output:
            log_std = self.log_std_head(features).clamp(self.min_log_std, self.max_log_std)
            self.distribution.update(torch.stack((mean, log_std), -2))
            return self.distribution.sample()
        return mean


class ContactCritic(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim),
            *intermediate_layers(self.obs_dim, 512, 256, 128),
            nn.Linear(128, output_dim),
        )


def data_path(cfg):
    return ROOT / cfg["data"]


def build_env(cfg, *, num_envs, backend, visual=False, evaluation=None):
    level = 0 if evaluation is None else evaluation[0]
    if backend == "mujoco" and evaluation is None and num_envs > 64:
        raise ValueError("Use MJWarp for large training batches")
    key = TaskKey(SLOPES[level], 0.75, 0.0, "FL")
    scene = scene_config()
    if backend == "mujoco" and evaluation is None:
        # MuJoCo shares a fixed terrain model between worlds. Mixed training uses MJWarp.
        cfg = {**cfg, "pspi": {**cfg["pspi"], "preview_fraction": 0.0}}
    env = make_env(
        config=scene,
        backend_type=backend,
        phase="brace",
        num_envs=num_envs,
        fixed_key=key if backend == "mujoco" or evaluation is not None else None,
        fixed_command=(0.0, 0.0, 0.0),
        force_mani=True,
        full_start=True,
        visual=visual,
        sim_dt=cfg["physics_dt"],
        seed=cfg["seed"],
        episode_seconds=cfg["episode_seconds"],
        bank_path=BANK,
        audit_geoms=AUDIT_GEOMS,
        task_type=ContactTrackerTask,
        task_kwargs={
            "tracker": cfg,
            "data_path": data_path(cfg),
            "sequence_path": ROOT / cfg["ground_sequences"],
            "evaluation": evaluation,
        },
        settings_overrides={"approach": {"enable_button_manipulation": False}},
        mjwarp_constraint_capacity=cfg.get("mjwarp_constraint_capacity")
        if backend == "mjwarp"
        else None,
        nominal_fixtures=True,
    )
    try:
        env.reset()
        return env
    except BaseException:
        env.close()
        raise


def actor_options(task, cfg):
    return {
        "scale": task.targets.scale.tolist(),
        **{key: cfg[key] for key in ("initial_std_rad", "minimum_std_rad", "maximum_std_rad")},
    }


def runner_config(vector, cfg):
    module = __name__
    config = shared.ppo_runner_config(vector, cfg)
    config.update(
        obs_groups=OBS_GROUPS,
        actor={
            "class_name": f"{module}:ContactActor",
            **actor_options(vector.unilab.task, cfg),
        },
        critic={"class_name": f"{module}:ContactCritic"},
    )
    return config


def actor_contract(task):
    return {
        **shared.actor_contract(task),
        "mapping": "default_pose_residual_joint_clamp",
        "action_scale_rad": task.targets.scale.tolist(),
        "history_shape": [5, 46],
        "feet": ["FL", "FR", "RL", "RR"],
        "target_representation": "active foot sphere centers and surface normals in body frame",
        "distribution": "state_dependent_log_std",
    }


def contract(env, cfg, runner_cfg):
    task = env.task
    return {
        "actor": actor_contract(task),
        "backend": env.backend.backend_type,
        "envs": env.num_envs,
        "physics_dt": env.physics_dt,
        "data_sha256": shared.digest(data_path(cfg)),
        "sequence_sha256": shared.digest(ROOT / cfg["ground_sequences"]),
        "settings": task.cfg,
        "scene": task.config,
        "run": cfg,
        "ppo": runner_cfg,
    }


def load_actor(env, cfg, checkpoint):
    expected = checkpoint["contract"]
    if (
        expected["actor"] != actor_contract(env.task)
        or expected["data_sha256"] != shared.digest(data_path(cfg))
        or expected["sequence_sha256"] != shared.digest(ROOT / cfg["ground_sequences"])
    ):
        raise ValueError("Checkpoint observation, physical action or contact data contract differs")
    vector = shared.ClimbingVector(env)
    actor = ContactActor(
        vector.get_observations(), OBS_GROUPS, "actor", 12, **actor_options(env.task, cfg)
    ).to(vector.device)
    actor.load_state_dict(checkpoint["rsl"]["actor_state_dict"], strict=True)
    return vector, actor.eval()


def update(vector, runner, rollout_steps):
    alg = runner.alg
    start = time.monotonic()
    alg.train_mode()
    obs = vector.get_observations()
    task = vector.unilab.task
    exploration = []
    probe_indices = []
    first_residuals = []
    sampled_clipping, sampled_target_jumps = [], []
    with torch.inference_mode():
        for step in range(rollout_steps):
            action = alg.act(obs)
            if not action.isfinite().all():
                raise RuntimeError("Non-finite action before physics step")
            std = alg.actor.output_distribution_params[1] * alg.actor.action_scale
            selection = slice(step % 8, None, 8)
            stage = task.exploration_stage()[selection]
            exploration.append((std[selection], stage))
            probe_indices.append(task.rows[selection] + step * vector.num_envs)
            starting = task.age == 0
            target = task.targets.decode(action)
            unclipped = task.default + action * task.targets.scale
            sampled_clipping.append((target[selection] != unclipped[selection]).float())
            sampled_target_jumps.append((target[selection] - task.previous_target[selection]).abs())
            first_residuals.append((target - task.default)[starting].abs())
            obs, reward, done, extra = vector.step(action)
            if not torch.stack(
                [
                    reward.isfinite().all(),
                    *(value.isfinite().all() for value in obs.values()),
                    vector.unilab.overflow == 0,
                ]
            ).all():
                if int(vector.unilab.overflow):
                    raise RuntimeError(
                        "MJWarp contact or constraint buffer overflow "
                        f"(mask={int(vector.unilab.overflow):#x}, "
                        f"contact_capacity={task.cfg['contact_capacity']}, "
                        f"constraint_capacity={task.cfg['constraint_capacity']})"
                    )
                raise RuntimeError("Non-finite observation or reward after physics step")
            if extra["terminal"] is not None:
                raise RuntimeError("Mani uses a finite horizon, including its timeout penalty")
            alg.process_env_step(obs, reward, done, {})
        alg.compute_returns(obs)
        storage = alg.storage
        if not torch.stack(
            [
                torch.isfinite(t).all()
                for t in (
                    storage.actions,
                    storage.actions_log_prob,
                    storage.advantages,
                    storage.returns,
                    *storage.observations.values(),
                    *obs.values(),
                )
            ]
        ).all():
            raise RuntimeError("Non-finite rollout or GAE")
        flat = storage.observations.flatten(0, 1)
        sample_rows = torch.cat(probe_indices)
        stages = torch.cat([stage for _, stage in exploration])
        indices = [sample_rows[:: max(1, len(sample_rows) // 1024)]]
        for i in range(len(EXPLORATION_STAGES)):
            rows = sample_rows[stages == i]
            indices.append(rows[:: max(1, len(rows) // 64)][:64])
        probe = flat[torch.cat(indices)].clone()
        old = tuple(param.clone() for param in alg.actor.distribution_parameters(probe))
        first = torch.cat(first_residuals).flatten()
        rollout_metrics = {}
        for name, values in (
            ("returns", storage.returns),
            ("value_prediction", storage.values),
            ("advantage", storage.advantages),
        ):
            rollout_metrics.update(
                {
                    f"ppo/{name}_min": float(values.min()),
                    f"ppo/{name}_max": float(values.max()),
                    f"ppo/{name}_std": float(values.std()),
                }
            )
        if first.numel():
            rollout_metrics["actor/first_action_residual"] = float(first.mean())
            rollout_metrics["actor/first_action_residual_max"] = float(first.max())
            rollout_metrics["actor/first_action_residual_p90"] = float(first.quantile(0.9))
        clipping = torch.cat(sampled_clipping)
        jumps = torch.cat(sampled_target_jumps)
        rollout_metrics["actor/physical_joint_clip_fraction"] = float(clipping.mean())
        rollout_metrics["actor/target_jump_rad"] = float(jumps.mean())
        rollout_metrics["actor/target_jump_rad_p90"] = float(jumps.flatten().quantile(0.9))
        for joint, (clip, jump) in enumerate(zip(clipping.mean(0), jumps.mean(0), strict=True)):
            rollout_metrics[f"actor/joint_clip_fraction_{joint}"] = float(clip)
            rollout_metrics[f"actor/target_jump_rad_{joint}"] = float(jump)
        features = alg.actor.mlp(torch.cat([probe[key] for key in ACTOR_GROUPS], -1))
        raw_mean = alg.actor.mean_head(features)
        raw_std = alg.actor.log_std_head(features)
        physical_std = old[1] * alg.actor.action_scale
        rollout_metrics.update(
            {
                "actor/mean_pre_tanh_p99": float(raw_mean.abs().flatten().quantile(0.99)),
                "actor/mean_saturation_fraction": float((old[0].abs() >= 0.999).float().mean()),
                "actor/log_std_raw_min": float(raw_std.min()),
                "actor/log_std_raw_max": float(raw_std.max()),
                "actor/log_std_lower_saturation": float(
                    (raw_std < alg.actor.min_log_std).float().mean()
                ),
                "actor/log_std_upper_saturation": float(
                    (raw_std > alg.actor.max_log_std).float().mean()
                ),
            }
        )
        for q, key in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
            rollout_metrics[f"actor/physical_std_{key}"] = float(physical_std.flatten().quantile(q))
    collected = time.monotonic()
    batch = vector.num_envs * rollout_steps
    covered_per_epoch = batch // alg.num_mini_batches * alg.num_mini_batches
    expected_steps = alg.num_learning_epochs * alg.num_mini_batches
    health = task.tracker["ppo"]
    losses, guard = guarded_update(
        alg,
        probe,
        old,
        max_lr=health["max_learning_rate"],
        mean_limit=health["max_probe_kl"],
        max_limit=health["max_probe_kl_per_row"],
        critic_limit=health["max_probe_value"],
    )
    accepted = guard["ppo/accepted_minibatches"]
    if losses is None:
        return {
            **rollout_metrics,
            **guard,
            "ppo/minibatches": 0,
            "ppo/unique_coverage": 0.0,
            "ppo/learning_rate": alg.learning_rate,
            "performance/gpu_reserved_bytes": torch.cuda.memory_reserved(vector.device)
            if vector.device.type == "cuda"
            else 0,
            "performance/rollout_seconds": collected - start,
            "performance/optimize_seconds": time.monotonic() - collected,
        }
    with torch.inference_mode():
        if accepted != expected_steps or covered_per_epoch != batch:
            raise RuntimeError(
                f"Incomplete PPO optimization or coverage: {accepted}/{expected_steps}, "
                f"{covered_per_epoch}/{batch}"
            )
        std = torch.cat([values for values, _ in exploration])
        stages = torch.cat([stage for _, stage in exploration])
        result = {
            **rollout_metrics,
            **guard,
            "ppo/value_loss": losses["value"],
            "ppo/policy_loss": losses["surrogate"],
            "ppo/entropy": losses["entropy"],
            "ppo/minibatches": accepted,
            "ppo/unique_coverage": covered_per_epoch / batch,
            "ppo/actor_grad_clipped_peak": guard["ppo/actor_grad_after_clip"],
            "ppo/critic_grad_clipped_peak": guard["ppo/critic_grad_after_clip"],
            "ppo/action_std": float((std / alg.actor.action_scale).mean()),
            "ppo/action_std_rad": float(std.mean()),
            "ppo/action_std_rad_min": float(std.min()),
            "ppo/action_std_rad_max": float(std.max()),
            "ppo/learning_rate": alg.learning_rate,
            "performance/gpu_reserved_bytes": torch.cuda.memory_reserved(vector.device)
            if vector.device.type == "cuda"
            else 0,
            "performance/rollout_seconds": collected - start,
            "performance/optimize_seconds": time.monotonic() - collected,
        }
        high = alg.actor.max_log_std.exp() * alg.actor.action_scale
        low = alg.actor.min_log_std.exp() * alg.actor.action_scale
        for i, label in enumerate(EXPLORATION_STAGES):
            subset = std[stages == i]
            if not subset.numel():
                continue
            prefix = f"exploration/std_rad_by_state/{label}"
            quantiles = subset.flatten().quantile(subset.new_tensor([0.1, 0.5, 0.9])).tolist()
            result.update(
                {
                    f"{prefix}/{key}": value
                    for key, value in zip(
                        ("p10", "median", "p90"),
                        quantiles,
                        strict=True,
                    )
                }
            )
            result.update(
                {
                    f"{prefix}/count": len(subset),
                    f"{prefix}/mean": float(subset.mean()),
                    f"{prefix}/min": float(subset.min()),
                    f"{prefix}/max": float(subset.max()),
                    f"{prefix}/lower_fraction": float((subset <= low + 1e-7).float().mean()),
                    f"{prefix}/upper_fraction": float((subset >= high - 1e-7).float().mean()),
                }
            )
            result.update(
                {f"{prefix}/joint_{j}": value for j, value in enumerate(subset.mean(0).tolist())}
            )
        if not all(math.isfinite(value) for value in result.values()):
            raise FloatingPointError("Non-finite PPO statistics")
    return result


def initialize(args, runner, device):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {"initialization": "random", "seed": torch.initial_seed(), "git_commit": commit}


def validate(env):
    task = env.task
    if (
        sum(task.OBS_WIDTHS[name] for name in ACTOR_GROUPS) != 269
        or task.dt != task.tracker["control_dt"]
    ):
        raise ValueError("Invalid Mani observation or control period")
    if task.env.max_episode_length <= task.hold_steps:
        raise ValueError("Episode needs time for both approach and five-second hold")


@torch.inference_mode()
def promotion_evaluation(task, actor, cfg, backend, update):
    if update % cfg["promotion_eval_interval_updates"]:
        return
    device = task.device
    level = task.pspi.frontier
    episodes = cfg["promotion_eval_episodes"]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            totals = evaluate_course(cfg, actor, backend, level, episodes)
    finally:
        # UniLab managers hold cycles that retain the closed evaluation world's tensors.
        gc.collect()
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    record_course_evaluation(task.pspi, cfg, level, update, totals)


def evaluate_course(cfg, actor, backend, level, episodes):
    env = build_env(
        {**cfg, "seed": cfg["seed"] + 10_000 + level},
        num_envs=episodes,
        backend=backend,
        evaluation=(level, "standing"),
    )
    try:
        vector = shared.ClimbingVector(env)
        obs = vector.get_observations()
        for _ in range(env.max_episode_length):
            obs, _, _, _ = vector.step(actor(obs))
            if env.task.episode_count.all():
                break
        return dict(zip(OUTCOMES, env.task.last_episode.sum(0).tolist(), strict=True))
    finally:
        env.close()


def record_course_evaluation(pspi, cfg, level, update, totals):
    final_course = level == len(SLOPES) - 1
    rates = episode_rates(totals, final_course=final_course)
    evaluated = int(totals["episodes"])
    promoted = not final_course and pspi.promote(
        int(totals["safe_stable3"]),
        evaluated,
        threshold=cfg["promotion_success_rate"],
        minimum_episodes=cfg["promotion_eval_episodes"],
    )
    pspi.evaluation = {
        "evaluated_slope": SLOPES[level],
        "evaluation_update": update,
        "evaluation_episode_count": evaluated,
        "evaluation_stable3_rate": rates["ever_stable3_rate"],
        "evaluation_stable5_rate": rates["ever_stable5_rate"],
        "evaluation_safe_stable3_rate": rates["safe_stable3_rate"],
        "evaluation_safe_stable5_rate": rates["safe_stable5_rate"],
        "evaluation_safe_success_rate": rates["success_rate"],
        "evaluation_correct_contact_rate": rates["correct_contact_rate"],
        "evaluation_precise5_rate": rates["precise5_rate"],
        "evaluation_safe_precise5_rate": rates["safe_precise5_rate"],
        "evaluation_collision_rate": rates["collision_rate"],
        "evaluation_fall_rate": rates["fall_rate"],
        "evaluation_terminal_stable_rate": rates["terminal_stable_rate"],
        "evaluation_foot_error_m": totals["final_foot_error_m"] / max(evaluated, 1),
        "promoted_from": SLOPES[level] if promoted else 0,
        "promoted_to": SLOPES[pspi.frontier] if promoted else 0,
    }


def train(args):
    cfg = yaml.safe_load(args.config.read_text())
    if args.envs is not None:
        cfg["num_envs"] = args.envs
    if args.minutes is not None:
        cfg["training_minutes"] = args.minutes
    interval = args.checkpoint_interval_minutes or 15
    if interval < 1:
        raise ValueError("The checkpoint interval must be at least one minute")
    if args.resume:
        saved = read_checkpoint(args.resume)
        cfg = dict(saved["run_config"])
        if args.envs is not None and args.envs != cfg["num_envs"]:
            raise ValueError("Resume requires the original number of worlds")
        if args.minutes is not None and args.minutes != cfg["training_minutes"]:
            raise ValueError("Resume requires the original time budget")

    if not all(
        key in cfg["ppo"]
        for key in ("max_learning_rate", "max_probe_kl", "max_probe_kl_per_row", "max_probe_value")
    ):
        raise ValueError(
            "Legacy training config: use the checkpoint for evaluation or start a guarded run"
        )
    if not 0 < cfg["ppo"]["learning_rate"] <= cfg["ppo"]["max_learning_rate"]:
        raise ValueError("Initial learning rate must not exceed its ceiling")
    warned = False
    collapse_windows = 0

    def monitor_progress(task, stats, elapsed):
        nonlocal warned, collapse_windows
        if stats.get("ppo/rejected_update"):
            return "PPO update rejected and rolled back"
        prefixes = [f"{slope}deg/standing" for slope in SLOPES]
        episodes = sum(stats.get(f"{p}/episodes", 0) for p in prefixes)
        collisions = sum(stats.get(f"{p}/collision", 0) for p in prefixes)
        duration = sum(
            stats.get(f"{p}/episode/length_seconds", 0) * stats.get(f"{p}/episodes", 0)
            for p in prefixes
        ) / max(episodes, 1)
        limit = cfg["pspi"]
        collapse = (
            episodes >= limit["collapse_min_episodes"]
            and collisions / max(episodes, 1) >= limit["collapse_collision_rate"]
            and duration < limit["collapse_episode_seconds"]
        )
        collapse_windows = collapse_windows + 1 if collapse else 0
        stats["diagnostic/collapse_windows"] = collapse_windows
        stats["episode/length_seconds"] = duration
        stats["episode/collision_rate"] = collisions / max(episodes, 1)
        stats["episode/fall_rate"] = sum(stats.get(f"{p}/fall", 0) for p in prefixes) / max(
            episodes, 1
        )
        stats["episode/timeout_rate"] = sum(stats.get(f"{p}/timeout", 0) for p in prefixes) / max(
            episodes, 1
        )
        if collapse_windows >= limit["collapse_windows"]:
            return "Persistent collisions and short normal-start episodes"
        if (
            not task.node_visit_counts.any()
            and not task.pspi.totals[:, OUTCOMES.index("first")].any()
        ):
            if not warned and elapsed >= 60 * limit["zero_progress_minutes"]:
                warned = True
                print("WARNING: no physical ground visit or front support", flush=True)
            if elapsed >= 60 * limit["zero_progress_stop_minutes"]:
                return "No physical ground visit or front support by diagnostic time limit"
        return None

    def train_update(vector, runner, rollout_steps):
        stats = update(vector, runner, rollout_steps)
        task = vector.unilab.task
        number = task.update + 1
        since = time.monotonic()
        if args.backend == "mjwarp" and not stats.get("ppo/rejected_update"):
            promotion_evaluation(task, runner.alg.actor, cfg, args.backend, number)
        stats["performance/promotion_eval_seconds"] = time.monotonic() - since
        return stats

    recipe = shared.TrainingRecipe(
        schema=SCHEMA,
        algorithm_name="PPO Go2 Unified Contact Tracker",
        build=partial(build_env, backend=args.backend),
        configure=runner_config,
        contract=contract,
        initialize=initialize,
        update=train_update,
        validate=validate,
        checkpoint_interval_minutes=interval,
        recovery_interval_minutes=5,
        retain_initial_checkpoint=True,
        stop_reason=monitor_progress,
    )
    shared.train(args, cfg, recipe)


def add_train_arguments(parser):
    parser.add_argument("--config", type=Path, default=SETTINGS)
    parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mjwarp")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--minutes", type=float)
    parser.add_argument(
        "--checkpoint-interval-minutes",
        type=int,
        help="Save at this time interval and at shutdown, with an initial checkpoint",
    )
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
