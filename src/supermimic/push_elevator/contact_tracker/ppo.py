"""Single-policy PPO for final-contact Mani and PSPI."""

import math
import subprocess
import time
from functools import partial
from pathlib import Path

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
from .task import ACTOR_GROUPS, AUDIT_GEOMS, ContactTrackerTask

SCHEMA = "go2-mani-contact-pspi/dense"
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
        maximum_std_rad,
    ):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim),
            *intermediate_layers(self.obs_dim, 2048, 1024, 512, 256),
            nn.Linear(256, output_dim),
        )
        with torch.no_grad():
            nn.init.uniform_(self.mlp[-1].weight, -1e-3, 1e-3)
            nn.init.zeros_(self.mlp[-1].bias)
        scale = torch.tensor(scale)
        self.log_std = nn.Parameter((initial_std_rad / scale).log())
        self.register_buffer("max_log_std", (maximum_std_rad / scale).log())
        self.distribution = HeteroscedasticGaussianDistribution(
            output_dim,
            std_type="log",
            std_range=(1e-4, 2.0),
        )

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        mean = self.mlp(torch.cat([obs[key] for key in ACTOR_GROUPS], -1)).tanh()
        if stochastic_output:
            self.distribution.update(
                torch.stack((mean, self.bounded_log_std().expand_as(mean)), -2)
            )
            return self.distribution.sample()
        return mean

    def bounded_log_std(self):
        return self.log_std.clamp_max(self.max_log_std)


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
        task_kwargs={"tracker": cfg, "data_path": data_path(cfg), "evaluation": evaluation},
        settings_overrides={"approach": {"enable_button_manipulation": False}},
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
        **{key: cfg[key] for key in ("initial_std_rad", "maximum_std_rad")},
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
    }


def contract(env, cfg, runner_cfg):
    task = env.task
    return {
        "actor": actor_contract(task),
        "backend": env.backend.backend_type,
        "envs": env.num_envs,
        "physics_dt": env.physics_dt,
        "data_sha256": shared.digest(data_path(cfg)),
        "settings": task.cfg,
        "scene": task.config,
        "run": cfg,
        "ppo": runner_cfg,
    }


def load_actor(env, cfg, checkpoint):
    if checkpoint["contract"]["actor"] != actor_contract(env.task) or checkpoint["contract"][
        "data_sha256"
    ] != shared.digest(data_path(cfg)):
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
    with torch.inference_mode():
        probe = obs[: min(vector.num_envs, 1024)]
        for step in range(rollout_steps):
            action = alg.act(obs)
            if step == 0:
                old = tuple(
                    param[: len(probe)].clone() for param in alg.actor.output_distribution_params
                )
            obs, reward, done, extra = vector.step(action)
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
        if int(vector.unilab.overflow):
            raise RuntimeError("MJWarp contact or constraint buffer overflow")
    collected = time.monotonic()
    grad = torch.zeros(2, device=vector.device)
    accepted = 0

    def observe_step(optimizer, args, kwargs):
        nonlocal accepted
        norms = torch.stack(
            [
                torch.linalg.vector_norm(
                    torch.stack(
                        [
                            parameter.grad.detach().norm()
                            for parameter in model.parameters()
                            if parameter.grad is not None
                        ]
                    )
                )
                for model in (alg.actor, alg.critic)
            ]
        )
        if not norms.isfinite().all():
            raise FloatingPointError("Non-finite PPO gradient")
        grad.copy_(torch.maximum(grad, norms))
        accepted += 1

    hook = alg.optimizer.register_step_pre_hook(observe_step)
    try:
        losses = alg.update()
    finally:
        hook.remove()
    with torch.inference_mode():
        alg.actor(probe, stochastic_output=True)
        kl = alg.actor.get_kl_divergence(old, alg.actor.output_distribution_params).mean()
        if not all(
            p.isfinite().all() for model in (alg.actor, alg.critic) for p in model.parameters()
        ):
            raise FloatingPointError("Non-finite PPO parameters")
        std = alg.actor.bounded_log_std().exp()
        result = {
            "ppo/value_loss": losses["value"],
            "ppo/policy_loss": losses["surrogate"],
            "ppo/entropy": losses["entropy"],
            "ppo/probe_kl": float(kl),
            "ppo/minibatches": accepted,
            "ppo/unique_coverage": min(1.0, accepted / alg.num_mini_batches),
            "ppo/actor_grad_clipped_peak": float(grad[0]),
            "ppo/critic_grad_clipped_peak": float(grad[1]),
            "ppo/action_std": float(std.mean()),
            "ppo/action_std_rad": float((std * 1.30).mean()),
            "ppo/action_std_rad_min": float((std * 1.30).min()),
            "ppo/action_std_rad_max": float((std * 1.30).max()),
            "ppo/learning_rate": alg.learning_rate,
            "performance/rollout_seconds": collected - start,
            "performance/optimize_seconds": time.monotonic() - collected,
        }
        if not all(math.isfinite(value) for value in result.values()):
            raise FloatingPointError("Non-finite PPO statistics")
    return result


def initialize(args, runner, device):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {"initialization": "random", "seed": torch.initial_seed(), "git_commit": commit}


def validate(env):
    task = env.task
    if (
        sum(task.OBS_WIDTHS[name] for name in ACTOR_GROUPS) != 245
        or task.dt != task.tracker["control_dt"]
    ):
        raise ValueError("Invalid Mani observation or control period")
    if task.env.max_episode_length <= task.hold_steps:
        raise ValueError("Episode needs time for both approach and five-second hold")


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

    def stop_reason(task, stats, elapsed):
        if (
            elapsed > 60 * cfg["pspi"]["zero_progress_minutes"]
            and task.pspi.frontier == 0
            and not task.pspi.totals[:, 2:4].any()
            and not task.pspi.count.any()
        ):
            return "no forward PSPI visits or front load after the initial slope exploration budget"
        return None

    recipe = shared.TrainingRecipe(
        schema=SCHEMA,
        algorithm_name="PPO Go2 Mani PSPI",
        build=partial(build_env, backend=args.backend),
        configure=runner_config,
        contract=contract,
        initialize=initialize,
        update=update,
        validate=validate,
        checkpoint_interval_minutes=interval,
        retain_initial_checkpoint=True,
        stop_reason=stop_reason,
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
