"""Single-policy PPO with the Mani KL guard and a bounded physical exploration scale."""

import math
import time
from functools import partial
from pathlib import Path

import torch
import yaml
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from torch import nn

from .. import ppo_climbing as shared
from ..configuration_bank import TaskKey
from ..dual_head_ppo import DualHeadPPO, PPOUpdateSnapshot, intermediate_layers, observation_scale
from ..scene import CONFIGS, ROOT, load_config
from ..unilab.env import make_env
from .data import GROUPS
from .task import ACTOR_GROUPS, AUDIT_GEOMS, ContactTrackerTask

SCHEMA = "go2-mani-contact-tracker/1"
SETTINGS = CONFIGS / "ppo_contact_tracker.yaml"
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
            nn.Linear(256, output_dim),
        )
        with torch.no_grad():
            nn.init.uniform_(self.mlp[-1].weight, -1e-3, 1e-3)
            nn.init.zeros_(self.mlp[-1].bias)
        scale = torch.tensor(scale)
        self.log_std = nn.Parameter((initial_std_rad / scale).log())
        self.register_buffer("min_log_std", (minimum_std_rad / scale).log())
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
        return self.log_std.clamp(self.min_log_std, self.max_log_std)


class ContactCritic(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim),
            *intermediate_layers(self.obs_dim, 512, 256, 128),
            nn.Linear(128, output_dim),
        )


class ContactPPO(PPO):
    _loss = DualHeadPPO._loss
    _adapt_learning_rate = DualHeadPPO._adapt_learning_rate

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        max_update_kl,
        min_learning_rate,
        max_learning_rate,
        **kwargs,
    ):
        super().__init__(actor, critic, storage, normalize_advantage_per_mini_batch=False, **kwargs)
        self.max_update_kl = max_update_kl
        self.min_learning_rate = min_learning_rate
        self.max_learning_rate = max_learning_rate
        if not (
            0 < self.min_learning_rate <= self.learning_rate <= self.max_learning_rate
            and 0 < 2 * self.desired_kl < self.max_update_kl
        ):
            raise ValueError("Invalid learning-rate or KL bounds")
        self.probes = {
            f"{prefix}/{name}": module
            for prefix, model in (("actor", actor), ("critic", critic))
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        }

    def process_env_step(self, obs, rewards, dones, extras):
        if extras["terminal"] is not None:
            rewards = rewards.clone()
            rewards[extras["timeout"]] += self.gamma * self.critic(extras["terminal"]).flatten()
        super().process_env_step(obs, rewards, dones, {})

    def update(self):
        snapshot = PPOUpdateSnapshot(self.optimizer)
        before = [layer.weight.detach().clone() for layer in self.probes.values()]
        sums = torch.zeros(5, device=self.device)
        grad = torch.zeros(len(self.probes) + 2, device=self.device)
        batch_size = (
            self.storage.actions.shape[0] * self.storage.actions.shape[1] // self.num_mini_batches
        )
        weights = torch.ones(batch_size, 1, device=self.device)
        peak_kl, current_kl, accepted, attempted = 0.0, 0.0, 0, 0
        rolled_back, early_stop = False, False
        for batch in self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        ):
            attempted += 1
            loss, stats = self._loss(batch, weights, weights)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                norms = [
                    (layer.weight.grad.square().sum() + layer.bias.grad.square().sum()).sqrt()
                    for layer in self.probes.values()
                ]
                norms.extend(
                    (
                        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm),
                        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm),
                    )
                )
                grad = grad.maximum(torch.stack(norms))
            self.optimizer.step()
            with torch.no_grad():
                self.actor.log_std.clamp_(self.actor.min_log_std, self.actor.max_log_std)
                self.actor(batch.observations, stochastic_output=True)
                kl = self.actor.get_kl_divergence(
                    batch.old_distribution_params, self.actor.output_distribution_params
                )
                current_kl = float(kl.mean())
            if math.isfinite(current_kl):
                peak_kl = max(peak_kl, current_kl)
            if not math.isfinite(current_kl) or current_kl > self.max_update_kl:
                snapshot.restore()
                self.learning_rate = max(self.min_learning_rate, self.learning_rate * 0.5)
                for group in self.optimizer.param_groups:
                    group["lr"] = self.learning_rate
                rolled_back = True
                accepted = 0
                sums.zero_()
                break
            accepted += 1
            sums.add_(stats.flatten())
            if current_kl > 2 * self.desired_kl:
                early_stop = True
                break
        if not rolled_back:
            self._adapt_learning_rate(sums.new_tensor(peak_kl))
        self.storage.clear()
        fields = ("policy_loss", "entropy", "kl", "clip_fraction", "value_loss")
        result = {
            f"ppo/{name}": value
            for name, value in zip(fields, (sums / max(1, accepted)).tolist(), strict=True)
        }
        with torch.no_grad():
            changes = [
                (layer.weight - old).abs().max()
                for layer, old in zip(self.probes.values(), before, strict=True)
            ]
        result.update(
            {
                f"parameter_change/{name}": value
                for name, value in zip(self.probes, torch.stack(changes).tolist(), strict=True)
            }
        )
        result.update(
            {
                f"grad/{name}": value
                for name, value in zip(
                    (*self.probes, "actor_total", "critic_total"), grad.tolist(), strict=True
                )
            }
        )
        result.update(
            {
                "ppo/attempted_minibatch_kl": peak_kl,
                "ppo/rollback": int(rolled_back),
                "ppo/kl_early_stop": int(early_stop),
                "ppo/minibatches_accepted": accepted,
                "ppo/minibatches_attempted": attempted,
                "ppo/learning_rate": self.learning_rate,
            }
        )
        return result


def data_path(cfg):
    return ROOT / cfg["data"]


def build_env(cfg, *, num_envs, backend, visual=False, evaluation=None, variation=0.0):
    scene = load_config(CONFIGS / "low_button_preview.yaml")
    scene["scene"]["front_foot_ramp_friction"] = 0.65
    env = make_env(
        config=scene,
        backend_type=backend,
        phase="approach_brace",
        num_envs=num_envs,
        fixed_key=TaskKey(90, 0.75, 0.0, "FL"),
        force_mani=True,
        fixed_command=(0.0, 0.0, 0.0),
        full_start=True,
        visual=visual,
        sim_dt=cfg["physics_dt"],
        seed=cfg["seed"],
        episode_seconds=cfg["episode_seconds"],
        bank_path=shared.BANK,
        audit_geoms=AUDIT_GEOMS,
        track_com=True,
        task_type=ContactTrackerTask,
        task_kwargs={
            "tracker": cfg,
            "data_path": data_path(cfg),
            "evaluation": evaluation,
            "variation": variation,
        },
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
    config["algorithm"].update(
        class_name=f"{module}:ContactPPO",
        **{
            key: cfg["ppo"][key]
            for key in ("max_update_kl", "min_learning_rate", "max_learning_rate")
        },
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
    task, alg = vector.unilab.task, runner.alg
    start = time.monotonic()
    sums = torch.zeros(2, device=vector.device)
    alg.train_mode()
    obs = vector.get_observations()
    with torch.inference_mode():
        for _ in range(rollout_steps):
            raw = alg.act(obs)
            obs, reward, done, extras = vector.step(raw)
            sums += torch.stack((reward.mean(), (raw.abs() >= 1).float().mean()))
            alg.process_env_step(obs, reward, done, extras)
        alg.compute_returns(obs)
        storage = alg.storage
        tensors = (
            storage.actions,
            storage.actions_log_prob,
            storage.rewards,
            storage.returns,
            storage.advantages,
            storage.values,
            *storage.distribution_params,
            *storage.observations.values(),
            *obs.values(),
        )
        if not torch.stack([tensor.isfinite().all() for tensor in tensors]).all():
            raise RuntimeError("Non-finite rollout, Gaussian action distribution or GAE")
        if overflow := int(vector.unilab.overflow):
            raise RuntimeError(f"MJWarp buffer overflow mask {overflow:#x}")
    collect = time.monotonic() - start
    result = alg.update()
    with torch.no_grad():
        std = alg.actor.bounded_log_std().exp() * task.targets.scale
        reward, saturation = (sums / rollout_steps).tolist()
        result.update(
            {
                "ppo/mean_reward": reward,
                "ppo/action_saturation": saturation,
                "ppo/action_std_rad": float(std.mean()),
                "ppo/action_std_max_rad": float(std.max()),
                "performance/collection_seconds": collect,
                "performance/optimization_seconds": time.monotonic() - start - collect,
            }
        )
    if vector.device.type == "cuda":
        free, total = torch.cuda.mem_get_info(vector.device)
        result["performance/gpu_device_used_bytes"] = total - free
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError("Non-finite PPO statistics")
    return result


def initialize(args, runner, device):
    if any(
        not p.requires_grad
        for model in (runner.alg.actor, runner.alg.critic)
        for p in model.parameters()
    ):
        raise RuntimeError("All Actor and Critic parameters must be trainable")
    return {"initialization": "random", "seed": torch.initial_seed()}


def validate(env):
    task = env.task
    if (
        sum(task.OBS_WIDTHS[name] for name in ACTOR_GROUPS) != 277
        or task.dt != task.tracker["control_dt"]
    ):
        raise ValueError("Invalid tracker policy observation or control period")
    if not math.isclose(task.contact_steps * task.dt, task.tracker["contact_seconds"]):
        raise ValueError("Contact duration must be an integer number of control steps")
    if not (
        0
        < task.tracker["minimum_std_rad"]
        <= task.tracker["initial_std_rad"]
        <= task.tracker["maximum_std_rad"]
    ):
        raise ValueError("Invalid physical exploration limits")


def best_checkpoints(task, stats):
    best = []
    for group in GROUPS:
        metric = (
            stats[f"{group}/success"] * 20
            + stats[f"{group}/stable_5s"] * 10
            + stats[f"{group}/stable_2s"] * 5
            + stats[f"{group}/second_front"] * 3
            + stats[f"{group}/first_front"]
            + stats[f"{group}/hold_peak_seconds"]
        )
        if stats[f"{group}/episodes"] and metric > task.best_score.get(group, -1):
            task.best_score[group] = metric
            best.append(group)
    return best


def train(args):
    cfg = yaml.safe_load(args.config.read_text())
    if args.envs is not None:
        cfg["num_envs"] = args.envs
    if args.minutes is not None:
        cfg["training_minutes"] = args.minutes
    if args.checkpoint_interval_minutes is not None:
        cfg["checkpoint_interval_minutes"] = args.checkpoint_interval_minutes
    interval = cfg.get("checkpoint_interval_minutes")
    if interval is not None and interval < 1:
        raise ValueError("The checkpoint interval must be at least one minute")
    recipe = shared.TrainingRecipe(
        schema=SCHEMA,
        algorithm_name="PPO (Go2 Mani Contact Tracker)",
        build=partial(build_env, backend=args.backend),
        configure=runner_config,
        contract=contract,
        initialize=initialize,
        update=update,
        validate=validate,
        best_checkpoints=best_checkpoints if interval is None else None,
        checkpoint_minutes=(15, 30, 60, 90, 120),
        checkpoint_interval_minutes=interval,
        retain_initial_checkpoint=True,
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
