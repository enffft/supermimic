"""Shared SuperMimic Actor and upstream RSL-RL PPO smoke integration."""

from copy import deepcopy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from torch import nn

from supermimic.policy.nets import Policy, PolicyCfg

from .observations import PRIVILEGED_SIZE, TASK_SIZE


class Go2LocoManiActor(MLPModel):
    """Same SiLU/tanh mean architecture used by the Go2 PPO comparison."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
        hidden = kwargs.get("hidden_dims", (2048, 1024, 512, 256))
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        history = obs["proprio"].shape[-1] // 42
        policy = Policy(
            PolicyCfg(
                history=history,
                num_joints=output_dim,
                goal_dim=TASK_SIZE + PRIVILEGED_SIZE,
                goal_interface="loco_mani",
                goal_encoding="direct",
                action_output="tanh",
                goal_term_sizes=(TASK_SIZE + PRIVILEGED_SIZE,),
                goal_term_scale=(1.0,),
                decoder_hidden=tuple(hidden),
            )
        )
        self.mlp = nn.Sequential(
            FixedScale(torch.cat((policy.decoder.scale, policy.decoder.goal_scale))),
            policy.decoder.mlp.net,
            nn.Tanh(),
        )


class FixedScale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", scale)

    def forward(self, x):
        return x * self.scale


class SmokeRunner(OnPolicyRunner):
    """Report measured losses from the upstream rollout / GAE / optimizer update."""

    def update_once(self):
        obs = self.env.get_observations()
        self.alg.train_mode()
        transitions = self.cfg["num_steps_per_env"] * self.env.num_envs
        sampled_modes = {"locomotion": 0, "manipulation": 0}
        with torch.inference_mode():
            for _ in range(self.cfg["num_steps_per_env"]):
                mani = int(obs["task"][:, 3].sum())
                sampled_modes["manipulation"] += mani
                sampled_modes["locomotion"] += self.env.num_envs - mani
                action = self.alg.act(obs)
                obs, reward, done, extras = self.env.step(action)
                finite = all(torch.isfinite(item).all() for item in (*obs.values(), action, reward))
                if not finite or action.shape != (self.env.num_envs, 12):
                    raise RuntimeError("Invalid PPO rollout values or action shape")
                self.alg.process_env_step(obs, reward, done, extras)
            self.alg.compute_returns(obs)
        before = next(self.alg.actor.parameters()).detach().clone()
        losses = self.alg.update()
        changed = not torch.equal(before, next(self.alg.actor.parameters()).detach())
        if not changed or not all(torch.isfinite(torch.tensor(v)) for v in losses.values()):
            raise RuntimeError("PPO failed to update finite actor parameters")
        return {
            "transitions": transitions,
            "mode_transitions": sampled_modes,
            "losses": losses,
            "actor_parameters_changed": changed,
        }


def runner_config(steps=8, *, learning_epochs=5, mini_batches=4):
    return {
        "num_steps_per_env": steps,
        "obs_groups": {
            "actor": ["proprio", "task", "privileged"],
            "critic": ["proprio", "task", "privileged"],
        },
        "actor": {
            "class_name": "supermimic.push_elevator.ppo:Go2LocoManiActor",
            "hidden_dims": [2048, 1024, 512, 256],
            "activation": "swish",
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.3,
                "std_type": "log",
            },
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [256, 128], "activation": "swish"},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": learning_epochs,
            "num_mini_batches": mini_batches,
            "learning_rate": 2.0e-4,
            "gamma": 0.99,
            "lam": 0.95,
            "entropy_coef": 0.01,
            "clip_param": 0.20,
            "desired_kl": 0.01,
            "schedule": "adaptive",
        },
        "logger": "tensorboard",
        "save_interval": 10,
    }


def smoke(vector, steps=8, updates=1):
    if not 1 <= updates <= 3:
        raise ValueError("Use 1–3 smoke updates")
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    config = runner_config(steps, learning_epochs=1)
    runner = SmokeRunner(vector, deepcopy(config), device="cpu")
    observations = vector.get_observations()
    with torch.inference_mode():
        deterministic = runner.alg.actor(observations)
    return {
        "device": vector.device,
        "num_envs": vector.num_envs,
        "observation_shapes": {key: list(value.shape) for key, value in observations.items()},
        "action_shape": list(deterministic.shape),
        "rejected_tasks": len(vector.rejected_tasks),
        "updates": [runner.update_once() for _ in range(updates)],
    }
