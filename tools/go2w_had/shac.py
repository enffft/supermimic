"""Short-horizon policy gradients and TD(lambda) on one physical rollout."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from .policy import Actor, Critic
from .reference_tracking import CATEGORIES, MOTION_KEYS, VELOCITY_AXES, VELOCITY_KEYS


def actor_returns(reward, values, failed, truncated, gamma):
    """Sum discounted segment returns, closing each at its real endpoint."""
    discount = torch.ones_like(reward[0])
    total = torch.zeros_like(discount)
    for t in range(len(reward)):
        boundary = failed[t] | truncated[t] | (t == len(reward) - 1)
        bootstrap = boundary & ~failed[t]
        total = total + discount * (reward[t] + gamma * torch.where(bootstrap, values[t], 0.0))
        discount = torch.where(boundary, 1.0, discount * gamma)
    return total


def actor_objective(reward, values, failed, truncated, gamma):
    return -actor_returns(reward, values, failed, truncated, gamma).mean() / len(reward)


@torch.no_grad()
def td_lambda(reward, values, failed, truncated, gamma, lam):
    """Use pre-reset next observations for time limits and zero for failures."""
    carry = values[-1]
    returns = []
    for t in reversed(range(len(reward))):
        boundary = failed[t] | truncated[t]
        continuation = torch.where(boundary, values[t], carry.lerp(values[t], 1.0 - lam))
        carry = reward[t] + gamma * torch.where(failed[t], 0.0, continuation)
        returns.append(carry)
    return torch.stack(returns[::-1])


class SHAC:
    def __init__(self, env, settings):
        self.env, self.settings = env, settings
        self.actor = Actor().to(env.device)
        self.critic = Critic(env.reference.history, scheduled=env.task == "omni").to(env.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=settings["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=settings["critic_lr"])
        self.actor_updates = self.critic_updates = self.physical_steps = 0

    def collect(self, horizon, explore=True, reset=True, diagnostics=False):
        observations, transitions = [], []
        for _ in range(horizon):
            observations.append(self.env.critic_input(self.env.current).detach())
            history = self.env.current.actor_history
            noise = (
                torch.randn_like(self.env.current.previous_action) * self.settings["action_noise"]
                if explore
                else 0.0
            )
            transitions.append(self.env.transition(self.actor(history, noise), reset=reset))
        batch = [torch.stack(items) for items in zip(*transitions, strict=True)]
        (
            rewards,
            costs,
            next_observations,
            failed,
            truncated,
            falls,
            collisions,
            overflow,
            categories,
            velocity_error,
        ) = batch
        values = self.target(next_observations)
        gamma = self.settings["gamma"]
        objective = actor_objective(rewards, values, failed, truncated, gamma)
        targets = td_lambda(rewards, values, failed, truncated, gamma, self.settings["gae_lambda"])
        iteration_limit = (overflow & self.env.physics.iteration_flags) != 0
        hard_error = (overflow & self.env.physics.hard_flags) != 0
        stats = torch.cat(
            (
                rewards.detach().mean().reshape(1),
                costs.detach().mean((0, 1)),
                torch.stack(
                    [
                        event.sum()
                        for event in (
                            failed,
                            truncated,
                            falls,
                            collisions,
                            iteration_limit,
                            hard_error,
                        )
                    ]
                ),
            )
        )
        telemetry = None
        if diagnostics:
            with torch.no_grad():
                rows = torch.cat(
                    (
                        torch.ones_like(rewards)[..., None],
                        rewards[..., None],
                        costs,
                        velocity_error.square(),
                        torch.stack((falls, collisions), -1),
                    ),
                    dim=-1,
                ).flatten(0, 1)
                by_category = torch.zeros((len(CATEGORIES), rows.shape[1]), device=rows.device)
                by_category.index_add_(0, categories.flatten(), rows)
                telemetry = (
                    by_category,
                    torch.stack((values.min(), values.max(), targets.min(), targets.max())),
                )
        return objective, torch.stack(observations), targets, stats, telemetry

    def update(self):
        cfg = self.settings
        loss, observations, targets, stats, telemetry = self.collect(
            cfg["horizon"], diagnostics=True
        )
        self.physical_steps += cfg["horizon"] * self.env.num_envs
        self.actor_opt.zero_grad(set_to_none=True)
        if stats[-1].item():
            raise FloatingPointError(
                f"Warp reported capacity overflows or invalid accelerated states in {int(stats[-1])} lane-steps"
            )
        loss.backward()
        self.env.detach()
        actor_grad = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
        )
        if (
            not torch.isfinite(loss)
            or not torch.isfinite(targets).all()
            or not torch.isfinite(stats).all()
        ):
            raise FloatingPointError("Non-finite rollout objective, target or reward term")
        self.actor_opt.step()
        self.actor_updates += 1

        observations = observations.flatten(0, 1)
        targets = targets.flatten()
        losses = []
        for _ in range(cfg["critic_epochs"]):
            permutation = torch.randperm(len(targets), device=targets.device)
            for indices in permutation.tensor_split(cfg["critic_minibatches"]):
                error = F.mse_loss(self.critic(observations[indices]), targets[indices])
                self.critic_opt.zero_grad(set_to_none=True)
                error.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
                )
                self.critic_opt.step()
                self.critic_updates += 1
                losses.append(error.detach())
        with torch.no_grad():
            for target, param in zip(
                self.target.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(param, 1.0 - cfg["target_decay"])
        by_category, value_range = telemetry
        global_values = (
            torch.cat(
                (
                    loss.detach()[None],
                    actor_grad.detach()[None],
                    torch.stack(losses).mean()[None],
                    stats,
                    value_range,
                    self.env.scheduled_episodes.reshape(1),
                )
            )
            .cpu()
            .tolist()
        )
        global_keys = (
            "actor_loss",
            "actor_grad_norm",
            "critic_mse",
            "reward",
            *MOTION_KEYS,
            *VELOCITY_KEYS,
            "failed",
            "truncated",
            "falls",
            "collisions",
            "solver_limit",
            "bad_physics",
            "target_value_min",
            "target_value_max",
            "td_lambda_min",
            "td_lambda_max",
            "scheduled_episodes",
        )
        metrics = dict(zip(global_keys, global_values, strict=True))
        metrics["actor_gradient_clipped"] = metrics["actor_grad_norm"] > cfg["gradient_clip"]
        starts = self.env.episode_starts.tolist()
        total_starts = sum(starts)
        metrics["categories"] = {}
        for category, row, count in zip(CATEGORIES, by_category.tolist(), starts, strict=True):
            steps, reward, *components, falls, collisions = row
            costs, velocities = components[:5], components[5:]
            metrics["categories"][category] = dict(
                steps=int(steps),
                command_fraction=steps / (cfg["horizon"] * self.env.num_envs),
                episode_starts=count,
                sampled_fraction=count / total_starts if total_starts else None,
                reward=reward / steps if steps else None,
                falls=int(falls),
                collisions=int(collisions),
                fall_rate=falls / steps if steps else None,
                collision_rate=collisions / steps if steps else None,
                tracking_cost={
                    key: val / steps if steps else None
                    for key, val in zip(MOTION_KEYS + VELOCITY_KEYS, costs, strict=True)
                },
                velocity_rmse={
                    key: (val / steps) ** 0.5 if steps else None
                    for key, val in zip(VELOCITY_AXES, velocities, strict=True)
                },
            )
        self.env.episode_starts.zero_()
        self.env.scheduled_episodes.zero_()
        return metrics
