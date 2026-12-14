"""Dual-head policy models and grouped objectives on the RSL-RL PPO lifecycle."""

from copy import deepcopy
from itertools import pairwise

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch import nn

from supermimic.policy.nets import PolicyCfg

from .dual_head_task import LOCO_HEAD, MANI_HEAD, MANI_TASK
from .ppo import FixedScale
from .teacher import HISTORY_TERMS


def observation_scale(width):
    scales = PolicyCfg().obs_term_scale
    proprio = [
        torch.full((5 * count,), 1.0 / scale)
        for count, scale in zip(HISTORY_TERMS, scales, strict=True)
    ]
    return FixedScale(torch.cat((*proprio, torch.ones(width - 210))))


def intermediate_layers(*widths):
    return [
        layer
        for inputs, outputs in pairwise(widths)
        for layer in (nn.Linear(inputs, outputs), nn.SiLU())
    ]


class DualHeadActor(MLPModel):
    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *,
        initial_action,
        initial_std,
        mani_geometry_dim=0,
    ):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim), *intermediate_layers(self.obs_dim, 2048, 1024, 512)
        )
        self.loco_head = nn.Sequential(*intermediate_layers(512, 256), nn.Linear(256, output_dim))
        self.mani_geometry_dim = mani_geometry_dim
        self.mani_head = nn.Sequential(
            *intermediate_layers(512 + mani_geometry_dim, 256), nn.Linear(256, output_dim)
        )
        with torch.no_grad():
            bias = torch.tensor(initial_action).atanh()
            for head in (self.loco_head, self.mani_head):
                nn.init.uniform_(head[-1].weight, -1e-3, 1e-3)
                head[-1].bias.copy_(bias)
        self.log_std_loco = nn.Parameter(torch.tensor(initial_std[LOCO_HEAD]).log())
        self.log_std_mani = nn.Parameter(torch.tensor(initial_std[MANI_HEAD]).log())
        self.distribution = HeteroscedasticGaussianDistribution(
            output_dim, std_type="log", std_range=(0.005, 1.0)
        )

    def features(self, obs):
        latent = self.get_latent(obs)
        if self.mani_geometry_dim:
            # Preserve the exact Loco input representation even on Mani rows.
            task = obs["task"]
            latent = torch.cat(
                (
                    latent[:, :213],
                    torch.zeros_like(task[:, 3:]),
                    latent[:, 222:229],
                    torch.zeros_like(latent[:, 229:235]),
                ),
                -1,
            )
        return self.mlp(latent)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        feature = self.features(obs)
        mani_feature = (
            torch.cat((feature, obs["mani_geometry"]), -1) if self.mani_geometry_dim else feature
        )
        mani = obs["active_head"] == MANI_HEAD
        mean = torch.where(mani, self.mani_head(mani_feature), self.loco_head(feature)).tanh()
        if stochastic_output:
            log_std = torch.where(mani, self.log_std_mani, self.log_std_loco)
            self.distribution.update(torch.stack((mean, log_std), dim=-2))
            return self.distribution.sample()
        return mean

    @torch.no_grad()
    def inherit_historical_loco(self, source):
        """Split the already validated Terrain-Grounded Actor at its 512D feature layer."""
        decoder = source.decoder
        layers = decoder.mlp.net
        if (layers[0].in_features, self.obs_dim) != (222, 235):
            raise ValueError("Expected a 222D historical Actor and a 235D Dual-Head Actor")
        if decoder.action_output != "tanh":
            raise ValueError("Historical Actor must use tanh action output")
        for src, dest in ((2, 3), (4, 5)):
            self.mlp[dest].load_state_dict(layers[src].state_dict())
        self.mlp[1].weight.copy_(torch.nn.functional.pad(layers[0].weight, (0, 13)))
        self.mlp[1].bias.copy_(layers[0].bias)
        self.mlp[0].scale[:222].copy_(torch.cat((decoder.scale, decoder.goal_scale)))
        self.loco_head[0].load_state_dict(layers[6].state_dict())
        self.loco_head[2].load_state_dict(layers[8].state_dict())

    def exploration_std(self):
        return (
            torch.stack((self.log_std_loco, self.log_std_mani))
            .clamp(*self.distribution.log_std_range)
            .exp()
        )


class DualValueCritic(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim), *intermediate_layers(self.obs_dim, 512, 256)
        )
        self.loco_value = nn.Sequential(*intermediate_layers(256, 128), nn.Linear(128, output_dim))
        self.mani_value = nn.Sequential(*intermediate_layers(256, 128), nn.Linear(128, output_dim))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        feature = self.mlp(self.get_latent(obs))
        return torch.where(
            obs["task_mode"] == MANI_TASK, self.mani_value(feature), self.loco_value(feature)
        )


def group_weights(ids):
    return torch.stack((ids == 0, ids == 1), dim=-1).float()


def group_means(values, weights):
    return (values[:, None] * weights).sum(0) / weights.sum(0).clamp_min(1)


def balanced_mean(means, present):
    return (means * present).sum() / present.sum().clamp_min(1)


def normalize_advantages(storage):
    advantage = storage.advantages.flatten()
    head = storage.observations["active_head"].flatten().long()
    weights = group_weights(head)
    mean = group_means(advantage, weights)
    centered = advantage - mean[head]
    std = group_means(centered.square(), weights).sqrt()
    storage.advantages.copy_((centered / (std[head] + 1e-8)).view_as(storage.advantages))
    return mean, std, weights.sum(0)


def stratified_indices(obs, *, task_fixed=False):
    """Shuffle distinct samples and distribute each task/head stratum round robin."""
    strata = obs["task_mode"].flatten().long()
    if not task_fixed:
        strata = strata + obs["active_head"].flatten().long()
    return tuple((strata == k).nonzero().flatten() for k in range(2 if task_fixed else 3))


def stratified_batches(strata, num_batches):
    shuffled = [pool[torch.randperm(len(pool), device=pool.device)] for pool in strata]
    return torch.cat(shuffled).reshape(-1, num_batches).transpose(0, 1)


class PPOUpdateSnapshot:
    """Restore the policy, value function and Adam moments after an unsafe update."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.parameters = [p for group in optimizer.param_groups for p in group["params"]]
        self.values = [p.detach().clone() for p in self.parameters]
        self.state = deepcopy(optimizer.state_dict())

    @torch.no_grad()
    def restore(self):
        for parameter, saved in zip(self.parameters, self.values, strict=True):
            parameter.copy_(saved)
        self.optimizer.load_state_dict(self.state)


class DualHeadPPO(PPO):
    """Use upstream sampling, rollout tensors and GAE with routed objectives."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        task_fixed=False,
        protect_loco=False,
        freeze_mani=False,
        max_update_kl=None,
        mani_only=False,
        min_learning_rate=1e-5,
        max_learning_rate=1e-2,
        **kwargs,
    ):
        super().__init__(actor, critic, storage, normalize_advantage_per_mini_batch=True, **kwargs)
        self.task_fixed = task_fixed
        self.protect_loco = protect_loco
        self.max_update_kl = max_update_kl
        self.mani_only = mani_only
        self.min_learning_rate = min_learning_rate
        self.max_learning_rate = max_learning_rate
        if not 0 < min_learning_rate <= max_learning_rate:
            raise ValueError("Invalid adaptive learning-rate bounds")
        if (
            mani_only
            and self.schedule == "adaptive"
            and not min_learning_rate <= self.learning_rate <= max_learning_rate
        ):
            raise ValueError("Initial adaptive learning rate must be within bounds")
        if mani_only and (
            not task_fixed
            or protect_loco
            or freeze_mani
            or max_update_kl is None
            or not self.desired_kl
            or self.desired_kl < 0
        ):
            raise ValueError("Independent Mani requires all-Mani routing and positive KL targets")
        if protect_loco:
            actor.mlp.requires_grad_(False)
            actor.loco_head.requires_grad_(False)
            actor.log_std_loco.requires_grad_(False)
        if freeze_mani:
            actor.mani_head.requires_grad_(False)
            actor.log_std_mani.requires_grad_(False)
            critic.mani_value.requires_grad_(False)
        if freeze_mani or max_update_kl is not None:
            self.optimizer.param_groups[0]["params"] = [
                p for p in self.optimizer.param_groups[0]["params"] if p.requires_grad
            ]
        # Sidecar shares the RSL-RL write cursor. These flags are diagnostic;
        # GAE uses physical done plus the bootstrapped timeout reward.
        shape = storage.dones.shape[:2]
        self.transition_outcomes = TensorDict(
            {
                "terminated": torch.zeros(shape, dtype=torch.bool, device=self.device),
                "truncated": torch.zeros(shape, dtype=torch.bool, device=self.device),
                "next_active_head": torch.zeros(shape, dtype=torch.bool, device=self.device),
                "reward": torch.zeros(shape, device=self.device),
            },
            batch_size=shape,
        )
        if mani_only:
            self.actor_heads = ((), tuple(actor.parameters()))
            self.value_heads = ((), tuple(critic.parameters()))
            self.gradient_layers = {
                f"grad/{model_name}/{layer_name}_norm": tuple(layer.parameters())
                for model_name, model in (("actor", actor), ("critic", critic))
                for layer_name, layer in model.named_modules()
                if isinstance(layer, nn.Linear)
            }
            self.gradient_layers["grad/actor/log_std_norm"] = (actor.log_std_mani,)
            return
        self.actor_heads = (
            (*self.actor.loco_head.parameters(), self.actor.log_std_loco),
            (*self.actor.mani_head.parameters(), self.actor.log_std_mani),
        )
        self.value_heads = (
            tuple(self.critic.loco_value.parameters()),
            tuple(self.critic.mani_value.parameters()),
        )

    def process_env_step(self, obs, rewards, dones, extras):
        row = self.transition_outcomes[self.storage.step]
        for key in ("terminated", "truncated", "next_active_head"):
            row[key].copy_(extras[key])
        row["reward"].copy_(rewards)
        if extras["terminal"] is not None:
            rewards = rewards.clone()
            rewards[extras["timeout"]] += self.gamma * self.critic(extras["terminal"]).flatten()
        super().process_env_step(obs, rewards, dones, {})

    def compute_returns(self, obs):
        # RSL-RL computes raw value targets and GAE. Replace only its global normalization.
        super().compute_returns(obs)
        self.advantage_mean, self.advantage_std, self.sample_counts = normalize_advantages(
            self.storage
        )

    def _loss(self, batch, action_groups, value_groups):
        self.actor(batch.observations, stochastic_output=True)
        log_prob = self.actor.get_output_log_prob(batch.actions)
        ratio = (log_prob - batch.old_actions_log_prob.flatten()).exp()
        advantage = batch.advantages.flatten()
        clipped = ratio.clamp(1 - self.clip_param, 1 + self.clip_param)
        policy = group_means(torch.maximum(-advantage * ratio, -advantage * clipped), action_groups)
        values = self.critic(batch.observations)
        value_error = (values - batch.returns).square()
        if self.use_clipped_value_loss:
            bounded = batch.values + (values - batch.values).clamp(
                -self.clip_param, self.clip_param
            )
            value_error = value_error.maximum((bounded - batch.returns).square())
        value = group_means(value_error.flatten(), value_groups)
        entropy = group_means(self.actor.output_entropy, action_groups)
        action_present = action_groups.sum(0) > 0
        value_present = value_groups.sum(0) > 0
        loss = (
            balanced_mean(policy, action_present)
            + self.value_loss_coef * balanced_mean(value, value_present)
            - self.entropy_coef * balanced_mean(entropy, action_present)
        )
        with torch.no_grad():
            kl = self.actor.get_kl_divergence(
                batch.old_distribution_params, self.actor.output_distribution_params
            )
            clip_fraction = group_means((ratio != clipped).float(), action_groups)
            stats = torch.stack(
                (policy, entropy, group_means(kl, action_groups), clip_fraction, value)
            )
        return loss, stats

    def _adapt_learning_rate(self, kl):
        if self.schedule == "adaptive" and self.desired_kl is not None:
            worst = float(kl.max())
            if worst > 2 * self.desired_kl:
                self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
            elif 0 < worst < self.desired_kl / 2:
                self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate

    def update(self):
        st = self.storage
        obs = st.observations.flatten(0, 1)
        actions, values, returns, advantages, log_prob = (
            tensor.flatten(0, 1)
            for tensor in (st.actions, st.values, st.returns, st.advantages, st.actions_log_prob)
        )
        params = tuple(p.flatten(0, 1) for p in st.distribution_params)
        action_groups = group_weights(obs["active_head"].flatten())
        value_groups = group_weights(obs["task_mode"].flatten())
        strata = stratified_indices(obs, task_fixed=self.task_fixed)
        # Counts per minibatch are fixed across epochs by round-robin assignment.
        slots = torch.arange(self.num_mini_batches, device=self.device)
        start = 0
        presence = []
        for pool in strata:
            quotient, tail = divmod(len(pool), self.num_mini_batches)
            presence.append(quotient + ((slots - start) % self.num_mini_batches < tail).long())
            start += len(pool)
        if self.task_fixed:
            action_counts = value_counts = torch.stack(presence, -1)
        else:
            pure, approach, climbing = presence
            action_counts = torch.stack((pure + approach, climbing), -1)
            value_counts = torch.stack((pure, approach + climbing), -1)
        batch_presence = torch.cat((action_counts, value_counts), -1).bool().tolist()
        params_by_head = (*self.actor_heads, *self.value_heads)
        counts = torch.cat((action_counts[:, None].expand(-1, 4, -1), value_counts[:, None]), 1)
        denominators = counts.sum(0).clamp_min(1)
        total_stats = torch.zeros_like(denominators, dtype=torch.float32)
        peak_kl = torch.zeros(2, device=self.device)
        guarded = self.max_update_kl is not None
        track_geometry_grad = guarded and not self.mani_only and self.actor.mani_geometry_dim > 0
        if self.mani_only:
            gradients = torch.zeros(len(self.gradient_layers), device=self.device)
        if guarded:
            snapshot = PPOUpdateSnapshot(self.optimizer)
            geometry_grad = 0.0
        rolled_back = False
        attempted_kl = 0.0
        early_stop = False
        used_minibatches = 0
        for epoch in range(self.num_learning_epochs):
            epoch_stats = torch.zeros_like(total_stats)
            for i, index in enumerate(stratified_batches(strata, self.num_mini_batches)):
                batch = RolloutStorage.Batch(
                    observations=obs[index],
                    actions=actions[index],
                    values=values[index],
                    advantages=advantages[index],
                    returns=returns[index],
                    old_actions_log_prob=log_prob[index],
                    old_distribution_params=tuple(p[index] for p in params),
                )
                loss, stats = self._loss(batch, action_groups[index], value_groups[index])
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Adam momentum must not move an inactive branch.
                for present, parameters in zip(batch_presence[i], params_by_head, strict=True):
                    if not present:
                        for parameter in parameters:
                            parameter.grad = None
                if self.mani_only:
                    norms = torch.stack(
                        [
                            torch.linalg.vector_norm(
                                torch.stack(
                                    [
                                        torch.linalg.vector_norm(parameter.grad.detach())
                                        for parameter in layer
                                    ]
                                )
                            )
                            for layer in self.gradient_layers.values()
                        ]
                    )
                    gradients = gradients.maximum(norms)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                if track_geometry_grad:
                    grad = self.actor.mani_head[0].weight.grad[:, 512:]
                    geometry_grad = max(geometry_grad, float(grad.detach().abs().amax()))
                self.optimizer.step()
                if guarded:
                    with torch.no_grad():
                        self.actor(batch.observations, stochastic_output=True)
                        kl = self.actor.get_kl_divergence(
                            batch.old_distribution_params, self.actor.output_distribution_params
                        )
                        measured = float(kl.mean())
                    attempted_kl = max(attempted_kl, measured)
                    if not torch.isfinite(kl).all() or measured > self.max_update_kl:
                        snapshot.restore()
                        self.learning_rate *= 0.5
                        if self.mani_only:
                            self.learning_rate = max(self.min_learning_rate, self.learning_rate)
                        for group in self.optimizer.param_groups:
                            group["lr"] = self.learning_rate
                        rolled_back = True
                        break
                epoch_stats.add_(stats * counts[i])
                used_minibatches += 1
                if self.mani_only and measured > 2 * self.desired_kl:
                    # Accept the step under the hard limit and stop before more epochs.
                    early_stop = True
                    break
            epoch_stats /= counts[: i + 1].sum(0).clamp_min(1) if self.mani_only else denominators
            if rolled_back:
                total_stats.zero_()
                peak_kl.zero_()
                break
            if not self.mani_only:
                self._adapt_learning_rate(epoch_stats[2])
            peak_kl = peak_kl.maximum(epoch_stats[2])
            total_stats += epoch_stats
            if early_stop or (
                self.protect_loco and float(epoch_stats[2].max()) > 3 * self.desired_kl
            ):
                break
        if self.mani_only and not rolled_back:
            self._adapt_learning_rate(peak_kl.new_tensor(attempted_kl))
        fields = ("policy_loss", "entropy", "kl", "clip_fraction", "value_loss")
        result = {
            f"ppo/{name}_{field}": value
            for field, pair in zip(fields, (total_stats / (epoch + 1)).tolist())
            for name, value in zip(("loco", "mani"), pair)
        }
        for i, name in enumerate(("loco", "mani")):
            result.update(
                {
                    f"head/{name}_samples": int(self.sample_counts[i]),
                    f"head/{name}_minibatch_min_samples": int(action_counts[:, i].min()),
                    f"head/{name}_advantage_mean": float(self.advantage_mean[i]),
                    f"head/{name}_advantage_std": float(self.advantage_std[i]),
                    f"ppo/{name}_peak_epoch_kl": float(peak_kl[i]),
                }
            )
        if guarded:
            result.update(
                {
                    "ppo/rollback": int(rolled_back),
                    "ppo/attempted_minibatch_kl": attempted_kl,
                    **(
                        {"head/mani_geometry_gradient_max": geometry_grad}
                        if track_geometry_grad
                        else {}
                    ),
                }
            )
        if self.mani_only:
            result.update(zip(self.gradient_layers, gradients.tolist(), strict=True))
            result.update(
                {
                    "ppo/kl_early_stop": int(early_stop),
                    "ppo/minibatches_accepted": 0 if rolled_back else used_minibatches,
                }
            )
        st.clear()
        return result
