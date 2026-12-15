"""Trust-region checks for the full-motion Teacher's real-physics PPO."""

import copy
from dataclasses import dataclass
from math import log1p

import torch
from torch import nn
from torch.nn import functional as F

from supermimic.sugarv2.command_latent import ACTION_GROUPS, motor_coordinates
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.dynamic_execution import compose_motion


@dataclass(frozen=True)
class KLConfig:
    target: float = 0.01
    hard_limit: float = 0.02
    p99_limit: float = 0.10
    retries: int = 2


def surrogate(log_ratio, advantage, clip):
    # In each sign branch only the side actually clipped by PPO is bounded.
    effective = torch.where(
        advantage >= 0,
        log_ratio.clamp_max(log1p(clip)),
        log_ratio.clamp_min(log1p(-clip)),
    )
    return -(effective.double().exp() * advantage).mean()


@torch.no_grad()
def policy_statistics(actor, condition, old_mean, raw, old_logp, std, clip):
    means = torch.cat([actor(*batch) for batch in zip(
        *(value.split(8192) for value in condition), strict=True
    )])
    channel = 0.5 * ((means - old_mean) / std).square()
    joint = channel.sum(-1)
    log_ratio = torch.distributions.Normal(means, std).log_prob(raw).sum(-1) - old_logp
    finite = torch.isfinite(joint).all() & torch.isfinite(log_ratio).all()
    if not finite:
        return None
    kl = channel.mean(0).tolist()
    q = joint.new_tensor([0.5, 0.95, 0.99])
    return {
        "kl": float(joint.mean()),
        "kl_max": float(joint.max()),
        "kl_quantiles": joint.quantile(q).tolist(),
        "kl_channels": kl,
        "kl_groups": {group: sum(kl[i] for i in indices) for group, indices in ACTION_GROUPS.items()},
        "log_ratio_range": [float(log_ratio.min()), float(log_ratio.max())],
        "log_ratio_quantiles": log_ratio.quantile(q.new_tensor([.01, .5, .99])).tolist(),
        "clip_fraction": float(((log_ratio < log1p(-clip)) | (log_ratio > log1p(clip))).float().mean()),
        "logp_max_error": float(log_ratio.abs().max()),
    }


def gradient_comparison(actor, objective, auxiliary):
    params = tuple(actor.parameters())
    count = len(tuple(actor.encoder.parameters()))
    left = torch.autograd.grad(objective, params, retain_graph=True)
    right = torch.autograd.grad(auxiliary, params, retain_graph=True)
    result = {}
    for name, section in (("encoder", slice(None, count)), ("decoder", slice(count, None))):
        a, b = left[section], right[section]
        a_norm, b_norm = (torch.stack([x.norm() for x in part]).norm() for part in (a, b))
        dot = sum((x * y).sum() for x, y in zip(a, b, strict=True))
        result[name] = {
            "ppo": float(a_norm), "weighted_aux": float(b_norm),
            "weighted_ratio": float(b_norm / a_norm.clamp_min(1e-20)),
            "cosine": float(dot / (a_norm * b_norm).clamp_min(1e-20)),
        }
    return result


def update_tracking(actor, critic, actor_opt, critic_opt, block, bootstrap, config, kl_config,
                    device, shuffle, *, std, old_mean, auxiliary=None, beta=0.0):
    reward = block["reward"]
    if "truncation_value" in block:
        reward = reward + config.gamma * block["truncation_value"]
    gae = advantages(reward, block["value"], block["done"], bootstrap, config.gamma, config.gae_lambda)
    target = (gae + block["value"]).flatten().to(device)
    gain = gae.flatten().to(device)
    gain = (gain - gain.mean()) / gain.std(unbiased=False).clamp_min(1e-6)
    *condition, critic_input, raw, old_logp = (x.flatten(0, 1).to(device) for x in block["ppo"])
    std, old_mean = std.to(device), old_mean.flatten(0, 1).to(device)
    initial = policy_statistics(actor, condition, old_mean, raw, old_logp, std, config.clip)
    if initial is None or initial["logp_max_error"] > .002 or not torch.isfinite(target).all():
        raise ValueError(f"Invalid Teacher rollout likelihood or return: {initial}")
    base_lr = config.actor_learning_rate
    for group in actor_opt.param_groups:
        group["lr"] = base_lr
    accepted, rejected, trace = 0, 0, []
    stopped = False
    comparisons = None
    last = initial
    actor_norms, values, policies, critic_norms = [], [], [], []
    for _ in range(config.epochs):
        order = torch.randperm(len(target), generator=shuffle).to(device)
        for rows in order.tensor_split(config.minibatches):
            if not stopped:
                mean = actor(*(value[rows] for value in condition))
                difference = torch.distributions.Normal(mean, std).log_prob(raw[rows]).sum(-1) - old_logp[rows]
                policy = surrogate(difference, gain[rows], config.clip)
                actor_opt.zero_grad(set_to_none=True)
                objective = policy
                if auxiliary is not None and beta:
                    imitation = auxiliary(actor)
                    if imitation is not None:
                        objective = objective + beta * imitation
                        if comparisons is None:
                            comparisons = gradient_comparison(actor, policy, beta * imitation) | {
                                "loss": float(imitation.detach()), "weight": beta,
                            }
                if objective.isfinite():
                    objective.backward()
                    norm = nn.utils.clip_grad_norm_(actor.parameters(), config.gradient_clip)
                else:
                    norm = objective.new_tensor(float("inf"))
                if norm.isfinite():
                    actor_norms.append(float(norm))
                    policies.append(float(policy.detach()))
                    # Save the moments and step counter as well as the parameters.
                    weights = copy.deepcopy(actor.state_dict())
                    optimizer = copy.deepcopy(actor_opt.state_dict())
                    for retry in range(kl_config.retries + 1):
                        lr = actor_opt.param_groups[0]["lr"]
                        actor_opt.step()
                        trial = policy_statistics(actor, condition, old_mean, raw, old_logp, std, config.clip)
                        valid = (trial is not None and trial["kl"] <= kl_config.hard_limit
                                 and trial["kl_quantiles"][-1] <= kl_config.p99_limit)
                        trace.append({"accepted": valid, "lr": lr, "retry": retry, "statistics": trial})
                        if valid:
                            accepted += 1
                            last = trial
                            stopped = trial["kl"] >= kl_config.target
                            break
                        rejected += 1
                        actor.load_state_dict(weights)
                        actor_opt.load_state_dict(copy.deepcopy(optimizer))
                        for group in actor_opt.param_groups:
                            group["lr"] = lr / 2
                    else:
                        stopped = True
                else:
                    stopped = True
                    rejected += 1
                    trace.append({"accepted": False, "reason": "nonfinite_objective_or_gradient"})
            value = F.mse_loss(critic(critic_input[rows]).squeeze(-1), target[rows])
            critic_opt.zero_grad(set_to_none=True)
            (config.value_weight * value).backward()
            norm = nn.utils.clip_grad_norm_(critic.parameters(), config.gradient_clip, error_if_nonfinite=True)
            critic_opt.step()
            critic_norms.append(float(norm))
            values.append(float(value.detach()))
    with torch.no_grad():
        predictions = torch.cat([critic(x).squeeze(-1) for x in critic_input.split(8192)])
        variance = target.var(unbiased=False)
        explained = float(1 - (target - predictions).var(unbiased=False) / variance) if variance > 0 else None
    accepted_lrs = [trial["lr"] for trial in trace if trial["accepted"]]
    for group in actor_opt.param_groups:
        group["lr"] = base_lr
    return last | {
        "initial_logp_max_error": initial["logp_max_error"],
        "accepted": accepted, "rejected": rejected, "trace": trace,
        "acceptance_rate": accepted / max(1, accepted + rejected),
        "base_lr": base_lr, "lr": accepted_lrs[-1] if accepted_lrs else None,
        "accepted_lrs": accepted_lrs, "auxiliary": comparisons,
        "value_loss": sum(values) / len(values), "critic_grad": sum(critic_norms) / len(critic_norms),
        "actor_grad": sum(actor_norms) / max(1, len(actor_norms)),
        "policy_loss": sum(policies) / max(1, len(policies)), "explained_variance": explained,
    }


@torch.no_grad()
def calibrate_exploration(actor, condition, torque, spec, rng):
    """Grid search on executed RMS, including asymmetric slopes and compensation clipping."""
    decoder = actor.decoder
    _, scale = motor_coordinates(spec)
    mean = actor(*condition)
    noise = torch.randn((16, *mean.shape), generator=rng, device=mean.device)
    deterministic, _ = compose_motion(decoder.motion(mean), torque, spec)
    targets = mean.new_full((23,), .0085)
    for name, magnitude in (("wheel", .165), ("arm", .009), ("jaw", .0007)):
        targets[list(ACTION_GROUPS[name])] = magnitude
    grid = torch.logspace(-2.6, -.45, 28, device=mean.device)
    measured = []
    for width in grid:
        motion = decoder.motion(mean + width * noise)
        executed, _ = compose_motion(motion, torque.expand(*motion.shape[:-1], 18), spec)
        measured.append(((executed - deterministic) * scale).square().mean((0, 1)).sqrt())
    measured = torch.stack(measured)
    ids = ((measured.clamp_min(1e-9) / targets).log().abs()).argmin(0)
    return grid[ids], measured[ids, torch.arange(23, device=ids.device)]
