"""Bound the native PPO optimizer and reject catastrophic distribution updates.

The probe is fixed for the whole update. An aborted update restores both models
and Adam moments; the caller must stop before collecting another rollout.
"""
from copy import deepcopy
import math

import torch


class RejectedUpdate(RuntimeError):
    pass


def cap_learning_rate(algorithm, maximum):
    """RSL-RL adapts LR inside each minibatch; cap immediately before Adam."""
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Invalid PPO learning-rate ceiling")
    rate = min(float(algorithm.learning_rate), maximum)
    if not math.isfinite(rate) or rate <= 0:
        raise RejectedUpdate("Non-finite or non-positive native learning rate")
    algorithm.learning_rate = rate
    for group in algorithm.optimizer.param_groups:
        group["lr"] = rate
    return rate


def guarded_update(algorithm, probe, old, *, max_lr, mean_limit, max_limit):
    """Keep native loss/GAE/minibatches, with a transactional actor-health guard.

    Full probe after each step, no Gaussian sample or RNG consumption. Fixed
    probe limits are deliberately much wider than native minibatch desired_kl.
    These are engineering abort thresholds, not PPO optimization targets.
    """
    if not (0 < mean_limit <= max_limit and math.isfinite(max_limit)):
        raise ValueError("Invalid PPO probe KL limits")
    saved = deepcopy(algorithm.save())
    original_lr = float(algorithm.learning_rate)
    metrics = {
        "ppo/rejected_update": 0,
        "ppo/attempted_minibatches": 0,
        "ppo/guard_nonfinite": 0,
        "ppo/guard_peak_kl": 0.0,
        "ppo/guard_peak_max_kl": 0.0,
    }
    rates = []

    @torch.no_grad()
    def inspect():
        params = algorithm.actor.distribution_parameters(probe)
        kl = algorithm.actor.get_kl_divergence(old, params)
        if not torch.isfinite(kl).all() or not all(
            torch.isfinite(p).all() for p in params
        ):
            metrics["ppo/guard_nonfinite"] = 1
            raise RejectedUpdate("Non-finite fixed-probe distribution")
        mean, maximum = float(kl.mean()), float(kl.max())
        metrics["ppo/guard_peak_kl"] = max(metrics["ppo/guard_peak_kl"], mean)
        metrics["ppo/guard_peak_max_kl"] = max(metrics["ppo/guard_peak_max_kl"], maximum)
        if rates:
            prefix = f"ppo/optimizer_step/{len(rates):02d}"
            metrics[f"{prefix}/probe_kl"] = mean
            metrics[f"{prefix}/probe_max_kl"] = maximum
        if mean > mean_limit or maximum > max_limit:
            raise RejectedUpdate(f"Fixed-probe KL mean={mean:.6g}, max={maximum:.6g}")

    def before_step(optimizer, args, kwargs):
        rate = cap_learning_rate(algorithm, max_lr)
        rates.append(rate)
        metrics["ppo/attempted_minibatches"] = len(rates)
        metrics[f"ppo/optimizer_step/{len(rates):02d}/lr"] = rate

    def after_step(optimizer, args, kwargs):
        inspect()

    pre = algorithm.optimizer.register_step_pre_hook(before_step)
    post = algorithm.optimizer.register_step_post_hook(after_step)

    def restore():
        algorithm.load(saved, None, strict=True)
        algorithm.learning_rate = original_lr
        cap_learning_rate(algorithm, max_lr)
        algorithm.optimizer.zero_grad(set_to_none=True)
        algorithm.storage.clear()

    try:
        losses = algorithm.update()
        # Check also after the native end-of-update normalization.
        inspect()
        if not all(
            torch.isfinite(p).all()
            for model in (algorithm.actor, algorithm.critic)
            for p in model.parameters()
        ):
            metrics["ppo/guard_nonfinite"] = 1
            raise RejectedUpdate("Non-finite Actor or Critic parameter")
    except RejectedUpdate as exc:
        restore()
        metrics["ppo/rejected_update"] = 1
        print(f"REJECTED PPO UPDATE: {exc}; restored Actor, Critic and Adam", flush=True)
        losses = None
    except Exception:
        restore()
        raise
    finally:
        pre.remove()
        post.remove()
    if rates:
        metrics["ppo/actual_lr_min"] = min(rates)
        metrics["ppo/actual_lr_max"] = max(rates)
    return losses, metrics
