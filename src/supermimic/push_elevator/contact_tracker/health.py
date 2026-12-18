"""Task-local instrumentation and transactional protection around native RSL-RL PPO."""

import math
import time
from copy import deepcopy

import torch


class RejectedUpdate(RuntimeError):
    pass


def cap_learning_rate(algorithm, maximum):
    """Cap the actual next Adam step, after native minibatch adaptation."""
    rate = float(algorithm.learning_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise RejectedUpdate("Non-finite or non-positive learning rate")
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Invalid learning-rate ceiling")
    rate = min(rate, maximum)
    algorithm.learning_rate = rate
    for group in algorithm.optimizer.param_groups:
        group["lr"] = rate
    return rate


def kl_components(old, new):
    old_mean, old_std = old
    mean, std = new
    mean_part = (0.5 * ((old_mean - mean) / std).square()).sum(-1)
    ratio = old_std / std
    std_part = (0.5 * (ratio.square() - 1) - ratio.log()).sum(-1)
    return mean_part, std_part


def guarded_update(algorithm, probe, old, *, max_lr, mean_limit, max_limit, critic_limit=1000):
    """Reject an entire update before the changed policy can collect another rollout."""
    if not (0 < mean_limit <= max_limit and math.isfinite(max_limit)):
        raise ValueError("Invalid PPO probe KL limits")
    since = time.monotonic()
    saved = deepcopy(algorithm.save())
    original_lr = float(algorithm.learning_rate)
    metrics = {
        "ppo/rejected_update": 0,
        "ppo/attempted_minibatches": 0,
        "ppo/accepted_minibatches": 0,
        "ppo/guard_peak_kl": 0.0,
        "ppo/guard_peak_max_kl": 0.0,
        "ppo/guard_nonfinite": 0,
        "ppo/guard_snapshot_host_seconds": time.monotonic() - since,
    }
    rates, ratio_samples, clips, native_kls = [], [], [], []
    requested_rates = []
    params = [list(m.parameters()) for m in (algorithm.actor, algorithm.critic)]
    pre_norms, post_norms = [[], []], [[], []]
    grad_parts = {}
    handles = []
    storage = algorithm.storage
    generator = getattr(storage, "mini_batch_generator", None)
    batch = None

    def instrument_batches(*args, **kwargs):
        nonlocal batch
        for item in generator(*args, **kwargs):
            batch = item
            yield item

    if generator is not None:
        storage.mini_batch_generator = instrument_batches

    def record_grad(parameter, grad):
        grad_parts[parameter] = grad.detach().norm()

    for group in params:
        for parameter in group:
            if parameter.requires_grad:
                handles.append(
                    parameter.register_hook(
                        lambda grad, parameter=parameter: record_grad(parameter, grad)
                    )
                )

    @torch.no_grad()
    def inspect():
        new = algorithm.actor.distribution_parameters(probe)
        mean_part, std_part = kl_components(old, new)
        kl = mean_part + std_part
        values = algorithm.critic(probe)
        if not (
            kl.isfinite().all() and values.isfinite().all() and all(p.isfinite().all() for p in new)
        ):
            metrics["ppo/guard_nonfinite"] = 1
            raise RejectedUpdate("Non-finite fixed-probe distribution or value")
        mean, maximum = float(kl.mean()), float(kl.max())
        metrics["ppo/guard_peak_kl"] = max(metrics["ppo/guard_peak_kl"], mean)
        metrics["ppo/guard_peak_max_kl"] = max(metrics["ppo/guard_peak_max_kl"], maximum)
        metrics.update(
            {
                "ppo/probe_kl": mean,
                "ppo/probe_kl_mean": mean,
                "ppo/probe_kl_max": maximum,
                "ppo/kl_mean_component": float(mean_part.mean()),
                "ppo/kl_std_component": float(std_part.mean()),
                "ppo/probe_value_abs_max": float(values.abs().max()),
            }
        )
        if rates:
            prefix = f"ppo/optimizer_step/{len(rates):02d}"
            metrics[f"{prefix}/probe_kl"] = mean
            metrics[f"{prefix}/probe_max_kl"] = maximum
        if mean > mean_limit or maximum > max_limit or float(values.abs().max()) > critic_limit:
            metrics["ppo/probe_kl_p90"], metrics["ppo/probe_kl_p99"] = kl.quantile(
                kl.new_tensor([0.9, 0.99])
            ).tolist()
            raise RejectedUpdate(
                f"Fixed-probe KL mean={mean:.6g}, max={maximum:.6g}, value={float(values.abs().max()):.6g}"
            )
        return kl

    @torch.no_grad()
    def before_step(optimizer, args, kwargs):
        requested_rates.append(float(algorithm.learning_rate))
        rate = cap_learning_rate(algorithm, max_lr)
        rates.append(rate)
        metrics["ppo/attempted_minibatches"] = len(rates)
        metrics[f"ppo/optimizer_step/{len(rates):02d}/lr"] = rate
        for i, group in enumerate(params):
            pre = torch.stack([grad_parts[p] for p in group if p in grad_parts]).norm()
            post = torch.stack([p.grad.detach().norm() for p in group if p.grad is not None]).norm()
            if not (pre.isfinite() and post.isfinite()):
                metrics["ppo/guard_nonfinite"] = 1
                raise RejectedUpdate("Non-finite PPO gradient")
            pre_norms[i].append(pre)
            post_norms[i].append(post)
        grad_parts.clear()
        if batch is not None:
            # Use the exact distribution and action tensor from the native minibatch.
            log_ratio = algorithm.actor.get_output_log_prob(
                batch.actions
            ) - batch.old_actions_log_prob.reshape(-1)
            ratio = log_ratio.exp()
            kl = algorithm.actor.get_kl_divergence(
                batch.old_distribution_params, algorithm.actor.output_distribution_params
            )
            if not (ratio.isfinite().all() and kl.isfinite().all()):
                metrics["ppo/guard_nonfinite"] = 1
                raise RejectedUpdate("Non-finite native minibatch ratio or KL")
            ratio_samples.append(ratio[:: max(1, len(ratio) // 256)])
            clips.append(((ratio - 1).abs() > algorithm.clip_param).float().mean())
            native_kls.append(kl.mean())

    def after_step(optimizer, args, kwargs):
        inspect()

    handles.append(algorithm.optimizer.register_step_pre_hook(before_step))
    handles.append(algorithm.optimizer.register_step_post_hook(after_step))

    def restore():
        since = time.monotonic()
        algorithm.load(saved, None, strict=True)
        algorithm.learning_rate = original_lr
        algorithm.optimizer.zero_grad(set_to_none=True)
        storage.clear()
        # Drop the cached distribution computed from rejected parameters.
        if hasattr(algorithm.actor, "distribution"):
            with torch.no_grad():
                mean, std = algorithm.actor.distribution_parameters(probe)
                algorithm.actor.distribution.update(torch.stack((mean, std.log()), -2))
        metrics["ppo/guard_restore_host_seconds"] = time.monotonic() - since

    try:
        losses = algorithm.update()
        kl = inspect()
        metrics["ppo/probe_kl_p90"], metrics["ppo/probe_kl_p99"] = kl.quantile(
            kl.new_tensor([0.9, 0.99])
        ).tolist()
        if not all(p.isfinite().all() for group in params for p in group):
            metrics["ppo/guard_nonfinite"] = 1
            raise RejectedUpdate("Non-finite parameter")
        if not all(math.isfinite(value) for value in losses.values()):
            raise RejectedUpdate("Non-finite native PPO loss")
        metrics["ppo/accepted_minibatches"] = len(rates)
    except RejectedUpdate as exc:
        restore()
        metrics["ppo/rejected_update"] = 1
        print(f"REJECTED PPO UPDATE: {exc}; restored Actor, Critic and Adam", flush=True)
        losses = None
    except Exception:
        restore()
        raise
    finally:
        for handle in handles:
            handle.remove()
        if generator is not None:
            storage.mini_batch_generator = generator
    if rates:
        metrics.update({"ppo/actual_lr_min": min(rates), "ppo/actual_lr_max": max(rates)})
    if requested_rates and all(math.isfinite(rate) for rate in requested_rates):
        metrics["ppo/scheduler_requested_lr_max"] = max(requested_rates)
    for i, name in enumerate(("actor", "critic")):
        if pre_norms[i]:
            metrics[f"ppo/{name}_grad_before_clip"] = float(torch.stack(pre_norms[i]).max())
            metrics[f"ppo/{name}_grad_after_clip"] = float(torch.stack(post_norms[i]).max())
    if ratio_samples:
        ratios = torch.cat(ratio_samples)
        metrics["ppo/ratio_p01"], metrics["ppo/ratio_p50"], metrics["ppo/ratio_p99"] = (
            ratios.quantile(ratios.new_tensor([0.01, 0.5, 0.99])).tolist()
        )
        metrics["ppo/clip_fraction"] = float(torch.stack(clips).mean())
        metrics["ppo/native_minibatch_kl_mean"] = float(torch.stack(native_kls).mean())
        metrics["ppo/native_minibatch_kl_max"] = float(torch.stack(native_kls).max())
    return losses, metrics
