"""Batch-independent H32 updates for the pinned Go2W Blind learner."""

import random

import numpy as np
import torch


def observation_noise(state, horizon):
    """Draw once in the reference eager order (time, observation term, trajectory)."""
    return tuple(
        torch.stack(term) for term in zip(*(
            tuple(torch.rand((len(state), width), dtype=state.dtype, device=state.device)
                  for width in (3, 3, 12, 12))
            for _ in range(horizon)
        ))
    )


def _gradient_l2(gradients):
    device = next((g.device for g in gradients if g is not None), torch.device("cpu"))
    total = torch.zeros((), device=device)
    for gradient in gradients:
        if gradient is not None:
            total = total + gradient.detach().square().sum()
    return total.sqrt()


def accumulated_actor(rollout, learner, seed, constants, weights, order, dt, finish_update,
                      *, update_actor=True):
    args = learner.args
    optimizer = learner.optimizers[1]
    optimizer.zero_grad(set_to_none=True)
    size = len(seed["state"])
    noise = observation_noise(seed["state"], args.horizon)
    total_base_loss = seed["state"].new_zeros(())
    total_symmetry_loss = seed["state"].new_zeros(())
    symmetry_config = getattr(learner, "precision_config", None)
    symmetry = None if symmetry_config is None else symmetry_config.get("symmetry", {})
    symmetry_enabled = bool(update_actor and symmetry and symmetry.get("enabled", False))
    if symmetry_enabled:
        from .precision_optimization import symmetry_eligibility
        eligible = symmetry_eligibility(seed["command"], seed.get("course"), symmetry_config)
        symmetry_count = eligible.sum().clamp_min(1)
        symmetry_weight = float(symmetry["weight"])
    else:
        eligible = torch.zeros(size, dtype=torch.bool, device=seed["state"].device)
        symmetry_count = seed["state"].new_ones(())
        symmetry_weight = 0.0

    diagnostic_done = getattr(learner, "symmetry_gradient_diagnostic_done", False)
    gradient_diagnostic = bool(symmetry_enabled and symmetry.get("gradient_diagnostics", False)
                               and not diagnostic_done)
    base_gradient_norm = symmetry_gradient_norm = None
    parameters = list(learner.actor.parameters())
    base_gradient_sum = symmetry_gradient_sum = None
    symmetry_sum = seed["state"].new_zeros(())
    for start in range(0, size, args.imag_micro_batch):
        part = slice(start, min(start + args.imag_micro_batch, size))
        with torch.set_grad_enabled(update_actor):
            loss, inputs, targets = rollout(
                learner.model, learner.actor, learner.target, {k: v[part] for k, v in seed.items()},
                constants, weights, order, horizon=args.horizon, dt=dt, gamma=args.gamma, lam=args.lam,
                field=learner.field, step_fn=learner.imagined_step,
                noise_draws=tuple(draw[:, part] for draw in noise),
            )
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            print("RECOVERY skipped non-finite Actor micro batch; optimizer unchanged", flush=True)
            return None
        if start == 0:
            all_inputs = inputs.new_empty((args.horizon, size, inputs.shape[-1]))
            all_targets = targets.new_empty((args.horizon, size))
        all_inputs[:, part] = inputs.detach()
        all_targets[:, part] = targets.detach()
        fraction = (part.stop - part.start) / size
        base_contribution = loss * fraction
        symmetry_contribution = loss.new_zeros(())
        if symmetry_enabled:
            from .precision_optimization import symmetry_samples
            per_sample, mirror_mask = symmetry_samples(
                learner.actor, seed["history"][part], seed["command"][part],
                None if "course" not in seed else seed["course"][part], symmetry_config)
            mirror_values = torch.where(mirror_mask, per_sample, torch.zeros_like(per_sample))
            symmetry_sum = symmetry_sum + mirror_values.detach().sum()
            symmetry_contribution = symmetry_weight * mirror_values.sum() / symmetry_count
        if gradient_diagnostic:
            base_gradients = torch.autograd.grad(
                base_contribution, parameters, retain_graph=True, allow_unused=True)
            symmetry_gradients = torch.autograd.grad(
                symmetry_contribution, parameters, retain_graph=True, allow_unused=True)
            if base_gradient_sum is None:
                base_gradient_sum = [None if grad is None else grad.detach().clone()
                                     for grad in base_gradients]
                symmetry_gradient_sum = [None if grad is None else grad.detach().clone()
                                         for grad in symmetry_gradients]
            else:
                base_gradient_sum = [left if right is None else right.detach().clone()
                                     if left is None else left + right.detach()
                                     for left, right in zip(base_gradient_sum, base_gradients)]
                symmetry_gradient_sum = [left if right is None else right.detach().clone()
                                         if left is None else left + right.detach()
                                         for left, right in zip(symmetry_gradient_sum, symmetry_gradients)]
        if update_actor:
            (base_contribution + symmetry_contribution).backward()
        total_base_loss += base_contribution.detach()
        total_symmetry_loss += symmetry_contribution.detach()
        del loss, base_contribution, symmetry_contribution, inputs, targets
    total_loss = total_base_loss + total_symmetry_loss
    if symmetry_enabled:
        if gradient_diagnostic:
            base_gradient_norm = _gradient_l2(base_gradient_sum)
            symmetry_gradient_norm = _gradient_l2(symmetry_gradient_sum)
        raw_symmetry_loss = symmetry_sum / symmetry_count
        ratio = (symmetry_gradient_norm / base_gradient_norm.clamp_min(1e-12)
                 if base_gradient_norm is not None and symmetry_gradient_norm is not None else None)
        if gradient_diagnostic:
            learner.symmetry_gradient_snapshot = {
                "actor_gradient_norm": base_gradient_norm.detach(),
                "weighted_symmetry_gradient_norm": symmetry_gradient_norm.detach(),
                "gradient_norm_ratio": ratio.detach(),
            }
        gradient_snapshot = getattr(learner, "symmetry_gradient_snapshot", {})
        learner.last_symmetry_diagnostics = {
            "enabled": True,
            "raw_loss": raw_symmetry_loss.detach(),
            "weighted_loss": total_symmetry_loss.detach(),
            "eligible_samples": eligible.sum().detach(),
            "eligible_fraction": eligible.float().mean().detach(),
            "actor_loss": total_base_loss.detach(),
            "actor_gradient_norm": gradient_snapshot.get("actor_gradient_norm"),
            "weighted_symmetry_gradient_norm": gradient_snapshot.get(
                "weighted_symmetry_gradient_norm"),
            "gradient_norm_ratio": gradient_snapshot.get("gradient_norm_ratio"),
        }
        if gradient_diagnostic:
            learner.symmetry_gradient_diagnostic_done = True
    else:
        learner.last_symmetry_diagnostics = {
            "enabled": False, "raw_loss": total_loss.new_zeros(()),
            "weighted_loss": total_loss.new_zeros(()), "eligible_samples": total_loss.new_zeros(()),
            "eligible_fraction": total_loss.new_zeros(()), "actor_loss": total_base_loss.detach(),
            "actor_gradient_norm": None, "weighted_symmetry_gradient_norm": None,
            "gradient_norm_ratio": None,
        }
    learner.last_actor_base_loss = total_base_loss.detach()
    if not update_actor:
        optimizer.zero_grad(set_to_none=True)
        if getattr(args, "value_diagnostics", False):
            with torch.no_grad():
                flat_inputs = all_inputs.flatten(0, 1)
                flat_targets = all_targets.flatten()
                count = min(4096, len(flat_targets))
                indices = torch.linspace(0, len(flat_targets) - 1, count,
                                         device=flat_targets.device).long()
                targets = flat_targets[indices]
                predictions = learner.critic(flat_inputs[indices]).reshape(-1)
                errors = predictions - targets
                target_variance = targets.var(unbiased=False)
                learner.last_value_diagnostics = {
                    "count": count,
                    "target_mean": targets.mean().item(),
                    "target_std": targets.std(unbiased=False).item(),
                    "prediction_mean": predictions.mean().item(),
                    "prediction_std": predictions.std(unbiased=False).item(),
                    "td_error_mean_abs": errors.abs().mean().item(),
                    "td_error_rmse": errors.square().mean().sqrt().item(),
                    "explained_variance": (1 - errors.var(unbiased=False)
                                            / target_variance.clamp_min(1e-8)).item(),
                }
        return total_loss, all_inputs, all_targets
    if finish_update(optimizer, parameters, args.actor_grad_clip_element):
        return total_loss, all_inputs, all_targets
    return None


def accumulated_dynamics(model, field, batch, micro_batch, optimizer, finish_update, *, return_tensor=False):
    # Match the reference prefix even if a window contains later valid rows after a reset.
    valid = batch["valid"].squeeze(-1).bool().cumprod(dim=1).bool()
    count = valid.sum().clamp_min(1)
    collision_denom = 1
    if model.predict_collisions:
        prefix = torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), dim=1)
        usable = prefix & batch["collision_valid"].squeeze(-1).bool()
        collision_denom = (usable & torch.isfinite(batch["collision"]).all(-1)).sum().clamp_min(1)
    optimizer.zero_grad(set_to_none=True)
    total_loss = batch["state"].new_zeros(())
    totals = [torch.zeros_like(total_loss) for _ in range(6)]
    for start in range(0, len(valid), micro_batch):
        part = {k: v[start:start + micro_batch] for k, v in batch.items()}
        main, collision, contact, force, num_labels, positives, predictions, _ = (
            model.terrain_loss_parts(part, field)
        )
        loss = main / count
        if model.predict_collisions:
            loss = loss + collision / collision_denom
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            print("RECOVERY skipped non-finite WM micro batch; optimizer unchanged", flush=True)
            return None
        loss.backward()
        total_loss += loss.detach()
        for total, value in zip(totals, (contact, force, num_labels, positives, predictions, collision)):
            total.add_(value.detach())
        del main, collision, loss
    contact, force, num_labels, positives, predictions, collision_sum = totals
    model.last_contact_metrics = {}
    if model.predict_contacts:
        model.last_contact_metrics.update(contact_bce=contact / count, contact_force_loss=force / count)
    if model.predict_collisions:
        model.last_contact_metrics.update(
            collision_bce=collision_sum / collision_denom,
            collision_label_rate=positives / collision_denom,
            collision_prediction_mean=predictions / collision_denom,
            collision_label_count=num_labels,
        )
    if finish_update(optimizer, list(model.parameters())):
        return total_loss if return_tensor else total_loss.item()
    return None


def capture_rng(device):
    name, keys, pos, has_gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, has_gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gaussian, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and str(device).startswith("cuda"):
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
