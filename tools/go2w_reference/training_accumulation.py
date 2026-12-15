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


def accumulated_actor(rollout, learner, seed, constants, weights, order, dt, finish_update,
                      *, update_actor=True):
    args = learner.args
    optimizer = learner.optimizers[1]
    optimizer.zero_grad(set_to_none=True)
    size = len(seed["state"])
    noise = observation_noise(seed["state"], args.horizon)
    total_loss = seed["state"].new_zeros(())
    for start in range(0, size, args.imag_micro_batch):
        part = slice(start, min(size, start + args.imag_micro_batch))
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
        contribution = loss * ((part.stop - start) / size)
        if update_actor:
            contribution.backward()
        total_loss += contribution.detach()
        del loss, contribution, inputs, targets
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
    if finish_update(optimizer, list(learner.actor.parameters()), args.actor_grad_clip_element):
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
