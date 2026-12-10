"""Interval training metrics and held-out World Model diagnostics."""

import json

import torch
import torch.nn.functional as F

from unisupermimic.rl.algos.supermimic.geometry import matvec

from .contract import leg_position_target


def classification_metrics(logits, labels, valid):
    predicted = logits > 0
    true_positive = (predicted & labels & valid).sum()
    return {
        "accuracy": ((predicted == labels) & valid).sum()
        / valid.expand_as(labels).sum().clamp_min(1),
        "precision": true_positive / (predicted & valid).sum().clamp_min(1),
        "recall": true_positive / (labels & valid).sum().clamp_min(1),
        "positives": (labels & valid).sum(),
    }


def wm_auxiliary_loss(predictions, window, cfg, *, metrics=True):
    valid = (window["mask"].bool() & window["contact_valid"])[..., None]
    total = window["mask"].new_zeros(())
    values = {}
    for name, predicted in predictions.items():
        target = window[name]
        if name == "wheel_force":
            pointwise = F.smooth_l1_loss(predicted, target, reduction="none")
            if metrics:
                with torch.no_grad():
                    delta = cfg.force_scale_n * (predicted.clamp(-8, 8).sinh() - target.sinh())
                    values["wheel_force_rmse_n"] = (
                        (delta.square() * valid).sum() / valid.expand_as(target).sum().clamp_min(1)
                    ).sqrt()
        else:
            pointwise = F.binary_cross_entropy_with_logits(
                predicted, target.float(), reduction="none"
            )
            if metrics:
                for index, label in enumerate(
                    ("light", "severe") if name == "nonwheel_collision" else ("",)
                ):
                    p = predicted[..., index : index + 1] if label else predicted
                    t = target[..., index : index + 1] if label else target
                    for key, value in classification_metrics(p, t, valid).items():
                        values[f"{name}_{label + '_' if label else ''}{key}"] = value
        loss = (pointwise * valid).sum() / valid.expand_as(target).sum().clamp_min(1)
        weight = {
            "wheel_contact": cfg.contact_loss,
            "wheel_force": cfg.force_loss,
            "nonwheel_collision": cfg.collision_loss,
        }[name]
        total = total + weight * loss
        if metrics:
            values[f"{name}_loss"] = loss.detach()
    return total, values


@torch.no_grad()
def wm_metrics(predicted, actual, mask):
    result = {}
    for name, index in (
        ("base_linvel", 2),
        ("base_angvel", 3),
        ("joint_position", 4),
        ("joint_velocity", 5),
    ):
        square = (predicted[index] - actual[index]).square().mean(-1)
        for step in (1, 8, 16, 32):
            if step <= square.shape[1]:
                valid = mask[:, step - 1]
                result[f"h{step}_{name}_rmse"] = (
                    (square[:, step - 1] * valid).sum() / valid.sum().clamp_min(1)
                ).sqrt()
    return result


@torch.no_grad()
def paired_action_response(
    learner, states, actions_plus, actions_minus, contexts, actual_plus, actual_minus, valid
):
    """Compare paired real trajectories from a common start.

    Actions are B×H×16, states are B×H×41, and valid is B×H for both branches.
    Returned vectors use world linear velocity to match the stored state.
    """
    if actions_plus.shape != actions_minus.shape or valid.shape != actions_plus.shape[:2]:
        raise ValueError("World Model response test requires paired, aligned sequences")
    plus = learner._wm_rollout(states, actions_plus, contexts)
    minus = learner._wm_rollout(states, actions_minus, contexts)
    predicted = plus[2] - minus[2]
    actual = learner._unflatten_state(actual_plus)[2] - learner._unflatten_state(actual_minus)[2]
    valid = valid.bool().cumprod(1).bool()
    result = wm_metrics(plus, learner._unflatten_state(actual_plus), valid)
    for step in (1, 8, 16, 32):
        if step > predicted.shape[1]:
            continue
        p, a = predicted[:, step - 1], actual[:, step - 1]
        valid_step = valid[:, step - 1] & (a.norm(dim=-1) > 1e-6)
        result[f"h{step}_response_count"] = valid_step.sum()
        result[f"h{step}_response_cosine"] = F.cosine_similarity(p[valid_step], a[valid_step])
        result[f"h{step}_response_norm_ratio"] = p[valid_step].norm(dim=-1) / a[valid_step].norm(
            dim=-1
        )
    return result


def begin_iteration(env, learner):
    env.tgi_log = [] if (learner.iteration + 1) % learner.cfg.log_every == 0 else None


@torch.no_grad()
def record_real(env, terms, raw):
    if getattr(env, "tgi_log", None) is None:
        return
    command = env.command_manager.get_term("velocity")
    state = env.velocity_next_state
    clean = env.velocity_pre_action["action"]
    action = env.velocity_executed_action
    goal = env.velocity_pre_action["goal"]
    rotation = state[1].transpose(-1, -2)
    measured = torch.cat(
        (matvec(rotation, state[2])[:, :2], matvec(rotation, state[3])[:, 2:3]), -1
    )
    torque = env.velocity_measured_torque
    error = (measured - goal).square().mean(0)
    clean_q = leg_position_target(
        clean, command.mdp.control, command.mdp.default_q, command.mdp.limits
    )
    applied_q = leg_position_target(
        action, command.mdp.control, command.mdp.default_q, command.mdp.limits
    )
    mode = env.velocity_terrain_tags["command_mode"]
    side = (mode == 3) & (env.velocity_terrain_tags["command_domain"] == 0)
    vy = goal[:, 1]
    speed_bin = (vy.abs() / 0.05).long().clamp(0, 7) + 8 * (vy < 0).long()
    lateral = torch.zeros(16, device=action.device, dtype=torch.long).scatter_add_(
        0, speed_bin, side.long()
    )
    env.tgi_log.append(
        {
            "reward_raw": {key: value.mean() for key, value in raw.items()}
            | {"termination": env.reset_terminated.float().mean()},
            "reward_rate": {key: value.mean() for key, value in terms.items()},
            "tracking_mse": error,
            "action_saturation": (action.abs() >= 1).float().mean(),
            "executed_noise_abs": (action - clean).abs().mean(0),
            "leg_target_noise_rad": (applied_q - clean_q).abs().mean(),
            "wheel_target_noise_rad_s": (action[:, 12:] - clean[:, 12:]).abs().mean()
            * command.mdp.control.wheel_velocity_scale,
            "leg_speed_rad_s": state[5][:, :12].abs().mean(),
            "wheel_speed_rad_s": state[5][:, 12:].abs().mean(),
            "torque_abs_nm": torque.abs().mean(),
            "command_modes": torch.bincount(mode, minlength=6),
            "flat_lateral_bins": lateral,
        }
    )


def _json(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    return value


def finish_iteration(env, learner):
    if not env.tgi_log:
        return
    records = env.tgi_log
    weighted = {
        key: torch.stack([row["reward_rate"][key] for row in records]).mean() * env.cfg.ctrl_dt
        for key in records[0]["reward_rate"]
    }
    weighted["termination"] = 0.0
    scalar = {
        key: torch.stack([row[key] for row in records]).float().mean(0)
        for key in records[0]
        if key not in ("reward_rate", "reward_raw", "command_modes", "flat_lateral_bins")
    }
    mse = scalar.pop("tracking_mse")
    scalar.update(tracking_rmse=mse.sqrt(), xy_tracking_rmse=mse[:2].sum().sqrt())
    replay = learner.buffer
    env.tgi_log = None
    with (learner.log_dir / "tgi_metrics.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                _json(
                    {
                        "iteration": learner.iteration,
                        "world_model": learner.extra_state.get("tgi_wm", {}),
                        "real": scalar,
                        "reward_raw": {
                            key: torch.stack([row["reward_raw"][key] for row in records]).mean()
                            for key in records[0]["reward_raw"]
                        },
                        "reward_per_step": weighted,
                        "commands": {
                            key: torch.stack([row[key] for row in records]).sum(0)
                            for key in ("command_modes", "flat_lateral_bins")
                        },
                        "curriculum": env.command_manager.get_term("velocity").curriculum.summary(),
                        "replay": {
                            "recent_rows": replay.size,
                            "historical_success": replay.history.size if replay.history else 0,
                            "historical_rare": replay.contact_history.size
                            if replay.contact_history
                            else 0,
                            "wm_draws": replay.contact_mix_counts,
                            "wm_domain_level_draws": replay.contact_mix_scopes,
                            "actor_historical_fraction": learner.extra_state.get(
                                "tgi_actor_historical_fraction", 0
                            ),
                        },
                    }
                ),
                allow_nan=False,
            )
            + "\n"
        )
