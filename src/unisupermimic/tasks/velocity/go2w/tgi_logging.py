"""Interval training metrics and held-out World Model diagnostics."""

import json

import torch
import torch.nn.functional as F

from unisupermimic.rl.algos.supermimic.geometry import matvec

from .contract import leg_position_target, wheel_velocity_target


def classification_metrics(logits, labels, valid):
    predicted = logits > 0
    true_positive = (predicted & labels & valid).sum()
    positives = (labels & valid).sum()
    predicted_positives = (predicted & valid).sum()
    return {
        "accuracy": ((predicted == labels) & valid).sum()
        / valid.expand_as(labels).sum().clamp_min(1),
        "precision": true_positive / predicted_positives.clamp_min(1),
        "recall": true_positive / positives if int(positives) else None,
        "positives": positives,
        "valid": valid.expand_as(labels).sum(),
        "predicted_positives": predicted_positives,
    }


def wm_auxiliary_loss(predictions, window, cfg, *, metrics=True):
    valid = (window["mask"].bool() & window["contact_valid"])[..., None]
    total = window["mask"].new_zeros(())
    values = {}
    for name, predicted in predictions.items():
        target = torch.where(valid, window[name], torch.zeros_like(window[name]))
        predicted = torch.where(valid, predicted, 0.0)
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
                predicted, target.float(), reduction="none",
                pos_weight=(
                    predicted.new_tensor([1.0, cfg.severe_pos_weight])
                    if name == "nonwheel_collision" else None
                ),
            )
            if metrics:
                for index, label in enumerate(
                    ("light", "severe") if name == "nonwheel_collision" else ("",)
                ):
                    p = predicted[..., index : index + 1] if label else predicted
                    t = target[..., index : index + 1] if label else target
                    for key, value in classification_metrics(p, t, valid).items():
                        values[f"{name}_{label + '_' if label else ''}{key}"] = value
                if name == "nonwheel_collision":
                    values["severe_collision_label_fraction"] = (
                        (target[..., 1] & valid[..., 0]).sum() / valid.sum().clamp_min(1)
                    )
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


def reward_diagnostic_groups(goal, domain, clearance):
    vx, vy, wz = goal[..., :3].unbind(-1)
    flat = domain == 0
    idle_x, idle_y, idle_w = vx.abs() < 0.05, vy.abs() < 0.05, wz.abs() < 0.05
    lateral = flat & idle_x & idle_w
    return {
        "flat_forward": flat & (vx >= 0.05) & idle_y & idle_w,
        "flat_low_lateral": lateral & (vy.abs() >= 0.05) & (vy.abs() < 0.20),
        "flat_high_lateral": lateral & (vy.abs() >= 0.20),
        "flat_yaw": flat & idle_x & idle_y & ~idle_w,
        "flat_stand": flat & idle_x & idle_y & idle_w,
        "stair_approach_lift": (domain >= 4) & (clearance > 0),
    }


REWARD_DIAGNOSTIC_TERMS = (
    "track_xy", "track_yaw", "tracking_error_cost", "leg_joint_deviation",
    "rolling_leg_motion", "unnecessary_wheel_lift", "nonwheel_collision", "severe_collision",
)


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


def paired_perturbations(nominal, direction, epsilon):
    """Symmetric bounded commands and actual separation projected on the supplied direction."""
    raw_plus, raw_minus = nominal + epsilon * direction, nominal - epsilon * direction
    plus, minus = raw_plus.clamp(-1, 1), raw_minus.clamp(-1, 1)
    denom = direction.square().sum(-1)
    span = ((plus - minus) * direction).sum(-1) / denom.clamp_min(1e-12)
    # With multidimensional directions, clipping also changes the direction itself.
    valid = ((raw_plus == plus) & (raw_minus == minus)).all(-1) & (span > 0) & (denom > 0)
    return plus, minus, span, valid


def tracking_vector(state):
    inverse = state[1].transpose(-1, -2)
    return torch.cat((matvec(inverse, state[2])[..., :2], matvec(inverse, state[3])[..., 2:3]), -1)


def response_metrics(predicted, measured, valid, signal_floor=1e-6):
    good = valid & (measured.norm(dim=-1) > signal_floor)
    measured_axis = (measured.abs() > signal_floor) & valid[..., None]
    return {
        "response_count": good.sum(),
        "low_signal_count": (valid & ~good).sum(),
        "response_cosine": F.cosine_similarity(predicted[good], measured[good]),
        "response_norm_ratio": predicted[good].norm(dim=-1) / measured[good].norm(dim=-1),
        "axis_signal": measured_axis,
        "axis_sign_match": (predicted.sign() == measured.sign()) & measured_axis,
        "axis_delta": (predicted - measured)[valid],
        "predicted": predicted,
        "measured": measured,
        "valid": valid,
    }


@torch.no_grad()
def paired_action_response(
    learner, states, actions_plus, actions_minus, contexts, actual_plus, actual_minus, valid,
    *, span=None, signal_floor=1e-6,
):
    """Compare paired real trajectories from a common start.

    Actions are B×H×16, states are B×H×41, and valid is B×H for both branches.
    Responses use body vx/vy/yaw to match the task commands. Supply actual action
    separation for derivatives, or omit it to report raw differences.
    """
    if actions_plus.shape != actions_minus.shape or valid.shape != actions_plus.shape[:2]:
        raise ValueError("World Model response test requires paired, aligned sequences")
    plus = learner._wm_rollout(states, actions_plus, contexts)
    minus = learner._wm_rollout(states, actions_minus, contexts)
    return paired_trajectory_response(
        plus, minus, learner._unflatten_state(actual_plus), learner._unflatten_state(actual_minus),
        valid, span=span, signal_floor=signal_floor,
    )


def paired_trajectory_response(plus, minus, actual_plus, actual_minus, valid, *, span, signal_floor):
    predicted = tracking_vector(plus) - tracking_vector(minus)
    actual = tracking_vector(actual_plus) - tracking_vector(actual_minus)
    if span is not None:
        valid = valid & (span > 0)[:, None]
        scale = span.clamp_min(1e-12)[:, None, None]
        predicted, actual = predicted / scale, actual / scale
    valid = valid.bool().cumprod(1).bool()
    endpoints = tuple(torch.cat((p, m), dim=0) for p, m in zip(plus, minus, strict=True))
    targets = tuple(torch.cat((p, m), dim=0) for p, m in zip(actual_plus, actual_minus, strict=True))
    result = wm_metrics(endpoints, targets, torch.cat((valid, valid), dim=0))
    for step in (1, 8, 16, 32):
        if step > predicted.shape[1]:
            continue
        per_step = response_metrics(
            predicted[:, step - 1], actual[:, step - 1], valid[:, step - 1], signal_floor
        )
        result.update({f"h{step}_{key}": value for key, value in per_step.items()})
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
    action_term = env.action_manager.get_term("mixed")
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
    domain = env.velocity_terrain_tags["command_domain"]
    valid_contact = env.velocity_terrain_tags["contact_valid"]
    severe = env.velocity_terrain_tags["nonwheel_collision"][:, 1] & valid_contact
    from .tgi_curriculum import pure_skill

    # Signed pure skills 0–6, coupled commands 7.
    skill = pure_skill(goal).remainder(8)
    scope = domain * 8 + skill
    domain_skill_valid = torch.bincount(scope, weights=valid_contact.float(), minlength=64)
    domain_skill_severe = torch.bincount(scope, weights=severe.float(), minlength=64)
    preclip = action_term.noisy_unclipped
    proposed_q = leg_position_target(
        action, command.mdp.control, command.mdp.default_q, command.mdp.limits, clamp_target=False
    )
    effort = torque.new_tensor(
        tuple(command.mdp.control.leg_effort_limits) + tuple(command.mdp.control.wheel_effort_limits)
    )
    distance = env.velocity_terrain_tags["traversal"][:, 3] - state[0][:, 0]
    near_stair = (distance > 0) & (distance < 1.8)
    lift = torch.where(near_stair, raw["unnecessary_wheel_lift"], 0.0)
    groups = reward_diagnostic_groups(goal, domain, lift)
    rates = {
        key: terms.get(key, torch.zeros_like(vy)) * env.cfg.ctrl_dt
        for key in REWARD_DIAGNOSTIC_TERMS
    }
    rates["rolling_gate"] = raw["rolling_gate"]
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
            "actor_action_rms_sq": clean.square().mean(0),
            "leg_noise_preclip_rms_sq": (preclip - clean)[:, :12].square().view(-1, 4, 3).mean((0, 1)),
            "executed_noise_rms_sq": (action - clean).square().mean(0),
            "action_clip_rms_sq": (preclip - action).square().mean(0),
            "action_clip_fraction": (preclip != action).float().mean(0),
            "leg_target_noise_rms_sq": (applied_q - clean_q).square().mean(0),
            "wheel_target_noise_rms_sq": (
                wheel_velocity_target(action, command.mdp.control)
                - wheel_velocity_target(clean, command.mdp.control)
            ).square().mean(0),
            "leg_target_limit_fraction": (
                (proposed_q <= command.mdp.limits[:, 0]) | (proposed_q >= command.mdp.limits[:, 1])
            ).float().mean(0),
            "motor_saturation_fraction": (torque.abs() >= effort - 1e-4).float().mean(0),
            "noise_multiplier": action.new_tensor(
                action_term.collection_noise_std * action_term.noise_multiplier
            ),
            "severe_domain_skill_valid": domain_skill_valid,
            "severe_domain_skill_count": domain_skill_severe,
            "reward_groups": {
                name: (
                    mask.sum(), {key: torch.where(mask, val, 0.0).sum() for key, val in rates.items()}
                )
                for name, mask in groups.items()
            },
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
        if key not in ("reward_rate", "reward_raw", "command_modes", "flat_lateral_bins", "reward_groups")
    }
    for key in tuple(scalar):
        if key.endswith("_rms_sq"):
            scalar[key.removesuffix("_sq")] = scalar.pop(key).sqrt()
    group_metrics = {}
    for name in records[0]["reward_groups"]:
        entries = [row["reward_groups"][name] for row in records]
        count = torch.stack([n for n, _ in entries]).sum()
        group_metrics[name] = {"count": count} | {
            key: torch.stack([values[key] for _, values in entries]).sum() / count.clamp_min(1)
            for key in entries[0][1]
        }
    valid = torch.stack([row["severe_domain_skill_valid"] for row in records]).sum(0).reshape(8, 8)
    severe = torch.stack([row["severe_domain_skill_count"] for row in records]).sum(0).reshape(8, 8)
    scalar["severe_domain_skill_valid"] = valid
    scalar["severe_domain_skill_count"] = severe
    scalar["severe_domain_skill_fraction"] = severe / valid.clamp_min(1)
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
                        "reward_groups_per_step": group_metrics,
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
                            "wm_last_batch_draws": replay.last_contact_mix_counts,
                            "historical_severe": replay.severe_history.size if replay.severe_history else 0,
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
