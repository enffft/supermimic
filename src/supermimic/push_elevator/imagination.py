"""Differentiable task progress, shared reward and Go2 imagination."""

from math import cos, radians
from typing import NamedTuple

import torch

from supermimic.kinematics.rotations import projected_gravity
from supermimic.tasks.velocity_reward import velocity_reward_terms

from .rewards import (
    batched_manipulation_terms,
    blend_approach_brace,
    brace_errors,
    climbing_terms,
    contact_slip,
    gait_reward_terms,
)
from .teacher import (
    approach_goal,
    approach_guidance,
    dual_front_support,
    flatten_history,
    joint_targets,
    proprio_frame,
    task_command,
)
from .unilab.feet import GO2_FOOT_RADIUS, go2_feet_world


class Rollout(NamedTuple):
    rewards: torch.Tensor
    survival: torch.Tensor
    done: torch.Tensor
    features: torch.Tensor
    action_saturation: torch.Tensor


class ManiSignals(NamedTuple):
    gravity: torch.Tensor
    apex: torch.Tensor
    base_error: torch.Tensor
    foot_error: torch.Tensor
    ground: torch.Tensor
    wall: torch.Tensor
    slip: torch.Tensor
    loading: torch.Tensor
    collision: torch.Tensor
    cap_contact: torch.Tensor


def soft_termination(state, context):
    upright = -projected_gravity(state[:, 3:7])[:, 2]
    min_up = torch.where(context.mode, cos(radians(105)), cos(radians(70)))
    fall_z = ((0.17 - state[:, 2]) / 0.015).sigmoid()
    fall_tilt = ((min_up - upright) / 0.045).sigmoid()
    return 1 - (1 - fall_z) * (1 - fall_tilt)


def _or(a, b):
    return a + (1 - a) * b


def _threshold(x, t, scale):
    # Remove the no-load sigmoid baseline.
    low = torch.sigmoid(torch.zeros_like(x) - t / scale)
    return (((x - t) / scale).sigmoid() - low).clamp_min(0) / (1 - low)


def surface_normal_load(pred, context):
    return (pred.force[:, 1, :4] * context.normal[:, None]).sum(-1).clamp_min(0)


def transition_guidance(state, goal, memory, context, settings, front_load):
    return approach_guidance(
        state,
        goal,
        memory,
        settings["approach"],
        base_goal=context.base_goal,
        dual_support=dual_front_support(front_load, settings["mani"]["minimum_normal_force"]),
    )


def mani_signals(pred, context, feet, foot_velocity):
    state, p, force = pred.state, pred.probability, pred.force
    normal = context.normal
    ground = _threshold(force[:, 0, :4, 2].clamp_min(0), 0.1, 0.6)
    wall = surface_normal_load(pred, context)
    wall_prob = _threshold(wall, 0.1, 0.6)
    slip = contact_slip(foot_velocity, normal, ground, wall_prob)
    apex, base_error, foot_error = brace_errors(
        state, feet, normal, context.base_goal, context.support_goals, GO2_FOOT_RADIUS
    )
    # Non-foot collision candidates and rear-foot wall contact are penalties.
    collision = torch.cat((p[:, :, 4:].flatten(1), wall_prob[:, 2:]), -1).amax(-1)
    return ManiSignals(
        projected_gravity(state[:, 3:7]),
        apex,
        base_error,
        foot_error,
        ground,
        wall,
        slip,
        force[:, :, :4].norm(dim=-1).sum(1),
        collision,
        p[:, 2:],
    )


def update_progress(progress, pred, signals, context, config, dt, done, *, brace_only=False):
    hold, braced, age, pressed, wrong, recovery, recovered, collision = progress.unbind(-1)
    speed = pred.state[:, 19:22].norm(dim=-1)
    angular = pred.state[:, 22:25].norm(dim=-1)
    effective = _threshold(signals.wall, config["minimum_normal_force"], 0.8)
    threshold = context.button[:, 3]
    # Peak slider displacement and contact both matter. A distant foot earns no event.
    peak = _threshold(pred.peak, threshold[:, None], 0.0003)
    rows = torch.arange(progress.shape[0], device=progress.device)
    ours = signals.cap_contact[rows, 0, context.leg]
    designated = torch.nn.functional.one_hot(context.leg, signals.cap_contact.shape[-1]).bool()
    others = (signals.cap_contact[:, 0] * ~designated).amax(-1)
    bad_press = _or(peak[:, 1], peak[:, 0] if brace_only else peak[:, 0] * others) * context.mode
    wrong_event = (1 - wrong) * bad_press
    wrong = _or(wrong, bad_press)
    collision = _or(collision, signals.collision * context.mode)
    rear = signals.ground[:, 2:].prod(-1)
    stable = (
        effective[:, :2].prod(-1)
        * rear
        * (1 - done)
        * (1 - wrong)
        * (1 - signals.collision)
        * (1 - peak[:, 0])
        * context.mode
    )
    for norm, limit, softness in (
        (speed, config["maximum_base_speed"], 0.025),
        (angular, config["maximum_angular_speed"], 0.075),
        (signals.slip.amax(-1), config["maximum_slip_speed"], 0.02),
        (signals.base_error, 0.32**2, 0.015),
        (signals.foot_error.amax(-1), 0.18**2, 0.008),
    ):
        stable = stable * ((limit - norm) / softness).sigmoid()
    hold = (hold + dt * (stable - 4 * (1 - stable))).clamp_min(0)
    establish = _threshold(hold, config["hold_seconds"] - dt / 2, 0.035)
    if brace_only:
        result = torch.stack(
            (hold, _or(braced, establish), age, pressed, wrong, recovery, recovered, collision), -1
        )
        return result, torch.zeros_like(pressed), wrong_event
    # Only the previous step's brace memory can qualify a press.
    partner = effective[rows, 1 - context.leg]
    press_event = (
        (1 - pressed)
        * braced
        * ours
        * peak[:, 0]
        * partner
        * rear
        * (1 - wrong)
        * (1 - collision)
        * (1 - done)
        * context.mode
    )
    pressed = pressed + press_event
    age = age + braced * dt
    braced = _or(braced, establish)
    stand = (
        signals.ground.prod(-1)
        * (1 - effective.amax(-1))
        * (1 - signals.collision)
        * (1 - done)
        * (1 - wrong)
        * ((0.15 - speed) / 0.03).sigmoid()
        * ((0.5 - angular) / 0.08).sigmoid()
        * ((-signals.gravity[:, 2] - 0.90) / 0.025).sigmoid()
    )
    recovery_score = pressed * stand
    recovery = (recovery + dt * (recovery_score - 4 * (1 - recovery_score))).clamp_min(0)
    recovered = _or(recovered, _threshold(recovery, config["recovery_seconds"], 0.035))
    result = torch.stack((hold, braced, age, pressed, wrong, recovery, recovered, collision), -1)
    return result, press_event, wrong_event


def reward_step(
    state,
    pred,
    context,
    progress,
    command,
    action,
    previous_action,
    target,
    previous_loading,
    params,
    config,
    settings,
    standing_z,
    *,
    guide_goal=None,
    guide=None,
):
    following = pred.state
    dt = params.dt
    torque = (params.kp * (target - following[:, 7:19]) - params.kd * following[:, 25:]).clamp(
        -params.effort_limits, params.effort_limits
    )
    feet, velocity = go2_feet_world(following)
    guided = guide_goal is not None
    if guided:
        command = torch.where(context.mode[:, None], guide.velocity, command)
    loco = velocity_reward_terms(
        state,
        following,
        command,
        action,
        previous_action,
        params,
        measured_torque=torque,
    )
    loco.update(
        gait_reward_terms(
            feet, velocity, GO2_FOOT_RADIUS, command, config["training"]["gait_reward"]
        )
    )
    terms = {"loco/" + k: v * ~context.mode * dt for k, v in loco.items()}
    signals = mani_signals(pred, context, feet, velocity)
    done = soft_termination(following, context)
    next_progress, press_event, wrong_event = update_progress(
        progress,
        pred,
        signals,
        context,
        settings["mani"],
        dt,
        done,
        brace_only=guided,
    )
    rows = torch.arange(state.shape[0], device=state.device)
    brace = batched_manipulation_terms(
        following,
        signals.gravity,
        context.normal,
        context.leg,
        signals.apex,
        context.base_goal,
        signals.base_error,
        signals.foot_error,
        signals.wall,
        signals.ground,
        signals.slip,
        context.caps[:, 0],
        pred.button[:, 0, 0],
        context.button[:, 3],
        signals.cap_contact[rows, 0, context.leg],
        progress[:, 1],
        next_progress[:, 2],
        next_progress[:, 3],
        press_event,
        wrong_event,
        signals.collision,
        action,
        previous_action,
        torque,
        signals.loading,
        previous_loading,
        settings["mani"]["post_brace_support_scale"],
        standing_z,
        not guided,
        context.mode,
        config["training"]["manipulation_reward"],
        dt,
    )
    if guided:
        next_guide = transition_guidance(
            following,
            guide_goal,
            guide.memory,
            context,
            settings,
            signals.wall[:, :2],
        )
        next_progress = torch.cat(
            (
                next_progress[:, :2],
                (next_guide.memory * context.mode)[:, None],
                next_progress[:, 3:],
            ),
            -1,
        )
        # The objective multiplies this first-exit hazard by survival up to t.
        # No additional dt or (1-done) belongs on the terminal cost.
        brace = blend_approach_brace(
            loco,
            brace,
            guide,
            next_guide,
            context.mode,
            done,
            next_progress[:, 1] - progress[:, 1],
            progress[:, 0],
            following,
            settings,
            params,
        )
        brace.update(
            climbing_terms(
                following,
                context.base_goal,
                signals.base_error,
                signals.apex,
                context.support_goals,
                signals.foot_error,
                velocity,
                signals.wall,
                signals.ground,
                signals.slip,
                next_guide,
                context.mode,
                settings["mani"],
                config["training"],
                dt,
            )
        )
    terms.update(brace)
    return terms, next_progress, signals.loading, done


def critic_input(spec, state, context, button, command, physical, progress, loading, virtual=None):
    feat = task_command(state, context, command, virtual)
    position = ((state[:, :3] - context.base_goal[:, :3]) * context.mode[:, None]).clamp(-2, 2)
    orientation = ((state[:, 3:7] * context.base_goal[:, 3:7]).sum(-1).abs() * context.mode)[
        :, None
    ]
    normalized_button = (
        torch.stack((button[..., 0] / context.button[:, 2:3], button[..., 1] / 0.2), -1)
        * context.valid[:, 2:, None]
    )
    return torch.cat(
        (
            spec.canonical(state),
            feat,
            normalized_button.flatten(1),
            spec.normalize_xi(physical),
            loading / 80.0,
            position,
            orientation,
            progress,
        ),
        -1,
    )


def imagine(actor, wm, start, context, task, horizon, *, observation_noise=False):
    state, button, progress = (start[k] for k in ("state", "button", "progress"))
    history = start["history"].float()
    physical, command = start["physical"], start["command"]
    previous_target, previous_action, loading, alpha = (
        start[k] for k in ("previous_target", "previous_clean", "loading", "alpha")
    )
    goal = approach_goal(context, task.cfg["approach"]) if getattr(task, "guided", False) else None
    guide = (
        transition_guidance(state, goal, progress[:, 2], context, task.cfg, start["front_load"])
        if goal is not None
        else None
    )
    virtual = guide.velocity if guide is not None else None
    features = [
        critic_input(wm.spec, state, context, button, command, physical, progress, loading, virtual)
    ]
    rewards, done, actions = [], [], []
    for _ in range(horizon):
        frame_history = history
        if observation_noise:
            bound = state.new_tensor([0.01] * 12 + [0.5] * 12 + [0.2] * 3 + [0.05] * 3 + [0.0] * 12)
            frame_history = history + (2 * torch.rand_like(history) - 1) * bound
        action = actor(
            flatten_history(frame_history), task_command(state, context, command, virtual)
        )
        target = joint_targets(
            action,
            previous_target,
            context.mode,
            alpha,
            task.velocity_params,
            task.limits,
            task.cfg["mani"]["target_slew_rad_per_control_step"],
            guide.gate if guide is not None else None,
        )
        pred = wm(state, target, previous_target, button, physical, context)
        terms, progress, loading, ended = reward_step(
            state,
            pred,
            context,
            progress,
            command,
            action,
            previous_action,
            target,
            loading,
            task.velocity_params,
            task.config,
            task.cfg,
            task.standing_z,
            guide_goal=goal,
            guide=guide,
        )
        state, button = pred.state, pred.button
        if goal is not None:
            guide = transition_guidance(
                state,
                goal,
                progress[:, 2],
                context,
                task.cfg,
                surface_normal_load(pred, context)[:, :2],
            )
            virtual = guide.velocity
        observation = proprio_frame(state, task.default, action, physical[:, 1:13])
        history = torch.cat((history[:, 1:], observation[:, None]), 1)
        previous_target, previous_action = target, action
        rewards.append(torch.stack(tuple(terms.values())).sum(0))
        done.append(ended)
        actions.append(action)
        features.append(
            critic_input(
                wm.spec, state, context, button, command, physical, progress, loading, virtual
            )
        )

    done = torch.stack(done)
    survival = torch.cat((torch.ones_like(done[:1]), 1 - done), 0).cumprod(0)
    return Rollout(
        torch.stack(rewards),
        survival,
        done,
        torch.stack(features),
        (torch.stack(actions).abs() >= 0.98).float().mean(),
    )
