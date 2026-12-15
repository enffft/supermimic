"""Bounded SuperMimic training and physical playback for the M1 ball collection Teacher."""

import argparse
import json
import os
import signal
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from time import perf_counter, process_time, sleep

import mujoco
import numpy as np
import torch
import yaml

from supermimic.kinematics.rotations import (
    heading_quat,
    quat_apply_inverse,
    quat_from_rotvec,
    quat_mul,
)
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import (
    ACTIONS,
    BALL,
    CONTACT,
    FUTURE,
    GOAL_FRAME_SIZE,
    GOAL_SIZE,
    TCP,
    WHEELS,
    Q,
)
from supermimic.sugarv2.dynamic_actions import (
    action_definition,
    action_report,
    incompatibility,
    initialize_jaw_residual,
    install_limits,
    motor_coordinates,
    observation_coordinates,
    read_action_definition,
    residual_action_definition,
)
from supermimic.sugarv2.dynamic_control import (
    FIXED_PRIOR_RESIDUAL, TABLE_CONTROL_MODES, heading_velocity, roll_pitch, root_pose_errors,
)
from supermimic.sugarv2.dynamic_curriculum import DynamicCurriculum
from supermimic.sugarv2.dynamic_exploration import ExplorationNoise, GroupedMotorPulse, exploration_metrics
from supermimic.sugarv2.dynamic_execution import ZERO_CENTERED_TORQUE
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.dynamic_dual_head import (
    DUAL_CHECKPOINT_SCHEMA, TORQUE_DIM,
    DualHeadCritic,
    DualHeadTeacher,
    configure_trainable_heads,
)
from supermimic.sugarv2.dynamic_learning import (
    Replay,
    checked_replay_window,
    critic_features,
    ReplaySchedule,
    RewardConfig,
    TrainingConfig,
    actor_update,
    fit_critic,
    gae,
    imagined_critic_data,
    imagine_rollout,
    model_update,
    validate_model,
    value_limit,
)
from supermimic.sugarv2.dynamic_policy_trace import PolicyTrace, slip_statistics, tracking_metrics
from supermimic.sugarv2.dynamic_priors import OFFSET_LIMIT_RAD
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    GATE_WAIT_FRAMES,
    COMMAND,
    CONTEXT_SIZE,
    DYNAMIC_SIZE,
    GRASP_END,
    IMPACT,
    INTERACTION_METRICS,
    LATENT_SIZE,
    LOST,
    MAX_BALLS,
    OBS_SIZE,
    PLACE,
    REF_TCP,
    RELEASED,
    STABILITY_REWARD_METRICS,
    TASK,
    WAIT,
    CommandTeacher,
    MotionBank,
    Reference,
    SingleBallWorldModel,
)
from supermimic.sugarv2.dynamic_unilab import BallCollectionLane
from supermimic.sugarv2.interaction_reference import DT
from supermimic.sugarv2.interaction_train import CPU_IDS, save_checkpoint
from supermimic.world_model.dynamics import MLP

SCHEMA = "m1_dynamic_command_latent_aligned_v3"
DUAL_SCHEMA = DUAL_CHECKPOINT_SCHEMA
LEGACY = ("m1_dynamic_command_latent_v1", "m1_dynamic_command_latent_v2")
LEARNING_COUNTS = ("world_model_optimizer_steps", "world_model_sampled_windows", "world_model_predicted_transitions",
                   "world_model_valid_transitions", "actor_optimizer_steps", "actor_imagination_start_states",
                   "actor_imagined_transitions", "actor_valid_imagined_transitions", "critic_optimizer_steps")
LEARNING_TIMES = ("physical_collection_time", "world_model_learning_time", "actor_learning_time", "critic_learning_time")
LEGACY_REWARD_VERSION = "m1_tracking_with_configurable_jaw_v1"
REWARD_VERSION = "m1_tracking_with_wheel_position_v2"
INTERACTION_REWARD_VERSION = "m1_interaction_tracking_v3"
STABILITY_REWARD_VERSION = "m1_stability_slip_wait_v4"
VERSIONED_POLICY = (INTERACTION_REWARD_VERSION, STABILITY_REWARD_VERSION)
WM_REPRESENTATION = "m1_heading_integrated_root_twist_v2"
WM_STRUCTURED_REPRESENTATION = "m1_heading_integrated_root_and_joints_tcp_fk_v3"
WM_ACTION_NORMALIZATION = "clipped_normalized_actuator_command_v1"

EPISODE_FIELDS = ("steps", "episodes", "falls", "targets", "grasps", "hold_2s", "placements",
                  "retained_placements", "required_balls", "successes", "switches",
                  "assist_engaged", "assist_active_steps", "assist_releases", "assist_drops")
TRACKING_FIELDS = ("vx_mae", "vy_mae", "wz_mae", "root_position_m", "root_rotation_rad",
                   "leg_rad", "arm_rad", "tcp_m", "jaw_m")
JAW_METRICS = ("jaw_reference_m", "jaw_residual_m", "jaw_command_m", "jaw_actual_m", "jaw_raw_output")
WAIT_METRICS = ("grasp_wait_entries", "grasp_wait_contact_successes", "grasp_wait_timeouts",
                "grasp_wait_released_then_lift_successes")
ROOT_TRACKING_METRICS = ("root_xy_rmse_m", "root_height_rmse_m", "root_roll_tracking_rmse_rad",
                         "root_pitch_tracking_rmse_rad", "root_yaw_rmse_rad")



def from_index(path):
    return [path / key for key in json.loads((path / "index.json").read_text())]


def require_unique_reference_ids(refs):
    ids = [ref.record["id"] for ref in refs]
    if len(ids) != len(set(ids)):
        raise ValueError("Reference list contains duplicate IDs. Supply each ID once.")


def tracking_error(state, ref, positions, final_velocity=False):
    if final_velocity:
        command = heading_velocity(state)
    else:
        velocity = quat_apply_inverse(heading_quat(state[:, 3:7]), state[:, 7:10])
        command = torch.column_stack((velocity[:, :2], state[:, 12]))
    error = (state[:, Q] - ref[:, Q]).abs()
    orientation = (state[:, 3:7] * ref[:, 3:7]).sum(-1).abs().clamp_max(1.)
    return torch.cat((
        (command - ref[:, COMMAND]).abs(),
        (state[:, :3] - ref[:, :3]).norm(dim=-1, keepdim=True),
        2. * orientation.acos()[:, None],
        error[:, positions[:12]].mean(-1, keepdim=True), error[:, 16:22].mean(-1, keepdim=True),
        (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1, keepdim=True),
        error[:, -2:].mean(-1, keepdim=True),
    ), dim=-1)


def collect_stability_metrics(rewards, poses, contacts):
    terms, lateral, soft = (torch.stack(items) for items in zip(*rewards, strict=True))
    state, ref, closing = (torch.stack(items) for items in zip(*poses, strict=True))
    xy, z, _, yaw = root_pose_errors(state, ref)
    rp = (roll_pitch(state[..., 3:7]) - roll_pitch(ref[..., 3:7])).square().mean((0, 1))
    errors = torch.stack((xy.mean(), z.mean(), *rp, yaw.mean())).sqrt().tolist()
    ground = torch.stack(contacts).numpy()
    speed = lateral.numpy()
    turning = ref[..., COMMAND.stop - 1].abs().numpy() >= .20
    result = dict(zip(STABILITY_REWARD_METRICS, terms.mean((0, 2)).tolist(), strict=True))
    result.update(zip(ROOT_TRACKING_METRICS, errors, strict=True))
    result.update(wheel_ground_contact_rate=float(ground.mean()), wheel_soft_contact_weight=float(soft.mean()))
    for name, mask in (("wheel_lateral_slip", None), ("wheel_ground_lateral_slip", ground),
                       ("wheel_turn_ground_lateral_slip", ground & turning[..., None]),
                       ("wheel_grasp_ground_lateral_slip", ground & closing.numpy()[..., None])):
        result.update({f"{name}_{key}": value for key, value in slip_statistics(speed, mask).items()})
    for i, wheel in enumerate(("far", "fbl", "rar", "rbl")):
        result[f"wheel_{wheel}_ground_lateral_slip_rms_m_s"] = slip_statistics(speed[..., i], ground[..., i])["rms_m_s"]
    return result


def summarize_episodes(metrics):
    summary = {}
    for count, values in enumerate(metrics.tolist(), 1):
        row = dict(zip(EPISODE_FIELDS, values, strict=True))
        for key, numerator, denominator in (
            ("fall_rate", "falls", "episodes"), ("grasp_rate", "grasps", "targets"),
            ("hold_2s_rate", "hold_2s", "targets"), ("placement_rate", "placements", "targets"),
            ("mean_completed_balls", "retained_placements", "episodes"),
            ("completion_ratio", "retained_placements", "required_balls"),
            ("full_success_rate", "successes", "episodes"),
        ):
            row[key] = row[numerator] / row[denominator] if row[denominator] else None
        summary[str(count)] = row
    return summary


@torch.no_grad()
def collect(lane, actor, critic, steps, exploration, reward_config, curriculum=None, torque_exploration=None,
            pulses=None, *, ppo_sample=None, physical_reward=None, feedforward=None,
            full_control=None, reset=None, episode_limit=None, tracking_observer=None):
    start = perf_counter()
    block = {key: [] for key in ("state", "next", "clip", "frame", "gate", "last", "action", "done", "value", "reward",
                                "ball_id", "mode", "target_switch", "model_valid")}
    ppo_rows, physical_parts = [], []
    task_event_counts = torch.zeros(5, dtype=torch.long)
    assisted = []
    timing = {key: 0. for key in ("gather_s", "forward_s", "physics_s", "critic_forward_s")}
    resets, samples = [], []
    metrics = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
    tracking = torch.zeros(len(TRACKING_FIELDS) + 4, dtype=torch.float64)
    bank = lane.bank
    previous, previous_valid = (exploration.state, exploration.valid) if exploration is not None else (None, None)
    noise_samples, wheel_metrics, interaction_metrics, jaw_metrics, wait_durations = [], [], [], [], []
    stability_metrics = [] if bank.tread is not None and physical_reward is None else None
    posture, ground_contacts = [], []
    contact_counts = torch.zeros(3, dtype=torch.long)
    wait_counts = torch.zeros(len(WAIT_METRICS), dtype=torch.long)
    heading_steps = []
    dual = bank.action_config.mode == "dual_head_total_ff_v1"
    motion_steps, exploration_steps, truncation_values, truncation_masks = [], [], [], []
    compensation = []
    motor_metrics = ([] if bank.action_config.mode in ("full_reference_residual", *TABLE_CONTROL_MODES)
                     and ppo_sample is None else None)
    reward_kwargs = reward_config.dense_kwargs()
    state = lane.state()
    for _ in range(steps):
        clip, frame, gate, last = lane.reference.clone(), lane.frame, lane.gate, lane.last.clone()
        ball = bank.target(clip, gate)
        tick = perf_counter()
        condition = (bank.condition(state, last, clip, frame, gate) if full_control is None
                     else full_control.condition(bank, state, last, clip, frame, gate))
        timing["gather_s"] += perf_counter() - tick
        tick = perf_counter()
        output = actor(*condition)
        if dual:
            action_mean, torque_mean = output
            jaw_raw = action_mean[:, -1]
        else:
            action_mean = output
            torque_mean = None
            jaw_raw = action_mean[:, -1]
        timing["forward_s"] += perf_counter() - tick
        if ppo_sample is not None:
            action_mean, logp = ppo_sample(action_mean)
        if exploration is not None and exploration.enabled:
            noise = exploration.sample(action_mean)
            noise_samples.append(noise)
            action_mean = action_mean + noise
        if torque_exploration is not None and torque_exploration.enabled:
            torque_mean = torque_mean + torque_exploration.sample(torque_mean)
        mean = (action_mean, torque_mean) if dual else action_mean
        jaw = []
        if full_control is not None:
            torque = full_control.feedforward(state)
            compensation.append(torque)
            action, execution = full_control.execute(mean, state, torque=torque)
            deterministic, _ = full_control.execute(output, state, torque=torque)
            exploration_steps.append(action - deterministic)
            motion_steps.append(execution[..., :23])
            jaw = [execution[..., 22]]
        else:
            executed = bank.execute(mean, clip, frame, jaw, gate=gate, state=state,
                                     motor_diagnostics=motor_metrics, return_exec=dual,
                                     movement_perturbation=pulses.sample() if pulses is not None else None,
                                     feedforward=None if feedforward is None else feedforward(state, lane.elapsed == 0))
            if dual:
                action, exec41 = executed
                block.setdefault("exec41", []).append(exec41)
            else:
                action = executed
        tick = perf_counter()
        value = action_mean.new_zeros(len(action_mean))
        if critic is not None:
            features = (critic_features(critic, bank, state, last, clip, frame, gate)
                        if getattr(critic, "task_conditioned", False) else torch.cat(condition, dim=-1))
            value = critic(features).squeeze(-1)
        if ppo_sample is not None:
            ppo_rows.append((*condition, features, action_mean, logp))
        timing["critic_forward_s"] += perf_counter() - tick
        if tracking_observer is not None:
            tracking_observer.before_step(state, clip, frame, gate, condition, action, execution, torque)
        tick = perf_counter()
        following, reward_frame, done, switch, events, long_hold = lane.step(action)
        timing["physics_s"] += perf_counter() - tick
        fall, grasp, _, placed, success = events
        reward_gate = gate
        if lane.assist:
            reward_gate = gate.clone()
            reward_gate[:, ASSIST_ACTIVE] = lane.assist_step[:, 1]
        wait_step = lane.grasp_wait_step
        heading_step = lane.basket_wait_step
        if wait_step is not None:
            wait_counts += torch.stack(wait_step[1:5]).sum(-1)
            wait_durations.append(wait_step.duration)
        if heading_step is not None:
            heading_steps.append(heading_step)
        stationary = bank.stationary(clip, reward_frame, lane.gate)
        grasp_stationary = None if wait_step is None else wait_step.frozen
        if wait_step is not None:
            # After a target switch the lane has already cleared Gate for the next ball.
            stationary = grasp_stationary if heading_step is None else grasp_stationary | heading_step.frozen
        if tracking_observer is not None:
            done, stationary = tracking_observer.after_step(
                state, following, clip, frame, reward_frame, gate, action, last,
                events, done, switch, stationary,
            )
        if physical_reward is not None:
            reward, parts = physical_reward(state, following, clip, reward_frame, gate, action, last,
                                            events, done, switch, stationary=stationary)
            physical_parts.append(parts)
            if tracking_observer is not None:
                tracking_observer.record_tasks(following, gate, events, done, switch, parts)
            bilateral = (following[:, CONTACT] > .5).all(-1)
            task_event_counts += torch.stack((
                (bilateral & ~lane.seen_finger_contact[:, 1]).sum(), grasp.sum(),
                (parts["rim"] > 0).sum(), (parts["drop"] < 0).sum(), lane.robot_basket_contact.sum(),
            ))
            lane.seen_finger_contact[:, 1] |= bilateral
            lane.seen_finger_contact[switch] = False
        else:
            reward = bank.dense_reward(following, clip, reward_frame, reward_gate, action, last, events,
                                       **reward_kwargs, stationary=stationary, grasp_stationary=grasp_stationary,
                                       released=lane.gate[:, RELEASED].bool(), wheel_metrics=wheel_metrics,
                                       interaction_metrics=interaction_metrics, wait_count=lane.gate[:, WAIT],
                                       stability_metrics=stability_metrics)
        if stability_metrics is not None:
            fingers = following[:, CONTACT] > .5
            on_ball = torch.stack((fingers.any(-1), fingers.all(-1)), dim=-1)
            new_contacts = (on_ball & ~lane.seen_finger_contact).sum(0)
            lane.seen_finger_contact |= on_ball
            contact_counts[:2] += new_contacts
            contact_counts[2] += (done & (lane.gate[:, LOST] >= 3)).sum()
            marks = bank.events[clip, gate[:, TASK]]
            closing = (reward_frame >= marks[:, IMPACT]) & (reward_frame <= marks[:, GRASP_END])
            ref = bank.at(clip, reward_frame, stationary=stationary)
            posture.append((following[:, :13], ref, closing))
            ground_contacts.append(lane.wheel_ground_contacts)
        jaw_metrics.append(torch.column_stack((jaw[0], following[:, Q.stop - 2:Q.stop].mean(-1), jaw_raw)))
        if episode_limit is not None:
            truncated = ~done & (lane.elapsed >= episode_limit)
            term_value = torch.zeros_like(value)
            if truncated.any():
                if tracking_observer is not None:
                    tracking_observer.truncate(truncated, clip, reward_frame)
                post = lane.state()[truncated]
                features = critic_features(critic, bank, post, action[truncated], lane.reference[truncated],
                                           lane.frame[truncated], lane.gate[truncated])
                term_value[truncated] = critic(features).squeeze(-1)
                physical_reward.reset(truncated)
            truncation_values.append(term_value)
            truncation_masks.append(truncated)
            done = done | truncated
        transition = (
            state, following, clip, frame, gate, last, action, done, value, reward, ball, gate[:, PLACE], switch, ~switch,
        )
        for key, value_at_step in zip((key for key in block if key != "exec41"), transition, strict=True):
            block[key].append(value_at_step)
        if lane.assist:
            assisted.append(lane.assist_step[:, 1].clone())
        ids = done.nonzero(as_tuple=True)[0]
        category = bank.ball_count[clip] - 1
        retained = torch.zeros_like(category)
        if ids.numel():
            basket = bank.inside_basket(lane.qpos[ids][:, lane.ball_q], lane.qvel[ids][:, lane.ball_v])
            retained[ids] = (lane.completed_balls[ids] & basket & lane.basket_support[ids]).sum(-1)
        metrics.index_add_(0, category, torch.stack((
            torch.ones_like(done), done, fall, switch, grasp, long_hold, placed,
            retained, done * (category + 1), success, switch, *lane.assist_step.unbind(1),
        ), dim=1).long())
        tracking[:-4] += tracking_error(state, bank.at(clip, frame, stationary=bank.stationary(clip, frame, gate)),
                                        bank.positions, bank.final_velocity).sum(0)
        tracking[-4] += ((following[:, BALL] - following[:, TCP]).norm(dim=-1) * grasp).sum()
        tracking[-3] += grasp.sum()
        release = (lane.gate[:, RELEASED] > 0) & (gate[:, RELEASED] == 0)
        release_error = (following[:, BALL] - bank.release_points[clip, gate[:, TASK]]).norm(dim=-1)
        tracking[-2] += (release_error * release).sum()
        tracking[-1] += release.sum()
        if ids.numel():
            if curriculum is not None:
                timed_out = (lane.gate[:, WAIT] >= GATE_WAIT_FRAMES)
                if wait_step is not None:
                    timed_out = torch.where(wait_step.frozen, wait_step.timeout, timed_out)
                if heading_step is not None:
                    timed_out |= heading_step.timeout
                full_success = success & (retained == category + 1) & ~fall
                curriculum.finish(bank, torch.column_stack((clip, lane.full_start, full_success,
                    lane.episode_assisted, lane.episode_grasps, lane.completed_balls.sum(-1), fall, timed_out))[ids].tolist())
            tick = perf_counter()
            if reset is None:
                lane.reset(ids)
            else:
                reset(ids)
            if exploration is not None:
                exploration.reset(ids)
            if torque_exploration is not None:
                torque_exploration.reset(ids)
            resets.append(perf_counter() - tick)
            samples.append(lane.reference[ids])
        state = lane.state() if ids.numel() or switch.any() else following
        if ids.numel():
            metrics[:, EPISODE_FIELDS.index("targets")] += (bank.ball_count[lane.reference[ids]] - 1).bincount(minlength=MAX_BALLS)
    bootstrap = None
    if critic is not None:
        features = critic_features(critic, bank, state, lane.last, lane.reference, lane.frame, lane.gate)
        bootstrap = critic(features).squeeze(-1)
    data = {key: torch.stack(values) for key, values in block.items()}
    if ppo_rows:
        data["ppo"] = tuple(torch.stack(values) for values in zip(*ppo_rows, strict=True))
    if truncation_values:
        data["truncation_value"] = torch.stack(truncation_values)
        timing["truncated_episodes"] = int(torch.stack(truncation_masks).sum())
    if assisted:
        data["assist_active"] = torch.stack(assisted)
    if physical_parts:
        timing["reward_components"] = {
            name: float(torch.stack([row[name] for row in physical_parts]).mean()) for name in physical_parts[0]
        }
        timing["physical_events"] = dict(zip(
            ("bilateral_targets", "lifted_targets", "transported_above_rim", "drops", "basket_collision_steps"),
            task_event_counts.tolist(), strict=True,
        ))
        raw = data["ppo"][-2]
        bounded_action = raw.tanh()
        commanded_motion = torch.stack(motion_steps) if motion_steps else (
            bounded_action * bank.execution_spec.action_residual_scale)
        units = torch.cat((bank.execution_spec.motor_scale, raw.new_tensor([JAW_TRAVEL / 2])))
        action_change = (data["action"] - data["last"]) * units
        physical_exploration = torch.stack(exploration_steps) * units if exploration_steps else None
        residual_metrics = {}
        for name, group in (("leg", bank.legs), ("wheel", bank.wheels), ("arm", bank.arms), ("jaw", [-1])):
            bounded = bounded_action[..., group]
            delta = commanded_motion[..., group]
            residual_metrics[name] = dict(
                mean=float(delta.mean()), rms=float(delta.square().mean().sqrt()),
                saturation=float((bounded.abs() > .98).float().mean()),
                command_change_rms_per_s=float((action_change[..., group] / DT).square().mean().sqrt()),
            )
            if physical_exploration is not None:
                residual_metrics[name]["executed_exploration_rms_si"] = float(
                    physical_exploration[..., group].square().mean().sqrt())
        timing["motion_actions" if full_control is not None else "residuals"] = residual_metrics
        if compensation:
            offset = torch.stack(compensation) / full_control.spec.kp
            timing["dynamics_compensation"] = {
                name: {
                    "rms_rad": float(offset[..., group].square().mean().sqrt()),
                    "clip_rate": float((offset[..., group].abs() >= OFFSET_LIMIT_RAD - 1e-6).float().mean()),
                }
                for name, group in (("leg", slice(12)), ("arm", slice(12, 18)))
            }
    else:
        wheel_reward, squared = zip(*wheel_metrics, strict=True)
        mse = torch.stack(squared).mean((0, 1, 2))
        timing.update(reward_wheel_position=float(torch.stack(wheel_reward).mean()),
                      wheel_position_rmse_m=float(mse.sum().sqrt()),
                      **dict(zip((f"wheel_position_{axis}_rmse_m" for axis in "xyz"), mse.sqrt().tolist(), strict=True)))
        timing.update(exploration_metrics(noise_samples, data["done"], previous, previous_valid))
        for fields, values in ((INTERACTION_METRICS, interaction_metrics), (JAW_METRICS, jaw_metrics)):
            timing.update(zip(fields, torch.stack(values).mean((0, 1)).tolist(), strict=True))
    durations = torch.stack(wait_durations).flatten() if wait_durations else torch.empty(0)
    seconds = durations[durations > 0].numpy() * DT
    timing.update(zip(WAIT_METRICS, wait_counts.tolist(), strict=True))
    timing.update(grasp_wait_duration_mean=float(seconds.mean()) if len(seconds) else 0.,
                  grasp_wait_duration_median=float(np.median(seconds)) if len(seconds) else 0.)
    if stability_metrics is not None:
        timing.update(collect_stability_metrics(stability_metrics, posture, ground_contacts))
        timing.update(zip(("finger_contact_episodes", "bilateral_contact_episodes", "physical_drop_episodes"),
                          contact_counts.tolist(), strict=True))
    if heading_steps:
        _, entered, resumed, timeout, duration, error = (torch.stack(values) for values in zip(*heading_steps, strict=True))
        finished = duration[duration > 0].float() * DT
        timing.update(basket_turn_gate_entries=int(entered.sum()), basket_turn_gate_resumes=int(resumed.sum()),
                      basket_turn_gate_timeouts=int(timeout.sum()),
                      basket_heading_error_at_entry=float(error[entered].abs().rad2deg().sum() / entered.sum().clamp_min(1)),
                      basket_heading_error_at_resume=float(error[resumed].abs().rad2deg().sum() / resumed.sum().clamp_min(1)),
                      basket_turn_wait_mean_seconds=float(finished.mean()) if finished.numel() else 0.,
                      basket_turn_wait_max_seconds=float(finished.max()) if finished.numel() else 0.)
    if motor_metrics:
        if dual:
            rows = {key: torch.cat([row[key] for row in motor_metrics])
                    for key in ("residual23", "torque_saturated", "projected", "exec41",
                                "action_saturated", "invalid", "prior_flags", "feedback", "torque_pre")}
            timing.update(dual_execution_metrics(bank, rows))
        else:
            ref, delta, command = (torch.cat(values) for values in zip(*motor_metrics, strict=True))
            for name, group in (("leg", bank.legs), ("wheel", bank.wheels), ("arm", bank.arms), ("jaw", [-1])):
                residual = delta[:, group]
                error = (command[:, group] - ref[:, group] - residual).abs()
                timing.update({f"{name}_{key}": float(value) for key, value in (
                    ("reference_command_mean", ref[:, group].mean()), ("residual_mean", residual.mean()),
                    ("residual_rms", residual.square().mean().sqrt()),
                    ("residual_abs_p95", torch.quantile(residual.abs().flatten(), .95)),
                    ("command_saturation_rate", (error > 1e-5).float().mean()),
                    ("executed_command_error", error.mean()))})
    timing["collect_s"] = perf_counter() - start
    return data, bootstrap, metrics, tracking, timing, resets, samples, seconds


def dual_execution_metrics(bank, rows):
    from supermimic.sugarv2.dynamic_priors import FLAG_NO_SUPPORT

    metrics = {}
    for name, indices, unit in (("leg", bank.legs, "rad"), ("wheel", bank.wheels, "rad_s"),
                                ("arm", bank.arms, "rad"), ("jaw", [22], "m")):
        metrics[f"{name}_residual_rms_{unit}"] = float(rows["residual23"][..., indices].square().mean().sqrt())
        metrics[f"{name}_logit_saturation_rate"] = float(rows["action_saturated"][..., indices].float().mean())
        metrics[f"{name}_command_projection_rate"] = float(rows["projected"][..., indices].float().mean())
    for name, indices in (("leg", slice(23, 35)), ("arm", slice(35, 41))):
        metrics[f"{name}_feedforward_rms_nm"] = float(rows["exec41"][..., indices].square().mean().sqrt())
    if "torque_pre" in rows:
        axes = tuple(range(rows["torque_pre"].ndim - 1))
        rms = rows["torque_pre"].square().mean(axes).sqrt().tolist()
        names = [M1_JOINTS[i] for i in (*bank.legs.tolist(), *bank.arms.tolist())]
        metrics.update((f"predicted_feedforward_{name}_rms_nm", val) for name, val in zip(names, rms, strict=True))
    return dict(metrics, torque_logit_saturation_rate=float(rows["torque_saturated"].float().mean()),
                invalid_prior_fallback_rate=float(rows["invalid"].float().mean()),
                no_support_rate=float(rows["prior_flags"].bitwise_and(FLAG_NO_SUPPORT).ne(0).float().mean()),
                j1_feedback_rms_rad=float(rows["feedback"][..., 3].square().mean().sqrt()),
                shoulder_bearing_singular_rate=float(rows["feedback"][..., 4].mean()))


@torch.no_grad()
def real_critic_data(bank, block, bootstrap, config, *, critic=None, sample_size=None):
    learn = config.learning
    stop = block["state"].shape[1] - learn.validation_envs
    values, reward, survival = (block[key][:, :stop] for key in ("value", "reward", "done"))
    survival = (~survival).float()
    next_values = torch.cat((values[1:], bootstrap[None, :stop]))
    if config.critic.training_mode == "mixed_gae":
        next_values = next_values.clamp(max=value_limit(config))
    # Collection advances to the real next goal on a switch. Only resets
    # terminate the real trajectory, including a terminal sample at block end.
    targets = gae(values, next_values, reward, survival, survival, learn.gamma, learn.gae_lambda)
    targets = targets.flatten().clamp(max=value_limit(config))
    keys = tuple(block[key][:, :stop].flatten(0, 1) for key in Replay.CONDITION)
    if sample_size is not None and len(targets) > sample_size:
        chosen = torch.randperm(len(targets), device=targets.device)[:sample_size]
        keys = tuple(key[chosen] for key in keys)
        targets = targets[chosen]
    return critic_features(critic, bank, *keys), targets


def prefit_critic(bank, actor, critic, model, optimizer, replay, block, bootstrap, config):
    needed = (*Replay.CONDITION, "done", "value", "reward")
    real = real_critic_data(bank, {key: block[key].to(bank.device) for key in needed},
                           bootstrap.to(bank.device), config, critic=critic,
                           sample_size=config.actor.effective_batch_size if critic.task_conditioned else None)
    if not getattr(critic, "task_conditioned", False):
        real_fit = fit_critic(critic, optimizer, real, config.critic)
    with torch.no_grad():
        _, data = imagine_rollout(bank, actor, critic, model, replay.starts(config.actor.micro_batch_size), config)
    imagined = imagined_critic_data(critic, data, config)
    if critic.task_conditioned:
        return fit_critic(critic, optimizer, imagined, config.critic, real=real)
    imagined_fit = fit_critic(critic, optimizer, imagined, config.critic)
    return dict(real_critic=real_fit, imagined_critic=imagined_fit,
                critic_optimizer_steps=real_fit["critic_optimizer_steps"] + imagined_fit["critic_optimizer_steps"])


def collect_fixed_replays(bank, scene, args, config, actor, action_meta, center, scale, device):
    from tools.ball_collection.batch_generate import atomic_json

    frames = config.learning.fixed_model_frames
    count = min(args.envs, 64)
    replays = []
    report = {}
    nominal = deepcopy(actor)
    with torch.no_grad():
        nominal.action_head.weight.zero_()
        nominal.action_head.bias.zero_()
    table_bank = copy(bank)
    table_bank.prior_source = "table_a"
    table_bank.execution_spec = None
    for i, (name, source_bank, policy) in enumerate((("supervised", bank, actor), ("c1", table_bank, nominal))):
        lane = BallCollectionLane(source_bank, scene, args.output / f"fixed_{name}.xml", count, args.cpu_ids,
                                  center, scale, torch.Generator().manual_seed(args.seed + 100 + i),
                                  evaluation=True, wheel_contacts=config.reward.root_tracking_split)
        replay = Replay(frames, 0, torch.device("cpu"), dual_exec=True, sample_device=device)
        total_metrics = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
        try:
            install_limits(lane, action_meta)
            if source_bank is table_bank:
                table_bank.attach_prior_sidecars(lane.model, action_meta)
            lane.reset(lane.rows)
            pulses = GroupedMotorPulse(source_bank, count, args.seed + 200 + i)
            exploration = ExplorationNoise(replace(config.exploration, std=0., action_std=()))
            for start in range(0, frames, args.steps):
                block, _, metrics, *_ = collect(lane, policy, None, min(args.steps, frames - start), exploration,
                                                config.reward, pulses=pulses)
                replay.append(block)
                total_metrics += metrics
        finally:
            lane.close()
        bilateral = replay.storage["next"][..., CONTACT].gt(.5).all(-1)
        carry = bilateral & replay.storage["gate"][..., PLACE].bool()
        report[name] = dict(bytes=replay.nbytes, transitions=frames * count, bilateral_frames=int(bilateral.sum()),
                            bilateral_transport_frames=int(carry.sum()),
                            events=dict(zip(EPISODE_FIELDS, total_metrics.sum(0).tolist(), strict=True)))
        replays.append(replay)
    atomic_json(args.output / "fixed_replay.json", report)
    return replays


def wm_sample(replay, fixed, config):
    size, horizon = config.world_model.effective_batch_size, config.world_model.horizon
    n = round(size * config.learning.fixed_model_fraction)
    if not fixed or not n:
        return replay.windows(size, horizon, contact_fraction=.5 if "exec41" in replay.fields else 0.)
    sources = (replay, *fixed)
    counts = (size - n, n // 2, n - n // 2)
    parts = [source.windows(count, horizon, contact_fraction=.35) for source, count in zip(sources, counts, strict=True)]
    return tuple(torch.cat(fields, dim=0 if i == 0 else 1) for i, fields in enumerate(zip(*parts, strict=True)))


def dual_contact_validation_passed(validation):
    if validation.get("held_out_layouts", 0) < 20:
        return False
    limits = ((1, .80, .75), (4, .65, .65), (8, .50, .60))
    for horizon, recall, precision in limits:
        contact = validation.get(str(horizon), {}).get("bilateral_contact", {})
        if (contact.get("positives", 0) < 200 or contact.get("negatives", 0) < 200
                or (contact.get("recall") or 0.) < recall or (contact.get("precision") or 0.) < precision):
            return False
        if horizon == 4 and (contact["positive_tcp_rmse_m"] > .02 or contact["positive_ball_height_rmse_m"] > .01):
            return False
    one_step = validation["1"]["bilateral_contact"]
    if min(one_step["touch"], one_step["leave"]) < 20 or min(one_step["touch_hits"], one_step["leave_hits"]) == 0:
        return False
    response = validation.get("paired_response", {})
    for phase in ("approach", "closing", "lift", "carry"):
        for step in ("1", "4"):
            metrics = response.get(phase, {}).get(step)
            if (not metrics or metrics["samples"] < 8 or metrics["cosine"] < .7 or metrics["sign_rate"] < .8
                    or not .5 <= metrics["gain"] <= 2.):
                return False
    return True


def held_out_windows(paths, bank, *, training_layouts=None, supervised_layouts=(), horizon=8):
    """Build independent physical windows without crossing a terminal or target switch."""
    from tools.ball_collection.batch_generate import scene_fingerprint

    training = training_layouts
    if training is None:
        training = {scene_fingerprint(record["scene"]) for record in bank.records}
    training = training.union(supervised_layouts)
    from supermimic.sugarv2.dynamic_wm_probe import response_examples

    batches, layouts, contact_layouts = [], set(), set()
    interventions = []
    rng = np.random.default_rng(42)
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            scene_layouts = archive["layout_hashes"]
            identity = set(scene_layouts.tolist())
            if identity & training or identity & layouts:
                raise ValueError(f"{path}: world model validation layouts overlap")
            if str(archive["control_signature"]) != bank.prior_identity["control"]:
                raise ValueError(f"{path}: world model validation control semantics differ")
            layouts.update(identity)
            state = archive["control_state"]
            following = archive["tracking_state"]
            action = archive["motor23"]
            decomp = archive["exec41"]
            alive = archive["tracking_alive"]
            continues = alive & ~archive["control_done"] & ~archive["control_target_switch"]
            scores = alive & ~archive["control_target_switch"]
            if len(state) < horizon:
                raise ValueError(f"{path}: trajectory must contain at least {horizon} control steps")
            start = np.arange(len(state) - horizon + 1)
            time = start[:, None] + np.arange(horizon)[None, :]
            combined = np.concatenate((state[..., CONTACT], following[..., CONTACT]), axis=-1)
            distance = np.linalg.norm(state[..., TCP] - state[..., BALL], axis=-1)
            nearby = np.logical_or.reduce([(combined[shift:shift + len(start)] > .5).any(-1)
                                           | (distance[shift:shift + len(start)] < .10) for shift in range(horizon)])
            selected = nearby
            if horizon > 8:
                selected = (nearby & (rng.random(nearby.shape) < .35)) | (rng.random(nearby.shape) < .04)
            frame, row = np.nonzero(selected & alive[start])
            contact_layouts.update(scene_layouts[(alive & (combined > .5).any(-1)).any(0)].tolist())
            prefix = np.vstack((np.ones(len(frame), dtype=bool),
                                continues[time[frame, :-1].T, row])).cumprod(axis=0).astype(bool)
            ti = time[frame].T
            items = (state[frame, row], action[ti, row], following[ti, row],
                     prefix & scores[ti, row], decomp[ti, row])
            batches.append(tuple(torch.from_numpy(value) for value in items))
            interventions.extend(response_examples(archive, rng))
    sample = tuple(torch.cat(values, dim=0 if index == 0 else 1)
                   for index, values in enumerate(zip(*batches, strict=True)))
    if not len(sample[0]):
        raise ValueError("No held-out near-contact trajectory windows")
    if len(sample[0]) > 8192:
        choice = torch.randperm(len(sample[0]), generator=torch.Generator().manual_seed(42))[:8192]
        sample = (sample[0][choice], *(value[:, choice] for value in sample[1:]))
    batch = checked_replay_window(bank, tuple(value.to(bank.device) for value in sample))
    return batch, contact_layouts, interventions


def process_resources():
    # Linux RSS captures native physics allocations that the Torch counters omit.
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    return {key: int(status[field].split()[0]) / 1024 for key, field in (("rss_mib", "VmRSS"), ("peak_rss_mib", "VmHWM"))}


PPO_SCHEMA = "m1_dynamic_ppo_fixed_prior"


def checkpoint(path, *, training=False, metadata_only=False):
    saved = torch.load(path, map_location="meta" if metadata_only else "cpu", weights_only=True, mmap=True)
    if saved.get("schema") == "m1_dynamic_dual_total_ff_v1" and not metadata_only:
        raise ValueError("Dual-head v1 used different calibration and clock semantics. Use its metadata for a fresh v2 run.")
    if saved.get("schema") not in (SCHEMA, DUAL_SCHEMA, PPO_SCHEMA, "m1_dynamic_dual_total_ff_v1", *LEGACY):
        raise ValueError("Expected a command–latent Teacher checkpoint")
    if training and saved["schema"] not in (SCHEMA, DUAL_SCHEMA):
        raise ValueError("Legacy action/learner coordinates are incompatible with --resume. "
                         "Start fresh with --bank or --bank-from-checkpoint.")
    return saved["metadata"] if metadata_only else saved


def make_model(config, device):
    return SingleBallWorldModel(config.world_model.hidden_dims, precision=config.learning.precision,
                                canonical=True, structured_kinematics=config.world_model.structured_kinematics).to(device)


ORIGINAL_REWARD_KEYS = frozenset(("jaw_tracking_weight", "tcp_kernel", "wheel_position_weight", "wheel_position_sigma_m"))
STABILITY_REWARD_DEFAULTS = {k: v for k, v in vars(RewardConfig()).items()
                             if k.startswith(("root_", "wheel_lateral_", "wheel_contact_", "grasp_wait_"))}
INTERACTION_REWARD_DEFAULTS = {k: v for k, v in vars(RewardConfig()).items()
                               if k not in ORIGINAL_REWARD_KEYS and k not in STABILITY_REWARD_DEFAULTS}


def policy_contract(config):
    contract = dict(velocity_command=config.task.velocity_command, jaw_mode=config.action.jaw_mode,
                    reference_clock="grasp_end_wait_v1" if config.task.grasp_wait_seconds else "safe_lift_wait_v1")
    if config.action.mode in ("full_reference_residual", *TABLE_CONTROL_MODES):
        contract["action_mode"] = config.action.mode
    if config.action.mode in TABLE_CONTROL_MODES:
        contract["reference_clock"] = "safe_lift_plus_12_wait_v1"
        if config.task.grasp_wait_seconds:
            contract["reference_clock"] += "+grasp_end_wait_v1"
        prefix = "dual" if config.action.mode == "dual_head_total_ff_v1" else "fixed"
        contract[f"{prefix}_action"] = asdict(config.action)
        contract[f"{prefix}_clock"] = asdict(config.task)
        contract["dynamics_prior"] = dict(version=config.dynamics_prior.version,
                                          source=config.dynamics_prior.source,
                                          execution=config.dynamics_prior.execution,
                                          torque_bound_factor=config.dynamics_prior.torque_bound_factor)
        if config.dynamics_prior.torque_parameterization != ZERO_CENTERED_TORQUE:
            contract["dynamics_prior"]["torque_parameterization"] = config.dynamics_prior.torque_parameterization
    if config.action.mode == FIXED_PRIOR_RESIDUAL:
        from supermimic.sugarv2.dynamic_ppo_reward import REWARD_CONTRACT

        contract["physical_reward"] = REWARD_CONTRACT
        contract["assist_hold"] = "physical_grasp_then_simulated_hold"
    if config.task.basket_heading_gate:
        contract["reference_clock"] += "+basket_heading_v1"
    return contract


def policy_config(metadata):
    cfg = TrainingConfig.from_dict(metadata.get("learning_config", {}))
    if metadata.get("reward_version") in VERSIONED_POLICY and metadata.get("policy_contract") != policy_contract(cfg):
        raise ValueError("Checkpoint policy contract differs from its learning configuration")
    return cfg


def interaction_settings(config):
    return dict(action=asdict(config.action), task=asdict(config.task),
                reward={k: getattr(config.reward, k) for k in INTERACTION_REWARD_DEFAULTS})


def stability_settings(config):
    return dict(reward={k: getattr(config.reward, k) for k in STABILITY_REWARD_DEFAULTS},
                grasp_wait_seconds=config.task.grasp_wait_seconds)


def resolve_training_config(raw, metadata, std_override, allow_migration, allow_interaction=False, allow_stability=False):
    previous = None
    if metadata is not None:
        version = metadata["reward_version"]
        if (version not in (LEGACY_REWARD_VERSION, REWARD_VERSION, *VERSIONED_POLICY)
                or metadata["wm_state_normalization"] not in (WM_REPRESENTATION, WM_STRUCTURED_REPRESENTATION)
                or metadata["wm_action_normalization"] != WM_ACTION_NORMALIZATION):
            raise ValueError("Resume requires compatible reward and model representations")
        stored = deepcopy(metadata["learning_config"])
        if version == LEGACY_REWARD_VERSION:
            stored["reward"].setdefault("wheel_position_weight", 0.)
            stored["reward"].setdefault("wheel_position_sigma_m", .04)
            stored.setdefault("exploration", dict(mode="iid", std=metadata["configuration"].get("std", .12), rho=.95))
        if version not in VERSIONED_POLICY:
            for key, value in INTERACTION_REWARD_DEFAULTS.items():
                stored["reward"].setdefault(key, value)
            defaults = TrainingConfig()
            stored.setdefault("action", asdict(defaults.action))
            stored.setdefault("task", asdict(defaults.task))
        if version != STABILITY_REWARD_VERSION:
            for key, value in STABILITY_REWARD_DEFAULTS.items():
                stored["reward"].setdefault(key, value)
        defaults = TrainingConfig()
        for section, fields in (("action", ("mode", "leg_residual_scale_rad", "wheel_residual_scale_rad_s",
                                           "arm_residual_scale_rad")),
                                ("task", ("basket_heading_gate", "basket_heading_tolerance_deg",
                                          "basket_heading_wait_seconds"))):
            for key in fields:
                stored[section].setdefault(key, getattr(getattr(defaults, section), key))
        stored.setdefault("motion_bank", asdict(defaults.motion_bank))
        stored.setdefault("dynamics_prior", asdict(defaults.dynamics_prior))
        stored["dynamics_prior"].setdefault("torque_parameterization", ZERO_CENTERED_TORQUE)
        stored["exploration"]["action_std"] = tuple(stored["exploration"].get("action_std", ()))
        stored["exploration"].setdefault("torque_std", 0.)
        stored.setdefault("actor", {})
        stored["critic"].setdefault("gradient_diagnostic_every", 0)
        stored["world_model"].setdefault("structured_kinematics", False)
        stored.setdefault("prior_regularization", asdict(defaults.prior_regularization))
        for key in ("replay_device", "fixed_model_fraction", "fixed_model_frames"):
            stored["learning"].setdefault(key, getattr(defaults.learning, key))
        for key in ("freeze_backbone", "update_action", "update_torque"):
            stored["actor"].setdefault(key, getattr(defaults.actor, key))
        previous = policy_config({**metadata, "learning_config": stored})
        if previous.world_model.structured_kinematics != (metadata["wm_state_normalization"] == WM_STRUCTURED_REPRESENTATION):
            raise ValueError("Checkpoint WM representation and configuration disagree")
        if asdict(previous) != stored:
            raise ValueError("Checkpoint learning configuration is incomplete")
        if version not in VERSIONED_POLICY and interaction_settings(previous) != interaction_settings(TrainingConfig()):
            raise ValueError("Legacy reward version cannot use the interaction policy contract")
        if version != STABILITY_REWARD_VERSION and stability_settings(previous)["reward"] != STABILITY_REWARD_DEFAULTS:
            raise ValueError("Legacy reward version cannot use the stability rewards")
    cfg = previous if raw is None and previous is not None else TrainingConfig.from_dict({} if raw is None else raw)
    std_source = "checkpoint" if raw is None and previous is not None else "configuration"
    if std_override is not None:
        cfg = replace(cfg, exploration=replace(cfg.exploration, std=std_override))
        std_source = "cli"
    if previous is None:
        version = REWARD_VERSION if interaction_settings(cfg) == interaction_settings(TrainingConfig()) else INTERACTION_REWARD_VERSION
        if stability_settings(cfg)["reward"] != STABILITY_REWARD_DEFAULTS:
            version = STABILITY_REWARD_VERSION
        return cfg, version, std_source, None
    if (cfg.action.mode != previous.action.mode or cfg.task.basket_heading_gate != previous.task.basket_heading_gate
            or cfg.motion_bank != previous.motion_bank):
        raise ValueError("Full residual, basket clock and dynamic bank changes require fresh training")

    def migratable(config):
        return dict(wheel_position_weight=config.reward.wheel_position_weight,
                    wheel_position_sigma_m=config.reward.wheel_position_sigma_m, exploration=asdict(config.exploration))

    if replace(cfg, exploration=previous.exploration, action=previous.action, task=previous.task, reward=replace(
        previous.reward, jaw_tracking_weight=cfg.reward.jaw_tracking_weight, tcp_kernel=cfg.reward.tcp_kernel,
    )) != previous:
        raise ValueError("Resume requires compatible learning and existing reward settings")
    is_interaction = version in VERSIONED_POLICY
    stable_changed = (stability_settings(cfg)["reward"] != stability_settings(previous)["reward"]
                      or (is_interaction and cfg.task.grasp_wait_seconds != previous.task.grasp_wait_seconds))
    interaction_cfg = replace(cfg, task=replace(cfg.task, grasp_wait_seconds=previous.task.grasp_wait_seconds)) if is_interaction else cfg
    changed = interaction_settings(interaction_cfg) != interaction_settings(previous)
    if stable_changed:
        if (not allow_stability or version != INTERACTION_REWARD_VERSION or changed
                or migratable(cfg) != migratable(previous) or cfg.task.grasp_wait_seconds <= 0.):
            raise ValueError("Stability migration requires --allow-stability-migration from interaction v3 with only stability fields changed")
        migration = dict(before=dict(reward_version=version, **stability_settings(previous)),
                         after=dict(reward_version=STABILITY_REWARD_VERSION, **stability_settings(cfg)))
        return cfg, STABILITY_REWARD_VERSION, std_source, migration
    if changed and (not allow_interaction or version != REWARD_VERSION):
        raise ValueError("Interaction migration requires a wheel-position v2 checkpoint and --allow-interaction-migration")
    if migratable(cfg) != migratable(previous) and not allow_migration:
        raise ValueError("Wheel reward or exploration changed. Use --allow-reward-exploration-migration to resume")
    if changed:
        migration = dict(before=dict(reward_version=version, policy_contract=policy_contract(previous), **interaction_settings(previous)),
                         after=dict(reward_version=INTERACTION_REWARD_VERSION, policy_contract=policy_contract(cfg), **interaction_settings(cfg)),
                         reset_jaw_output=previous.action.jaw_mode == "direct" and cfg.action.jaw_mode == "reference_residual")
        if migratable(cfg) != migratable(previous):
            migration["before"].update(migratable(previous))
            migration["after"].update(migratable(cfg))
        return cfg, INTERACTION_REWARD_VERSION, std_source, migration
    if allow_migration and (migratable(cfg) != migratable(previous) or version == LEGACY_REWARD_VERSION):
        after_version = REWARD_VERSION if version == LEGACY_REWARD_VERSION else version
        migration = dict(before=dict(reward_version=version, **migratable(previous)),
                         after=dict(reward_version=after_version, **migratable(cfg)))
        return cfg, after_version, std_source, migration
    return cfg, version, std_source, None


@torch.no_grad()
def verify_mastery(reference, actor, cfg, drives, scene, output, cpu):
    """Three deterministic birth starts on the training physics protocol."""
    ref = Reference.load(reference)
    fixed = cfg.action.mode == FIXED_PRIOR_RESIDUAL
    bank = MotionBank([ref], *observation_coordinates(drives), "cpu", assist_hold=fixed,
                      action=cfg.action, task=cfg.task,
                      prior_source=cfg.dynamics_prior.source if fixed else "none",
                      prior_cache_dir=cfg.dynamics_prior.cache_dir if fixed else None)
    bank.set_action_bounds(drives)
    with TemporaryDirectory(prefix="mastery.", dir=output) as directory:
        lane = BallCollectionLane(bank, scene, Path(directory) / "scene.xml", 3, [cpu],
                                  *motor_coordinates(drives), torch.Generator().manual_seed(0), evaluation=True)
        install_limits(lane, drives)
        try:
            if fixed:
                bank.attach_fixed_tables(lane.model, drives)
            lane.reset(lane.rows, reference=torch.zeros_like(lane.rows), frame=torch.zeros_like(lane.rows), jitter=False)
            alive = torch.ones(3, dtype=torch.bool)
            wins = torch.zeros_like(alive)
            budget = len(ref.frames) + (bank.grasp_wait_steps + bank.basket_wait_steps + 100) * len(ref.order)
            for _ in range(budget):
                state = lane.state()
                logits = actor(*bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate))
                action = bank.execute(logits, lane.reference, lane.frame, gate=lane.gate, state=state)
                _, _, done, _, events, _ = lane.step(action)
                wins |= alive & events[-1]
                alive &= ~done
                if not alive.any():
                    break
            return wins.tolist()
        finally:
            lane.close()


def train(args):
    from concurrent.futures.process import BrokenProcessPool

    from tools.ball_collection.batch_generate import atomic_json
    from tools.ball_collection.dynamic_bank import (
        DEFAULT_CONFIG,
        MULTIBALL_CONFIG,
        WorkerPool,
        count_probabilities,
        read_config,
    )

    device = torch.device(args.device)
    torch.set_num_threads(args.torch_threads)
    saved = checkpoint(args.resume, training=True) if args.resume else None
    warm_start = checkpoint(args.init_learner_from, training=True) if getattr(args, "init_learner_from", None) else None
    metadata = saved["metadata"] if saved else None
    old_bank = checkpoint(args.bank_from_checkpoint, metadata_only=True) if args.bank_from_checkpoint else None
    raw = yaml.safe_load(args.learning_config.read_text()) if args.learning_config else None
    cfg, reward_version, std_source, migration = resolve_training_config(
        raw, metadata, args.std, args.allow_reward_exploration_migration, args.allow_interaction_migration,
        args.allow_stability_migration)
    if cfg.action.mode == FIXED_PRIOR_RESIDUAL:
        raise ValueError("Use the dynamic_ppo entry point for fixed-prior PPO")
    if saved and ((saved["schema"] == DUAL_SCHEMA) != (cfg.action.mode == "dual_head_total_ff_v1")):
        raise ValueError("Checkpoint actor schema and configured action contract differ; start a fresh run")
    cfg.validate(args.envs, args.steps, device)
    mixed_critic = cfg.critic.training_mode == "mixed_gae"
    if warm_start is not None:
        origin = warm_start["metadata"]
        original_config = policy_config(origin)
        if (saved or getattr(args, "init_supervised", None) or not mixed_critic
                or warm_start["schema"] != DUAL_SCHEMA or warm_start["learning_totals"]["actor_optimizer_steps"]
                or warm_start.get("timed_stages", {}).get("critic_warmed") is not True
                or policy_contract(cfg) != policy_contract(original_config) or cfg.reward != original_config.reward
                or cfg.world_model.hidden_dims != original_config.world_model.hidden_dims):
            raise ValueError("Learner initialization requires a compatible pre-RL dual-head warmup checkpoint")
    if cfg.action.mode != "dual_head_total_ff_v1" and getattr(args, "wm_validation_trajectory", None):
        raise ValueError("Recorded contact validation requires dual-head mode")
    if cfg.action.mode == "dual_head_total_ff_v1" and args.online_workers:
        raise ValueError("Dual-head prior caches require the frozen reference set; use --online-workers 0")
    warmup_minutes = getattr(args, "wm_only_minutes", None)
    staged = warmup_minutes is not None
    if staged and (args.minutes is None or not np.isfinite(warmup_minutes) or warmup_minutes <= 0
                   or cfg.dynamics_prior.source != "learned" or cfg.actor.freeze_backbone
                   or not (cfg.actor.update_action and cfg.actor.update_torque)):
        raise ValueError("Timed warmup requires learned torque, both heads and backbone trainable, and --minutes for RL")
    stage = (saved or {}).get("timed_stages")
    if saved and (bool(stage) != staged or (stage and (stage["warmup_budget_s"] != 60. * warmup_minutes
                                                     or stage["rl_budget_s"] != 60. * args.minutes))):
        raise ValueError("Resume timed training with its original warmup and RL budgets")
    if staged and stage is None:
        stage = dict(warmup_budget_s=60. * warmup_minutes, rl_budget_s=60. * args.minutes,
                     warmup_s=0., rl_s=0., critic_warmed=False)
    board_start = None
    learn = cfg.learning
    dynamic = cfg.motion_bank.dynamic_replacement
    residual = cfg.action.mode in ("full_reference_residual", "dual_head_total_ff_v1")
    previous_assist = bool(metadata and metadata.get("assist_hold", False))
    if args.assist_hold is None:
        args.assist_hold = previous_assist
    if cfg.action.mode == "dual_head_total_ff_v1" and args.assist_hold:
        raise ValueError("The first dual-head phase requires physical, unassisted ball retention")
    if dynamic and metadata and metadata.get("dynamic_bank", {}).get("capacity") != args.bank_capacity:
        raise ValueError("Dynamic Motion Bank resume requires its original capacity")
    scene = (args.scene or Path((metadata or old_bank)["source_scene"])).resolve()
    paths = [Path(path) for path in (metadata or old_bank or {}).get("references", [])]
    paths.extend(path for source in args.bank for path in from_index(source))
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if not paths:
        raise ValueError("At least one audited reference is required")
    dual = cfg.action.mode == "dual_head_total_ff_v1"
    if dual:
        ids = [json.loads((path / "record.json").read_text())["id"] for path in paths]
        if len(ids) != len(set(ids)):
            raise ValueError("Reference list contains duplicate IDs. Supply each ID once.")
        if len(ids) > args.bank_capacity:
            raise ValueError(f"Initial reference list exceeds --bank-capacity {args.bank_capacity}")
    refs = [Reference.load(path) for path in paths]
    if saved and dual:
        current_ids = [ref.record["id"] for ref in refs]
        if current_ids != metadata["reference_ids"]:
            raise ValueError("Dual-head resume requires the checkpoint's exact annotated reference set")
    explicit_definition = getattr(args, "action_definition", None)
    if explicit_definition is not None and (saved or not dual or args.birth_reference is not None):
        raise ValueError("--action-definition requires a fresh dual run without --birth-reference")
    if saved:
        action_meta = metadata["action_definition"]
    elif warm_start is not None:
        if [ref.record["id"] for ref in refs] != origin["reference_ids"]:
            raise ValueError("Learner initialization requires the same annotated reference set")
        action_meta = origin["action_definition"]
    elif explicit_definition is not None:
        action_meta = residual_action_definition(read_action_definition(explicit_definition))
    elif residual and old_bank and args.birth_reference is None:
        action_meta = residual_action_definition(old_bank["action_definition"])
    else:
        action_meta = action_definition(refs, scene, Reference.load(args.birth_reference) if args.birth_reference else None)
        if residual:
            action_meta = residual_action_definition(action_meta)
    for ref in refs:
        if reason := incompatibility(ref, action_meta):
            raise ValueError(f"{ref.path}: {reason}")
    if saved and [ref.record["id"] for ref in refs[:len(metadata["reference_ids"])]] != metadata["reference_ids"]:
        raise ValueError("Checkpoint reference IDs have changed")
    if dynamic and saved:
        if args.bank:
            raise ValueError("Dynamic Motion Bank resume uses exactly its checkpoint's active references")
        if metadata["dynamic_bank"]["active_handles"] != {ref.record["id"]: i for i, ref in enumerate(refs)}:
            raise ValueError("Checkpoint dynamic Motion Bank handle mapping has changed")
    journal = args.resume.parent / "online" if saved else None
    if (not dynamic and cfg.action.mode != "dual_head_total_ff_v1" and journal is not None
            and journal.is_dir()):
        known = {ref.path.resolve() for ref in refs}
        for record in sorted(journal.glob("*/record.json")):
            if len(refs) >= args.bank_capacity:
                break
            if record.parent.resolve() not in known:
                ref = Reference.load(record.parent)
                if incompatibility(ref, action_meta) is None:
                    refs.append(ref)
    center, scale = motor_coordinates(action_meta)
    obs_center, obs_scale = observation_coordinates(action_meta)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "actions.json").write_text(json.dumps(action_report(refs, action_meta), indent=2) + "\n")
    if dual:
        (args.output / "action_definition.json").write_text(json.dumps(action_meta, indent=2) + "\n")
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    online_seed = max(args.online_seed, (old_bank or {}).get("next_seed", 0))
    if old_bank:
        online_seed = max(online_seed, max(ref.record["seed"] for ref in refs) + 1)
    if dynamic and journal is not None and (journal / "seed_cursor.json").is_file():
        online_seed = max(online_seed, json.loads((journal / "seed_cursor.json").read_text()))
    base_count = metadata["initial_bank"] if saved else len(refs)
    if saved:
        online_seed = max(online_seed, metadata["next_seed"])
    if args.config is None:
        previous_config = metadata.get("configuration", {}).get("config") if saved else None
        args.config = (Path(previous_config) if previous_config else
                       MULTIBALL_CONFIG if any(len(ref.order) > 1 for ref in refs) else DEFAULT_CONFIG)
    probabilities = count_probabilities(read_config(args.config)).tolist()
    policy_options = dict(assist_hold=args.assist_hold, action=cfg.action, task=cfg.task,
                          prior_source=cfg.dynamics_prior.source, prior_cache_dir=cfg.dynamics_prior.cache_dir,
                          prior_torque_bound_factor=cfg.dynamics_prior.torque_bound_factor)
    cpu_bank = MotionBank(refs, obs_center, obs_scale, "cpu", probabilities, **policy_options)
    bank = cpu_bank
    if not args.allow_missing_counts and any(weight > 0 and not len(group)
                                             for weight, group in zip(probabilities, cpu_bank.classes, strict=True)):
        raise ValueError("An enabled ball-count stratum has no audited references")
    if len(cpu_bank.records) > args.bank_capacity:
        raise ValueError("Initial bank exceeds --bank-capacity")
    cpu_bank.set_action_bounds(action_meta)
    curriculum = DynamicCurriculum(cpu_bank, args.bank_capacity, (metadata or {}).get("dynamic_bank")) if dynamic else None
    actor = (DualHeadTeacher() if dual else CommandTeacher()).to(device)
    supervision = None
    if getattr(args, "init_supervised", None):
        if saved or not dual:
            raise ValueError("--init-supervised requires a fresh dual-head run")
        from supermimic.sugarv2.dynamic_supervision import load_supervised

        supervision = load_supervised(args.init_supervised, actor, action_meta, policy_contract(cfg))
    if warm_start is not None:
        actor.load_state_dict(warm_start["teacher"])
        supervision = origin["supervision"]
    calibration = ((metadata or {}).get("torque_calibration") if saved
                   else origin.get("torque_calibration") if warm_start is not None
                   else (supervision or {}).get("torque_calibration"))
    residual_torque = cfg.dynamics_prior.torque_parameterization != ZERO_CENTERED_TORQUE
    if dual and cfg.dynamics_prior.source == "learned" and residual_torque != (calibration is not None):
        raise ValueError("Learned torque weights and configured torque parameterization disagree")
    if dual and not saved and supervision is None and (cfg.dynamics_prior.source == "learned" or cfg.actor.freeze_backbone):
        raise ValueError("A learned torque source or frozen backbone requires --init-supervised")
    if dual:
        configure_trainable_heads(actor, action=cfg.actor.update_action, torque=cfg.actor.update_torque,
                                  backbone=not cfg.actor.freeze_backbone)
    if residual and saved is None and not dual:
        torch.nn.init.zeros_(actor.actor.net[-1].weight)
        torch.nn.init.zeros_(actor.actor.net[-1].bias)
    model = make_model(cfg, device)
    critic = (DualHeadCritic(task_conditioned=mixed_critic) if dual else MLP(CONTEXT_SIZE + GOAL_SIZE, (256, 192, 128), 1)).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor.learning_rate, betas=(.9, cfg.actor.beta2))
    model_opt = torch.optim.Adam(model.parameters(), lr=cfg.world_model.learning_rate)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic.learning_rate)
    if warm_start is not None and cfg.world_model.structured_kinematics == original_config.world_model.structured_kinematics:
        model.load_state_dict(warm_start["model"])
        model_opt.load_state_dict(warm_start["model_opt"])
    prior_actor = None
    if cfg.prior_regularization.action_weight or cfg.prior_regularization.torque_weight:
        if warm_start is not None or getattr(args, "init_supervised", None):
            prior_actor = deepcopy(actor).eval().requires_grad_(False)
        elif saved and "prior_actor" in saved:
            prior_actor = deepcopy(actor).eval().requires_grad_(False)
            prior_actor.load_state_dict(saved["prior_actor"])
        else:
            raise ValueError("Prior regularization requires a frozen supervised Actor")
    networks = dict(teacher=actor, model=model, critic=critic, actor_opt=actor_opt, model_opt=model_opt, critic_opt=critic_opt)
    iteration = prior_steps = prior_attempts = 0
    if saved:
        for key, obj in networks.items():
            obj.load_state_dict(saved[key])
        if migration and migration.get("reset_jaw_output"):
            initialize_jaw_residual(actor, actor_opt)
        iteration = saved["iteration"]
        prior_steps = saved.get("steps", 0)
        prior_attempts = metadata.get("online_attempted", 0)
        logged = args.resume.parent / "online" / "attempts.jsonl"
        if logged.is_file():
            seeds = [json.loads(line)["seed"] for line in logged.read_text().splitlines()]
            if seeds:
                online_seed = max(online_seed, max(seeds) + 1)
        torch.set_rng_state(saved["torch_rng"])
        rng.set_state(saved["reset_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    actors = (deepcopy(actor).cpu().eval(),
              deepcopy(critic).cpu().eval() if dual or cfg.critic.training_mode == "real_gae" else None)
    stability = reward_version == STABILITY_REWARD_VERSION
    pool = None
    wm = cfg.world_model
    predictions = wm.horizon * wm.effective_batch_size
    replay_device = device if learn.replay_device == "learner" else torch.device("cpu")
    replay = Replay(learn.replay_frames, learn.validation_envs, replay_device,
                    assist_hold=args.assist_hold, dual_exec=dual, sample_device=device)
    schedule = ReplaySchedule(wm.num_batches * predictions, learn.replay_ratio, saved["replay_credit"] if saved else 0.)
    totals = dict.fromkeys((*LEARNING_COUNTS, *LEARNING_TIMES), 0)
    cycles = saved["learning_cycles"] if saved else 0
    if saved:
        totals.update(saved["learning_totals"])
    validation = saved.get("validation", {}) if saved and args.assist_hold == previous_assist else {}
    actor_ready = saved.get("actor_ready", False) if saved and not dual else False
    fresh_cycles = 0
    critic_warmed = bool(stage and stage["critic_warmed"])
    actor_paused = None
    without_bilateral_contact = saturated_blocks = 0
    if dual:
        validation = {}
        schedule.credit = 0.
    rejected_actions = 0
    timings, reset_times, waits_ended = [], [], []
    counts = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
    tracking_totals = torch.zeros(len(TRACKING_FIELDS) + 4, dtype=torch.float64)
    sampled, new_samples, reset_count = {}, 0, 0
    new_by_count = torch.zeros(MAX_BALLS, dtype=torch.long)
    reset_by_count = torch.zeros_like(new_by_count)
    attempts, accepted, added = 0, 0, 0
    generator_cpu = 0.
    generator_rss = {}
    generator_live_rss = {}
    minimum_available_mib = float("inf")
    online_ids = []
    initial = len(cpu_bank.records)
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    old_signals = {name: signal.signal(name, request_stop) for name in (signal.SIGINT, signal.SIGTERM)}
    milestones = [minute for minute in (30, 60, 120, 180, 240)
                  if not staged and residual and args.minutes is not None and minute <= args.minutes]
    milestone_candidate = args.output / ".milestone_candidate.pt"
    milestone_marks = {}
    candidate_time = None

    def stage_seconds():
        if not staged:
            return None
        elapsed = 0. if board_start is None else perf_counter() - board_start
        return {**stage, "critic_warmed": critic_warmed, "rl_s" if critic_warmed else "warmup_s":
                stage["rl_s" if critic_warmed else "warmup_s"] + elapsed}

    def save(iterations):
        metadata = dict(action_definition=action_meta, learning_config=asdict(cfg), reward_version=reward_version,
                        policy_contract=policy_contract(cfg),
                        exploration_std_source=std_source, reward_exploration_migration=migration,
                        assist_hold=args.assist_hold,
                        wm_state_normalization=WM_STRUCTURED_REPRESENTATION if wm.structured_kinematics else WM_REPRESENTATION,
                        wm_action_normalization=WM_ACTION_NORMALIZATION, references=[str(path) for path in cpu_bank.paths],
                        reference_ids=list(cpu_bank.ids), initial_bank=base_count, next_seed=online_seed,
                        source_scene=str(scene.resolve()), online_attempted=prior_attempts + attempts,
                        configuration=json.loads(json.dumps({key: value for key, value in vars(args).items()
                                                              if key != "bank"}, default=str)),
                        probabilities=probabilities)
        if dual:
            metadata["prior_identity"] = cpu_bank.prior_identity
            metadata["torque_calibration"] = calibration
            metadata["supervision"] = supervision if not saved else saved["metadata"].get("supervision")
        if dynamic:
            active = [key for key in cpu_bank.ids if key not in cpu_bank.retiring]
            metadata["references"] = [str(cpu_bank.paths[cpu_bank.ids[key]]) for key in active]
            metadata["reference_ids"] = active
            metadata["dynamic_bank"] = curriculum.snapshot(cpu_bank)
        latest = args.output / "teacher.pt"
        save_checkpoint(latest, schema=DUAL_SCHEMA if dual else SCHEMA, metadata=metadata,
                        iteration=iteration + iterations, steps=prior_steps + iterations * args.steps * args.envs,
                        timed_stages=stage_seconds(),
                        replay_credit=schedule.credit, learning_cycles=cycles, learning_totals=totals, validation=validation, actor_ready=actor_ready,
                        torch_rng=torch.get_rng_state(), reset_rng=rng.get_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        **({"prior_actor": prior_actor.state_dict()} if prior_actor is not None else {}),
                        **{key: obj.state_dict() for key, obj in networks.items()})
        if iterations and iterations % args.checkpoint_every == 0:
            archive = args.output / f"teacher_{iteration + iterations:06d}.pt"
            if not archive.exists():
                os.link(latest, archive)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    contract = dict(observation=OBS_SIZE, goal=4, command=3, offsets=FUTURE, reference_frames=len(FUTURE),
                    frame_features=GOAL_FRAME_SIZE, horizon_seconds=DT * max(FUTURE), encoder_input=GOAL_SIZE,
                    latent=LATENT_SIZE, action=ACTIONS, model_state=DYNAMIC_SIZE)
    if dual:
        contract.update(prior_features=46, torque=18, exec=41, motor=23, critic_input=critic.input_size,
                        checkpoint_schema=DUAL_SCHEMA, prior_source=cfg.dynamics_prior.source)
    lane = None
    try:
        lane = BallCollectionLane(cpu_bank, scene, args.output / "scene.xml", args.envs, args.cpu_ids, center, scale, rng,
                                  wheel_contacts=stability)
        if wm.structured_kinematics:
            model.kinematics = TcpKinematics(lane, device)
        held_out = None
        if dual:
            cpu_bank.attach_prior_sidecars(lane.model, action_meta, torque_calibration=calibration)
            if saved and metadata.get("prior_identity") != cpu_bank.prior_identity:
                raise ValueError("Dual-head checkpoint and verified reference/cache manifest differ")
            if supervision and supervision["control"] != cpu_bank.prior_identity["control"]:
                raise ValueError("Supervised Actor control signature differs from training")
        if device.type != "cpu":
            bank = MotionBank(refs, obs_center, obs_scale, device, probabilities, **policy_options)
            bank.set_action_bounds(action_meta)
            if dual:
                bank.attach_prior_sidecars(lane.model, action_meta, source_bank=cpu_bank, torque_calibration=calibration)
        del refs
        if dual and getattr(args, "wm_validation_trajectory", None):
            fitted = supervision if supervision is not None else (metadata or {}).get("supervision")
            fitted = fitted or {}
            seen_layouts = (*fitted.get("training_layouts", ()), *fitted.get("validation_layouts", ()))
            held_out = held_out_windows(args.wm_validation_trajectory, bank, supervised_layouts=seen_layouts,
                                        horizon=32 if mixed_critic else 8)
        if stability:
            bank.tread = cpu_bank.tread.to(device)
        install_limits(lane, action_meta)
        fixed_replays = []
        if learn.fixed_model_fraction:
            fixed_actor = deepcopy(prior_actor if prior_actor is not None else actor).cpu().eval()
            fixed_replays = collect_fixed_replays(cpu_bank, scene, args, cfg, fixed_actor, action_meta, center, scale, device)
            del fixed_actor
        pulses = GroupedMotorPulse(cpu_bank, args.envs, args.seed + 300) if fixed_replays and staged else None
        diagnostics = lane.verify_reset()
        handoff = lane.verify_handoff()
        print(json.dumps(dict(contract=contract, reset_check=diagnostics, handoff_check=handoff, assist_hold=args.assist_hold)), flush=True)
        lane.reset(lane.rows)
        exploration = ExplorationNoise(cfg.exploration, cpu_bank)
        torque_exploration = ExplorationNoise(replace(cfg.exploration, std=cfg.exploration.torque_std, action_std=()))
        if staged:
            actor.requires_grad_(critic_warmed)
        print(json.dumps(dict(exploration=asdict(cfg.exploration), exploration_std_source=std_source,
                              reward=asdict(cfg.reward), reward_exploration_migration=migration,
                              resumed_iteration=iteration, resumed_steps=prior_steps, resumed_cycles=cycles,
                              replay_credit=schedule.credit, bank=initial)), flush=True)
        counts[:, EPISODE_FIELDS.index("targets")] = (cpu_bank.ball_count[lane.reference] - 1).bincount(minlength=MAX_BALLS)
        if dynamic:
            curriculum.sample(cpu_bank, lane.reference, iteration)
        if residual and saved is None:
            save(0)
            if dual:
                os.link(args.output / "teacher.pt", args.output / "initial.pt")
        if args.online_workers and (dynamic or len(cpu_bank.records) < args.bank_capacity):
            pool = WorkerPool(args.output / "online", args.config, args.online_workers, online_seed,
                              attempts=args.online_attempts or None, cpu_ids=args.worker_cpus, budget=args.attempt_timeout,
                              managed=dynamic)
            atomic_json(pool.directory / "index.json", online_ids)
        start = perf_counter()
        if staged:
            if held_out is not None and not saved:
                from supermimic.sugarv2.dynamic_wm_probe import paired_action_response

                sample, identities, interventions = held_out
                initial_wm = validate_model(bank, model, sample, (1, 4, 8, 16, 32) if mixed_critic else (1, 4, 8),
                                            contacts=True, kinematics=model.kinematics)
                initial_wm["held_out_layouts"] = len(identities)
                initial_wm["paired_response"] = paired_action_response(lane, bank, model, interventions, grouped=mixed_critic)
                atomic_json(args.output / "wm_initial.json", initial_wm)
            board_start = start = perf_counter()
        last_rl_seconds = stage["rl_s"] if staged else 0.
        start_cpu = process_time()
        budget_s = args.minutes * 60. if not staged and args.minutes is not None else None
        last_report_s = -10.
        elapsed_before = longest_block = 0.
        while not stopping:
            index = len(timings)
            if args.iterations is not None and index >= args.iterations:
                break
            tick = perf_counter()
            if budget_s is not None and tick - start >= budget_s:
                break
            if staged and critic_warmed and stage_seconds()["rl_s"] >= stage["rl_budget_s"]:
                break
            if dynamic:
                if pool is not None and pool.active and index % 25 == 0 and (key := curriculum.candidate()):
                    actors[0].load_state_dict(actor.state_dict())
                    wins = verify_mastery(cpu_bank.paths[cpu_bank.ids[key]], actors[0], cfg, action_meta, scene,
                                          args.output, args.cpu_ids[0])
                    curriculum.verified(key, all(wins))
                    with (args.output / "mastery.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(reference=key, iteration=iteration + index, successes=wins)) + "\n")
                if pool is not None and pool.active:
                    curriculum.retire(cpu_bank, bank)
                curriculum.reclaim(cpu_bank, bank, lane, replay)
            if pool is not None and pool.active:
                try:
                    incoming = []
                    for row in pool.poll():
                        attempts += 1
                        accepted += row["accepted"]
                        generator_cpu += row["cpu_s"]
                        generator_rss[row["worker_pid"]] = row["worker_peak_rss_kib"] / 1024
                        generator_live_rss[row["worker_pid"]] = row.get("worker_rss_kib", 0) / 1024
                        if row["accepted"]:
                            if not dynamic:
                                online_ids.append(row["id"])
                            if len(cpu_bank.records) + len(incoming) < args.bank_capacity:
                                ref = Reference.load(pool.directory / row["id"])
                                reason = incompatibility(ref, action_meta) or cpu_bank.basket_incompatibility(ref)
                                if cpu_bank.geometry(ref.record) != cpu_bank.signature:
                                    reason = "shared scene geometry"
                                if dynamic and (row["id"] in curriculum.stats or any(
                                    ref.record.get("layout_hash") == entry.layout_hash
                                    for entry in curriculum.stats.values() if entry.layout_hash is not None
                                )):
                                    reason = "duplicate reference ID or layout"
                                if reason:
                                    rejected_actions += 1
                                    with (args.output / "action_rejections.jsonl").open("a") as stream:
                                        stream.write(json.dumps(dict(reference=row["id"], reason=reason)) + "\n")
                                    if dynamic:
                                        rmtree(ref.path)
                                else:
                                    incoming.append(ref)
                                    if dynamic:
                                        online_ids.append(row["id"])
                            elif dynamic:
                                rmtree(pool.directory / row["id"])
                    if incoming:
                        added += cpu_bank.add(incoming)
                        if bank is not cpu_bank:
                            bank.add(incoming)
                        if dynamic:
                            curriculum.admit([ref.record for ref in incoming], iteration + index + 1)
                            curriculum.disk_bytes.update({ref.record["id"]: curriculum.reference_bytes(ref.path)
                                                          for ref in incoming})
                    if online_ids:
                        atomic_json(pool.directory / "index.json", online_ids)
                    if dynamic:
                        pool.fill(args.bank_capacity - len(cpu_bank.records), count=curriculum.generation_count(cpu_bank))
                    elif len(cpu_bank.records) >= args.bank_capacity:
                        pool.stop_submitting()
                    online_seed = pool.next_seed
                except (BrokenProcessPool, OSError, ValueError) as exc:
                    print(f"Online generation unavailable: {exc}", flush=True)
                    pool.stop_submitting()
            update_bank_s = perf_counter() - tick
            for dest, source in zip(actors, (actor, critic), strict=True):
                if dest is not None:
                    dest.load_state_dict(source.state_dict())
            block, bootstrap, metrics, tracking, row, resets, samples, wait_lengths = collect(
                lane, *actors, args.steps, exploration, cfg.reward, curriculum, torque_exploration,
                pulses=pulses if not critic_warmed else None)
            waits_ended.extend(wait_lengths)
            counts += metrics
            tracking_totals += tracking
            was_paused = actor_paused is not None
            if dual and not mixed_critic and not staged and not was_paused and totals["actor_optimizer_steps"]:
                if "bilateral_contact_episodes" in row:
                    without_bilateral_contact = (0 if row["bilateral_contact_episodes"]
                                                 else without_bilateral_contact + 1)
                saturation = max(row[f"{group}_logit_saturation_rate"] for group in ("leg", "wheel", "arm", "jaw"))
                saturation = max(saturation, row["torque_logit_saturation_rate"])
                saturated_blocks = saturated_blocks + 1 if saturation > .20 else 0
                if without_bilateral_contact >= 8:
                    actor_paused = "eight_blocks_without_new_bilateral_contact"
                elif saturated_blocks >= 3:
                    actor_paused = "three_blocks_with_persistent_head_saturation"
            reset_times.extend(resets)
            if samples:
                ids = torch.cat(samples)
                reset_count += len(ids)
                reset_by_count += (cpu_bank.ball_count[ids] - 1).bincount(minlength=MAX_BALLS)
                if dynamic:
                    curriculum.sample(cpu_bank, ids, iteration + index + 1)
                    status = ids.new_tensor([curriculum.stats[key].admission_iteration > 0 for key in cpu_bank.ids])
                    new_ids = ids[status[ids].bool()]
                else:
                    new_ids = ids[ids >= initial]
                new_by_count += (cpu_bank.ball_count[new_ids] - 1).bincount(minlength=MAX_BALLS)
                new_samples += len(new_ids)
                sampled.update((cpu_bank.records[i]["id"], int(cpu_bank.ball_count[i])) for i in new_ids.unique().tolist())
            current = dict.fromkeys((*LEARNING_COUNTS, *LEARNING_TIMES), 0)
            current["physical_collection_time"] = row["collect_s"]
            replay.append(block)
            schedule.add(args.envs * args.steps)
            stats, observations = {}, {}
            learning_rounds = 0
            while schedule.credit >= 1. - 1e-12 and replay.length >= wm.horizon and not stopping:
                for _ in range(wm.num_batches):
                    tick = perf_counter()
                    sample = wm_sample(replay, fixed_replays, cfg)
                    sample = checked_replay_window(bank, sample)
                    wm_metrics = model_update(bank, model, model_opt, sample, wm.micro_batch_size)
                    current["world_model_learning_time"] += perf_counter() - tick
                    current["world_model_sampled_windows"] += wm.effective_batch_size
                    current["world_model_predicted_transitions"] += predictions if wm_metrics["world_model_valid_transitions"] else 0
                    for key, value in wm_metrics.items():
                        if key in current:
                            current[key] += value
                        else:
                            stats[key] = stats.get(key, 0.) + value
                            observations[key] = observations.get(key, 0) + 1
                cycles += 1
                fresh_cycles += 1
                learning_rounds += 1
                schedule.consume()
                tilt_rmse = validation.get("8", {}).get("tilt_rmse")
                validated = (learn.warmup_max_tilt_rmse is None or
                             (tilt_rmse is not None and tilt_rmse <= learn.warmup_max_tilt_rmse))
                if staged:
                    actor_ready = critic_warmed
                elif mixed_critic:
                    if not critic_warmed and fresh_cycles > learn.warmup_cycles and validated:
                        metrics = prefit_critic(bank, actor, critic, model, critic_opt, replay, block, bootstrap, cfg)
                        current["critic_optimizer_steps"] += metrics["critic_optimizer_steps"]
                        atomic_json(args.output / "critic_prefit.json", metrics)
                        critic_warmed = True
                        continue
                    actor_ready = critic_warmed
                elif dual:
                    contact_ready = held_out is not None and dual_contact_validation_passed(validation)
                    if fresh_cycles > learn.warmup_cycles and validated and contact_ready and not critic_warmed:
                        needed = (*Replay.CONDITION, "done", "value", "reward")
                        real = {key: block[key].to(device) for key in needed}
                        metrics = fit_critic(critic, critic_opt, real_critic_data(bank, real, bootstrap.to(device), cfg),
                                             cfg.critic)
                        current["critic_optimizer_steps"] += metrics["critic_optimizer_steps"]
                        with torch.no_grad():
                            _, data = imagine_rollout(bank, actor, critic, model,
                                                      replay.starts(cfg.actor.micro_batch_size), cfg)
                        metrics = fit_critic(critic, critic_opt, imagined_critic_data(critic, data, cfg), cfg.critic)
                        current["critic_optimizer_steps"] += metrics["critic_optimizer_steps"]
                        critic_warmed = True
                        with (args.output / "actor_ready.json").open("w") as stream:
                            json.dump(dict(fresh_cycles=fresh_cycles, validation=validation,
                                           critic_optimizer_steps=current["critic_optimizer_steps"]), stream, indent=2)
                        # The first actor update starts on the next learning cycle.
                        continue
                    actor_ready = critic_warmed and contact_ready and validated and actor_paused is None
                else:
                    actor_ready |= cycles > learn.warmup_cycles and validated
                if actor_ready and not stopping:
                    tick = perf_counter()
                    interval = cfg.critic.gradient_diagnostic_every
                    prior_starts = (fixed_replays[0].starts(cfg.actor.effective_batch_size, nominal_rows=True)
                                    if prior_actor is not None else None)
                    actor_metrics, critic_data = actor_update(bank, actor, critic, model, actor_opt,
                                                              replay.starts(cfg.actor.effective_batch_size), cfg,
                                                              prior_actor=prior_actor, prior_starts=prior_starts,
                                                              diagnose_gradients=bool(interval and (
                                                                  totals["actor_optimizer_steps"]
                                                                  + current["actor_optimizer_steps"]) % interval == 0))
                    current["actor_learning_time"] += perf_counter() - tick
                    tick = perf_counter()
                    real_data = None
                    if critic_data is None or mixed_critic:
                        needed = (*Replay.CONDITION, "done", "value", "reward")
                        real_data = real_critic_data(bank, {key: block[key].to(device) for key in needed},
                                                     bootstrap.to(device), cfg, critic=critic,
                                                     sample_size=cfg.actor.effective_batch_size if mixed_critic else None)
                    critic_metrics = (fit_critic(critic, critic_opt, critic_data, cfg.critic, real=real_data)
                                      if critic_data is not None else fit_critic(critic, critic_opt, real_data, cfg.critic))
                    current["critic_learning_time"] += perf_counter() - tick
                    for key, value in (actor_metrics | critic_metrics).items():
                        if key in current:
                            current[key] += value
                        elif key == "critic_value_min":
                            stats[key] = min(stats.get(key, value), value)
                            observations[key] = 1
                        elif key == "critic_value_max":
                            stats[key] = max(stats.get(key, value), value)
                            observations[key] = 1
                        else:
                            stats[key] = stats.get(key, 0.) + value
                            observations[key] = observations.get(key, 0) + 1
                if budget_s is not None and perf_counter() - start >= budget_s:
                    break
                if staged and critic_warmed and stage_seconds()["rl_s"] >= stage["rl_budget_s"]:
                    break
            for key, value in current.items():
                totals[key] += value
            row.update(current, **{key: value / observations[key] for key, value in stats.items()})
            row["model_s"] = current["world_model_learning_time"]
            end_warmup = (staged and not critic_warmed and stage_seconds()["warmup_s"] >= stage["warmup_budget_s"]
                          and totals["world_model_optimizer_steps"] > 0 and not stopping)
            validate_now = end_warmup or not validation or (index + 1) % learn.validation_every == 0
            if validate_now and (held_out is not None or (learn.validation_envs and replay.length >= 32)):
                if held_out is not None:
                    from supermimic.sugarv2.dynamic_wm_probe import paired_action_response

                    sample, identities, interventions = held_out
                    validation = validate_model(bank, model, sample, (1, 4, 8, 16, 32) if mixed_critic else (1, 4, 8),
                                                contacts=True, kinematics=model.kinematics)
                    validation["held_out_layouts"] = len(identities)
                    validation["paired_response"] = paired_action_response(lane, bank, model, interventions, grouped=mixed_critic)
                else:
                    # The validation RNG must leave subsequent training batches unchanged.
                    with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device]):
                        sample = replay.windows(learn.validation_windows, 32, validation=True)
                    sample = checked_replay_window(bank, sample)
                    horizons = (1, 4, 8, 16, 32) if dual else (1, 5, 8, 16, 32)
                    validation = validate_model(bank, model, sample, horizons, contacts=dual)
                with (args.output / "wm_validation.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(iteration=iteration + index + 1, horizons=validation)) + "\n")
            memory = Path("/proc/meminfo").read_text()
            available = next(int(line.split()[1]) / 1024 for line in memory.splitlines() if line.startswith("MemAvailable:"))
            minimum_available_mib = min(minimum_available_mib, available)
            saturated = block["action"].abs() > .98
            row.update(
                leg_action_saturation=float(saturated[..., cpu_bank.positions[:12]].float().mean()),
                wheel_action_saturation=float(saturated[..., cpu_bank.wheels].float().mean()),
                arm_action_saturation=float(saturated[..., cpu_bank.positions[12:]].float().mean()),
                jaw_action_saturation=float(saturated[..., -1].float().mean()),
            )
            row.update(available_mib=available, reward=float(block["reward"].mean()),
                       gpu_peak_mib=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.,
                       **dict(zip(TRACKING_FIELDS, (tracking[:-4] / (args.envs * args.steps)).tolist(), strict=True)),
                       update_bank_s=update_bank_s, bank=len(cpu_bank.records), iteration=iteration + index + 1,
                       resets=reset_count, new_samples=new_samples, **process_resources())
            if dynamic:
                row.update(curriculum.metrics(cpu_bank), bank_new_admitted=added, online_pending=len(pool.pending) if pool else 0,
                           online_accepted=accepted, online_rejected=attempts - accepted + rejected_actions)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            timings.append(row)
            elapsed = perf_counter() - start
            steps = len(timings) * args.steps * args.envs
            remaining = max(0., budget_s - elapsed) if budget_s is not None else None
            row.update(ball_counts=summarize_episodes(counts), bank_frames=cpu_bank.used, assist_hold=args.assist_hold,
                       cpu_bank_bytes=cpu_bank.storage_nbytes, gpu_bank_bytes=bank.storage_nbytes if device.type == "cuda" else 0,
                       elapsed_s=elapsed, remaining_s=remaining, cumulative_steps=prior_steps + steps,
                       learning_cycles=learning_rounds, actor_ready=actor_ready, cumulative_learning=totals.copy(),
                       real_environment_steps=args.steps * args.envs, configured_replay_ratio=learn.replay_ratio,
                       actual_replay_ratio=totals["world_model_predicted_transitions"] / (prior_steps + steps),
                       actual_valid_replay_ratio=totals["world_model_valid_transitions"] / (prior_steps + steps),
                       replay_bytes=replay.nbytes, action_rejections=rejected_actions)
            if staged:
                row.update(timed_stages=stage_seconds(), phase="joint_rl" if critic_warmed else "wm_warmup")
            if dual:
                row.update(fresh_learning_cycles=fresh_cycles, critic_warmed=critic_warmed,
                           contact_validation_passed=dual_contact_validation_passed(validation),
                           actor_pause_reason=actor_paused)
                if not was_paused and actor_paused is not None:
                    save(len(timings))
                    os.link(args.output / "teacher.pt", args.output / "first_failure.pt")
            with (args.output / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if end_warmup:
                # Preserve the current model and replay. Critic fitting sits outside both timed budgets.
                stage = stage_seconds()
                board_start = None
                tick = perf_counter()
                critic_fit = prefit_critic(bank, actor, critic, model, critic_opt, replay, block, bootstrap, cfg)
                totals["critic_optimizer_steps"] += critic_fit["critic_optimizer_steps"]
                totals["critic_learning_time"] += perf_counter() - tick
                critic_warmed = True
                actor.requires_grad_(True)
                save(len(timings))
                os.link(args.output / "teacher.pt", args.output / "wm_030min.pt")
                atomic_json(args.output / "wm_stage.json", dict(timing=stage_seconds(), validation=validation,
                                                               **({"critic_fit": critic_fit} if mixed_critic else {
                                                                   key: critic_fit[key] for key in ("real_critic", "imagined_critic")}),
                                                               totals=totals))
                print(f"WM warmup completed after {stage['warmup_s'] / 60.:.3f} min. Starting joint RL.", flush=True)
                board_start = perf_counter()
            if staged and critic_warmed:
                current_rl_seconds = stage_seconds()["rl_s"]
                regular_marks = (5, 10, 15, 30, 60, 90) if mixed_critic else (15, 30, 45, 60, 75)
                marks = [minute for minute in (*regular_marks, args.minutes)
                         if last_rl_seconds < minute * 60. <= current_rl_seconds and minute <= args.minutes]
                if marks:
                    save(len(timings))
                    for minute in sorted(set(marks)):
                        tag = f"{int(minute):03d}" if float(minute).is_integer() else f"{minute:06.2f}"
                        os.link(args.output / "teacher.pt", args.output / f"rl_{tag}min.pt")
                last_rl_seconds = current_rl_seconds
            if elapsed - last_report_s >= 10.:
                remaining_text = f" | {remaining / 60.:.2f} min remaining" if remaining is not None else ""
                print(f"Training {elapsed / 60.:.2f} min{remaining_text} | {steps:,} env steps | "
                      f"reward {row['reward']:.3f} | WM replay {row['actual_replay_ratio']:.2f}x | "
                      f"actor updates {totals['actor_optimizer_steps']} | bank {row['bank']}", flush=True)
                last_report_s = elapsed
            longest_block = max(longest_block, elapsed - elapsed_before)
            elapsed_before = elapsed
            next_mark = milestones[0] * 60 if milestones else float("inf")
            near_mark = next_mark - 2 * longest_block <= elapsed
            if len(timings) % args.checkpoint_every == 0 or near_mark:
                save(len(timings))
            if elapsed >= next_mark:
                minute = milestones.pop(0)
                use_previous = candidate_time is not None and next_mark - candidate_time < elapsed - next_mark
                archive = args.output / f"teacher_{minute:03d}min.pt"
                os.link(milestone_candidate if use_previous else args.output / "teacher.pt", archive)
                milestone_marks[str(minute)] = candidate_time if use_previous else elapsed
                milestone_candidate.unlink(missing_ok=True)
                candidate_time = None
            elif near_mark:
                milestone_candidate.unlink(missing_ok=True)
                os.link(args.output / "teacher.pt", milestone_candidate)
                candidate_time = elapsed
        elapsed = perf_counter() - start
        stop_reason = "signal" if stopping else "time_budget" if args.minutes is not None else "iteration_budget"
        save(len(timings))
        if staged and not stopping and stage_seconds()["rl_s"] >= stage["rl_budget_s"]:
            minute = args.minutes
            tag = f"{int(minute):03d}" if float(minute).is_integer() else f"{minute:06.2f}"
            archive = args.output / f"rl_{tag}min.pt"
            if not archive.exists():
                os.link(args.output / "teacher.pt", archive)
        for minute in milestones:
            if not stopping and elapsed >= minute * 60:
                os.link(args.output / "teacher.pt", args.output / f"teacher_{minute:03d}min.pt")
                milestone_marks[str(minute)] = elapsed_before
        milestone_candidate.unlink(missing_ok=True)
        total = len(timings) * args.steps * args.envs
        print(f"Training ended after {elapsed / 60.:.2f} min | {total:,} env steps | "
              f"checkpoint {args.output / 'teacher.pt'}", flush=True)
        if not timings:
            return
        iterations = len(timings)
        sum_per_run = {key: sum(row[key] for row in timings) for key in (
            "collect_s", "physics_s", "gather_s", "forward_s", "model_s", "update_bank_s",
        )}
        frames = iterations * args.steps
        unique_by_count = (torch.tensor(list(sampled.values()), dtype=torch.long) - 1).bincount(minlength=MAX_BALLS)
        summary = dict(contract=contract, reset_check=diagnostics, handoff_check=handoff, assist_hold=args.assist_hold,
                       iterations=iterations, steps=total, cumulative_steps=prior_steps + total,
                       elapsed_s=elapsed, budget_minutes=args.minutes, stop_reason=stop_reason, envs=args.envs,
                       physics_steps_s=total / sum_per_run["physics_s"], collection_steps_s=total / sum_per_run["collect_s"],
                       train_steps_s=total / elapsed, gather_ms=1000 * sum_per_run["gather_s"] / frames,
                       teacher_forward_ms=1000 * sum_per_run["forward_s"] / frames,
                       model_update_ms=1000 * sum_per_run["model_s"] / iterations,
                       reset_mean_ms=1000 * float(np.mean(reset_times)) if reset_times else 0.,
                       reset_p95_ms=1000 * float(np.percentile(reset_times, 95)) if reset_times else 0.,
                       cpu_cores=(process_time() - start_cpu) / elapsed, generation_cpu_cores=generator_cpu / elapsed,
                       peak_worker_rss_mib=sum(generator_rss.values()), worker_rss_mib=sum(generator_live_rss.values()),
                       **process_resources(), min_host_available_mib=minimum_available_mib,
                       gpu_peak_mib=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.,
                       bank=len(cpu_bank.records), bank_frame_bytes=cpu_bank.used * cpu_bank.frames.shape[1] * 4,
                       reset_count=reset_count, resets_s=reset_count / elapsed,
                       ref_reuse_mean=reset_count / len(cpu_bank.records),
                       online_attempted=attempts, online_qualified=accepted, online_qualified_s=accepted / elapsed,
                       online_added=added, online_action_rejected=rejected_actions,
                       unique_new_sampled=len(sampled), new_sampled=new_samples,
                       learning_config=asdict(cfg), reward_version=reward_version, exploration_std_source=std_source,
                       policy_contract=policy_contract(cfg),
                       reward_exploration_migration=migration, learning_cycles=cycles, learning_totals=totals,
                       configured_replay_ratio=learn.replay_ratio,
                       actual_replay_ratio=totals["world_model_predicted_transitions"] / (prior_steps + total),
                       actual_valid_replay_ratio=totals["world_model_valid_transitions"] / (prior_steps + total),
                       replay_bytes=replay.nbytes, validation=validation,
                       new_sampling_ratio=new_samples / max(1, reset_count),
                       reset_samples_by_count=reset_by_count.tolist(), new_samples_by_count=new_by_count.tolist(),
                       new_unique_by_count=unique_by_count.tolist(),
                       ball_counts=summarize_episodes(counts), bank_frames=cpu_bank.used,
                       cpu_bank_bytes=cpu_bank.storage_nbytes, gpu_bank_bytes=bank.storage_nbytes if device.type == "cuda" else 0,
                       tracking=dict(zip(TRACKING_FIELDS, (tracking_totals[:-4] / total).tolist(), strict=True)),
                       grasp_error_m=float(tracking_totals[-4] / tracking_totals[-3]) if tracking_totals[-3] else None,
                       release_error_m=float(tracking_totals[-2] / tracking_totals[-1]) if tracking_totals[-1] else None)
        summary["interaction"] = {
            **{key: sum(row[key] for row in timings) / iterations for key in (*INTERACTION_METRICS, *JAW_METRICS)},
            **{key: sum(row[key] for row in timings) for key in WAIT_METRICS},
            "grasp_wait_duration_mean": float(np.mean(waits_ended)) if waits_ended else None,
            "grasp_wait_duration_median": float(np.median(waits_ended)) if waits_ended else None,
        }
        if dynamic:
            summary["dynamic_bank"] = curriculum.metrics(cpu_bank)
        if staged:
            summary["timed_stages"] = stage_seconds()
        if milestone_marks:
            summary["milestone_elapsed_s"] = milestone_marks
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        if lane is not None:
            lane.close()
        if pool is not None:
            for row in pool.close():
                if row["accepted"] and row["id"] not in online_ids:
                    if dynamic:
                        rmtree(pool.directory / row["id"])
                    else:
                        online_ids.append(row["id"])
            atomic_json(pool.directory / "index.json", online_ids)
        for name, handler in old_signals.items():
            signal.signal(name, handler)


def evaluation_references(saved, sources):
    from tools.ball_collection.batch_generate import scene_fingerprint

    refs = [Reference.load(path) for source in sources for path in from_index(source)]
    if not refs:
        raise ValueError("Evaluation requires at least one reference")
    require_unique_reference_ids(refs)
    training = [json.loads((Path(path) / "record.json").read_text())
                for path in saved["metadata"]["references"]]
    training_seeds = {row["seed"] for row in training}
    training_layouts = {scene_fingerprint(row["scene"]) for row in training}
    for row in saved["metadata"].get("dynamic_bank", {}).get("statistics", {}).values():
        training_seeds.add(row["seed"])
        training_layouts.add(row["layout_hash"])
    for ref in refs:
        if ref.record["seed"] in training_seeds or scene_fingerprint(ref.record["scene"]) in training_layouts:
            raise ValueError(f"Evaluation overlaps training: {ref.path}")
    return refs


@torch.no_grad()
def run_policy(args):
    zero_residual = getattr(args, "zero_residual", False)
    baseline = getattr(args, "dual_baseline", None)
    table_baseline = getattr(args, "table_baseline", None)
    supervised_path = getattr(args, "supervised_checkpoint", None)
    metadata_only = zero_residual or baseline is not None or table_baseline is not None or supervised_path is not None
    saved = None if metadata_only else checkpoint(args.checkpoint)
    meta = checkpoint(args.checkpoint, metadata_only=True) if metadata_only else saved["metadata"]
    is_eval = args.command == "evaluate"
    if is_eval:
        refs = evaluation_references({"metadata": meta}, args.bank)
    else:
        paths = [Path(path) for path in meta["references"]] if args.bank is None else from_index(args.bank)
        if args.reference is not None:
            paths = [path for path in paths if path.name == args.reference]
        if args.ball_count is not None:
            paths = [path for path in paths if len(json.loads((path / "record.json").read_text())["scene"]["balls"])
                     == args.ball_count]
        if not paths:
            raise ValueError("No matching reference")
        refs = [Reference.load(paths[0])]
    drives = meta.get("action_definition", meta)
    dual = baseline is not None or supervised_path is not None or (saved is not None and saved["schema"] == DUAL_SCHEMA)
    fixed = table_baseline is not None or (saved is not None and saved["schema"] == PPO_SCHEMA)
    if fixed:
        args.assist_hold = True
    elif args.assist_hold is None:
        args.assist_hold = bool(meta.get("assist_hold", False))

    if metadata_only:
        raw_config = yaml.safe_load(args.learning_config.read_text())
        if fixed:
            raw_config.pop("ppo", None)
        cfg = TrainingConfig.from_dict(raw_config)
        expected_mode = (FIXED_PRIOR_RESIDUAL if fixed else
                         "dual_head_total_ff_v1" if dual else "full_reference_residual")
        if cfg.action.mode != expected_mode:
            raise ValueError(f"Expected an evaluation configuration with {expected_mode}")
        drives = residual_action_definition(drives)
        if dual or fixed:
            cfg = replace(cfg, dynamics_prior=replace(cfg.dynamics_prior, source=table_baseline or baseline or "learned"))
    else:
        cfg = (policy_config(meta) if dual or fixed or meta.get("reward_version") in VERSIONED_POLICY else TrainingConfig())
        if fixed and (cfg.action.mode != FIXED_PRIOR_RESIDUAL or meta["policy_contract"] != policy_contract(cfg)):
            raise ValueError("Invalid fixed-prior PPO checkpoint contract")
    prior_override = getattr(args, "prior_source", None)
    if prior_override is not None:
        if not dual or baseline:
            raise ValueError("--prior-source requires dual-head weights")
        cfg = replace(cfg, dynamics_prior=replace(cfg.dynamics_prior, source=prior_override))
    cache_override = getattr(args, "prior_cache_dir", None)
    if cache_override is not None:
        cfg = replace(cfg, dynamics_prior=replace(cfg.dynamics_prior, cache_dir=str(cache_override)))
    center, scale = motor_coordinates(drives)
    bank = MotionBank(refs, *observation_coordinates(drives), "cpu", assist_hold=args.assist_hold,
                      action=cfg.action, task=cfg.task, prior_source=cfg.dynamics_prior.source,
                      prior_cache_dir=cfg.dynamics_prior.cache_dir,
                      prior_torque_bound_factor=cfg.dynamics_prior.torque_bound_factor)
    if "action_lower" in drives:
        bank.set_action_bounds(drives)
    freeze_disabled = getattr(args, "no_grasp_freeze", False)
    if freeze_disabled:
        bank.freeze_at_grasp_end = False
    model = None
    if not metadata_only:
        model = (DualHeadTeacher() if dual else CommandTeacher()).eval()
        model.load_state_dict(saved["teacher"])
    supervision_metadata = None
    if supervised_path:
        from supermimic.sugarv2.dynamic_supervision import load_supervised

        model = DualHeadTeacher().eval()
        supervision_metadata = load_supervised(supervised_path, model, drives, policy_contract(cfg))
    torch.set_num_threads(1)
    lane = BallCollectionLane(bank, Path(meta["source_scene"]), args.output.with_suffix(".xml"), len(refs),
                              getattr(args, "cpu_ids", None) or [min(os.sched_getaffinity(0))],
                              center, scale, torch.Generator().manual_seed(0), evaluation=True, wheel_contacts=True)
    try:
        if dual:
            calibration = ((supervision_metadata or {}).get("torque_calibration") if supervised_path
                           else meta.get("torque_calibration") if saved is not None else None)
            residual_torque = cfg.dynamics_prior.torque_parameterization != ZERO_CENTERED_TORQUE
            if bank.prior_source == "learned" and residual_torque != (calibration is not None):
                raise ValueError("Learned torque weights and configured torque parameterization disagree")
            bank.attach_prior_sidecars(lane.model, drives, baseline=baseline is not None,
                                       torque_calibration=calibration)
            identity = supervision_metadata or meta.get("prior_identity", {})
            if (saved is not None or supervised_path) and identity.get("control") != bank.prior_identity["control"]:
                raise ValueError("Evaluation scene differs from the checkpoint control signature")
        if fixed:
            bank.attach_fixed_tables(lane.model, drives)
            if saved is not None and meta["prior_identity"]["control"] != bank.prior_identity["control"]:
                raise ValueError("PPO checkpoint actuator or robot model differs from the evaluation scene")
            expected = {x["id"]: x for x in meta.get("prior_identity", {}).get("entries", ())} if saved else {}
            for entry in bank.prior_identity["entries"]:
                if entry["id"] in expected and expected[entry["id"]] != entry:
                    raise ValueError(f"{entry['id']}: prior differs from the PPO checkpoint")
        install_limits(lane, drives)
        initial_frame = getattr(args, "frame", 0)
        lane.reset(lane.rows, reference=lane.rows, frame=torch.full_like(lane.rows, initial_frame), jitter=False)
        trace = PolicyTrace(lane, refs, cfg.reward.wheel_contact_height_m, cfg.reward.wheel_contact_softness_m)
        supervision_path = getattr(args, "supervision", None)
        if supervision_path and baseline != "table_a":
            raise ValueError("Supervision collection requires --dual-baseline table_a")
        lesson = []
        physical_reward = None
        reward_rows = []
        if fixed:
            from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward

            physical_reward = PhysicalTeacherReward(lane, cfg.reward)
        stable_run = torch.zeros(len(refs), dtype=torch.long)
        stable_peak = torch.zeros((len(refs), MAX_BALLS), dtype=torch.long)
        reached_basket = torch.zeros_like(stable_peak, dtype=torch.bool)
        input_identity = None
        record_steps = dual and (not is_eval or args.trajectory is not None or supervision_path is not None)
        if record_steps:
            from tools.ball_collection.batch_generate import scene_fingerprint

            input_identity = [scene_fingerprint(ref.record["scene"]) for ref in refs]
        display = mujoco.MjData(lane.model)
        if getattr(args, "viewer", False):
            from mujoco import viewer
            window = viewer.launch_passive(lane.model, display)
        else:
            window = nullcontext()
        alive = torch.ones(len(refs), dtype=torch.bool)
        stats = torch.zeros(len(refs), len(EPISODE_FIELDS), dtype=torch.long)
        stats[:, EPISODE_FIELDS.index("targets")] = 1
        states, actions, modes, frames, balls, qpos, assist_steps = [], [], [], [], [], [], []
        steps = args.steps or int(bank.length.max()) + (2 * 50 + bank.grasp_wait_steps + bank.basket_wait_steps) * MAX_BALLS
        motor_metrics = [] if cfg.action.mode in ("full_reference_residual", *TABLE_CONTROL_MODES) else None
        with window as view:
            if view is not None:
                with view.lock():
                    view.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    view.cam.trackbodyid = lane.model.body("robot/BASE_LINK").id
                    view.cam.distance = 3.
            for _ in range(steps):
                if view is not None and not view.is_running():
                    break
                state = lane.state()
                task = lane.gate[:, TASK]
                was_released = lane.gate[:, RELEASED].bool()
                if model is None:
                    move = state.new_zeros((len(state), ACTIONS))
                    output_values = (move, state.new_zeros((len(state), TORQUE_DIM))) if dual else move
                else:
                    condition = bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
                    output_values = model(*condition)
                logits = (tuple(value.float() for value in output_values)
                          if isinstance(output_values, tuple) else output_values)
                jaw = []
                action = bank.execute(logits, lane.reference, lane.frame, jaw, gate=lane.gate, state=state,
                                      motor_diagnostics=motor_metrics)
                if not is_eval:
                    states.append(state[0].numpy())
                    actions.append(action[0].numpy())
                    modes.append(int(lane.gate[0, PLACE]))
                    frames.append(int(lane.frame[0]))
                    balls.append(int(bank.target(lane.reference, lane.gate)[0]))
                    qpos.append(lane.qpos[0].numpy().copy())
                step_trace = motor_metrics[-1] if dual else None
                if record_steps:
                    step_trace.update(control_state=state, last_motor23=lane.last.clone(),
                                      control_task=task.clone(), control_reference=lane.reference.clone(),
                                      control_qpos=lane.qpos.clone(), control_qvel=lane.qvel.clone(),
                                      action_logits=logits[0], torque_logits=logits[1])
                if supervision_path:
                    lesson.append(torch.cat(bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate), dim=-1))
                if physical_reward is not None:
                    previous_gate, last = lane.gate.clone(), lane.last.clone()
                next_state, reward_frame, done, switch, events, long_hold = lane.step(action)
                if physical_reward is not None:
                    grasp_wait = lane.grasp_wait_step
                    basket_wait = lane.basket_wait_step
                    frozen = grasp_wait.frozen if grasp_wait is not None else torch.zeros_like(done)
                    if basket_wait is not None:
                        frozen = frozen | basket_wait.frozen
                    reward, parts = physical_reward(
                        state, next_state, lane.reference, reward_frame, previous_gate, action, last,
                        events, done, switch, stationary=frozen,
                    )
                    reward_rows.append((reward, parts, switch.clone()))
                if record_steps:
                    step_trace.update(control_target_switch=switch.clone(), control_done=done.clone())
                stable_run = torch.where(alive & events[2], stable_run + 1, 0)
                stable_peak[lane.rows, task] = stable_peak[lane.rows, task].maximum(stable_run)
                stable_run.masked_fill_(switch, 0)
                at_opening = ((next_state[:, BALL][:, :2] - bank.basket[:2]).abs() + bank.radius <= bank.half).all(-1)
                above_rim = next_state[:, BALL.stop - 1] - bank.radius > bank.rim
                reached_basket[lane.rows, task] |= alive & events[2] & at_opening & above_rim
                release = (lane.gate[:, RELEASED].bool() & ~was_released) | lane.assist_step[:, 2]
                trace_logits = logits[0] if isinstance(logits, tuple) else logits
                trace.append(next_state, reward_frame, alive, task, jaw[0], trace_logits, events[1], release, events[3])
                if not is_eval:
                    assist_steps.append(lane.assist_step[0].numpy().copy())
                done &= alive
                fall, grasp, _, placed, success = events
                basket = bank.inside_basket(lane.qpos[:, lane.ball_q], lane.qvel[:, lane.ball_v])
                retained = (lane.completed_balls & basket & lane.basket_support).sum(-1)
                stats += torch.stack((
                    alive, done, fall, switch, grasp, long_hold, placed,
                    done * retained, done * bank.ball_count, success, switch, *lane.assist_step.unbind(1),
                ), dim=-1) * alive[:, None]
                alive &= ~done
                if getattr(args, "first_ball", False):
                    alive &= ~switch
                if view is not None:
                    with view.lock():
                        display.qpos[:] = lane.qpos[0].numpy()
                        display.qvel[:] = lane.qvel[0].numpy()
                        mujoco.mj_forward(lane.model, display)
                    view.sync()
                    sleep(DT)
                if not alive.any():
                    break
        rows = [dict(reference=ref.record["id"], seed=ref.record["seed"], ball_count=len(ref.order),
                     **dict(zip(EPISODE_FIELDS, result, strict=True)))
                for ref, result in zip(refs, stats.tolist(), strict=True)]
        trajectory = trace.arrays()
        if reward_rows:
            trajectory["physical_reward"] = torch.stack([row[0] for row in reward_rows]).numpy()
            trajectory["physical_target_switch"] = torch.stack([row[2] for row in reward_rows]).numpy()
            trajectory.update({f"reward_{name}": torch.stack([row[1][name] for row in reward_rows]).numpy()
                               for name in reward_rows[0][1]})
        if (dual or fixed) and motor_metrics:
            trajectory.update({key: torch.stack([row[key] for row in motor_metrics]).numpy()
                               for key in motor_metrics[0]})
        if is_eval:
            counts = torch.zeros(MAX_BALLS, len(EPISODE_FIELDS), dtype=torch.long)
            counts.index_add_(0, bank.ball_count - 1, stats)
            per_scene, tracking = tracking_metrics(trajectory)
            for row, metrics, peaks, reached in zip(rows, per_scene, stable_peak.tolist(),
                                                   reached_basket.sum(-1).tolist(), strict=True):
                row.update(metrics, carried_above_basket=reached, continuous_stable_steps=peaks[:row["ball_count"]],
                           holds_1s=sum(n >= round(1 / DT) for n in peaks),
                           holds_5s=sum(n >= round(5 / DT) for n in peaks))
            output = dict(iteration=0 if metadata_only else saved["iteration"],
                          cumulative_steps=0 if metadata_only else saved.get("steps"), assist_hold=args.assist_hold,
                          initial_frame=initial_frame, max_steps=steps, tracking=tracking,
                          policy_contract=policy_contract(cfg), grasp_freeze_disabled=freeze_disabled,
                          ball_counts=summarize_episodes(counts), episodes=rows)
            if motor_metrics:
                alive_rows = torch.from_numpy(trajectory["tracking_alive"])
                if dual or fixed:
                    output["dual_execution"] = dual_execution_metrics(
                        bank, {key: torch.stack([row[key] for row in motor_metrics])[alive_rows]
                               for key in motor_metrics[0]})
                else:
                    target, residual, command = (torch.stack(items)[alive_rows]
                                                 for items in zip(*motor_metrics, strict=True))
                    error = (command - target - residual).abs()
                    output["motor_tracking"] = {name: dict(clip_rate=float((error[:, group] > 1e-5).float().mean()),
                        max_clip=float(error[:, group].max())) for name, group in
                        (("leg", bank.legs), ("wheel", bank.wheels), ("arm", bank.arms), ("jaw", [-1]))}
            if reward_rows:
                alive_mask = trajectory["tracking_alive"]
                values = {key: value[alive_mask] for key, value in trajectory.items()
                          if key.startswith("reward_") or key == "physical_reward"}
                output["physical_reward"] = {
                    key: dict(min=float(value.min()), max=float(value.max()), mean=float(value.mean()),
                              sum=float(value.sum()), nonzero=int(np.count_nonzero(value)))
                    for key, value in values.items()
                }
            if dual or fixed:
                output.update(prior_source=bank.prior_source, uses_weights=model is not None,
                              prior_identity=bank.prior_identity)
            if zero_residual:
                output["zero_residual"] = True
            args.output.write_text(json.dumps(output, indent=2) + "\n")
            if args.trajectory is not None:
                asset = (dict(layout_hashes=input_identity, control_signature=bank.prior_identity["control"])
                         if dual else {})
                np.savez_compressed(args.trajectory, **trajectory, initial_frame=initial_frame,
                                    reference_ids=[ref.record["id"] for ref in refs], dt=DT, **asset)
            if supervision_path:
                from supermimic.sugarv2.dynamic_supervision import save_examples

                save_examples(supervision_path, trajectory, torch.stack(lesson).numpy(), refs,
                              input_identity, drives, bank.prior_identity["control"], policy_contract(cfg),
                              bank.execution_spec.torque_bound)
        else:
            single_scene = {key: value[:, 0] if value.ndim > 1 else value for key, value in trajectory.items()}
            np.savez(args.output, state=states, action=actions, mode=modes, frame=frames, ball_id=balls, qpos=qpos,
                     assist_step=assist_steps, **single_scene,
                     initial_frame=initial_frame, reference_id=refs[0].record["id"], dt=DT)
            output = dict(assist_hold=args.assist_hold, **rows[0])
        print(json.dumps(output), flush=True)
    finally:
        lane.close()


@torch.no_grad()
def diagnose_world_model(args):
    """Probe physically recorded windows on unseen layouts with controlled actuator commands."""
    saved = checkpoint(args.checkpoint, training=True)
    meta = saved["metadata"]
    config = policy_config(meta)
    torch.set_num_threads(1)
    model = make_model(config, torch.device("cpu")).eval()
    model.load_state_dict(saved["model"])
    refs = evaluation_references(saved, args.bank)
    if len(refs) > 32:
        raise ValueError("Use at most 32 held-out references per CPU diagnostic")
    drives = meta["action_definition"]
    bank = MotionBank(refs, *observation_coordinates(drives), "cpu", action=config.action, task=config.task,
                      prior_source=config.dynamics_prior.source, prior_cache_dir=config.dynamics_prior.cache_dir,
                      prior_torque_bound_factor=config.dynamics_prior.torque_bound_factor)
    bank.set_action_bounds(drives)
    lane = BallCollectionLane(bank, Path(meta["source_scene"]), args.output.with_suffix(".xml"), len(refs),
                              args.cpu_ids, *motor_coordinates(drives), torch.Generator().manual_seed(0), evaluation=True)
    install_limits(lane, drives)
    kinematics = TcpKinematics(lane, bank.device)
    model.kinematics = kinematics
    try:
        results = {}
        if getattr(args, "trajectory", None):
            from tools.ball_collection.batch_generate import scene_fingerprint

            if saved["schema"] != DUAL_SCHEMA:
                raise ValueError("Recorded contact validation requires a dual checkpoint")
            bank.attach_prior_sidecars(lane.model, drives, baseline=True, geometry_only=True)
            training_layouts = {scene_fingerprint(json.loads((Path(path) / "record.json").read_text())["scene"])
                                for path in meta["references"]}
            from supermimic.sugarv2.dynamic_wm_probe import paired_action_response

            fitted = meta.get("supervision") or {}
            fitted_layouts = (*fitted.get("training_layouts", ()), *fitted.get("validation_layouts", ()))
            sample, identities, interventions = held_out_windows(
                args.trajectory, bank, training_layouts=training_layouts, supervised_layouts=fitted_layouts, horizon=32)
            scores = validate_model(bank, model, sample, (1, 4, 8, 16, 32), contacts=True, kinematics=kinematics)
            scores["held_out_layouts"] = len(identities)
            scores["paired_response"] = paired_action_response(lane, bank, model, interventions, grouped=True)
            results["recorded_contacts"] = scores
        for name in ("standing", "straight", "turn", "leg_perturbation", "tilt_perturbation"):
            lane.reset(lane.rows, reference=lane.rows, frame=torch.zeros_like(lane.rows), jitter=False)
            action = torch.zeros(len(refs), ACTIONS)
            if name == "straight":
                action[:, bank.wheels] = .26
            if name == "turn":
                action[:, bank.wheels] = torch.tensor([.60, -.60, .60, -.60])
                qpos, qvel = lane.qpos.clone(), lane.qvel.clone()
                qvel[:, 5] = -.28
                lane.backend.set_state_tensor(lane.rows, qpos, qvel)
                lane.refresh()
            if name == "tilt_perturbation":
                # Controlled roll and angular velocity near the failure threshold.
                # Elevate the body to avoid introducing ground penetration at initialization.
                qpos, qvel = lane.qpos.clone(), lane.qvel.clone()
                initial = torch.linspace(.48, .74, len(refs))
                roll = torch.column_stack((initial, torch.zeros(len(refs), 2)))
                qpos[:, 2] += .15
                qpos[:, 3:7] = quat_mul(qpos[:, 3:7], quat_from_rotvec(roll))
                qvel[:, 3] = torch.linspace(.7, 2.4, len(refs))
                lane.backend.set_state_tensor(lane.rows, qpos, qvel)
                lane.refresh()
            starts, actions, targets, terminals = [], [], [], []
            for t in range(80):
                if name == "leg_perturbation" and t == 10:
                    action[:, bank.positions[[1, 2, 7, 8]]] = torch.tensor([.8, -.9, .8, -.9])
                if name == "leg_perturbation" and t == 30:
                    action.zero_()
                starts.append(lane.state())
                actions.append(action.clone())
                following, _, done, switch, events, _ = lane.step(action)
                targets.append(following)
                terminals.append(torch.stack((~switch, done, events[0])))
                # The finite diagnostic trace is retained, but all windows are
                # censored strictly after the first physical terminal.
            valid, done, fall = torch.stack(terminals, dim=1).unbind()
            active = torch.cat((torch.ones_like(done[:1]), (~done & valid)[:-1])).cumprod(dim=0).bool()
            valid &= active
            starts = torch.stack(starts)
            horizon, stride = 32, 1 if name == "tilt_perturbation" else 2
            # Score all or subsampled start frames. Right-pad actions to keep
            # short valid windows through terminal states near the end.
            def windows(rows):
                rows = torch.stack(rows) if isinstance(rows, list) else rows
                padding = rows.new_zeros((horizon - 1, *rows.shape[1:]))
                unfolded = torch.cat((rows, padding)).unfold(0, horizon, stride)
                return unfolded.flatten(0, 1).movedim(-1, 0)
            sample = (starts[::stride].flatten(0, 1), windows(actions), windows(targets), windows(valid))
            results[name] = dict(horizons=validate_model(bank, model, sample),
                                 physical_falls=int((fall & active).any(0).sum()),
                                 peak_planar_speed_m_s=float(starts[..., 7:9].norm(dim=-1)[active].max()),
                                 peak_yaw_rate_rad_s=float(starts[..., 12].abs()[active].max()))
        result = dict(iteration=saved["iteration"], checkpoint=str(args.checkpoint), references=len(refs),
                      action_input="normalized motor23", probes=results)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        lane.close()



@torch.no_grad()
def audit_actions(args):
    refs = [Reference.load(path) for source in args.bank for path in from_index(source)]
    if not refs:
        raise ValueError("Action audit requires audited references")
    birth = Reference.load(args.birth_reference) if args.birth_reference else None
    meta = action_definition(refs, args.scene.resolve(), birth)
    result = action_report(refs, meta)
    if args.command == "zero-action":
        from supermimic.sugarv2.dynamic_reference import fall_metrics

        torch.set_num_threads(1)
        selected = {}
        for ref in refs:
            selected.setdefault(len(ref.order), ref)
        refs = list(selected.values())
        bank = MotionBank(refs, *observation_coordinates(meta), "cpu")
        center, scale = motor_coordinates(meta)
        lane = BallCollectionLane(bank, args.scene.resolve(), args.output.with_suffix(".xml"), len(refs),
                                  args.cpu_ids, center, scale, torch.Generator().manual_seed(0), evaluation=True)
        install_limits(lane, meta)
        try:
            lane.reset(lane.rows, reference=lane.rows, frame=torch.zeros_like(lane.rows), jitter=False)
            q0 = lane.state()
            q_start = q0[:, Q][:, bank.positions]
            action = torch.zeros(len(refs), ACTIONS)
            states = [q0]
            for _ in range(args.steps):
                following, *_ = lane.step(action)
                states.append(following)
            trajectory = torch.stack(states)
            height, tilt = fall_metrics(trajectory, bank.signature[1])
            controls = lane.controls[:, lane.motors]
            display = mujoco.MjData(lane.model)
            terrain = lane.model.geom("terrain").id
            tires = [lane.model.geom(f"robot/{M1_JOINTS[i].removesuffix('_JOINT')}_LINK_collision").id for i in WHEELS]
            support = []
            for i in range(len(refs)):
                display.qpos[:] = lane.qpos[i].numpy()
                display.qvel[:] = lane.qvel[i].numpy()
                display.ctrl[:] = lane.controls[i].numpy()
                mujoco.mj_forward(lane.model, display)
                grounded = set()
                nontire_robot_ground = set()
                for contact in display.contact:
                    a, b = contact.geom
                    if terrain not in (a, b):
                        continue
                    other = b if a == terrain else a
                    if other in tires:
                        grounded.add(other)
                    elif (lane.model.geom(other).name or "").startswith("robot/"):
                        nontire_robot_ground.add(lane.model.geom(other).name)
                support.append((len(grounded), sorted(nontire_robot_ground)))
            yaw_free_tilt = (1. - 2. * trajectory[..., 4:6].square().sum(-1)).clamp(-1., 1.).acos()
            result["zero_action"] = [
                dict(ball_count=len(ref.order), steps=args.steps,
                     falls=bool(((height[:, i] < 0.) | (tilt[:, i] > 0.)).any()),
                     position_target_max_error_rad=float((controls[i, bank.positions] - q_start[i]).abs().max()),
                     wheel_target_max_abs_rad_s=float(controls[i, bank.wheels].abs().max()),
                     position_tracking_max_error_rad=float((trajectory[:, i, Q][:, bank.positions] - q_start[i]).abs().max()),
                     final_leg_error_rad=float((trajectory[-1, i, Q][bank.positions[:12]] - q_start[i, :12]).abs().max()),
                     final_arm_error_rad=float((trajectory[-1, i, Q][bank.positions[12:]] - q_start[i, 12:]).abs().max()),
                     wheel_velocity_max_abs_rad_s=float(trajectory[:, i, 37 + bank.wheels].abs().max()),
                     height_start_m=float(trajectory[0, i, 2]), height_min_m=float(trajectory[:, i, 2].min()),
                     height_end_m=float(trajectory[-1, i, 2]),
                     base_displacement_m=float((trajectory[-1, i, :3] - trajectory[0, i, :3]).norm()),
                     tilt_max_rad=float(yaw_free_tilt[:, i].max()),
                     jaw_target_m=float(controls[i, -1]), final_wheels_on_ground=support[i][0],
                     final_nonwheel_robot_ground_contacts=support[i][1])
                for i, ref in enumerate(refs)
            ]
        finally:
            lane.close()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if "zero_action" in result:
        print(json.dumps(result["zero_action"]), flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    learning = shared
    learning.add_argument("--bank", type=Path, action="append", default=[])
    learning.add_argument("--scene", type=Path)
    learning.add_argument("--output", type=Path, required=True)
    source = learning.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--bank-from-checkpoint", type=Path)
    learning.add_argument("--learning-config", type=Path)
    learning.add_argument("--wm-only-minutes", type=float,
                          help="Freeze the supervised actor for this many minutes, then run the --minutes RL budget")
    learning.add_argument("--init-supervised", type=Path,
                          help="Initialize only the dual Actor from a matching supervised artifact")
    learning.add_argument("--init-learner-from", type=Path,
                          help="Initialize Actor and WM from a compatible pre-RL warmup checkpoint, with a new Critic")
    learning.add_argument("--wm-validation-trajectory", action="append", type=Path, default=[],
                          help="Held-out dual evaluation trajectory for contact validation")
    learning.add_argument("--allow-reward-exploration-migration", action="store_true")
    learning.add_argument("--allow-interaction-migration", action="store_true",
                          help="Migrate a wheel-position v2 checkpoint to the revised command, reward, jaw and clock")
    learning.add_argument("--allow-stability-migration", action="store_true",
                          help="Migrate interaction v3 to stability rewards and the new grasp timeout")
    learning.add_argument("--birth-reference", type=Path)
    learning.add_argument("--action-definition", type=Path,
                          help="Reuse frozen motor and observation coordinates for a fresh dual-head run")
    learning.add_argument("--config", type=Path)
    learning.add_argument("--allow-missing-counts", action="store_true")
    learning.add_argument("--bank-capacity", type=int, default=500)
    learning.add_argument("--checkpoint-every", type=int, default=25)
    learning.add_argument("--attempt-timeout", type=float, default=120.)
    learning.add_argument("--online-workers", type=int, default=0)
    learning.add_argument("--online-attempts", type=int, default=64, help="Zero generates for the full run")
    learning.add_argument("--online-seed", type=int, default=100000)
    learning.add_argument("--worker-cpus", type=int, nargs="+")
    learning.add_argument("--seed", type=int, default=42)
    learning.add_argument("--envs", type=int, default=128)
    budget = learning.add_mutually_exclusive_group(required=True)
    budget.add_argument("--minutes", type=float, help="Wall-clock training minutes for this invocation, including on resume")
    budget.add_argument("--iterations", type=int, help="Rollout and update cycles for reproducible benchmarks")
    learning.add_argument("--assist-hold", action=argparse.BooleanOptionalAction, default=None,
                          help="Simulated carry assistance after a physical grasp. Inherit the checkpoint setting on resume.")
    learning.add_argument("--steps", type=int, default=32)
    learning.add_argument("--std", type=float, help="Override exploration.std from the learning configuration or checkpoint")
    learning.add_argument("--device", default="cuda:0")
    learning.add_argument("--torch-threads", type=int, default=1)
    learning.add_argument("--cpu-ids", type=int, nargs="+", default=CPU_IDS)
    sub.add_parser("train", parents=[shared])
    sub.add_parser("benchmark", parents=[shared], help="Use a bounded run and record learning times and peak memory")
    sub.add_parser("audit-actions")
    sub.add_parser("zero-action")
    for name in ("audit-actions", "zero-action"):
        audit = sub.choices[name]
        audit.add_argument("--bank", type=Path, action="append", required=True)
        audit.add_argument("--scene", type=Path, required=True)
        audit.add_argument("--birth-reference", type=Path)
        audit.add_argument("--output", type=Path, required=True)
        if name == "zero-action":
            audit.add_argument("--steps", type=int, default=100)
            audit.add_argument("--cpu-ids", type=int, nargs="+", default=[min(os.sched_getaffinity(0))])
    play = sub.add_parser("replay")
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--reference")
    play.add_argument("--bank", type=Path)
    play.add_argument("--prior-cache-dir", type=Path)
    play.add_argument("--ball-count", type=int, choices=range(1, MAX_BALLS + 1))
    play.add_argument("--frame", type=int, default=0)
    play.add_argument("--steps", type=int)
    play.add_argument("--output", type=Path, required=True)
    play.add_argument("--viewer", action="store_true")
    play.add_argument("--assist-hold", action="store_true")
    play.add_argument("--table-baseline", choices=("table_a", "table_b"))
    play.add_argument("--learning-config", type=Path)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--bank", type=Path, action="append", required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--steps", type=int)
    evaluation.add_argument("--cpu-ids", type=int, nargs="+")
    evaluation.add_argument("--trajectory", type=Path, help="Save state and execution diagnostics to an NPZ")
    evaluation.add_argument("--supervision", type=Path, help="Record supervised examples from the table_a baseline")
    evaluation.add_argument("--first-ball", action="store_true", help="End each scene at first ball handoff")
    evaluation.add_argument("--frame", type=int, default=0, help="Evaluation start before the first grasp")
    evaluation.add_argument("--assist-hold", action="store_true")
    baseline = evaluation.add_mutually_exclusive_group()
    baseline.add_argument("--supervised-checkpoint", type=Path, help="Evaluate the supervised dual Actor")
    baseline.add_argument("--dual-baseline", choices=("none", "table_a"),
                          help="Evaluate the dual controller with zero movement residual and metadata only")
    baseline.add_argument("--table-baseline", choices=("table_a", "table_b"),
                          help="Use fixed C1 geometry and the selected dynamics table")
    baseline.add_argument("--zero-residual", action="store_true",
                            help="Use only reference PD targets, loading source metadata without network weights")
    evaluation.add_argument("--learning-config", type=Path, help="Policy configuration for a metadata-only baseline")
    evaluation.add_argument("--prior-source", choices=("none", "table_a"),
                            help="Ablate the torque output while retaining the learned movement head")
    evaluation.add_argument("--prior-cache-dir", type=Path)
    evaluation.add_argument("--no-grasp-freeze", action="store_true",
                            help="Disable only the grasp_end freeze for a deterministic clock diagnostic")
    diagnostic = sub.add_parser("validate-wm")
    diagnostic.add_argument("--checkpoint", required=True, type=Path)
    diagnostic.add_argument("--bank", required=True, type=Path, action="append")
    diagnostic.add_argument("--trajectory", type=Path, action="append", default=[],
                            help="Score dual contact prediction on recorded physical trajectories")
    diagnostic.add_argument("--output", required=True, type=Path)
    diagnostic.add_argument("--cpu-ids", type=int, nargs="+", default=[min(os.sched_getaffinity(0))])
    args = parser.parse_args()
    if args.command in ("audit-actions", "zero-action"):
        if args.output.suffix != ".json" or args.output.exists() or getattr(args, "steps", 1) < 1:
            parser.error("Action diagnostics require a new .json output and positive step count")
        if args.command == "zero-action" and args.output.with_suffix(".xml").exists():
            parser.error("Zero-action diagnostics require a new scene output path")
        audit_actions(args)
    elif args.command == "validate-wm":
        if args.output.suffix != ".json" or args.output.exists() or args.output.with_suffix(".xml").exists():
            parser.error("World Model diagnostics require a new .json output and scene path")
        diagnose_world_model(args)
    elif args.command in ("replay", "evaluate"):
        suffix = ".npz" if args.command == "replay" else ".json"
        if (args.steps is not None and args.steps < 1) or args.output.suffix != suffix:
            parser.error(f"Expected positive --steps (if specified) and an {suffix} output")
        if args.command == "evaluate" and args.trajectory is not None and args.trajectory.suffix != ".npz":
            parser.error("Evaluation trajectory output must end in .npz")
        external_config = (args.table_baseline is not None or getattr(args, "zero_residual", False)
                           or getattr(args, "dual_baseline", None) is not None
                           or getattr(args, "supervised_checkpoint", None) is not None)
        if external_config != (args.learning_config is not None):
            parser.error("Metadata-only baselines and supervised evaluation require --learning-config")
        if args.command == "evaluate":
            if args.supervision is not None and args.supervision.suffix != ".npz":
                parser.error("--supervision requires a new .npz path")
        run_policy(args)
    else:
        if args.resume is None and args.bank_from_checkpoint is None and (not args.bank or args.scene is None):
            parser.error("Fresh training requires --bank and --scene or --bank-from-checkpoint")
        if args.resume is not None and (args.scene is not None or args.birth_reference is not None):
            parser.error("Resume uses the stored scene and birth pose")
        if args.command == "benchmark" and args.resume:
            parser.error("Use fresh models for a benchmark")
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}. Use a new --output directory for this run.")
        if args.minutes is not None and (not np.isfinite(args.minutes * 60.) or args.minutes <= 0.):
            parser.error("--minutes must be positive and finite")
        if args.iterations is not None and args.iterations < 1:
            parser.error("--iterations must be positive")
        if min(args.envs, args.torch_threads, args.checkpoint_every, args.bank_capacity, args.attempt_timeout, args.steps) < 1:
            parser.error("Expected positive training sizes")
        if min(args.online_workers, args.online_attempts, args.online_seed, args.seed) < 0:
            parser.error("Expected non-negative worker counts and seeds")
        train(args)


if __name__ == "__main__":
    main()
