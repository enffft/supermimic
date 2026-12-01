"""Fit a command-conditioned M1 WBC with V3 imitation and physical PPO."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import shutil
import signal
from time import monotonic

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.policy.nets import Policy
from supermimic.robots.mjlab_assets import load_robot_spec_model
from supermimic.robots.spec import M1_ARM_JOINTS, M1_JOINTS, get_robot_spec
from supermimic.sugarv2.artifacts import file_sha256, publish
from supermimic.sugarv2.contact_gait import ContactGait, configure_wheel_loads, diagonal_support
from supermimic.sugarv2.online import advantages, checkpoint
from supermimic.sugarv2.references import m1_joint_array
from supermimic.sugarv2.sampled_wbc import (
    FIELDS, PROFILE, TCP_BODY, TCP_OFFSET, base_twist, errors, make_environment,
    policy_config, reachable_targets,
)
from supermimic.sugarv2.wbc import pretrain_features, wheel_indices
from supermimic.sugarv2.wbc_reset import WbcReset, load_physical_states


VERSION = "m1_v3_prior_tcp_twist_v1"
HEIGHT = .43
LIMITS = (.55, .15, .40)
VELOCITY_SCALES = (.13, .047, .13)
VELOCITY_WEIGHTS = (2.1, 3.0, 3.2)
WHEEL_RADIUS = .0975
TASK_NAMES = ("base_tracking", "stationary_tcp", "whole_body")
COMBINED_TCP_STRESS = (.24, -.064, .18)
FIXED_COMMANDS = (
    (0., 0., 0.),
    (.25, 0., 0.), (.50, 0., 0.), (-.25, 0., 0.), (-.43, 0., 0.),
    (0., .07, 0.), (0., .13, 0.), (0., -.07, 0.), (0., -.13, 0.),
    (0., 0., .20), (0., 0., .36), (0., 0., -.20), (0., 0., -.36),
    (.30, .08, 0.), (-.30, -.08, 0.), (.28, 0., .24), (.28, 0., -.24),
    (0., .08, .24), (0., -.08, -.24), (.23, .07, -.21), (-.23, -.07, .21),
)


def huber(value):
    magnitude = value.abs()
    return .5 * magnitude.clamp_max(1.).square() + (magnitude - 1.).clamp_min(0.)


def locomotion_reward(actual, command):
    """Measure improvement in each axis relative to the stationary response."""
    scale = command.new_tensor(VELOCITY_SCALES)
    weight = command.new_tensor(VELOCITY_WEIGHTS)
    return ((huber(command / scale) - huber((command - actual) / scale)) * weight).sum(-1)


class PriorPolicy(Policy):
    """SuperMimic actor with normalized motor feedforward for wheels and arm."""

    def __init__(self, cfg, *, arm_feedforward_only=False):
        super().__init__(cfg)
        self.arm_feedforward_only = arm_feedforward_only
        self.register_buffer("tcp_nominal", torch.zeros(3))
        self.register_buffer("arm_map", torch.zeros(10, 6))
        self.register_buffer("wheel_speed_scale", torch.tensor(9.))

    def arm_features(self, tcp):
        x, y, z = ((tcp - self.tcp_nominal) / .10).unbind(-1)
        return torch.stack((torch.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z), dim=-1)

    def forward(self, obs_hist, goal, interface=None):
        residual = super().forward(obs_hist, goal, interface)
        feedforward = torch.zeros_like(residual)
        feedforward[:, 3:16:4] = goal[:, :1] / (WHEEL_RADIUS * self.wheel_speed_scale)
        feedforward[:, 16:] = self.arm_features(goal[:, 3:6]) @ self.arm_map
        if self.arm_feedforward_only:
            residual = torch.cat((residual[:, :16], torch.zeros_like(residual[:, 16:])), dim=-1)
        return residual + feedforward.clamp(-.92, .92).atanh()


@torch.no_grad()
def fit_arm_feedforward(policy, spec, nominal, targets, arm_joints, scales):
    """Fit nearby poses with the arm PD gravity offset in the existing model."""
    model = load_robot_spec_model("m1_piper")
    state = mujoco.MjData(model)
    state.qpos[:7] = (0., 0., HEIGHT, 1., 0., 0., 0.)
    ids = [model.joint(name).id for name in M1_JOINTS]
    state.qpos[model.jnt_qposadr[ids]] = spec.default_joint_pos
    arm_ids = [model.joint(name).id for name in M1_ARM_JOINTS]
    qpos = model.jnt_qposadr[arm_ids]
    dofs = model.jnt_dofadr[arm_ids]
    neutral = np.asarray(spec.default_joint_pos[16:])
    samples = np.vstack((neutral, arm_joints.cpu().numpy()))
    calibrated = np.empty_like(samples)
    for i, q in enumerate(samples):
        state.qpos[qpos] = q
        mujoco.mj_forward(model, state)
        calibrated[i] = (q + state.qfrc_bias[dofs] / 32. - neutral)
    normalized = nominal.new_tensor(calibrated) / scales[16:]
    policy.tcp_nominal.copy_(nominal)
    policy.wheel_speed_scale.copy_(scales[3])
    features = policy.arm_features(torch.cat((nominal[None], targets)))
    reg = torch.eye(features.shape[1], device=nominal.device) * .10
    # Anchor the standing configuration and learn local target deviations.
    correction = torch.linalg.solve(features.T @ features + reg, features.T @ normalized)
    correction[0] = normalized[0]
    policy.arm_map.copy_(correction)
    return normalized.clamp(-.92, .92)


def load_prior(path, device, *, reference_resets=False):
    manifest = json.loads(path.with_name("manifest.json").read_text())
    if file_sha256(path) != manifest["references_sha256"]:
        raise ValueError("The prior archive does not match the audited manifest")
    with np.load(path, allow_pickle=False) as archive:
        if not np.isclose(archive["dt"], .02) or len(archive["leg_q"]) != manifest["clips"]:
            raise ValueError("Expected audited 50 Hz V3 references")
        data = {
            "root_quat_w": archive["base_quat"],
            "root_ang_vel_w": archive["base_ang_vel"],
            "joint_pos": m1_joint_array(archive["leg_q"], archive["wheel_q"], archive["arm_q"]),
            "joint_vel": m1_joint_array(archive["leg_qd"], archive["wheel_qd"], archive["arm_qd"]),
            "twist": archive["base_command_body"],
        }
        if reference_resets:
            data.update(root_pos_w=archive["base_pos"], root_lin_vel_w=archive["base_lin_vel"],
                        contact_mask=archive["contact_mask"])
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("The V3 prior contains nonfinite states")
    spec = get_robot_spec("m1_piper", m1_pose_profile=PROFILE)
    wheels = wheel_indices(spec)
    default = data["joint_pos"][0, 0].copy()
    default[wheels] = 0.
    spec = replace(spec, default_joint_pos=tuple(map(float, default)), default_base_height=HEIGHT)
    return {k: torch.as_tensor(v, device=device) for k, v in data.items()}, spec, manifest


def configure(cfg, spec):
    robot = cfg.scene.entities["robot"]
    robot.init_state.pos = (0., 0., HEIGHT)
    robot.init_state.joint_pos.update(zip(M1_JOINTS, spec.default_joint_pos))
    robot.articulation.soft_joint_pos_limit_factor = 1.
    for name in ("joint_pos", "joint_vel"):
        cfg.observations["policy"].terms[name].params["asset_cfg"].preserve_order = True


def action_targets(prior, spec, scales):
    target = (prior["joint_pos"] - prior["joint_pos"].new_tensor(spec.default_joint_pos)) / scales
    wheels = wheel_indices(spec)
    target[..., wheels] = prior["joint_vel"][..., wheels] / scales[wheels]
    if target.abs().max() > 1.00001:
        raise ValueError("Audited V3 references exceed the policy action range")
    return target.clamp(-1., 1.)


def pretrain(policy, optimizer, prior, spec, labels, nominal, targets, arm_targets, epochs):
    frames = torch.arange(labels.shape[1] - 1, device=labels.device)
    desired = torch.zeros((*labels.shape[:2], 9), device=labels.device)
    desired[..., :3] = prior["twist"]
    desired[..., 3:6] = nominal
    features = torch.cat([
        pretrain_features({k: v[i] for k, v in prior.items()}, labels[i], frames, spec)
        for i in range(len(labels))
    ])
    goal = desired[:, :-1].flatten(0, 1)
    action = labels[:, 1:].flatten(0, 1)
    # A second group gives the policy nearby stationary TCP targets and their
    # checked IK positions from the nominal standing proprioceptive state.
    arm_goal = desired[0, 0].repeat(len(targets), 1)
    arm_goal[:, :3] = 0.
    arm_goal[:, 3:6] = targets
    arm_actions = action.new_zeros((len(targets), action.shape[-1]))
    arm_actions[:, 16:] = arm_targets
    features = torch.cat((features, features[0].expand(len(targets), -1)))
    goals = torch.cat((goal, arm_goal))
    actions = torch.cat((action, arm_actions))
    last = None
    for _ in range(epochs):
        for ids in torch.randperm(len(actions), device=labels.device).split(1024):
            mean = policy(features[ids], goals[ids]).tanh()
            loss = F.smooth_l1_loss(mean, actions[ids], beta=.08)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last = loss.detach()
    return float(last)


class CommandSampler:
    """Blend commands at 50 Hz and assign V3 tracking episodes in a fixed proportion."""

    def __init__(self, env, nominal, targets, prior, labels, seed, *, balanced_tasks=False,
                 contact_gait=False, state_reset=None):
        self.state_reset = state_reset
        self.env = env
        self.nominal, self.targets = nominal, targets
        self.twists, self.labels = prior["twist"], labels
        self.rows = torch.arange(env.num_envs, device=env.device)
        self.rng = torch.Generator(device=env.device).manual_seed(seed)
        self.clip = torch.zeros_like(self.rows)
        self.imitation = torch.zeros_like(self.rows, dtype=torch.bool)
        self.assisted = self.imitation.clone()
        self.age = nominal.new_zeros(env.num_envs)
        self.start = nominal.new_zeros((env.num_envs, 6))
        self.end = self.start.clone()
        self.start[:, 3:] = self.end[:, 3:] = nominal
        self.cap = nominal.new_tensor(LIMITS)
        self.contact_gait = contact_gait
        self.task_masks = None
        if balanced_tasks:
            base_end = round(.40 * env.num_envs)
            tcp_end = base_end + max(1, round(.25 * env.num_envs))
            self.task_masks = torch.stack((self.rows < base_end,
                                           (self.rows >= base_end) & (self.rows < tcp_end),
                                           self.rows >= tcp_end), dim=-1)
        self.modes = torch.tensor(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                                   (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)),
                                  device=env.device)

    def sample(self, reset, motion_scale):
        select = reset | (self.age >= 2.4 - 1e-5)
        old = self.command()[0][:, :6]
        n = len(self.rows)
        draws = torch.rand((n, 9), device=self.env.device, generator=self.rng)
        imitate = draws[:, 0] < .45
        if self.task_masks is not None:
            imitate = self.task_masks[:, 0] & (draws[:, 0] < .75)
        if self.contact_gait:
            imitate = torch.zeros_like(imitate)
        self.imitation = torch.where(reset, imitate, self.imitation)
        self.assisted = torch.where(reset, draws[:, 1] < .5, self.assisted)
        choices = (draws[:, 2] * len(self.twists)).long()
        self.clip = torch.where(reset, choices, self.clip)
        if self.task_masks is None:
            mode = self.modes[(draws[:, 3] * len(self.modes)).long()]
        else:
            mode = self.modes[1 + (draws[:, 3] * (len(self.modes) - 1)).long()]
            mode = mode * (~self.task_masks[:, 1, None])
        signed = torch.where(draws[:, 4:7] < .5, -1., 1.)
        magnitude = (.35 + .65 * draws[:, 7:8]) * self.cap
        twist = mode * signed * magnitude * motion_scale
        twist[:, 0].clamp_min_(-.45)
        twist = twist / ((twist / self.cap).norm(dim=-1, keepdim=True) / 1.10).clamp_min(1.)
        target = self.targets[(draws[:, 8] * len(self.targets)).long()]
        if self.task_masks is not None:
            target = torch.where(self.task_masks[:, 0, None], self.nominal, target)
        self.start = torch.where(select[:, None], torch.where(reset[:, None], self.start * 0., old),
                                 self.start)
        self.start[:, 3:] = torch.where(reset[:, None], self.nominal, self.start[:, 3:])
        self.end = torch.where(select[:, None], torch.cat((twist, target), dim=-1), self.end)
        self.age = torch.where(select, 0., self.age)
        if self.state_reset is not None:
            seeded = (reset & (self.state_reset.kind != 0))[:, None]
            seeded_goal = torch.cat((self.state_reset.command, self.nominal.expand(n, -1)), dim=-1)
            self.start = torch.where(seeded, seeded_goal, self.start)
            self.end = torch.where(seeded, seeded_goal, self.end)

    def command(self):
        u = (self.age / 1.2).clamp(0., 1.)[:, None]
        mix = u.square() * (3. - 2. * u)
        command = torch.lerp(self.start, self.end, mix)
        tcp_velocity = (6. * u * (1. - u) / 1.2) * (self.end[:, 3:] - self.start[:, 3:])
        frame = self.env.episode_length_buf.clamp_max(self.twists.shape[1] - 1)
        twist = torch.where(self.imitation[:, None], self.twists[self.clip, frame], command[:, :3])
        tcp = torch.where(self.imitation[:, None], self.nominal, command[:, 3:])
        tcp_velocity = torch.where(self.imitation[:, None], 0., tcp_velocity)
        action = self.labels[self.clip, (frame + 1).clamp_max(self.labels.shape[1] - 1)]
        return torch.cat((twist, tcp, tcp_velocity), dim=-1), action


def yaw_assistance(robot, measured, command, eligible, max_torque, forces, torques, base_id):
    torques[:, 0, 2] = (10. * (command[:, 2] - measured[:, 2])).clamp(-max_torque, max_torque)
    torques[:, 0, 2] *= eligible & (command[:, 2].abs() > .025)
    robot.write_external_wrench_to_sim(forces, torques, body_ids=[base_id])


def mean_before_fall(samples, alive, start_frame=0):
    """Average each trial before its first fall, including early failures."""
    values = torch.stack(samples)
    valid = torch.stack(alive)
    keep = valid.clone()
    keep[:start_frame] = False
    keep = torch.where(keep.any(dim=0), keep, valid)
    totals = values.masked_fill(~keep[..., None], 0.).sum(dim=0)
    return totals / keep.sum(dim=0).clamp_min(1)[:, None]


def validation_rank(result):
    return result.get("evaluation_falls", 0), result["selection_score"]


@torch.no_grad()
def validate(policy, env, nominal, targets, *, balanced_tasks=False, contact_gait=False):
    """Check signed tracking with neither reference targets nor external assistance."""
    commands = nominal.new_tensor(FIXED_COMMANDS)
    cases = torch.cat((commands, commands)) if balanced_tasks else commands
    duration = 7.2 if contact_gait else 4.8
    steps = round(duration / env.step_dt)
    steady_frame = int(1.8 / env.step_dt + 1e-6) + 1
    robot = env.scene["robot"]
    tool = robot.body_names.index(TCP_BODY)
    offset = nominal.new_tensor(TCP_OFFSET).expand(env.num_envs, 3)
    base = robot.body_names.index("BASE_LINK")
    zero = nominal.new_zeros((env.num_envs, 1, 3))
    records = []
    gait = ContactGait(env) if contact_gait else None
    for start in range(0, len(cases), env.num_envs):
        chunk = cases[start:start+env.num_envs]
        count = len(chunk)
        desired = nominal.new_zeros((env.num_envs, 9))
        desired[:, 3:6] = nominal
        goal = desired[:, :3].clone()
        goal[:count] = chunk
        tcp = nominal.expand(env.num_envs, -1).clone()
        ids = torch.arange(start, start + count, device=env.device)
        tcp[:count] = torch.where(
            (ids < len(commands))[:, None], targets[ids * 7 % len(targets)], nominal,
        )
        obs, _ = env.reset()
        robot.write_external_wrench_to_sim(zero, zero, body_ids=[base])
        measurements, alive = [], []
        diagonal_frames = torch.zeros(env.num_envs, device=env.device)
        switches = torch.zeros_like(diagonal_frames)
        if gait is not None:
            gait.transitions.reset(slice(None))
        fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for frame in range(steps):
            time = frame * env.step_dt
            ramp = min(1., time / 1.2)
            desired[:, :3] = goal * (ramp * ramp * (3. - 2. * ramp))
            desired[:, 3:6] = torch.lerp(nominal, tcp, ramp * ramp * (3. - 2. * ramp))
            desired[:, 6:9] = (tcp - nominal) * (6. * ramp * (1. - ramp) / 1.2)
            data = robot.data
            actual = base_twist(data.root_link_quat_w, data.root_link_lin_vel_w, data.root_link_ang_vel_w)[:count]
            tracking = errors(robot, desired, tool, offset)
            measurements.append(torch.column_stack((actual, (actual - chunk).abs(),
                                                    tracking["tcp_pos_m"][:count], tracking["tcp_vel_m_s"][:count])))
            alive.append(~fell[:count])
            obs, _, fall, _, _ = env.step(policy(obs["policy"], desired).tanh())
            fell |= fall
            if gait is not None:
                load, _, active = gait.observe(desired)
                _, confirmed = diagonal_support(load)
                stable, alternate = gait.transitions.update(confirmed, active & ~fell)
                diagonal_frames += stable
                switches += alternate
        averages = mean_before_fall(measurements, alive, steady_frame)
        for target, row, fall in zip(chunk.tolist(), averages.tolist(), fell[:count].tolist()):
            measured, mae, pos, vel = row[:3], row[3:6], row[6], row[7]
            fall = int(fall)
            records.append(dict(command=target, mean=measured, mae=mae, tcp_pos_mae_m=pos,
                                tcp_vel_mae_m_s=vel, falls=fall))
        if gait is not None:
            for row, frames, count_swaps in zip(records[-count:], diagonal_frames[:count].tolist(),
                                                 switches[:count].tolist()):
                row.update(diagonal_loaded_s=frames * env.step_dt, confirmed_swaps=int(count_swaps))
    base_only_records = records[len(commands):]
    records = records[:len(commands)]
    normalized = np.array([row["mae"] for row in records]) / VELOCITY_SCALES
    active = np.abs(np.array(FIXED_COMMANDS)) > 0.
    normalized_speed_error = float(normalized[active].mean())
    inactive_axis_error = float(normalized[~active].mean())
    dynamic = []
    dynamic_commands = [commands[0], commands[19]]
    if contact_gait:
        dynamic_commands.append(nominal.new_tensor(COMBINED_TCP_STRESS))
    for command in dynamic_commands:
        goal = nominal.new_zeros((env.num_envs, 9))
        goal[:, :3] = command
        delta = targets[:min(env.num_envs, len(targets))] - nominal
        indices = torch.arange(env.num_envs, device=env.device) % len(delta)
        delta = delta[indices]
        obs, _ = env.reset()
        robot.write_external_wrench_to_sim(zero, zero, body_ids=[base])
        measurements, alive = [], []
        fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for frame in range(steps):
            time = frame * env.step_dt
            ramp = min(1., time / 1.2)
            s = time * 2. * np.pi / 3.
            goal[:, :3] = command * (ramp * ramp * (3. - 2. * ramp))
            goal[:, 3:6] = nominal + (.5 - .5 * np.cos(s)) * delta
            goal[:, 6:9] = (np.pi / 3. * np.sin(s)) * delta
            tracking = errors(robot, goal, tool, offset)
            measurements.append(torch.stack((tracking["tcp_pos_m"], tracking["tcp_vel_m_s"]), dim=-1))
            alive.append(~fell)
            obs, _, fall, _, _ = env.step(policy(obs["policy"], goal).tanh())
            fell |= fall
        position, velocity = mean_before_fall(measurements, alive).mean(dim=0).tolist()
        dynamic.append(dict(command=command.tolist(), tcp_pos_mae_m=position, tcp_vel_mae_m_s=velocity,
                            falls=int(fell.sum())))
    tcp = float(np.mean([r["tcp_pos_mae_m"] for r in records]))
    result = dict(duration_s=steps * env.step_dt, commands=records, active_axis_mae_normalized=normalized_speed_error,
                  inactive_axis_mae_normalized=inactive_axis_error, dynamic_tcp=dynamic,
                  tcp_pos_mae_m=tcp, falls=sum(r["falls"] for r in records),
                  selection_score=normalized_speed_error + .65 * inactive_axis_error + tcp / .15
                  + sum(r["falls"] for r in records) + sum(r["falls"] for r in dynamic) / env.num_envs)
    if balanced_tasks:
        result["task_evaluations"] = {
            "base_tracking": base_only_records,
            "stationary_tcp": dynamic[0],
            "whole_body": dynamic[1],
        }
    if contact_gait:
        result["evaluation_falls"] = sum(row["falls"] for row in (*records, *base_only_records, *dynamic))
        challenging = active.copy()
        challenging[:, 0] = False
        result["selection_score"] += .7 * float(normalized[challenging].mean())
        result["selection_score"] += float(np.mean([
            row["tcp_pos_mae_m"] / .10 + .25 * row["tcp_vel_mae_m_s"] / .20 for row in dynamic
        ]))
        result["selection_score"] += .5 * sum(row["falls"] for row in base_only_records)
    return result


def train(args, env, policy, prior, labels, nominal, targets, evaluate, payload, stop, status,
          resume=None, state_reset=None):
    robot = env.scene["robot"]
    tool = robot.body_names.index(TCP_BODY)
    base = robot.body_names.index("BASE_LINK")
    offset = nominal.new_tensor(TCP_OFFSET).expand(env.num_envs, 3)
    forces = nominal.new_zeros((env.num_envs, 1, 3))
    torques = torch.zeros_like(forces)
    sampler = CommandSampler(env, nominal, targets, prior, labels, args.seed + 1,
                             balanced_tasks=args.balanced_tasks, contact_gait=args.contact_gait,
                             state_reset=state_reset)
    gait = ContactGait(env) if args.contact_gait else None
    task_weights = None
    if sampler.task_masks is not None:
        task_weights = sampler.task_masks.T.to(nominal.dtype)
        status["task_envs"] = dict(zip(TASK_NAMES, sampler.task_masks.sum(dim=0).tolist()))
    critic = nn.Sequential(nn.Linear(policy.input_contract.obs_dim + 9, 256),
                           nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).to(env.device)
    optimizer = torch.optim.AdamW([{"params": policy.parameters(), "lr": .00017},
                                   {"params": critic.parameters(), "lr": .00075}])
    start_iteration = 0
    previous_seconds = 0.
    if resume is not None:
        start_iteration = resume["iteration"]
        previous_seconds = resume["elapsed_s"]
        critic.load_state_dict(resume["value"])
        optimizer.load_state_dict(resume["optimizer"])
        torch.manual_seed(args.seed + start_iteration)
    if args.actor_lr is not None:
        optimizer.param_groups[0]["lr"] = args.actor_lr
    sample_count = env.num_envs * args.steps
    minibatch_size = args.minibatch_size or max(1024, (sample_count + 6) // 7)
    std = nominal.new_tensor([.075, .08, .08, .075] * 4 + [.055] * 6)
    if args.arm_feedforward_only:
        std[16:] = 1e-5
    origin = nominal.new_zeros((1 if state_reset is None else 3, env.num_envs))
    origin[0].fill_(1.)
    origin_ids = torch.arange(len(origin), device=env.device)[:, None]
    all_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    obs, _ = env.reset()
    previous = nominal.new_zeros((env.num_envs, 22))
    sampler.sample(all_reset, min(1., .65 + .35 * previous_seconds / (55. * 60.)))
    started = monotonic()
    iteration = start_iteration
    best = (float("inf"), float("inf"))
    if args.contact_gait and "best_validation" in payload:
        best = validation_rank(payload["best_validation"])
        payload["elapsed_s"] = previous_seconds
        checkpoint(args.output_dir / "wbc_best.pt", payload, policy, critic, optimizer, start_iteration)
    elif resume is not None and resume.get("best_validation") and not args.contact_gait:
        best = validation_rank(resume["best_validation"])
        publish(args.output_dir / "validation_inherited_best.json", resume["best_validation"])
        shutil.copy2(resume["best_checkpoint"], args.output_dir / "wbc_best.pt")
    next_eval = (int(previous_seconds // (60 * args.eval_every)) + 1) * args.eval_every
    output = args.output_dir
    remaining = args.minutes * 60. - previous_seconds
    status.update(status="benchmark" if args.benchmark_updates else "training",
                  start=datetime.now().astimezone().isoformat(), minibatch_size=minibatch_size,
                  resume_iteration=start_iteration, carryover_s=previous_seconds,
                  estimated_finish=(datetime.now().astimezone() + timedelta(seconds=remaining)).isoformat())
    publish(output / "run.json", status)
    with (output / "progress.jsonl").open("w", buffering=1) as stream:
        while not stop[0]:
            segment_elapsed = monotonic() - started
            if args.benchmark_updates:
                if iteration - start_iteration >= args.benchmark_updates:
                    break
            elif segment_elapsed >= remaining:
                break
            elapsed = (previous_seconds + segment_elapsed) / 60.
            # Command coverage expands without changing the prior clips.
            motion_scale = min(1., .65 + .35 * elapsed / 55.)
            assist = args.assist_torque * max(0., 1. - elapsed / args.assist_minutes)
            imitation_weight = 0. if args.contact_gait else max(.32, .85 - elapsed / 160.)
            samples = defaultdict(list)
            metric_total = nominal.new_zeros(7)
            contact_total = nominal.new_zeros((len(origin), 4))
            task_total = nominal.new_zeros((len(TASK_NAMES), 5)) if task_weights is not None else None
            with torch.no_grad():
                for _ in range(args.steps):
                    desired, target = sampler.command()
                    if state_reset is not None:
                        origin = (state_reset.kind == origin_ids).to(nominal.dtype)
                    inputs = obs["policy"].clone()
                    distribution = torch.distributions.Normal(policy(inputs, desired), std)
                    raw = distribution.sample()
                    action = raw.tanh()
                    tracking = errors(robot, desired, tool, offset)
                    data = robot.data
                    actual = base_twist(data.root_link_quat_w, data.root_link_lin_vel_w, data.root_link_ang_vel_w)
                    velocity_error = (actual - desired[:, :3]).abs()
                    speed = locomotion_reward(actual, desired[:, :3])
                    # Posture and TCP terms cannot pay a standing bonus during a missed motion command.
                    tcp = .95 * torch.exp(-(tracking["tcp_pos_m"] / .067).square())
                    tcp += .28 * torch.exp(-(tracking["tcp_vel_m_s"] / .20).square())
                    gate = torch.exp(-(velocity_error / desired.new_tensor(VELOCITY_SCALES)).square().sum(-1) * .5)
                    height_cost = .50 * ((data.root_link_pos_w[:, 2] - HEIGHT) / .085).square()
                    tilt_cost = .35 * (tracking["base_tilt_rad"] / .28).square()
                    imit = sampler.imitation.clone()
                    prior_error = (action[:, :16] - target[:, :16]).abs().mean(-1)
                    yaw_assistance(robot, actual, desired, sampler.assisted, assist, forces, torques, base)
                    obs, _, fall, timeout, _ = env.step(action)
                    done = fall | timeout
                    reward = speed + (.25 + .75 * gate) * tcp - .55 * gate * prior_error * imit
                    reward -= height_cost + tilt_cost + .14 * (action - previous).square().mean(-1)
                    reward -= .015 * action.square().mean(-1) + 7. * fall
                    if gait is not None:
                        data = robot.data
                        after = base_twist(data.root_link_quat_w, data.root_link_lin_vel_w,
                                           data.root_link_ang_vel_w)
                        tilt = (-data.projected_gravity_b[:, 2]).clamp(-1., 1.).acos()
                        contact_reward, active, stable, alternate, slip = gait.reward(
                            desired, after, done, data.root_link_pos_w[:, 2], tilt,
                        )
                        reward += contact_reward
                        contact_total += origin @ torch.stack(
                            (active, stable, alternate, active * slip), dim=1,
                        ).to(nominal.dtype)
                        if state_reset is not None:
                            state_reset.collect(env, desired, after, sampler.age, stable & (slip < .06))
                    value = critic(torch.cat((inputs, desired), -1)).squeeze(-1)
                    for key, value_tensor in (
                        ("obs", inputs), ("goal", desired), ("raw", raw),
                        ("logp", distribution.log_prob(raw).sum(-1)), ("reward", reward),
                        ("done", done.clone()), ("value", value), ("target", target), ("imit", imit),
                    ):
                        samples[key].append(value_tensor)
                    metric_total += torch.cat((velocity_error.mean(0), torch.stack((
                        tracking["tcp_pos_m"].mean(), tracking["tcp_vel_m_s"].mean(),
                        fall.sum(), torques[:, 0, 2].abs().mean(),
                    ))))
                    if task_total is not None:
                        task_measurement = torch.cat((velocity_error, tracking["tcp_pos_m"][:, None],
                                                      tracking["tcp_vel_m_s"][:, None]), dim=-1)
                        task_total += task_weights @ task_measurement
                    previous = action * (~done)[:, None]
                    sampler.age += env.step_dt
                    sampler.sample(done, motion_scale)
                stack = {key: torch.stack(v) for key, v in samples.items()}
                final_value = critic(torch.cat((obs["policy"], sampler.command()[0]), -1)).squeeze(-1)
                gae = advantages(stack["reward"], stack["value"], stack["done"], final_value)
                returns = (gae + stack["value"]).flatten()
                adv = (gae.flatten() - gae.mean()) / gae.std().clamp_min(1e-6)
                batch = {key: v.flatten(0, 1) for key, v in stack.items()}
            for _ in range(4):
                for ids in torch.randperm(len(adv), device=env.device).split(minibatch_size):
                    goals, inputs = batch["goal"][ids], batch["obs"][ids]
                    mean = policy(inputs, goals)
                    dist = torch.distributions.Normal(mean, std)
                    ratio = (dist.log_prob(batch["raw"][ids]).sum(-1) - batch["logp"][ids]).clamp(-12., 12.).exp()
                    ppo = torch.minimum(ratio * adv[ids], ratio.clamp(.8, 1.2) * adv[ids])
                    value = critic(torch.cat((inputs, goals), -1)).squeeze(-1)
                    loss = -ppo.mean() + .04 * F.mse_loss(value, returns[ids])
                    if imitation_weight:
                        imitation = F.smooth_l1_loss(mean[:, :16].tanh(), batch["target"][ids, :16],
                                                      beta=.09, reduction="none").mean(-1)
                        loss += imitation_weight * (imitation * batch["imit"][ids]).mean()
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("Nonfinite WBC PPO loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 1.)
                    optimizer.step()
            iteration += 1
            elapsed_s = previous_seconds + monotonic() - started
            payload["elapsed_s"] = elapsed_s
            vx, vy, yaw, tcp_pos, tcp_vel, falls, force = metric_total.tolist()
            report = dict(
                iteration=iteration, elapsed_s=elapsed_s, motion_scale=motion_scale,
                assist_cap_nm=assist, assist_mean_nm=force / args.steps, imitation_weight=imitation_weight,
                reward_mean=float(batch["reward"].mean()), vx_mae_m_s=vx / args.steps,
                vy_mae_m_s=vy / args.steps, yaw_mae_rad_s=yaw / args.steps,
                tcp_pos_mae_m=tcp_pos / args.steps, tcp_vel_mae_m_s=tcp_vel / args.steps,
                fall_terminations=int(falls),
            )
            if task_total is not None:
                values = (task_total / (task_weights.sum(1, keepdim=True) * args.steps)).tolist()
                fields = ("vx_mae_m_s", "vy_mae_m_s", "yaw_mae_rad_s", "tcp_pos_mae_m", "tcp_vel_mae_m_s")
                report["tasks"] = {name: dict(zip(fields, v)) for name, v in zip(TASK_NAMES, values)}
            if gait is not None:
                active, diagonal, swaps, slip = contact_total.sum(0).tolist()
                report.update(diagonal_loaded_fraction=diagonal / max(active, 1.),
                              confirmed_swaps=int(swaps), loaded_lateral_slip_m_s=slip / max(active, 1.))
                if state_reset is not None:
                    names = ("standing", "reference", "sim_pool")
                    report["reset_counts"] = dict(zip(names, state_reset.reset_counts.tolist()))
                    report["pool_size"] = state_reset.pool_size
                    report["contact_by_reset"] = {
                        name: dict(active_steps=int(n), diagonal_loaded_fraction=d / max(n, 1.),
                                   confirmed_swaps=int(s), loaded_lateral_slip_m_s=l / max(n, 1.))
                        for name, (n, d, s, l) in zip(names, contact_total.tolist())
                    }
            stream.write(json.dumps(report, allow_nan=False) + "\n")
            if iteration == start_iteration + 1 or iteration % 25 == 0:
                checkpoint(output / "wbc_latest.pt", payload, policy, critic, optimizer, iteration)
            if not args.benchmark_updates and elapsed_s / 60. >= next_eval:
                result = evaluate(policy)
                result["iteration"] = iteration
                publish(output / f"validation_{int(next_eval):03d}m.json", result)
                rank = validation_rank(result)
                if rank < best:
                    best = rank
                    payload["best_validation"] = result
                    checkpoint(output / "wbc_best.pt", payload, policy, critic, optimizer, iteration)
                if next_eval % 60 == 0:
                    checkpoint(output / f"wbc_{int(next_eval):03d}m.pt",
                               payload, policy, critic, optimizer, iteration)
                next_eval += args.eval_every
                obs, _ = env.reset()
                sampler.sample(all_reset, motion_scale)
                previous.zero_()
                if gait is not None:
                    gait.transitions.reset(all_reset)
        checkpoint(output / "wbc_latest.pt", payload, policy, critic, optimizer, iteration)
    if not stop[0] and not args.benchmark_updates:
        result = evaluate(policy)
        result["iteration"] = iteration
        publish(output / "validation.json", result)
        if validation_rank(result) < best:
            payload["best_validation"] = result
            checkpoint(output / "wbc_best.pt", payload, policy, critic, optimizer, iteration)
            checkpoint(output / "wbc_latest.pt", payload, policy, critic, optimizer, iteration)


def load_resume(path, expected, minutes):
    resume = torch.load(path, map_location="cpu", weights_only=True)
    keys = ("command_version", "command_fields", "policy_cfg", "action_scales",
            "initial_joint_pos", "prior_sha256", "seed")
    mismatch = [key for key in keys if resume.get(key) != expected[key]]
    if mismatch:
        raise ValueError(f"Incompatible WBC checkpoint fields: {mismatch}")
    if "elapsed_s" not in resume:
        with (path.parent / "progress.jsonl").open() as log:
            for line in log:
                row = json.loads(line)
                if row["iteration"] == resume["iteration"]:
                    resume["elapsed_s"] = row["elapsed_s"]
                    break
    if not 0 <= resume.get("elapsed_s", -1) < minutes * 60.:
        raise ValueError("Resume requires the checkpoint training time and a larger total budget")
    best_path = path.with_name("wbc_best.pt")
    best_validation = resume.pop("best_validation", None)
    if best_path.is_file():
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        if all(best.get(key) == expected[key] for key in keys) and best["iteration"] <= resume["iteration"]:
            best_validation = best.get("best_validation", best_validation)
            if not best_validation or best_validation["iteration"] != best["iteration"]:
                best_validation = next((
                    value for path in sorted(best_path.parent.glob("validation*.json"))
                    if (value := json.loads(path.read_text())).get("iteration") == best["iteration"]
                ), None)
            if best_validation is not None:
                resume["best_validation"] = best_validation
                resume["best_checkpoint"] = best_path
    return resume


def run(args):
    torch.manual_seed(args.seed)
    prior, spec, manifest = load_prior(args.prior, args.device, reference_resets=args.rsi_fraction > 0.)
    nominal, targets, arm_joints = reachable_targets(args.seed, count=768, default_pose=spec.default_joint_pos,
                                                      base_height=HEIGHT, return_joints=True)
    _, test_targets = reachable_targets(args.seed + 1000, count=256, default_pose=spec.default_joint_pos,
                                        base_height=HEIGHT)
    nominal, targets, arm_joints, test_targets = (
        torch.as_tensor(x, dtype=torch.float32, device=args.device)
        for x in (nominal, targets, arm_joints, test_targets)
    )
    state_reset = None
    pool_metadata = {}
    if args.rsi_fraction:
        state_reset = WbcReset(prior, nominal, args.num_envs, args.rsi_fraction, args.seed + 3,
                               balanced_tasks=args.balanced_tasks, use_pool=args.pspi)
        if args.pspi_seed_pool is not None:
            states, sha = load_physical_states(args.pspi_seed_pool, manifest["references_sha256"], args.device)
            state_reset.seed_pool(states)
            pool_metadata = dict(pspi_seed_pool=str(args.pspi_seed_pool.resolve()),
                                 pspi_seed_states=len(states), pspi_seed_sha256=sha)

    def make_env(count, seed, *, training=False):
        def configure_env(cfg):
            configure(cfg, spec)
            if args.contact_gait:
                configure_wheel_loads(cfg)
            if training and state_reset is not None:
                state_reset.configure(cfg)

        return make_environment(count, seed, args.device, configure=configure_env)

    env, action_scales = make_env(args.num_envs, args.seed, training=True)
    evaluation_env = None

    def evaluate(policy):
        nonlocal evaluation_env
        if args.num_envs <= 96 and state_reset is None:
            return validate(policy, env, nominal, test_targets, balanced_tasks=args.balanced_tasks,
                            contact_gait=args.contact_gait)
        if evaluation_env is None:
            evaluation_env, _ = make_env(48, args.seed + 2000)
        return validate(policy, evaluation_env, nominal, test_targets,
                        balanced_tasks=args.balanced_tasks, contact_gait=args.contact_gait)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    stop = [False]

    def request_stop(_signum, _frame):
        stop[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    status = dict(status="loading_checkpoint" if args.resume_from else "pretraining",
                  minutes=args.minutes, seed=args.seed, num_envs=args.num_envs,
                  steps=args.steps, prior=str(args.prior.resolve()), balanced_tasks=args.balanced_tasks,
                  prior_sha256=manifest["references_sha256"], prior_clips=manifest["clips"],
                  pretrain_epochs=args.pretrain_epochs, command_fields=FIELDS,
                  max_command=LIMITS, min_forward_speed=-.45,
                  nominal_tcp_body_m=nominal.tolist(), tcp_target_lower_m=targets.min(0).values.tolist(),
                  tcp_target_upper_m=targets.max(0).values.tolist(),
                  assist_minutes=args.assist_minutes, assist_torque_nm=args.assist_torque,
                  contact_gait=args.contact_gait, arm_feedforward_only=args.arm_feedforward_only,
                  rsi_fraction=args.rsi_fraction, pspi=args.pspi, actor_lr_override=args.actor_lr,
                  rsi_candidate_frames=0 if state_reset is None else state_reset.reference_count)
    status.update(pool_metadata)
    meta = args.output_dir / "run.json"
    if args.resume_from:
        status["resumed_from"] = str(args.resume_from.resolve())
    publish(meta, status)
    try:
        scales = nominal.new_tensor(action_scales)
        labels = action_targets(prior, spec, scales)
        cfg = replace(policy_config(), goal_interface=VERSION, goal_term_sizes=(1, 1, 1, 3, 3),
                      goal_term_scale=(*LIMITS, .45, .20))
        policy = PriorPolicy(cfg, arm_feedforward_only=args.arm_feedforward_only).to(args.device)
        payload = dict(command_version=VERSION, command_fields=FIELDS, policy_cfg=asdict(cfg),
                       policy_to_motor="tanh", action_scales=action_scales,
                       initial_joint_pos=spec.default_joint_pos, initial_base_height=HEIGHT,
                       nominal_tcp_body_m=nominal.tolist(), prior_sha256=manifest["references_sha256"],
                       uses_demonstrations=True, seed=args.seed)
        payload.update(balanced_tasks=args.balanced_tasks, contact_gait=args.contact_gait,
                       arm_feedforward_only=args.arm_feedforward_only,
                       rsi_fraction=args.rsi_fraction, pspi=args.pspi, actor_lr_override=args.actor_lr)
        payload.update(pool_metadata)
        resume = None
        if args.resume_from:
            resume = load_resume(args.resume_from, payload, args.minutes)
            policy.load_state_dict(resume["policy"])
            payload["resumed_from"] = status["resumed_from"]
            if "best_validation" in resume and not args.contact_gait:
                payload["best_validation"] = resume["best_validation"]
            if (args.balanced_tasks or args.contact_gait) and not args.benchmark_updates and not stop[0]:
                result = evaluate(policy)
                result["iteration"] = resume["iteration"]
                publish(args.output_dir / "validation_resumed.json", result)
                if args.contact_gait:
                    payload["best_validation"] = result
        else:
            calibrated_arm = fit_arm_feedforward(policy, spec, nominal, targets, arm_joints, scales)
            labels[..., 16:] = calibrated_arm[0]
            optimizer = torch.optim.AdamW(policy.parameters(), lr=.001)
            loss = pretrain(policy, optimizer, prior, spec, labels, nominal, targets, calibrated_arm[1:],
                            args.pretrain_epochs)
            status["pretrain_last_batch_loss"] = loss
            first = evaluate(policy)
            first["iteration"] = 0
            publish(args.output_dir / "validation_pretrain.json", first)
            if args.contact_gait:
                payload["best_validation"] = first
        if not stop[0]:
            train(args, env, policy, prior, labels, nominal, targets, evaluate, payload,
                  stop, status, resume, state_reset)
        status["status"] = "interrupted" if stop[0] else "complete"
    except BaseException:
        status["status"] = "failed"
        raise
    finally:
        status["end"] = datetime.now().astimezone().isoformat()
        publish(meta, status)
        if evaluation_env is not None:
            evaluation_env.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=480.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=96)
    parser.add_argument("--balanced-tasks", action="store_true",
                        help="Allocate envs to base, stationary TCP, and combined tracking tasks.")
    parser.add_argument("--contact-gait", action="store_true",
                        help="Replace timed action imitation with measured wheel support and slip rewards.")
    parser.add_argument("--rsi-fraction", type=float, default=0.,
                        help="Probability of a seeded rather than standing reset for locomotion envs.")
    parser.add_argument("--pspi", action="store_true",
                        help="Progressively replace some RSI resets with qualified simulated states.")
    parser.add_argument("--pspi-seed-pool", type=Path,
                        help="Optional verified CPU MuJoCo state pool to seed PSPI.")
    parser.add_argument("--arm-feedforward-only", action="store_true",
                        help="Hold the arm output at its calibrated feedforward during locomotion tuning.")
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--minibatch-size", type=int, default=0,
                        help="PPO minibatch size, or 0 to use about seven minibatches per epoch.")
    parser.add_argument("--actor-lr", type=float, help="Override only the PPO actor learning rate.")
    parser.add_argument("--resume-from", type=Path, help="Resume actor, critic and optimizer in a new run.")
    parser.add_argument("--benchmark-updates", type=int, default=0,
                        help="Run a fixed number of PPO updates from a checkpoint without evaluation.")
    parser.add_argument("--pretrain-epochs", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--assist-torque", type=float, default=2.5)
    parser.add_argument("--assist-minutes", type=float, default=65.)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.minutes, args.num_envs, args.steps, args.eval_every,
           args.pretrain_epochs, args.assist_minutes) <= 0 or not np.isfinite(
               [args.minutes, args.assist_minutes, args.assist_torque]).all() or args.assist_torque < 0:
        parser.error("Training, evaluation and fade budgets must be positive. Assistance can be zero.")
    if not 0. <= args.rsi_fraction <= 1. or (args.rsi_fraction and not args.contact_gait):
        parser.error("--rsi-fraction must be between 0 and 1 and requires --contact-gait")
    if args.pspi and not args.rsi_fraction:
        parser.error("--pspi requires a positive --rsi-fraction")
    if args.pspi_seed_pool is not None and not args.pspi:
        parser.error("--pspi-seed-pool requires --pspi")
    if args.actor_lr is not None and (not np.isfinite(args.actor_lr) or args.actor_lr <= 0.):
        parser.error("--actor-lr must be a finite positive rate")
    if args.num_envs * args.steps < 2:
        parser.error("PPO requires at least two transitions")
    if args.balanced_tasks and args.num_envs < 3:
        parser.error("Balanced task sampling requires at least three environments")
    if min(args.minibatch_size, args.benchmark_updates) < 0 or (
        args.benchmark_updates and args.resume_from is None
    ):
        parser.error("Benchmarking needs --resume-from and nonnegative update and minibatch settings")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
