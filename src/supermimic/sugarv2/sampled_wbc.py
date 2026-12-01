"""Train a standing-reach and low-speed M1 controller from sampled commands."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import signal
from time import monotonic

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from torch import nn
from torch.nn import functional as F

from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg
from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse, quat_mul, yaw_quat
from supermimic.policy.nets import Policy, PolicyCfg
from supermimic.robots.mjlab_assets import load_robot_spec_model
from supermimic.robots.spec import M1_ARM_JOINTS, get_robot_spec
from supermimic.sugarv2 import ground_wbc
from supermimic.sugarv2.control import TCP_BODY, TCP_OFFSET
from supermimic.sugarv2.online import advantages, checkpoint
from supermimic.sugarv2.wbc import relative_tcp_velocity

VERSION = "m1_sampled_near_tcp_v1"
PROFILE = "dataset_carry"
STAND_HEIGHT = .39
MAX_TWIST = (.26, .07, .22)
TWIST_SCALES = (.10, .045, .12)  # m/s, m/s, rad/s
TWIST_WEIGHTS = (1.25, .45, 1.15)
FIELDS = ("vx_heading", "vy_heading", "wz", "tcp_x_body", "tcp_y_body", "tcp_z_body",
          "tcp_vx_body", "tcp_vy_body", "tcp_vz_body")


def reachable_targets(seed, count=512, *, default_pose=None, base_height=STAND_HEIGHT,
                      return_joints=False):
    """Sample compact arm configurations at a fixed upright base pose."""
    model = load_robot_spec_model("m1_piper")
    data = mujoco.MjData(model)
    spec = get_robot_spec("m1_piper", m1_pose_profile=PROFILE)
    qadr = np.array([model.joint(name).qposadr[0] for name in spec.joint_names])
    arm = np.array([model.joint(name).qposadr[0] for name in M1_ARM_JOINTS])
    default_pose = np.asarray(spec.default_joint_pos if default_pose is None else default_pose)
    q0 = default_pose[[spec.joint_names.index(name) for name in M1_ARM_JOINTS]]
    ranges = np.array([model.joint(name).range for name in M1_ARM_JOINTS])
    body = model.body(TCP_BODY).id
    # MuJoCo's compiled URDF model carries robot collision meshes. The
    # simulator supplies the floor separately.
    floor_margin = .16

    def geometry(joints):
        data.qpos[arm] = joints
        mujoco.mj_forward(model, data)
        point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ TCP_OFFSET
        contacts = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in data.contact if c.dist < -.001}
        return point, contacts

    data.qpos[:7] = [0., 0., base_height, 1., 0., 0., 0.]
    data.qpos[qadr] = default_pose
    nominal_world, rest_contacts = geometry(q0)
    rng = np.random.default_rng(seed)
    half_range = np.array([.18, .23, .25, .20, .13, .12])
    points = []
    joints = []
    configuration_count = count * 8
    for sample in rng.uniform(-half_range, half_range, (configuration_count, 6)):
        target = q0 + sample
        if np.any(target < ranges[:, 0] + .03) or np.any(target > ranges[:, 1] - .03):
            continue
        point, contacts = geometry(target)
        if (np.linalg.norm(point - nominal_world) > .115 or point[2] < floor_margin
                or contacts - rest_contacts):
            continue
        _, middle_contacts = geometry(q0 + .5 * sample)
        if middle_contacts - rest_contacts:
            continue
        points.append(point - data.qpos[:3])
        joints.append(target)
        if len(points) == count:
            break
    if len(points) != count:
        raise ValueError(f"Sampled only {len(points)} of {count} requested standing-reach poses")
    result = (nominal_world - data.qpos[:3], np.asarray(points))
    return (*result, np.asarray(joints)) if return_joints else result


class Sampler:
    def __init__(self, nominal, targets, num_envs, device, seed, max_twist=MAX_TWIST):
        self.nominal = torch.tensor(nominal, device=device, dtype=torch.float32)
        self.targets = torch.tensor(targets, device=device, dtype=torch.float32)
        self.start = self.nominal.expand(num_envs, -1).clone()
        self.target = self.start.clone()
        self.twist_start = torch.zeros_like(self.start)
        self.twist = torch.zeros_like(self.start)
        self.age = torch.full((num_envs,), 3., device=device)
        self.move = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.max_twist = self.start.new_tensor(max_twist)
        self.rng = torch.Generator(device=device).manual_seed(seed)

    def reset(self, reset, motion_scale, force_motion=None):
        """Reset completed episodes, and smoothly resample commands every 2.4 s."""
        command = self.command()
        old = self.age >= 2.4 - 1e-5
        select = old | reset
        if not bool(select.any()):
            return
        count = int(select.sum())
        fresh = reset[select, None]
        self.start[select] = torch.where(fresh, self.nominal, command[select, 3:6])
        self.twist_start[select] = torch.where(fresh, 0., command[select, :3])
        ids = torch.randint(len(self.targets), (count,), device=self.age.device, generator=self.rng)
        self.target[select] = self.targets[ids]
        random = torch.rand((count, 4), device=self.age.device, generator=self.rng)
        self.move[select] = random[:, 3] >= .30 if force_motion is None else force_motion
        self.twist[select] = (2 * random[:, :3] - 1) * self.max_twist * motion_scale * self.move[select, None]
        self.age[select] = 0.

    def command(self):
        duration = 1.2
        u = (self.age / duration).clamp(0., 1.)[:, None]
        blend = u.square() * (3. - 2. * u)
        rate = 6. * u * (1. - u) / duration
        return torch.cat((torch.lerp(self.twist_start, self.twist, blend),
                          torch.lerp(self.start, self.target, blend),
                          rate * (self.target - self.start)), dim=-1)


def environment_config(num_envs, seed):
    # Reuse the M1 scene, action manager, observations and fall termination.
    args = SuperMimicEnvCfgArgs(
        npz_files=[], robot_name="m1_piper", task_name="world_point_reach",
        m1_pose_profile=PROFILE, num_envs=num_envs, history_length=5, obs_noise=False,
        reset_noise=False, domain_randomization=False, action_noise_std=0.,
        episode_length_s=8., velocity_fall_tilt_deg=45., m1_fall_height=.23,
        record_transitions=False, seed=seed,
    )
    cfg = make_env_cfg(args)
    cfg.commands = {}
    cfg.rewards = {}
    del cfg.observations["goal"]
    cfg.scene.entities["robot"].init_state.pos = (0., 0., STAND_HEIGHT)
    action = cfg.actions["mixed"]
    action.action_scales = tuple(9. if name.endswith("FOOT_JOINT") else
                                 .55 if name.startswith("piper_x") else .34
                                 for name in action.joint_names)
    return cfg


def make_environment(num_envs, seed, device, *, configure=None):
    cfg = environment_config(num_envs, seed)
    if configure is not None:
        configure(cfg)
    configure_torch_backends()
    return ManagerBasedRlEnv(cfg, device=device), cfg.actions["mixed"].action_scales


def policy_config():
    return PolicyCfg(
        encoder_hidden=(128, 128), decoder_hidden=(256, 192, 128), latent_dim=32, history=5,
        num_joints=22, goal_interface=VERSION, goal_dim=len(FIELDS),
        goal_term_sizes=(3, 3, 3), goal_term_scale=(.22, .40, .22),
    )


def base_twist(quat, linear, angular):
    """Planar velocity in the heading frame and angular speed about world Z."""
    planar = quat_apply_inverse(yaw_quat(quat), linear)[:, :2]
    return torch.cat((planar, angular[:, 2:3]), dim=-1)


def errors(robot, command, tool_id, offset, *, wrist=None):
    data = robot.data
    base, quat = data.root_link_pos_w, data.root_link_quat_w
    linear, angular = data.root_link_lin_vel_w, data.root_link_ang_vel_w
    lever = quat_apply(data.body_link_quat_w[:, tool_id], offset)
    tcp = data.body_link_pos_w[:, tool_id] + lever
    tcp_lin = data.body_link_lin_vel_w[:, tool_id] + torch.cross(
        data.body_link_ang_vel_w[:, tool_id], lever, dim=-1)
    tcp_pos = quat_apply_inverse(quat, tcp - base)
    tcp_vel = relative_tcp_velocity(base, quat, linear, angular, tcp, tcp_lin)
    twist_error = base_twist(quat, linear, angular) - command[:, :3]
    result = {
        "tcp_pos_m": (tcp_pos - command[:, 3:6]).norm(dim=-1),
        "tcp_vel_m_s": (tcp_vel - command[:, 6:9]).norm(dim=-1),
        "base_vx_m_s": twist_error[:, 0].abs(),
        "base_vy_m_s": twist_error[:, 1].abs(),
        "base_xy_vel_m_s": twist_error[:, :2].norm(dim=-1),
        "yaw_rate_rad_s": twist_error[:, 2].abs(),
        "base_height_m": (base[:, 2] - (STAND_HEIGHT if wrist is None else ground_wbc.HEIGHT_REFERENCE)).abs(),
        "base_tilt_rad": (-data.projected_gravity_b[:, 2]).clamp(-1., 1.).acos(),
    }
    if wrist is not None:
        expected = quat_mul(quat, wrist.expand_as(quat))
        alignment = (data.body_link_quat_w[:, tool_id] * expected).sum(dim=-1).abs()
        result["tcp_orientation_rad"] = 2. * alignment.clamp_max(1.).acos()
        result["base_tilt_rad"] = (result["base_tilt_rad"] - ground_wbc.PITCH).abs()
        result["tcp_floor_depth_m"] = F.relu(.020 - tcp[:, 2])
    return result


POSE_REWARD_SCALES = {
    "tcp_pos_m": (.08, 3.), "tcp_vel_m_s": (.28, .8),
    "base_height_m": (.07, .55), "base_tilt_rad": (.22, .8),
}
LEGACY_TWIST_REWARD_SCALES = {"base_xy_vel_m_s": (.14, 2.), "yaw_rate_rad_s": (.25, .8)}
GROUND_POSE_REWARD_SCALES = {
    **POSE_REWARD_SCALES, "tcp_pos_m": (.027, 4.), "tcp_vel_m_s": (.12, .8),
    "base_height_m": (.045, .55), "tcp_orientation_rad": (.13, 1.6),
}


def twist_reward(axis_error, scales, weights):
    """Huber penalty on independently normalized speed errors."""
    magnitude = (axis_error / scales).abs()
    quadratic = magnitude.clamp_max(1.)
    penalty = .5 * quadratic.square() + F.relu(magnitude - 1.)
    return 2.8 - (weights * penalty).sum(dim=-1)


def objective(tracking, action, previous, fall, twist_parameters):
    pose_scales = GROUND_POSE_REWARD_SCALES if "tcp_orientation_rad" in tracking else POSE_REWARD_SCALES
    score = sum(weight / (1 + (tracking[name] / scale).square())
                for name, (scale, weight) in pose_scales.items())
    if twist_parameters is None:
        score += sum(weight / (1 + (tracking[name] / scale).square())
                     for name, (scale, weight) in LEGACY_TWIST_REWARD_SCALES.items())
    else:
        axis_error = torch.stack((tracking["base_vx_m_s"], tracking["base_vy_m_s"],
                                  tracking["yaw_rate_rad_s"]), dim=-1)
        score += twist_reward(axis_error, *twist_parameters)
    floor_cost = 30. * tracking.get("tcp_floor_depth_m", 0.)
    return score - floor_cost - .11 * (action - previous).square().mean(-1) - .025 * action.square().mean(-1) - 5. * fall


@torch.no_grad()
def validate_twist(policy, env, nominal):
    """Measure signed response to individual axes and combined commands."""
    commands = [(0., 0., 0.)]
    for axis, magnitude in enumerate(MAX_TWIST):
        for fraction in (-1., -.5, .5, 1.):
            target = [0., 0., 0.]
            target[axis] = fraction * magnitude
            commands.append(tuple(target))
    commands.extend(((.15, 0., .15), (.15, 0., -.15), (.15, .04, .15)))
    desired = torch.zeros((len(commands), len(FIELDS)), device=env.device)
    desired[:, 3:6] = desired.new_tensor(nominal)
    targets = desired.new_tensor(commands)
    robot = env.scene["robot"]
    tool = robot.body_names.index(TCP_BODY)
    offset = desired.new_tensor(TCP_OFFSET).expand(len(commands), -1)
    obs, _ = env.reset()
    responses = []
    tcp_errors = []
    falls = torch.zeros(len(commands), dtype=torch.int32, device=env.device)
    for step in range(round(5. / env.step_dt)):
        t = (step + 1) * env.step_dt
        u = min(t / 1.2, 1.)
        desired[:, :3] = targets * (u * u * (3. - 2. * u))
        obs, _, fall, _, _ = env.step(policy(obs["policy"], desired).tanh())
        falls += fall
        if t > 2.:
            data = robot.data
            responses.append(base_twist(data.root_link_quat_w, data.root_link_lin_vel_w,
                                        data.root_link_ang_vel_w))
            tcp_errors.append(errors(robot, desired, tool, offset)["tcp_pos_m"])
    response = torch.stack(responses)
    return [
        {"command": command, "measured_mean": mean, "mae": mae,
         "tcp_pos_mae_m": tcp, "fall_terminations": count}
        for command, mean, mae, tcp, count in zip(
            commands, response.mean(dim=0).tolist(), (response - targets).abs().mean(dim=0).tolist(),
            torch.stack(tcp_errors).mean(dim=0).tolist(), falls.tolist(),
        )
    ]


@torch.no_grad()
def validate_ground_height(policy, env, nominal):
    heights = (.032, .055, .09, .140)
    world = np.array([(x, 0., z) for x in (.700, .715, .725, .740) for z in heights])
    body = ground_wbc.BASE_ROTATION.inv().apply(world - (0., 0., ground_wbc.HEIGHT_REFERENCE))
    desired = torch.zeros((env.num_envs, len(FIELDS)), device=env.device)
    settled_targets = desired.new_tensor(body)
    start = desired.new_tensor(nominal)
    robot = env.scene["robot"]
    tool = robot.body_names.index(TCP_BODY)
    offset = desired.new_tensor(TCP_OFFSET).expand(env.num_envs, -1)
    wrist = desired.new_tensor(ground_wbc.WRIST_BODY)
    obs, _ = env.reset()
    observations = []
    falls = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    for i in range(200):
        u = min(i * env.step_dt / 1.2, 1.)
        desired[:, 3:6] = torch.lerp(start, settled_targets, u * u * (3. - 2. * u))
        desired[:, 6:9] = (settled_targets - start) * (6. * u * (1. - u) / 1.2)
        obs, _, fall, _, _ = env.step(policy(obs["policy"], desired).tanh())
        falls += fall
        if i >= 100:
            err = errors(robot, desired, tool, offset, wrist=wrist)
            data = robot.data
            tcp = data.body_link_pos_w[:, tool] + quat_apply(data.body_link_quat_w[:, tool], offset)
            observations.append(torch.stack((err["tcp_pos_m"], err["tcp_orientation_rad"], tcp[:, 2])))
    means = torch.stack(observations).mean(dim=0).T.tolist()
    return [
        {"nominal_world_x_m": float(x), "nominal_world_z_m": float(z), "position_mae_m": mae,
         "orientation_mae_rad": angle, "measured_world_z_m": measured_z, "falls": fall}
        for (x, _, z), (mae, angle, measured_z), fall in zip(world, means, falls.tolist())
    ]


def validate(policy, args):
    ground = getattr(args, "workspace", "standing") == "ground"
    target_fn = ground_wbc.reachable_targets if ground else reachable_targets
    max_twist = ground_wbc.MAX_TWIST if ground else MAX_TWIST
    nominal, targets = target_fn(args.seed + 1000, count=128)
    env, _ = make_environment(
        16, args.seed + 2000, args.device, configure=ground_wbc.configure if ground else None,
    )
    try:
        robot = env.scene["robot"]
        tool = robot.body_names.index(TCP_BODY)
        offset = torch.tensor(TCP_OFFSET, device=args.device).expand(env.num_envs, -1)
        wrist = offset.new_tensor(ground_wbc.WRIST_BODY) if ground else None
        summary = {}
        for label, moving in (("standing_reach", False), ("walking_reach", True)):
            sampler = Sampler(nominal, targets, env.num_envs, args.device, args.seed + 3000, max_twist)
            obs, _ = env.reset()
            done = torch.ones(env.num_envs, dtype=torch.bool, device=args.device)
            sums = defaultdict(float)
            peaks = defaultdict(float)
            fall_count = 0
            with torch.no_grad():
                for _ in range(240):
                    sampler.reset(done, 1., force_motion=moving)
                    desired = sampler.command()
                    tracking = errors(robot, desired, tool, offset, wrist=wrist)
                    for name, val in tracking.items():
                        sums[name] += float(val.mean())
                        peaks[name] = max(peaks[name], float(val.max()))
                    action = policy(obs["policy"], desired).tanh()
                    obs, _, fall, timeout, _ = env.step(action)
                    done = fall | timeout
                    fall_count += int(fall.sum())
                    sampler.age += env.step_dt
            summary[label] = {"envs": env.num_envs, "seconds_per_env": 240 * env.step_dt,
                              "fall_terminations": fall_count,
                              "mean": {name: val / 240 for name, val in sums.items()},
                              "max": dict(peaks)}
        if ground:
            summary["fixed_ground_height"] = validate_ground_height(policy, env, nominal)
        else:
            summary["fixed_twist"] = validate_twist(policy, env, nominal)
        return summary
    finally:
        env.close()


def train_loop(args, env, nominal, targets, action_scales, policy, stop, resume=None, prior=None):
    device = args.device
    robot = env.scene["robot"]
    tool = robot.body_names.index(TCP_BODY)
    offset = torch.tensor(TCP_OFFSET, device=device).expand(env.num_envs, -1)
    ground = args.workspace == "ground"
    wrist = offset.new_tensor(ground_wbc.WRIST_BODY) if ground else None
    max_twist = ground_wbc.MAX_TWIST if ground else MAX_TWIST
    start_iteration = 0 if resume is None else resume["iteration"]
    sampler = Sampler(nominal, targets, env.num_envs, device, args.seed + 1 + start_iteration, max_twist)
    critic = nn.Sequential(nn.Linear(policy.input_contract.obs_dim + len(FIELDS), 256),
                           nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).to(device)
    optimizer = torch.optim.AdamW([
        {"params": policy.parameters(), "lr": .0003},
        {"params": critic.parameters(), "lr": .0008},
    ])
    if resume is not None:
        policy.load_state_dict(resume["policy"])
        critic.load_state_dict(resume["value"])
        optimizer.load_state_dict(resume["optimizer"])
        torch.manual_seed(args.seed + start_iteration)
    obs, _ = env.reset()
    done = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    sampler.reset(done, args.motion_scale if args.motion_scale is not None else .20)
    previous = torch.zeros((env.num_envs, 22), device=device)
    std = .045 if ground else .14
    twist_parameters = None
    if args.twist_reward == "huber":
        twist_parameters = (previous.new_tensor(TWIST_SCALES), previous.new_tensor(TWIST_WEIGHTS))
    latest = args.output_dir / "wbc_latest.pt"
    payload = {"command_version": VERSION, "command_fields": FIELDS, "policy_cfg": asdict(policy.cfg),
               "policy_to_motor": "tanh", "action_scales": action_scales, "initialization": "random",
               "uses_demonstrations": False, "seed": args.seed, "twist_reward": args.twist_reward,
               "motion_scale": args.motion_scale, "workspace": args.workspace}
    if resume is not None:
        payload.update(resumed_from=str(args.resume_from.resolve()), resume_iteration=start_iteration)
    if prior is not None:
        payload["ground_prior"] = {key: value.cpu() for key, value in prior.state_dict().items()}

    def action_mean(obs, goal):
        output = policy(obs, goal)
        return output if prior is None else prior(goal) + .50 * output

    start = monotonic()
    next_snapshot = 20
    iteration = start_iteration
    with (args.output_dir / "progress.jsonl").open("w", buffering=1) as progress:
        while not stop[0] and (iteration == start_iteration or monotonic() - start < args.minutes * 60):
            samples = defaultdict(list)
            diagnostics = defaultdict(float)
            falls = 0
            with torch.no_grad():
                motion_scale = args.motion_scale if args.motion_scale is not None else min(
                    1., .20 + (monotonic() - start) / 900.)
                for _ in range(args.steps):
                    goal = sampler.command()
                    obs_policy = obs["policy"].clone()
                    tracking = errors(robot, goal, tool, offset, wrist=wrist)
                    value = critic(torch.cat((obs_policy, goal), dim=-1)).squeeze(-1)
                    dist = torch.distributions.Normal(action_mean(obs_policy, goal), std)
                    raw = dist.sample()
                    action = raw.tanh()
                    obs, _, fall, timeout, _ = env.step(action)
                    reward = objective(tracking, action, previous, fall, twist_parameters)
                    done = fall | timeout
                    previous = action * (~done)[:, None]
                    sampler.age += env.step_dt
                    sampler.reset(done, motion_scale)
                    falls += int(fall.sum())
                    for name, val in tracking.items():
                        diagnostics[name] += float(val.mean())
                    for name, tensor in (("obs", obs_policy), ("goal", goal), ("raw", raw),
                                         ("logp", dist.log_prob(raw).sum(-1)), ("value", value),
                                         ("reward", reward), ("done", done.clone())):
                        samples[name].append(tensor)
                final_g = sampler.command()
                final_v = critic(torch.cat((obs["policy"], final_g), dim=-1)).squeeze(-1)
                stack = {name: torch.stack(items) for name, items in samples.items()}
                gae = advantages(stack["reward"], stack["value"], stack["done"], final_v)
                returns = (gae + stack["value"]).flatten()
                adv = (gae.flatten() - gae.mean()) / gae.std().clamp_min(1e-6)
                batch = {name: items.flatten(0, 1) for name, items in stack.items()}
            for _ in range(4):
                for ids in torch.randperm(len(adv), device=device).split(1024):
                    current_obs, goals = batch["obs"][ids], batch["goal"][ids]
                    dist = torch.distributions.Normal(action_mean(current_obs, goals), std)
                    log_ratio = dist.log_prob(batch["raw"][ids]).sum(-1) - batch["logp"][ids]
                    ratio = log_ratio.clamp(-15., 15.).exp()
                    score = torch.minimum(ratio * adv[ids], ratio.clamp(.8, 1.2) * adv[ids])
                    predicted_v = critic(torch.cat((current_obs, goals), dim=-1)).squeeze(-1)
                    loss = -score.mean() + .025 * F.mse_loss(predicted_v, returns[ids])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite PPO loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 1.)
                    optimizer.step()
            iteration += 1
            seconds = monotonic() - start
            report = {"iteration": iteration, "elapsed_s": round(seconds, 2), "motion_scale": motion_scale,
                      "fall_terminations": falls, "mean_reward": float(batch["reward"].mean()),
                      **{name: val / args.steps for name, val in diagnostics.items()}}
            progress.write(json.dumps(report, allow_nan=False) + "\n")
            if iteration == start_iteration + 1 or iteration % 10 == 0:
                checkpoint(latest, payload, policy, critic, optimizer, iteration)
            if seconds >= next_snapshot * 60:
                checkpoint(args.output_dir / f"wbc_{next_snapshot:03d}m.pt",
                           payload, policy, critic, optimizer, iteration)
                next_snapshot += 20
    checkpoint(latest, payload, policy, critic, optimizer, iteration)


def run(args):
    ground = args.workspace == "ground"
    resume = None
    if args.resume_from is not None:
        resume = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        if (
            resume["command_version"] != VERSION
            or tuple(resume["command_fields"]) != FIELDS
            or resume["policy_cfg"] != asdict(policy_config())
            or resume.get("twist_reward", "legacy") != args.twist_reward
            or resume["seed"] != args.seed
            or resume["uses_demonstrations"]
            or resume.get("workspace", "standing") != args.workspace
        ):
            raise ValueError("Resume requires a matching sampled WBC command, policy, reward and seed")
        if args.motion_scale is None:
            args.motion_scale = resume.get("motion_scale")
        if args.motion_scale is None:
            raise ValueError("Set --motion-scale to the command scale to use when resuming")
    torch.manual_seed(args.seed)
    prior = None
    if ground:
        nominal, targets, prior = ground_wbc.reachable_targets(args.seed, fit_prior=True)
        if resume is not None:
            prior.load_state_dict(resume["ground_prior"])
        prior = prior.to(args.device)
    else:
        nominal, targets = reachable_targets(args.seed)
    policy = Policy(policy_config()).to(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model, action_scales = make_environment(
        args.num_envs, args.seed, args.device, configure=ground_wbc.configure if ground else None,
    )
    if resume is not None and tuple(resume["action_scales"]) != action_scales:
        model.close()
        raise ValueError("Resume checkpoint action scales differ from the current environment")
    started = datetime.now().astimezone()
    job = {"start": started.isoformat(),
           "estimated_finish": (started + timedelta(minutes=args.minutes)).isoformat(),
           "status": "training", "minutes": args.minutes, "num_envs": args.num_envs,
           "command_version": VERSION, "initialization": "random", "demonstrations": False,
           "nominal_tcp_body_m": nominal.tolist(), "target_min_body_m": targets.min(axis=0).tolist(),
           "target_max_body_m": targets.max(axis=0).tolist(), "target_count": len(targets),
           "max_twist_m_s_rad_s": ground_wbc.MAX_TWIST if ground else MAX_TWIST,
           "twist_reward": args.twist_reward, "workspace": args.workspace,
           "fixed_motion_scale": args.motion_scale}
    if args.twist_reward == "huber":
        job.update(twist_scales=TWIST_SCALES, twist_weights=TWIST_WEIGHTS)
    if resume is not None:
        job.update(resumed_from=str(args.resume_from.resolve()), resume_iteration=resume["iteration"])
    meta = args.output_dir / "run.json"

    def publish(status):
        job["status"] = status
        path = meta.with_suffix(".tmp")
        path.write_text(json.dumps(job, indent=2) + "\n")
        path.replace(meta)

    stop = [False]

    def request_stop(_signum, _frame):
        stop[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    publish("training")
    status = "failed"
    try:
        try:
            train_loop(args, model, nominal, targets, action_scales, policy, stop, resume, prior)
        finally:
            model.close()
        if stop[0]:
            status = "interrupted"
        else:
            publish("evaluating")
            policy.eval()
            controller = policy if prior is None else ground_wbc.GroundController(policy, prior)
            result = validate(controller, args)
            (args.output_dir / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
            status = "complete"
    finally:
        job["end"] = datetime.now().astimezone().isoformat()
        publish(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=180.)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--twist-reward", choices=("legacy", "huber"), default="legacy")
    parser.add_argument("--workspace", choices=("standing", "ground"), default="standing")
    parser.add_argument("--motion-scale", type=float, help="Use a fixed fraction of the command range")
    parser.add_argument("--resume-from", type=Path, help="Continue a sampled WBC checkpoint into a new output directory")
    args = parser.parse_args()
    if min(args.minutes, args.num_envs, args.steps) <= 0 or args.num_envs * args.steps < 2:
        parser.error("Positive training budget and at least two transitions are required")
    if args.motion_scale is not None and not 0. <= args.motion_scale <= 1.:
        parser.error("--motion-scale must be within [0, 1]")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
