"""Train the M1 ball teacher on UniLab CPU MuJoCo with PPO or SuperMimic."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import signal
from time import monotonic

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.kinematics.rotations import heading_quat, quat_apply, quat_apply_inverse, quat_normalize
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.artifacts import publish
from supermimic.sugarv2.ball_task import (
    BallTask, JAW_NAMES, JAW_TRAVEL, load_references, unilab_environment_factory,
)
from supermimic.sugarv2.control import TCP_BODY, TCP_OFFSET, advantages
from supermimic.sugarv2.training import split_scenes
from supermimic.world_model.dynamics import DynamicsMLP, MLP


ACTIONS = 23
WHEELS = (3, 7, 11, 15)
FUTURE = (0, 2, 5, 10, 20, 35)
Q, QD = slice(13, 37), slice(37, 61)
TCP, BALL, BALL_VEL, CONTACT = slice(61, 64), slice(64, 67), slice(67, 70), slice(70, 72)
STATE_SIZE = 72
GOAL_FRAME_SIZE = 42
GOAL_SIZE = len(FUTURE) * GOAL_FRAME_SIZE
DROP_FRAMES = 3
DROP_REWARD = -15.
ASSIST_OPENING_M = .030
ASSIST_CONSTRAINT = "teacher_ball_hold"
INTERACTION_VERSIONS = {
    "radial": "carry_drop_v1",
    "reference_path": "carry_drop_v2_reference_path",
}
CRITIC_ADAPT_UPDATES = 4


def motor_envelope(refs):
    positions = np.concatenate([r.joints[:, :22] for r in refs])
    lower = positions.min(axis=0)
    upper = positions.max(axis=0)
    center = (lower + upper) * .5
    scales = (upper - lower) * .5 + .26
    scales[16:] += .15
    center[list(WHEELS)] = 0.
    scales[list(WHEELS)] = 9.
    return tuple(center.tolist()), tuple(scales.tolist())


def reference_motor_targets(model, refs, center, scales):
    """Calibrate a kinematic reference to position PD using gravity and support load."""
    ids = np.array([model.joint(f"robot/{name}").id for name in M1_JOINTS])
    qadr, dof = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    motors = np.array([np.flatnonzero(model.actuator_trnid[:, 0] == j).item() for j in ids])
    base = model.body("robot/BASE_LINK").id
    wheels = [model.body(f"robot/{leg}_FOOT_LINK").id for leg in ("FAR", "FBL", "RAR", "RBL")]
    tires = [model.geom(f"robot/{leg}_FOOT_LINK_collision").id for leg in ("FAR", "FBL", "RAR", "RBL")]
    state = mujoco.MjData(model)
    jacobian = np.empty((3, model.nv))
    kp = model.actuator_gainprm[motors, 0]
    kd = -model.actuator_biasprm[motors, 2]
    output = []
    for ref in refs:
        target = ref.joints[:, :22].copy()
        for frame, q in enumerate(ref.joints):
            state.qpos[:7] = ref.root[frame, :7]
            state.qvel[:3] = ref.root[frame, 7:10]
            q_rot = ref.root[frame, 3:7].copy()
            q_rot[1:] *= -1
            mujoco.mju_rotVecQuat(state.qvel[3:6], ref.root[frame, 10:13].copy(), q_rot)
            state.qpos[qadr] = q[:22]
            state.qvel[dof] = ref.velocities[frame, :22]
            mujoco.mj_forward(model, state)
            centers = state.geom_xpos[tires]
            axes = state.geom_xmat[tires].reshape(4, 3, 3)[:, :, 2]
            size = model.geom_size[tires]
            depth = size[:, 0] * np.sqrt(np.maximum(0., 1. - axes[:, 2]**2)) + size[:, 1] * abs(axes[:, 2])
            support = centers[:, 2] - depth < .009
            force = np.zeros(4)
            if support.any():
                xy = centers[support, :2] - state.subtree_com[base, :2]
                weight = np.linalg.lstsq(np.vstack((xy.T, np.ones(support.sum()))), (0., 0., 1.), rcond=None)[0]
                weight = weight.clip(0., 1.)
                if weight.sum() > 0.:
                    force[support] = -model.opt.gravity[2] * model.body_subtreemass[base] * weight / weight.sum()
            torque = state.qfrc_bias[dof].copy()
            for wheel, body in enumerate(wheels):
                point = centers[wheel].copy()
                point[2] -= depth[wheel]
                mujoco.mj_jac(model, state, jacobian, None, point, body)
                torque -= jacobian[2, dof] * force[wheel]
            position = kp > 0.
            position[list(WHEELS)] = False
            offset = (torque[position] + kd[position] * state.qvel[dof[position]]) / kp[position]
            target[frame, position] += offset.clip(-.22, .22)
        action = (target - center) / scales
        action[:, list(WHEELS)] = ref.velocities[:, list(WHEELS)] / np.asarray(scales)[list(WHEELS)]
        # Leave enough action range for feedback in both directions.
        opening = ref.joints[:, -2:].mean(axis=-1)
        # A small closing offset gives the compliant pads a force margin while carrying.
        opening -= .005 * ((.045 - opening) / .015).clip(0., 1.)
        jaw = opening * (2. / JAW_TRAVEL) - 1.
        output.append(np.column_stack((action, jaw)).clip(-.97, .97))
    return output


class TeacherTask(BallTask):
    def __init__(self, refs, scene, device, seed, count, envelope, *, deterministic=False,
                 carry_progress="radial", assist_hold=False, environment_factory=None):
        self.center, self.scales = envelope
        self.assist_hold = assist_hold
        self.assist_eq = None
        self.interaction_version = interaction_version(carry_progress, assist_hold)
        self.drop_frames = torch.zeros(count, device=device, dtype=torch.long)
        self.ball_drop = torch.zeros(count, device=device, dtype=torch.bool)
        self.assist_released = torch.zeros_like(self.ball_drop)
        self.assist_rim_event = torch.zeros_like(self.ball_drop)
        self.previous_ball = torch.zeros(count, 3, device=device)
        self.previous_root_xy = torch.zeros(count, 2, device=device)
        self.previous_held = torch.zeros_like(self.ball_drop)
        self.carry_held = torch.zeros_like(self.ball_drop)
        self.rim_event = torch.zeros_like(self.ball_drop)
        self.carry_progress = torch.zeros(count, device=device)
        super().__init__(refs, scene, device, seed, count, deterministic=deterministic, place=True, environment_factory=environment_factory)
        self.carry_direction = None
        if carry_progress == "reference_path":
            self.carry_direction = reference_travel_directions(self.data["root"][..., :2], self.release_frame)
        robot = self.env.scene["robot"]
        self.joints = robot.find_joints(M1_JOINTS + JAW_NAMES, preserve_order=True)[0]
        self.tool = robot.body_names.index(TCP_BODY)
        if self.assist_hold:
            self.assist_eq = self.env.sim.mj_model.equality(ASSIST_CONSTRAINT).id
            self.env.sim.expand_model_fields(("eq_data",))
        self.wheel_idx = torch.tensor(WHEELS, device=device)
        self.tcp_offset = torch.tensor(TCP_OFFSET, device=device).expand(count, -1)
        self.data["control"] = self.padded(reference_motor_targets(
            self.env.sim.mj_model, refs, np.asarray(self.center), np.asarray(self.scales),
        ))
        self.future = torch.tensor(FUTURE, device=device)
        self.position_mask = torch.ones(24, device=device)
        self.position_mask[self.wheel_idx] = 0.
        self.q_center = self.basket.new_tensor((*self.center, JAW_TRAVEL/2, JAW_TRAVEL/2))
        self.q_scale = self.basket.new_tensor((*self.scales, JAW_TRAVEL/2, JAW_TRAVEL/2))
        self.v_scale = self.basket.new_tensor((5.,) * 16 + (4.,) * 6 + (.3, .3))
        self.state_scale = self.basket.new_tensor((
            1., 1., .40, 1., 1., 1., 1., .6, .6, .45, 2., 2., 2.,
            *self.q_scale.tolist(), *self.v_scale.tolist(), 1., 1., .4,
            1., 1., .4, .6, .6, .6, 1., 1.,
        ))
        self.state_origin = torch.zeros_like(self.state_scale)
        self.state_origin[Q] = self.q_center

    def padded(self, rows):
        width = self.data["root"].shape[1]
        return torch.as_tensor(np.stack([row[np.arange(width).clip(max=len(row)-1)] for row in rows]),
                               dtype=torch.float32, device=self.device)

    def configure(self, cfg):
        from mjlab.managers import TerminationTermCfg

        from supermimic.sugarv2.ball_mjlab import JawCfg

        super().configure(cfg)
        # Teacher and student both read physical_state(), so the generic WBC
        # observation history would only duplicate work on every rollout step.
        cfg.observations.clear()
        cfg.auto_reset = False
        cfg.scale_rewards_by_dt = False
        cfg.scene.entities["robot"].init_state.joint_pos.update(zip(M1_JOINTS, self.center))
        cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = 1.
        cfg.actions["mixed"].position_target_bounds = ()
        cfg.actions["mixed"].action_scales = self.scales
        cfg.actions["jaw"] = JawCfg(entity_name="robot")

        if self.assist_hold:
            scene_spec = cfg.scene.spec_fn

            def with_hold_constraint(spec):
                scene_spec(spec)
                spec.add_equality(
                    name=ASSIST_CONSTRAINT, type=mujoco.mjtEq.mjEQ_CONNECT,
                    objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"robot/{TCP_BODY}",
                    name2="ball/ball", active=False, solref=(.015, 1.),
                )

            cfg.scene.spec_fn = with_hold_constraint

        def ball_drop(env):
            return self.drop_terminal(env)

        cfg.terminations["ball_drop"] = TerminationTermCfg(func=ball_drop)

    def reset_reference(self, env, env_ids):
        super().reset_reference(env, env_ids)
        self.drop_frames[env_ids] = 0
        self.ball_drop[env_ids] = False
        self.assist_released[env_ids] = False
        self.assist_rim_event[env_ids] = False
        if self.assist_eq is not None:
            env.sim.data.eq_active[env_ids, self.assist_eq] = False
        self.previous_held[env_ids] = False
        self.carry_held[env_ids] = False
        self.rim_event[env_ids] = False
        self.carry_progress[env_ids] = 0.
        if self.deterministic:
            return
        # RSI only uses the ground-ball frames, before any reference attachment.
        ids = self.clip_id[env_ids]
        draw = torch.rand((len(ids), 2), device=self.device, generator=self.rng)
        start = (draw[:, 1] * (self.grasp_frame[ids] + 1)).long()
        start = torch.where(draw[:, 0] < .5, self.start[env_ids], start)
        self.start[env_ids] = start
        robot = env.scene["robot"]
        joints = robot.find_joints(M1_JOINTS + JAW_NAMES, preserve_order=True)[0]
        robot.write_root_state_to_sim(self.data["root"][ids, start], env_ids)
        robot.write_joint_state_to_sim(self.data["joints"][ids, start], self.data["velocities"][ids, start],
                                       joint_ids=joints, env_ids=env_ids)
        ball_state = self.basket.new_zeros((len(ids), 13))
        ball_state[:, :3] = self.data["ball"][ids, start] + self.jitter[env_ids]
        ball_state[:, 3] = 1.
        env.scene["ball"].write_root_state_to_sim(ball_state, env_ids)

    def physical_state(self):
        data = self.env.scene["robot"].data
        ball = self.env.scene["ball"].data
        tcp = data.body_link_pos_w[:, self.tool] + quat_apply(data.body_link_quat_w[:, self.tool], self.tcp_offset)
        contacts = self.env.scene["grasp_contacts"].data.found > 0
        return torch.cat((
            data.root_link_pos_w - self.basket, data.root_link_quat_w, data.root_link_lin_vel_w,
            data.root_link_ang_vel_w, data.joint_pos[:, self.joints] * self.position_mask,
            data.joint_vel[:, self.joints], tcp - self.basket,
            ball.root_link_pos_w - self.basket, ball.root_link_lin_vel_w, contacts.float(),
        ), dim=-1)

    def normalize(self, state):
        return (state - self.state_origin) / self.state_scale

    def index(self, clip, frame, offsets):
        return (frame[..., None] + offsets).minimum(self.length[clip, None] - 1)

    def goals(self, state, clip, frame):
        idx = self.index(clip, frame, self.future)
        ids = clip[:, None]
        root = self.data["root"][ids, idx]
        heading = heading_quat(state[:, 3:7])[:, None].expand(-1, len(self.future), -1)
        ref_pos = root[..., :3] - self.basket
        forward = root.new_tensor((1., 0., 0.)).expand_as(ref_pos)
        ref_forward = quat_apply(heading_quat(root[..., 3:7]), forward)
        up = quat_apply(root[..., 3:7], root.new_tensor((0., 0., 1.)).expand_as(ref_pos))
        q = (self.data["joints"][ids, idx] - self.q_center) / self.q_scale
        q[..., self.wheel_idx] = self.data["velocities"][ids, idx][..., self.wheel_idx] / 9.
        return torch.cat((
            quat_apply_inverse(heading, ref_pos - state[:, None, :3]),
            quat_apply_inverse(heading, ref_forward)[..., :2],
            quat_apply_inverse(heading, up), quat_apply_inverse(heading, root[..., 7:10]),
            q,
            quat_apply_inverse(heading, self.data["tcp"][ids, idx] - self.basket - state[:, None, TCP]),
            quat_apply_inverse(heading, self.data["ball"][ids, idx] - self.basket - state[:, None, BALL]),
            self.data["attached"][ids, idx, None],
        ), dim=-1).flatten(1)

    def action_prior(self, clip, frame):
        return self.data["control"][clip, (frame + 1).minimum(self.length[clip] - 1)]

    def tracking(self, state, clip, frame):
        ref = self.data["root"][clip, frame]
        position_error = state[:, :3] + self.basket - ref[:, :3]
        orientation = (state[:, 3:7] * ref[:, 3:7]).sum(dim=-1).square().clamp_max(1.)
        q_error = ((state[:, Q] - self.data["joints"][clip, frame]) / self.q_scale) * self.position_mask
        tcp_error = state[:, TCP] + self.basket - self.data["tcp"][clip, frame]
        velocity_error = state[:, 7:10] - ref[:, 7:10]
        wheel_error = (state[:, QD][:, self.wheel_idx] -
                       self.data["velocities"][clip, frame][:, self.wheel_idx])
        return (
            1.0 * torch.exp(-position_error.square().sum(-1) / .24**2)
            + .6 * torch.exp(-(1. - orientation) / .045)
            + .5 * torch.exp(-q_error.square().mean(-1) / .32**2)
            + 1.2 * torch.exp(-tcp_error.square().sum(-1) / .09**2)
            + .7 * torch.exp(-velocity_error.square().sum(-1) / .20**2)
            + .35 * torch.exp(-wheel_error.square().mean(-1) / 3.**2)
        )

    def opening_margin(self, ball):
        return (self.half - self.radius - ball[:, :2].abs()).amin(dim=-1)

    def ball_in_basket(self, env):
        """Check containment at the final step, independently of settling and collisions."""
        ball = env.scene["ball"].data.root_link_pos_w - self.basket
        support = (env.scene["basket_support"].data.found > 0).any(dim=-1)
        finger_contact = (env.scene["grasp_contacts"].data.found > 0).any(dim=-1)
        inside = (self.opening_margin(ball) >= 0.) & (ball[:, 2] >= self.radius)
        inside &= (ball[:, 2] + self.radius <= self.top) & support & ~finger_contact
        if self.assist_eq is not None:
            inside &= ~env.sim.data.eq_active[:, self.assist_eq]
        return inside

    def drop_terminal(self, env):
        ball = env.scene["ball"].data.root_link_pos_w - self.basket
        if self.assist_hold:
            active = env.sim.data.eq_active[:, self.assist_eq]
            jaw_opening = (env.action_manager.action[:, -1].clamp(-1., 1.) + 1.) * (.5 * JAW_TRAVEL)
            over_rim = (self.opening_margin(ball) >= 0.) & (ball[:, 2] - self.radius > self.top)
            self.drop_frames, self.ball_drop, release = assisted_release(
                self.drop_frames, active, jaw_opening, over_rim,
            )
            self.assist_released |= release
            at_rim = active & over_rim
            self.assist_rim_event = at_rim & ~self.cleared_rim
            self.cleared_rim |= at_rim
            env.sim.data.eq_active[:, self.assist_eq] = active & ~(release | self.ball_drop)
            return self.ball_drop
        authorized_release = self.cleared_rim & (self.opening_margin(ball) >= 0.)
        self.drop_frames = count_ball_loss(self.drop_frames, self.ever_grasped, self.contact(env),
                                           authorized_release, self.ever_placed)
        self.ball_drop = self.drop_frames >= DROP_FRAMES
        return self.ball_drop

    def activate_assist(self, env):
        robot = env.scene["robot"].data
        ball = env.scene["ball"].data.root_link_pos_w
        anchor = quat_apply_inverse(robot.body_link_quat_w[:, self.tool],
                                    ball - robot.body_link_pos_w[:, self.tool])
        data = env.sim.model.eq_data[:, self.assist_eq]
        engage = self.grasp_event
        # Match the ball's current center in the tool frame at physical pickup.
        data[:, :3] = torch.where(engage[:, None], anchor, data[:, :3])
        data[:, 3:6] = 0.
        env.sim.data.eq_active[:, self.assist_eq] |= engage

    def carry_required(self, clip, frame, cleared):
        before_release = frame < self.release_frame[clip]
        return torch.where(before_release, self.data["attached"][clip, frame], 1. - cleared)

    def carry_displacement(self, ball, previous_ball, root_xy, previous_root_xy, clip, frame):
        toward_opening = previous_ball[:, :2].norm(dim=-1) - ball[:, :2].norm(dim=-1)
        if self.carry_direction is None:
            return toward_opening
        direction = self.carry_direction[clip, frame]
        along_reference = ((root_xy - previous_root_xy) * direction).sum(dim=-1)
        # A delayed carry should still approach the opening when the reference starts to withdraw.
        return torch.where(frame < self.release_frame[clip], along_reference, toward_opening)

    def reward(self, env):
        # Use the same physical grasp, rim, and placement tests as the legacy task.
        cleared_before = self.cleared_rim.clone()
        self.update_interaction(env)
        if self.assist_hold:
            self.activate_assist(env)
        self.rim_event = self.cleared_rim & ~cleared_before
        if self.assist_hold:
            # The termination callback runs before reward and can update the rim flag.
            self.rim_event |= self.assist_rim_event
        frame, clip = self.frame(env), self.clip_id
        state = self.physical_state()
        ball = state[:, BALL]
        lifted = ball[:, 2] > self.radius + .05
        grip = (env.sim.data.eq_active[:, self.assist_eq] | (self.step_contact & ~self.ever_grasped)
                if self.assist_hold else self.step_contact)
        held = grip & lifted
        required = self.carry_required(clip, frame, self.cleared_rim.float())
        displacement = self.carry_displacement(
            ball, self.previous_ball, state[:, :2], self.previous_root_xy, clip, frame,
        )
        carry, tracking_weight, progress = carry_terms(
            displacement, held.float(), self.previous_held.float(), required, env.step_dt,
        )
        self.carry_held = held & required.bool()
        self.carry_progress = progress
        self.previous_ball = ball
        self.previous_root_xy = state[:, :2]
        self.previous_held = held
        lift_height = ((ball[:, 2] - self.radius) / .10).clamp(0., 1.)
        approach = (frame < self.release_frame[clip]) & ~self.ever_grasped
        score = (
            .65 * torch.exp(-self.distance.square() / .07**2) * approach
            + 2.0 * grip * lift_height
            + 4. * self.grasp_event
            + carry
            + 8. * self.rim_event
            + 2. * (self.settle > 0)
            + 15. * self.place_event
            - 2. * self.basket_collision
            - 7. * env.reset_terminated
        )
        action, last = env.action_manager.action, env.action_manager.prev_action
        reward = tracking_weight * self.tracking(state, clip, frame) + score - regularize(action, last)
        self.received_reward = torch.where(self.ball_drop, DROP_REWARD, reward)
        return self.received_reward

    def imagined_reward(self, state, previous, clip, frame, action, last, grasped, cleared):
        contacts = state[:, CONTACT].clamp(0., 1.).prod(dim=-1)
        previous_contacts = previous[:, CONTACT].clamp(0., 1.).prod(dim=-1)
        ball = state[:, BALL]
        lift_floor = self.radius + .05
        held = contacts * torch.sigmoid((ball[:, 2] - lift_floor) / .015)
        prior_held = previous_contacts * torch.sigmoid((previous[:, BALL][:, 2] - lift_floor) / .015)
        over_opening = torch.sigmoid(self.opening_margin(ball) / .025)
        above_rim = torch.sigmoid((ball[:, 2] - self.radius - self.top) / .018)
        next_cleared = torch.maximum(cleared, grasped * held * over_opening * above_rim)
        missing = grasped * (1. - contacts) * (1. - next_cleared * over_opening)
        required = self.carry_required(clip, frame, next_cleared)
        displacement = self.carry_displacement(ball, previous[:, BALL], state[:, :2],
                                               previous[:, :2], clip, frame)
        carry, tracking_weight, _ = carry_terms(displacement, held, prior_held, required, self.env.step_dt)
        lift_height = ((ball[:, 2] - self.radius) / .10).clamp(0., 1.)
        gap = (state[:, TCP] - ball).square().sum(-1)
        inside = over_opening * torch.sigmoid((self.top - self.radius - ball[:, 2]) / .025)
        inside *= torch.sigmoid((ball[:, 2] - self.radius) / .015)
        release = frame >= self.release_frame[clip]
        interaction = (
            .65 * torch.exp(-gap / .07**2) * ~release * (1. - grasped)
            + 2.0 * contacts * lift_height
            + carry + 8. * (next_cleared - cleared)
            + 2. * release * next_cleared * inside * (1. - contacts)
            * torch.exp(-state[:, BALL_VEL].square().sum(-1) / .18**2)
        )
        tilt = 2. * state[:, 4:6].square().sum(-1)
        fall_cost = 7. * torch.maximum(torch.sigmoid((.23 - state[:, 2]) / .016),
                                      torch.sigmoid((tilt - .293) / .030))
        reward = tracking_weight * self.tracking(state, clip, frame) + interaction - regularize(action, last) - fall_cost
        return reward, missing, next_cleared


def count_ball_loss(previous, grasped, both_fingers, authorized_release, placed):
    lost = grasped & ~both_fingers & ~authorized_release & ~placed
    return torch.where(lost, previous + 1, 0)


def interaction_version(carry_progress, assist_hold):
    return f"assisted_hold_v1_{carry_progress}" if assist_hold else INTERACTION_VERSIONS[carry_progress]


def assisted_release(previous, held, jaw_opening, over_rim):
    opening_frames = torch.where(held & (jaw_opening >= ASSIST_OPENING_M), previous + 1, 0)
    opened = opening_frames >= DROP_FRAMES
    return opening_frames, opened & ~over_rim, opened & over_rim


def reference_travel_directions(root_xy, release_frame):
    """Estimate the local travel direction over a 200 ms window ending before release."""
    frame = torch.arange(root_xy.shape[1], device=root_xy.device)
    row = torch.arange(root_xy.shape[0], device=root_xy.device)[:, None]
    before_release = (release_frame - 1).clamp_min(0)[:, None]
    start = (frame - 5).clamp_min(0).minimum(before_release)
    end = (frame + 5).minimum(before_release)
    delta = root_xy[row, end] - root_xy[row, start]
    distance = delta.norm(dim=-1, keepdim=True)
    return torch.where(distance >= .002, delta / distance.clamp_min(.002), 0.)


def carry_terms(displacement, held, previous_held, required, dt):
    """Give signed progress credit only while both consecutive states hold the ball."""
    progress = required * held * previous_held * (displacement / (.30 * dt)).clamp(-1., 1.)
    missing = required * (1. - held)
    reward = 1.2 * required * held + 1.8 * progress - .55 * missing
    return reward, 1. - .35 * missing, progress


def regularize(action, last):
    return .03 * action.square().mean(-1) + .25 * (action - last).square().mean(-1)


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MLP(GOAL_SIZE, (192, 128), 64)
        self.decoder = MLP(STATE_SIZE + ACTIONS + 64, (256, 192, 128), ACTIONS, last_gain=.035)

    def forward(self, state, last, goal, anchor):
        latent = self.encoder(goal).tanh()
        return self.decoder(torch.cat((state, last, latent), dim=-1)) + anchor.atanh()


class BallWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dynamics = DynamicsMLP(STATE_SIZE, ACTIONS, 0, (384, 384, 256), STATE_SIZE)

    def forward(self, task, state, action):
        normalized = task.normalize(state)
        delta = self.dynamics(normalized, action, normalized[..., :0]) * task.state_scale
        next_state = state + delta
        return torch.cat((next_state[..., :3], quat_normalize(next_state[..., 3:7]), next_state[..., 7:]), -1)


def teacher_action(task, teacher, state):
    clip, frame = task.clip_id, task.frame(task.env)
    return teacher(task.normalize(state), task.env.action_manager.action,
                   task.goals(state, clip, frame), task.action_prior(clip, frame)).tanh()


@torch.no_grad()
def evaluate(task, policy, *, action_fn=teacher_action, observe=None):
    """Run each held-out reference from approach to its settled-place window."""
    env = task.env
    env.reset()
    if observe is not None:
        observe(env)
    alive = torch.ones(task.count, dtype=torch.bool, device=task.device)
    grasped = torch.zeros_like(alive)
    placed = torch.zeros_like(alive)
    stable_placed = torch.zeros_like(alive)
    fallen = torch.zeros_like(alive)
    dropped = torch.zeros_like(alive)
    rim_cleared = torch.zeros_like(alive)
    released = torch.zeros_like(alive)
    carried = torch.zeros(task.count, device=task.device)
    collision = torch.zeros_like(alive)
    contact = torch.zeros(task.count, device=task.device)
    distance = torch.full_like(contact, float("inf"))
    root_error = torch.zeros_like(contact)
    tcp_error = torch.zeros_like(contact)
    step_count = torch.zeros_like(contact)
    ball_height = torch.zeros_like(contact)
    for _ in range(int(task.length.max())):
        state = task.physical_state()
        clip = task.clip_id
        action = action_fn(task, policy, state)
        _, _, terminated, timeout, _ = env.step(action)
        if observe is not None:
            observe(env)
        fall = terminated & ~task.ball_drop
        dropped |= task.ball_drop & alive
        rim_cleared |= task.cleared_rim & alive
        released |= task.assist_released & alive
        carried += task.carry_held * alive
        grasped |= task.ever_grasped & alive
        placed = torch.where(alive, task.ball_in_basket(env), placed)
        stable_placed |= task.ever_placed & alive
        collision |= task.basket_touched & alive
        fallen |= fall & alive
        contact += task.step_contact * alive
        distance = torch.where(alive, torch.minimum(distance, task.distance), distance)
        ball = env.scene["ball"].data.root_link_pos_w[:, 2]
        ball_height = torch.where(alive, torch.maximum(ball, ball_height), ball_height)
        root = env.scene["robot"].data.root_link_pos_w
        root_error += (root - task.data["root"][clip, task.frame(env), :3]).norm(dim=-1) * alive
        tcp = task.physical_state()[:, TCP] + task.basket
        tcp_error += (tcp - task.data["tcp"][clip, task.frame(env)]).norm(dim=-1) * alive
        step_count += alive
        done = terminated | timeout
        alive &= ~done
        if not alive.any():
            break
        if done.any():
            env.reset(env_ids=done.nonzero(as_tuple=True)[0])
    result = [
        dict(reference=reference.episode, grasped=bool(g), placed=bool(p), fallen=bool(f),
             basket_collision=bool(c), double_contact_s=float(t)*env.step_dt,
             minimum_tcp_ball_distance_m=float(d), ball_max_height_m=float(h),
             root_error_m=float(r), tcp_error_m=float(e), duration_s=float(n)*env.step_dt)
        for reference, g, p, f, c, t, d, h, r, e, n in zip(
            task.refs, grasped.tolist(), placed.tolist(), fallen.tolist(), collision.tolist(),
            contact.tolist(), distance.tolist(), ball_height.tolist(),
            (root_error / step_count.clamp_min(1.)).tolist(), (tcp_error / step_count.clamp_min(1.)).tolist(),
            step_count.tolist(),
        )
    ]
    for row, loss, rim, release, duration, stable in zip(
        result, dropped.tolist(), rim_cleared.tolist(), released.tolist(), carried.tolist(), stable_placed.tolist()
    ):
        row.update(ball_dropped=loss, rim_cleared=rim, held_transport_s=duration * env.step_dt)
        row["stable_placed"] = stable and not row["fallen"] and not row["basket_collision"]
        if task.assist_hold:
            row["assisted_legal_release"] = release
    return dict(cases=result, grasped=sum(row["grasped"] for row in result),
                placed=sum(row["placed"] for row in result),
                stable_placed=sum(row["stable_placed"] for row in result),
                basket_collisions=sum(row["basket_collision"] for row in result),
                fallen=sum(row["fallen"] for row in result), total=len(result),
                ball_dropped=sum(row["ball_dropped"] for row in result),
                rim_cleared=sum(row["rim_cleared"] for row in result),
                assist_hold=task.assist_hold,
                assisted_legal_releases=int(released.sum()) if task.assist_hold else None)


@torch.no_grad()
def collect(task, teacher, critic, steps, std):
    env = task.env
    batches = {key: [] for key in ("state", "goal", "anchor", "last", "raw", "logp", "action",
                                    "next", "reward", "done", "value", "clip", "frame",
                                    "grasped", "rim_cleared", "drop_frames")}
    metrics = torch.zeros(9, device=task.device)
    for _ in range(steps):
        clip, frame = task.clip_id.clone(), task.frame(env)
        state = task.physical_state()
        normalized = task.normalize(state)
        last, goal = env.action_manager.action.clone(), task.goals(state, clip, frame)
        anchor = task.action_prior(clip, frame)
        distribution = torch.distributions.Normal(teacher(normalized, last, goal, anchor), std)
        raw = distribution.sample()
        action = raw.tanh()
        grasped = task.ever_grasped.clone()
        rim_cleared = task.cleared_rim.clone()
        drop_frames = task.drop_frames.clone()
        _, reward, terminated, timeout, _ = env.step(action)
        done = terminated | timeout
        fall = terminated & ~task.ball_drop
        value = critic(torch.cat((normalized, last, goal), dim=-1)).squeeze(-1)
        for key, item in zip(batches, (state, goal, anchor, last, raw, distribution.log_prob(raw).sum(-1),
                                       action, task.physical_state(), reward.clone(), done.clone(), value,
                                       clip, frame, grasped, rim_cleared, drop_frames)):
            batches[key].append(item)
        metrics += torch.stack((task.grasp_event.sum(), task.place_event.sum(), fall.sum(), done.sum(),
                                task.step_contact.sum(), task.ball_drop.sum(), task.rim_event.sum(),
                                task.carry_held.sum(), task.carry_progress.sum()))
        if done.any():
            env.reset(env_ids=done.nonzero(as_tuple=True)[0])
    state, clip, frame = task.physical_state(), task.clip_id, task.frame(env)
    last = env.action_manager.action
    bootstrap = critic(torch.cat((task.normalize(state), last, task.goals(state, clip, frame)), dim=-1)).squeeze(-1)
    blocks = {key: torch.stack(tensors) for key, tensors in batches.items()}
    return blocks, bootstrap, metrics


def fit_model(task, model, optimizer, block, batch_size, horizon=5):
    device = task.device
    rows = torch.randint(block["state"].shape[0] - horizon + 1, (batch_size,), device=device)
    envs = torch.randint(task.count, (batch_size,), device=device)
    state = block["state"][rows, envs]
    valid = torch.ones_like(rows, dtype=torch.bool)
    error_total = state.new_zeros(())
    loss = state.new_zeros(())
    weight = state.new_ones(state.shape[-1])
    weight[TCP], weight[BALL], weight[CONTACT] = 3., 4., 2.
    state_scale = getattr(task, "model_state_scale", task.state_scale)
    model_valid = block.get("model_valid")
    for step in range(horizon):
        index = rows + step
        target = block["next"][index, envs]
        state = model(task, state, block["action"][index, envs])
        if model_valid is not None:
            valid = valid & model_valid[index, envs]
        error = (state - target) / state_scale
        loss += (F.smooth_l1_loss(error, torch.zeros_like(error), beta=.10, reduction="none") *
                 weight).mean(dim=-1).masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)
        error_total += error.detach().abs().mean(dim=-1).masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)
        valid = valid & ~block["done"][index, envs]
        state = torch.where(valid[:, None], state, target)
    optimizer.zero_grad(set_to_none=True)
    (loss / horizon).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach() / horizon), float(error_total / horizon)


def imagine(task, teacher, model, optimizer, block, critic, *, batch_size, horizon, weight):
    index = torch.randint(len(block["state"]), (batch_size,), device=task.device)
    rows = torch.randint(task.count, (batch_size,), device=task.device)
    state, last = block["state"][index, rows], block["last"][index, rows]
    clip, frame = block["clip"][index, rows], block["frame"][index, rows]
    total = state.new_zeros(batch_size)
    survival = torch.ones_like(total)
    grasped = block["grasped"][index, rows].float()
    cleared = block["rim_cleared"][index, rows].float()
    initial_drop_frames = block["drop_frames"][index, rows]
    recent_losses = deque([(initial_drop_frames >= age).float() for age in range(DROP_FRAMES - 1, 0, -1)],
                          maxlen=DROP_FRAMES)
    model.requires_grad_(False)
    critic.requires_grad_(False)
    try:
        for step in range(horizon):
            goal = task.goals(state, clip, frame)
            action = teacher(task.normalize(state), last, goal, task.action_prior(clip, frame)).tanh()
            previous, state = state, model(task, state, action)
            next_frame = frame + 1
            valid = next_frame < task.length[clip]
            bounded = next_frame.minimum(task.length[clip] - 1)
            if "slot" in task.data:
                valid &= task.data["slot"][clip, frame] == task.data["slot"][clip, bounded]
            frame = bounded
            reward, missing, cleared = task.imagined_reward(state, previous, clip, frame,
                                                            action, last, grasped, cleared)
            recent_losses.append(missing)
            drop = torch.stack(tuple(recent_losses)).prod(dim=0)
            total += .99**step * survival * valid * ((1. - drop) * reward + DROP_REWARD * drop)
            survival = survival * (1. - drop)
            if "slot" in task.data:
                survival = survival * valid
            last = action
        goal = task.goals(state, clip, frame)
        bootstrap = critic(torch.cat((task.normalize(state), last, goal), dim=-1)).squeeze(-1)
        total += .99**horizon * bootstrap.clamp(-30., 30.) * valid * survival
        optimizer.zero_grad(set_to_none=True)
        (-weight * total.mean() / horizon).backward()
        norm = nn.utils.clip_grad_norm_(teacher.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    finally:
        model.requires_grad_(True)
        critic.requires_grad_(True)
    return float(total.detach().mean()), float(norm)


def update_from_rollout(task, teacher, critic, actor_opt, critic_opt, block, bootstrap, std, *, update_actor):
    """Fit the critic to real returns and optionally take PPO actor updates."""
    gae = advantages(block["reward"], block["value"], block["done"], bootstrap)
    target = (gae + block["value"]).flatten()
    batch = {key: block[key].flatten(0, 1) for key in ("state", "goal", "last")}
    if update_actor:
        gain = gae.flatten()
        gain = (gain - gain.mean()) / gain.std().clamp_min(1e-6)
        batch.update({key: block[key].flatten(0, 1) for key in ("anchor", "raw", "logp")})
    minibatch = (len(target) + 7) // 8
    for _ in range(3):
        for index in torch.randperm(len(target), device=task.device).split(minibatch):
            obs = task.normalize(batch["state"][index])
            goal, last = batch["goal"][index], batch["last"][index]
            critic_loss = F.mse_loss(critic(torch.cat((obs, last, goal), dim=-1)).squeeze(-1), target[index])
            critic_opt.zero_grad(set_to_none=True)
            (.04 * critic_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
            critic_opt.step()
            if update_actor:
                mean = teacher(obs, last, goal, batch["anchor"][index])
                distribution = torch.distributions.Normal(mean, std)
                logp = distribution.log_prob(batch["raw"][index]).sum(-1)
                ratio = (logp - batch["logp"][index]).clamp(-12., 12.).exp()
                actor_loss = -torch.minimum(ratio * gain[index], ratio.clamp(.8, 1.2) * gain[index]).mean()
                actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(teacher.parameters(), 1., error_if_nonfinite=True)
                actor_opt.step()


def load_resume(path, metadata, minutes):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    contract = ("dataset", "seed", "split", "train_references", "eval_references",
                "motor_center", "motor_scales", "actions", "future_offset_frames")
    mismatches = [name for name in contract if saved["metadata"].get(name) != metadata.get(name)]
    if mismatches:
        raise ValueError(f"Incompatible teacher checkpoint fields: {mismatches}")
    if "elapsed_s" not in saved:
        with (path.parent / "progress.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["iteration"] == saved["iteration"]:
                    saved["elapsed_s"] = row["elapsed_s"]
                    break
    if not 0. <= saved.get("elapsed_s", -1.) < 60. * minutes:
        raise ValueError("Resume requires the saved update's elapsed time and a larger total budget")
    return saved


def train(args, task, test, metadata, stop, resume, initial_teacher):
    collector = task
    collector.env.reset()
    split_devices = str(args.device) != str(collector.device)
    use_world_model = args.algorithm == "supermimic"
    if split_devices:
        task = copy(collector)
        task.device = args.device
        for name, value in vars(collector).items():
            if torch.is_tensor(value):
                setattr(task, name, value.to(task.device))
        task.data = {name: value.to(task.device) for name, value in collector.data.items()}
    teacher = Teacher().to(task.device)
    if initial_teacher is not None:
        teacher.load_state_dict(initial_teacher)
    critic = MLP(STATE_SIZE + ACTIONS + GOAL_SIZE, (256, 128), 1).to(task.device)
    actor_opt = torch.optim.AdamW(teacher.parameters(), lr=8e-5)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    model = BallWorldModel().to(task.device) if use_world_model else None
    model_opt = torch.optim.AdamW(model.parameters(), lr=3e-4) if model is not None else None
    reward_changed = resume is not None and resume["metadata"].get("interaction_reward") != task.interaction_version
    std = task.basket.new_tensor([.085, .085, .085, .11] * 4 + [.09] * 6 + [.14])
    out = args.output_dir
    iteration = 0
    elapsed = 0.
    if resume is not None:
        teacher.load_state_dict(resume["teacher"])
        if model is not None:
            model.load_state_dict(resume["world_model"])
        critic.load_state_dict(resume["critic"])
        actor_state, model_state, critic_state = resume["optimizers"]
        actor_opt.load_state_dict(actor_state)
        if model_opt is not None:
            model_opt.load_state_dict(model_state)
        if not reward_changed:
            critic_opt.load_state_dict(critic_state)
        iteration, elapsed = resume["iteration"], resume["elapsed_s"]
        torch.manual_seed(args.seed + iteration)
    carryover = elapsed
    start = monotonic() - carryover
    first_iteration = iteration
    critic_adapt_until = first_iteration + (CRITIC_ADAPT_UPDATES if reward_changed else 0)
    replay = deque(maxlen=4)
    rank = None
    next_eval = carryover
    rollout_teacher = Teacher().to(collector.device) if split_devices else teacher
    rollout_critic = MLP(STATE_SIZE + ACTIONS + GOAL_SIZE, (256, 128), 1) if split_devices else critic
    rollout_std = std.to(collector.device)

    def save(path):
        temporary = path.with_suffix(".tmp")
        torch.save(dict(iteration=iteration, elapsed_s=elapsed,
                        teacher=teacher.state_dict(), critic=critic.state_dict(),
                        world_model=model.state_dict() if model is not None else None,
                        optimizers=[actor_opt.state_dict(), model_opt.state_dict() if model_opt else None,
                                    critic_opt.state_dict()],
                        metadata=metadata), temporary)
        temporary.replace(path)

    def assess():
        nonlocal rank
        if split_devices:
            rollout_teacher.load_state_dict(teacher.state_dict())
        result = evaluate(test, rollout_teacher)
        result.update(iteration=iteration, elapsed_s=monotonic() - start)
        publish(out / f"evaluation_{iteration:04d}.json", result)
        tcp_error = np.mean([case["tcp_error_m"] for case in result["cases"]])
        cleared_safely = sum(case["rim_cleared"] and not case["basket_collision"] for case in result["cases"])
        held = float(np.mean([case["held_transport_s"] for case in result["cases"]]))
        score = (result["placed"], result["stable_placed"], cleared_safely, -result["fallen"], result["grasped"],
                 -result["ball_dropped"], held, -tcp_error)
        if rank is None or score > rank:
            rank = score
            save(out / "teacher_best.pt")

    now = datetime.now().astimezone()
    metadata.update(status="training", start=now.isoformat(), resume_iteration=first_iteration,
                    carryover_s=carryover,
                    critic_adaptation_updates=critic_adapt_until - first_iteration,
                    estimated_finish=(now + timedelta(seconds=60. * args.minutes - carryover)).isoformat())
    publish(out / "run.json", metadata)
    pool = ThreadPoolExecutor(max_workers=1) if split_devices else nullcontext()
    with pool as worker, (out / "progress.jsonl").open("w", buffering=1) as stream:
        while not stop[0] and monotonic() - start < 60. * args.minutes:
            if split_devices:
                rollout_teacher.load_state_dict(teacher.state_dict())
                rollout_critic.load_state_dict(critic.state_dict())
            rollout_start = monotonic()
            replay_overlap_s = 0.
            if worker is None:
                block, bootstrap, metrics = collect(collector, teacher, critic, args.steps, std)
            else:
                pending = worker.submit(collect, collector, rollout_teacher, rollout_critic, args.steps, rollout_std)
                if replay:
                    overlap_start = monotonic()
                    fit_model(task, model, model_opt, replay[iteration % len(replay)], args.model_batch)
                    replay_overlap_s = monotonic() - overlap_start
                block, bootstrap, metrics = pending.result()
            rollout_end = monotonic()
            if split_devices:
                block = {name: value.to(task.device, non_blocking=True) for name, value in block.items()}
                bootstrap = bootstrap.to(task.device, non_blocking=True)
            wm_loss, wm_error = None, None
            if use_world_model:
                replay.append(block)
                wm_loss, wm_error = fit_model(task, model, model_opt, block, args.model_batch)
                if worker is None or len(replay) == 1:
                    fit_model(task, model, model_opt, replay[iteration % len(replay)], args.model_batch)
            update_ppo_actor = not use_world_model and iteration >= critic_adapt_until
            update_from_rollout(task, teacher, critic, actor_opt, critic_opt, block, bootstrap, std,
                                update_actor=update_ppo_actor)
            update_imagined_actor = use_world_model and iteration >= max(critic_adapt_until, args.wm_warmup)
            imag_return, imag_grad = None, None
            if update_imagined_actor:
                imag_return, imag_grad = imagine(task, teacher, model, actor_opt, block, critic,
                                                batch_size=args.imagination_batch, horizon=12, weight=.12)
            iteration += 1
            elapsed = monotonic() - start
            grasped, placed, falls, done, contact, drops, rim, held, carry_progress = metrics.tolist()
            mean_reward = float(block["reward"].mean())
            stream.write(json.dumps(dict(
                iteration=iteration, elapsed_s=elapsed, reward=mean_reward,
                rollout_s=rollout_end - rollout_start, learner_s=monotonic() - rollout_end,
                transitions=task.count * args.steps, replay_overlap_s=replay_overlap_s,
                grasp_events=int(grasped), place_events=int(placed), falls=int(falls),
                completed_segments=int(done), dual_contact_frames=int(contact),
                drop_failures=int(drops), rim_clearance_events=int(rim), held_transport_frames=int(held),
                mean_signed_carry_progress=carry_progress / max(held, 1.),
                actor_updated=update_ppo_actor or update_imagined_actor,
                model_loss=wm_loss, model_normalized_error=wm_error,
                imagined_return=imag_return, imagined_actor_grad_norm=imag_grad,
            ), allow_nan=False) + "\n")
            if iteration == first_iteration + 1 or iteration % 10 == 0:
                save(out / "teacher_latest.pt")
            if elapsed >= next_eval:
                assess()
                next_eval = monotonic() - start + 60. * args.eval_every
    save(out / "teacher_latest.pt")
    if not stop[0]:
        assess()
    metadata["status"] = "interrupted" if stop[0] else "complete"


def reference_split(dataset, seed):
    refs, scene = load_references(dataset, "full", ball_count=4)
    source_rows = [dict(episode_id=name, ball_count=4) for name in dict.fromkeys(
        ref.episode.split("/")[0] for ref in refs
    )]
    split = split_scenes(source_rows, seed)
    learn = [ref for ref in refs if split[ref.episode.split("/")[0]] == "train"]
    holdout = [ref for ref in refs if split[ref.episode.split("/")[0]] != "train"]
    return refs, scene, split, learn, holdout


def references_in_split(refs, split, name):
    return [ref for ref in refs if split[ref.episode.split("/", 1)[0]] == name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=120., help="Total training minutes including time before resume.")
    parser.add_argument("--envs", type=int, default=1024)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--resume-from", type=Path, help="Continue a checkpoint from the same algorithm.")
    checkpoints.add_argument("--initialize-from", type=Path, help="Start a new run with compatible teacher weights.")
    checkpoints.add_argument("--evaluate-checkpoint", type=Path, help="Evaluate fixed teacher weights without training.")
    parser.add_argument("--algorithm", choices=("ppo", "supermimic"), default="ppo")
    parser.add_argument("--assist-hold", action="store_true",
                        help="Assist physical grasps during carry and penalize premature jaw opening.")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("unilab", "mjlab"), default="unilab")
    parser.add_argument("--unilab-scene", type=Path, help="Exported MJCF for UniLab CPU collection")
    parser.add_argument("--collector-cpus", type=int, nargs="+", help="CPU affinity for native MuJoCo workers")
    parser.add_argument("--eval-every", type=float, default=20.)
    parser.add_argument("--carry-progress", choices=tuple(INTERACTION_VERSIONS), default="radial",
                        help="Measure held transport toward the opening or along the reference route.")
    parser.add_argument("--model-batch", type=int, default=1024)
    parser.add_argument("--imagination-batch", type=int, default=512)
    parser.add_argument("--wm-warmup", type=int, default=8)
    args = parser.parse_args()
    if not np.isfinite([args.minutes, args.eval_every]).all() or min(args.minutes, args.eval_every) <= 0.:
        parser.error("Training and evaluation intervals must be finite and positive.")
    if args.steps < 5 or min(args.envs, args.model_batch, args.imagination_batch) < 1 or args.wm_warmup < 0:
        parser.error("Rollouts need at least five steps and all batch sizes must be positive.")
    if args.backend == "unilab" and args.unilab_scene is None:
        parser.error("UniLab requires --unilab-scene. See docs/TRAINING.md for scene export.")
    if args.backend == "mjlab" and (args.unilab_scene is not None or args.collector_cpus is not None):
        parser.error("--unilab-scene and --collector-cpus require --backend unilab")
    if args.algorithm == "supermimic" and args.assist_hold and args.evaluate_checkpoint is None:
        parser.error("SuperMimic needs an unassisted scene for its differentiable reward.")
    factory = unilab_environment_factory(args.unilab_scene, args.collector_cpus)

    collector_device = "cpu" if factory is not None else args.device
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    refs, scene, split, learn, holdout = reference_split(args.dataset, args.seed)
    envelope = motor_envelope(learn)
    metadata = dict(status="initializing", dataset=str(args.dataset.resolve()), split=split,
                    train_references=[ref.episode for ref in learn], eval_references=[ref.episode for ref in holdout],
                    ball_xy_by_reference={ref.episode: ref.ball[0, :2].tolist() for ref in refs},
                    envs=args.envs, steps=args.steps, minutes=args.minutes, seed=args.seed,
                    motor_center=envelope[0], motor_scales=envelope[1],
                    actions=[*M1_JOINTS, "symmetric_jaw_opening"], future_offset_frames=FUTURE,
                    algorithm=args.algorithm,
                    wm_warmup=args.wm_warmup if args.algorithm == "supermimic" else None,
                    interaction_reward=interaction_version(args.carry_progress, args.assist_hold),
                    carry_progress_mode=args.carry_progress, ball_drop_frames=DROP_FRAMES,
                    ball_drop_reward=DROP_REWARD,
                    assist_hold=args.assist_hold,
                    assist_opening_threshold_m=ASSIST_OPENING_M if args.assist_hold else None,
                    rollout_scope="one physical target per original scattered-scene segment")
    validation = references_in_split(holdout, split, "validation")
    metadata.update(selection_split="validation", selection_references=[ref.episode for ref in validation])
    metadata.update(collector_backend="unilab_mujoco" if factory is not None else "mjlab",
                    collector_device=collector_device, learner_device=args.device,
                    collector_cpus=args.collector_cpus,
                    collector_scene=str(args.unilab_scene.resolve()) if args.unilab_scene else None)
    resume = initial_teacher = None
    if args.resume_from is not None:
        resume = load_resume(args.resume_from, metadata, args.minutes)
        previous_algorithm = resume["metadata"].get("algorithm")
        if previous_algorithm == "MuJoCo PPO":
            previous_algorithm = "ppo"
        if previous_algorithm != args.algorithm:
            parser.error("Resume requires the same algorithm. Use --initialize-from to transfer the actor.")
        metadata["resumed_from"] = str(args.resume_from.resolve())
    if args.initialize_from is not None:
        initial_teacher = load_resume(args.initialize_from, metadata, float("inf"))["teacher"]
        metadata["initialized_from"] = str(args.initialize_from.resolve())
    if args.evaluate_checkpoint is not None:
        resume = load_resume(args.evaluate_checkpoint, metadata, float("inf"))
        metadata["evaluated_checkpoint"] = str(args.evaluate_checkpoint.resolve())
        metadata["algorithm"] = resume["metadata"].get("algorithm")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    publish(args.output_dir / "run.json", metadata)
    stop = [False]

    def request_stop(_signum, _frame):
        stop[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    task, test = None, None
    try:
        evaluation_refs = holdout if args.evaluate_checkpoint is not None else validation
        test = TeacherTask(evaluation_refs, scene, collector_device, args.seed + 1000, len(evaluation_refs), envelope,
                           deterministic=True, carry_progress=args.carry_progress, assist_hold=args.assist_hold,
                           environment_factory=factory)
        if args.evaluate_checkpoint is not None:
            teacher = Teacher().to(collector_device).eval()
            teacher.load_state_dict(resume["teacher"])
            result = evaluate(test, teacher)
            result.update(iteration=resume["iteration"], checkpoint=metadata["evaluated_checkpoint"])
            publish(args.output_dir / "evaluation.json", result)
            metadata["status"] = "complete"
        else:
            task = TeacherTask(learn, scene, collector_device, args.seed, args.envs, envelope,
                               carry_progress=args.carry_progress, assist_hold=args.assist_hold,
                               environment_factory=factory)
            train(args, task, test, metadata, stop, resume, initial_teacher)
    except BaseException:
        metadata["status"] = "failed"
        raise
    finally:
        metadata["end"] = datetime.now().astimezone().isoformat()
        publish(args.output_dir / "run.json", metadata)
        for item in (task, test):
            if item is not None:
                item.env.close()


if __name__ == "__main__":
    main()
