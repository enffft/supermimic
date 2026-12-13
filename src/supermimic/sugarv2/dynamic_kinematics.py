"""Differentiable M1 end-effector kinematics on the model's state layout."""

import torch

from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse
from supermimic.sugarv2.ball_teacher import Q


class TcpKinematics:
    def __init__(self, lane, device):
        self.chain = G1Kinematics(lane.model, device=device, target_body=lane.body_names[0])
        self.position_indices = lane.robot_q.to(device)
        self.velocity_indices = lane.robot_v.to(device)
        self.offset = lane.tcp_offset.to(device)

    def __call__(self, root_pos, root_quat, linear_velocity, angular_velocity, joints, joint_velocity):
        shape = root_pos.shape[:-1]
        qpos = root_pos.new_zeros((*shape, self.chain.nq))
        qvel = root_pos.new_zeros((*shape, self.chain.nv))
        qpos[..., :3] = root_pos
        qpos[..., 3:7] = root_quat
        qpos[..., self.position_indices] = joints
        qvel[..., :3] = linear_velocity
        qvel[..., 3:6] = quat_apply_inverse(root_quat, angular_velocity)
        qvel[..., self.velocity_indices] = joint_velocity
        link = self.chain(qpos, qvel)
        orientation = link["quat"][..., -1, :]
        shift = quat_apply(orientation, self.offset.expand_as(root_pos))
        return (link["pos"][..., -1, :] + shift, orientation,
                link["lin_vel"][..., -1, :] + torch.cross(link["ang_vel"][..., -1, :], shift, dim=-1))

    def position(self, state):
        leading = state.shape[:-1]
        state = state.reshape(-1, state.shape[-1])
        joints = state.new_zeros((len(state), self.chain.nq))
        joints[:, :7] = state[:, :7]
        joints[:, self.position_indices] = state[:, Q]
        link = self.chain(joints)
        rotation = link["quat"][:, -1]
        return (link["pos"][:, -1] + quat_apply(rotation, self.offset.expand(len(state), -1))).reshape(*leading, 3)
