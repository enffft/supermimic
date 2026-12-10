"""Post-step wheel geometry and tracking diagnostics for deterministic M1 rollouts."""

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, quat_apply
from supermimic.sugarv2.ball_teacher import BALL, TCP, Q
from supermimic.sugarv2.dynamic_reference import JOINTS, REF_TCP
from supermimic.sugarv2.dynamic_wheels import WHEEL_LINKS, wheel_position_fk


def _rotate(quat, vector):
    return quat_apply(quat[..., None, :].expand(*vector.shape[:-1], 4), vector)


def _yaw_rate(root):
    forward = quat_apply(root[..., 3:7], root.new_tensor((1., 0., 0.)).expand_as(root[..., :3]))
    omega = root[..., 10:13]
    return omega[..., 2] - forward[..., 2] * (forward[..., :2] * omega[..., :2]).sum(-1) / (
        forward[..., :2].square().sum(-1).clamp_min(1e-8))


class PolicyTrace:
    def __init__(self, lane, refs):
        self.lane = lane
        self.refs = refs
        self.records = []
        self.planned_contact = []
        for ref in refs:
            with np.load(ref.path / "episode.npz", allow_pickle=False) as data:
                self.planned_contact.append(data["contact_mask"].astype(np.int8) if "contact_mask" in data else
                                            np.full((len(ref.frames), 4), -1, dtype=np.int8))
        geoms = [lane.model.geom(f"robot/{link}_collision") for link in WHEEL_LINKS]
        if any(geom.type[0] != mujoco.mjtGeom.mjGEOM_CYLINDER or not np.allclose(geom.pos[[0, 2]], 0.)
               or not np.allclose(np.abs(geom.quat), [2**-.5, 2**-.5, 0., 0.], atol=1e-6) for geom in geoms):
            raise ValueError("Wheel height requires an axially offset tread cylinder aligned with the wheel hinge")
        self.radius, self.half_width, self.axial_offset = torch.tensor(
            [[geom.size[0], geom.size[1], geom.pos[1]] for geom in geoms], dtype=torch.float32).T

    def append(self, state, frame, alive, task):
        self.records.append((state, frame, alive.clone(), task, self.lane.extra_sensor_values > 0))

    def _wheel_geometry(self, root, q):
        center = wheel_position_fk(q)
        abad = q[..., ::3]
        local_axis = torch.stack((torch.zeros_like(abad), abad.cos(), abad.sin()), dim=-1)
        vertical = _rotate(root[..., 3:7], local_axis)[..., 2]
        center_z = root[..., 2, None] + _rotate(root[..., 3:7], center)[..., 2]
        radial_depth = self.radius * (1. - vertical.square()).clamp_min(0.).sqrt()
        height = center_z + self.axial_offset * vertical - radial_depth - self.half_width * vertical.abs() - self.lane.floor
        return center, height

    def arrays(self):
        if not self.records:
            return {}
        state, frame, alive, task, contact = (torch.stack(items) for items in zip(*self.records, strict=True))
        bank = self.lane.bank
        ref = bank.at(self.lane.rows, frame)
        actual_center, actual_height = self._wheel_geometry(state, state[..., Q].index_select(-1, bank.legs))
        ref_center, ref_height = self._wheel_geometry(ref, ref[..., JOINTS].index_select(-1, bank.legs))
        plan = np.stack([mask[index] for mask, index in zip(self.planned_contact, frame.numpy().T, strict=True)], axis=1)
        return dict(tracking_state=state.numpy(), reference_frame=frame.numpy(), reference_state=ref.numpy(),
                    tracking_alive=alive.numpy(), tracking_task=task.numpy(), wheel_position_base_m=actual_center.numpy(),
                    reference_wheel_position_base_m=ref_center.numpy(), wheel_clearance_m=actual_height.numpy(),
                    reference_wheel_clearance_m=ref_height.numpy(), wheel_ground_contact=contact.numpy(),
                    reference_wheel_contact_planned=plan, base_yaw_rad=heading_yaw(state[..., 3:7]).numpy(),
                    reference_base_yaw_rad=heading_yaw(ref[..., 3:7]).numpy(), base_yaw_rate_rad_s=_yaw_rate(state).numpy(),
                    reference_base_yaw_rate_rad_s=_yaw_rate(ref).numpy())


def tracking_metrics(trace):
    actual, ref = trace["tracking_state"], trace["reference_state"]
    alive = trace["tracking_alive"]
    yaw = trace["base_yaw_rad"] - trace["reference_base_yaw_rad"]
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    distance = np.linalg.norm(actual[..., BALL] - actual[..., TCP], axis=-1)
    closest = np.min(np.where(alive & (trace["tracking_task"] == 0), distance, np.inf), axis=0)
    wheel = trace["wheel_position_base_m"] - trace["reference_wheel_position_base_m"]
    squared = dict(base_xy_rmse_m=np.sum((actual[..., :2] - ref[..., :2])**2, axis=-1), base_yaw_rmse_rad=yaw**2,
                   base_velocity_rmse_m_s=np.sum((actual[..., 7:10] - ref[..., 7:10])**2, axis=-1),
                   base_yaw_rate_rmse_rad_s=(trace["base_yaw_rate_rad_s"] - trace["reference_base_yaw_rate_rad_s"])**2,
                   wheel_position_rmse_m=np.mean(np.sum(wheel**2, axis=-1), axis=-1),
                   tcp_rmse_m=np.sum((actual[..., TCP] - ref[..., REF_TCP][..., :3])**2, axis=-1))
    rows = [dict(**{key: float(np.sqrt(value[keep, i].mean())) for key, value in squared.items()},
                 min_tcp_ball_m=float(closest[i])) for i, keep in enumerate(alive.T)]
    totals = {key: float(np.sqrt(value[alive].mean())) for key, value in squared.items()}
    totals["median_min_tcp_ball_m"] = float(np.median(closest))
    return rows, totals
