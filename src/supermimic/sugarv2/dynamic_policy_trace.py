"""Post-step wheel geometry and tracking diagnostics for deterministic M1 rollouts."""

import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, quat_apply
from supermimic.sugarv2.ball_teacher import BALL, CONTACT, TCP, Q
from supermimic.sugarv2.dynamic_control import heading_velocity, roll_pitch
from supermimic.sugarv2.dynamic_reference import EVENT_NAMES, JOINTS, REF_TCP
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.dynamic_wheels import wheel_position_fk, wheel_soft_contact, wheel_tread
from supermimic.sugarv2.interaction_reference import DT


def slip_statistics(lateral, mask=None):
    values = np.abs(lateral if mask is None else lateral[mask])
    if not values.size:
        return dict(samples=0, rms_m_s=0., mean_abs_m_s=0., p95_m_s=0.)
    return dict(samples=values.size, rms_m_s=float(np.sqrt(np.mean(values**2))),
                mean_abs_m_s=float(values.mean()), p95_m_s=float(np.quantile(values, .95)))


def _rotate(quat, vector):
    return quat_apply(quat[..., None, :].expand(*vector.shape[:-1], 4), vector)


class PolicyTrace:
    def __init__(self, lane, refs, contact_height=.003, contact_softness=.003):
        self.lane = lane
        self.refs = refs
        self.records = []
        self.planned_contact = []
        self.phases = []
        for ref in refs:
            with np.load(ref.path / "episode.npz", allow_pickle=False) as data:
                self.planned_contact.append(data["contact_mask"].astype(np.int8) if "contact_mask" in data else
                                            np.full((len(ref.frames), 4), -1, dtype=np.int8))
                self.phases.append(data["task_phase"] if "task_phase" in data else np.full(len(ref.frames), "unknown"))
        self.radius, self.half_width, self.axial_offset = wheel_tread(lane.model).float()
        self.contact_height, self.contact_softness = contact_height, contact_softness

    def append(self, state, frame, alive, task, jaw, logits, grasp, release, placement):
        lane = self.lane
        wait = lane.grasp_wait_step
        if wait is None:
            wait = torch.zeros((len(state), 6), dtype=torch.long)
        else:
            wait = torch.column_stack(wait)
        heading = lane.basket_wait_step
        heading = torch.zeros_like(wait) if heading is None else torch.column_stack(heading)
        self.records.append((state, frame, alive.clone(), task, lane.extra_sensor_values > 0,
                             jaw, logits[:, -1], grasp, lane.end_reason, wait, heading, release, placement))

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
        state, frame, alive, task, contact, jaw, logits, grasp, end, wait, heading, release, placement = (
            torch.stack(items) for items in zip(*self.records, strict=True))
        bank = self.lane.bank
        ref = bank.at(self.lane.rows, frame)
        actual_center, actual_height, lateral = bank.wheel_contact(state)
        soft_contact = wheel_soft_contact(actual_height, self.contact_height, self.contact_softness)
        ref_center, ref_height = self._wheel_geometry(ref, ref[..., JOINTS].index_select(-1, bank.legs))
        plan = np.stack([mask[index] for mask, index in zip(self.planned_contact, frame.numpy().T, strict=True)], axis=1)
        phases = np.stack([phase[index] for phase, index in zip(self.phases, frame.numpy().T, strict=True)], axis=1)
        actual_twist = heading_velocity(state)
        ref_twist = heading_velocity(ref).masked_fill(wait[..., :1].bool() | heading[..., :1].bool(), 0.)
        closest = (state[..., BALL] - state[..., TCP]).norm(dim=-1)
        contacts = state[..., CONTACT] > .5
        return dict(tracking_state=state.numpy(), reference_frame=frame.numpy(), reference_state=ref.numpy(),
                    tracking_alive=alive.numpy(), tracking_task=task.numpy(), wheel_position_base_m=actual_center.numpy(),
                    reference_task_phase=phases, target_ball_id=bank.order[self.lane.rows, task].numpy(),
                    reference_wheel_position_base_m=ref_center.numpy(), wheel_clearance_m=actual_height.numpy(),
                    reference_wheel_clearance_m=ref_height.numpy(), wheel_ground_contact=contact.numpy(),
                    wheel_lateral_slip_m_s=lateral.numpy(), wheel_soft_contact_weight=soft_contact.numpy(),
                    reference_wheel_contact_planned=plan, base_yaw_rad=heading_yaw(state[..., 3:7]).numpy(),
                    reference_base_yaw_rad=heading_yaw(ref[..., 3:7]).numpy(), base_yaw_rate_rad_s=actual_twist[..., 2].numpy(),
                    reference_base_yaw_rate_rad_s=ref_twist[..., 2].numpy(),
                    base_heading_velocity=actual_twist.numpy(), reference_heading_velocity=ref_twist.numpy(),
                    jaw_reference_m=jaw[..., 0].numpy(), jaw_residual_m=jaw[..., 1].numpy(), jaw_command_m=jaw[..., 2].numpy(),
                    jaw_actual_m=state[..., Q.stop - 2:Q.stop].mean(-1).numpy(), jaw_raw_output=logits.numpy(),
                    tcp_ball_distance_m=closest.numpy(), finger_contact=contacts.numpy(),
                    ball_height_m=(state[..., BALL.stop - 1] - self.lane.floor).numpy(),
                    true_grasp=grasp.numpy(), end_reason=end.numpy(), tracking_events=bank.events[self.lane.rows, task].numpy(),
                    grasp_clock_frozen=wait[..., 0].bool().numpy(), grasp_wait_entry=wait[..., 1].bool().numpy(),
                    grasp_wait_resume=wait[..., 2].bool().numpy(), grasp_wait_timeout=wait[..., 3].bool().numpy(),
                    grasp_wait_lift_success=wait[..., 4].bool().numpy(), grasp_wait_duration_steps=wait[..., 5].numpy(),
                    basket_turn_end_frame=bank.basket_turn_ends[self.lane.rows, task].numpy(),
                    basket_heading_frozen=heading[..., 0].bool().numpy(), basket_heading_entry=heading[..., 1].bool().numpy(),
                    basket_heading_resume=heading[..., 2].bool().numpy(), basket_heading_timeout=heading[..., 3].bool().numpy(),
                    basket_heading_wait_duration_steps=heading[..., 4].long().numpy(),
                    basket_heading_error_rad=heading[..., 5].numpy(), released=release.numpy(), placed=placement.numpy(),
                    physical_time_s=((torch.arange(len(frame)) + 1) * DT).numpy())


def tracking_metrics(trace):
    actual, ref = trace["tracking_state"], trace["reference_state"]
    alive = trace["tracking_alive"]
    yaw = trace["base_yaw_rad"] - trace["reference_base_yaw_rad"]
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    distance = np.linalg.norm(actual[..., BALL] - actual[..., TCP], axis=-1)
    closest = np.min(np.where(alive & (trace["tracking_task"] == 0), distance, np.inf), axis=0)
    wheel = trace["wheel_position_base_m"] - trace["reference_wheel_position_base_m"]
    twist = trace["base_heading_velocity"] - trace["reference_heading_velocity"]
    squared = dict(base_xy_rmse_m=np.sum((actual[..., :2] - ref[..., :2])**2, axis=-1), base_yaw_rmse_rad=yaw**2,
                   base_velocity_rmse_m_s=np.sum((actual[..., 7:10] - ref[..., 7:10])**2, axis=-1),
                   base_planar_velocity_rmse_m_s=np.sum(twist[..., :2]**2, axis=-1),
                   base_yaw_rate_rmse_rad_s=twist[..., 2]**2,
                   wheel_position_rmse_m=np.mean(np.sum(wheel**2, axis=-1), axis=-1),
                   tcp_rmse_m=np.sum((actual[..., TCP] - ref[..., REF_TCP][..., :3])**2, axis=-1))
    axes = (roll_pitch(torch.from_numpy(actual[..., 3:7])) - roll_pitch(torch.from_numpy(ref[..., 3:7]))).numpy()
    squared.update(base_z_rmse_m=(actual[..., 2] - ref[..., 2])**2,
                   base_roll_rmse_rad=axes[..., 0]**2, base_pitch_rmse_rad=axes[..., 1]**2,
                   arm_rmse_rad=np.square(actual[..., Q.start + 16:Q.start + 22] -
                                          ref[..., JOINTS.start + 16:JOINTS.start + 22]).mean(-1))
    grasp_frozen = trace["grasp_clock_frozen"]
    basket_frozen = trace["basket_heading_frozen"]
    frozen = grasp_frozen | basket_frozen

    def rmse(mask, index=slice(None)):
        return {key: float(np.sqrt(value[:, index][mask].mean())) for key, value in squared.items()} if mask.any() else None

    rows = []
    for i, keep in enumerate(alive.T):
        wait = grasp_frozen[:, i]
        basket_wait = basket_frozen[:, i]
        durations = trace["grasp_wait_duration_steps"][keep, i]
        durations = durations[durations > 0]
        contacts = trace["finger_contact"][keep, i]
        first = trace["tracking_task"][:, i] == 0
        first_live = keep & first
        rows.append(dict(**rmse(keep, i), min_tcp_ball_m=float(closest[i]),
                         termination=END_REASONS[int(trace["end_reason"][keep, i][-1])],
                         bilateral_contact_steps=int(contacts.all(-1).sum()), any_contact_steps=int(contacts.any(-1).sum()),
                         first_ball_bilateral=bool(trace["finger_contact"][first_live, i].all(-1).any()),
                         first_ball_lifted=bool(trace["true_grasp"][first_live, i].any()),
                         normal_tracking=rmse(keep & ~(wait | basket_wait), i), grasp_wait_tracking=rmse(keep & wait, i),
                         basket_heading_wait_tracking=rmse(keep & basket_wait, i),
                         basket_heading_entries=int(trace["basket_heading_entry"][keep, i].sum()),
                         basket_heading_resumes=int(trace["basket_heading_resume"][keep, i].sum()),
                         basket_heading_timeouts=int(trace["basket_heading_timeout"][keep, i].sum()),
                         grasp_wait_frames=int((keep & wait).sum()),
                         grasp_wait_entries=int(trace["grasp_wait_entry"][keep, i].sum()),
                         grasp_wait_contact_successes=int(trace["grasp_wait_resume"][keep, i].sum()),
                         grasp_wait_timeouts=int(trace["grasp_wait_timeout"][keep, i].sum()),
                         grasp_wait_released_then_lift_successes=int(trace["grasp_wait_lift_success"][keep, i].sum()),
                         grasp_wait_completed_durations_steps=durations.tolist()))
    totals = rmse(alive)
    totals["median_min_tcp_ball_m"] = float(np.median(closest))
    totals["normal_tracking"] = rmse(alive & ~frozen)
    totals["grasp_wait_tracking"] = rmse(alive & grasp_frozen)
    totals["basket_heading_wait_tracking"] = rmse(alive & basket_frozen)
    turn = alive & (np.abs(trace["reference_base_yaw_rate_rad_s"]) >= .2)
    airborne = turn[..., None] & (trace["reference_wheel_contact_planned"] == 0)
    errors = trace["wheel_clearance_m"] - trace["reference_wheel_clearance_m"]
    totals["turn_wheel_lift_samples"] = int(airborne.sum())
    totals["turn_wheel_lift_rmse_m"] = float(np.sqrt(np.mean(errors[airborne] ** 2))) if airborne.any() else None
    totals["ground_slip"] = slip_statistics(trace["wheel_lateral_slip_m_s"],
                                            alive[..., None] & trace["wheel_ground_contact"])
    totals["turn_ground_slip"] = slip_statistics(trace["wheel_lateral_slip_m_s"],
                                                 turn[..., None] & trace["wheel_ground_contact"])
    totals["event_names"] = EVENT_NAMES
    return rows, totals
