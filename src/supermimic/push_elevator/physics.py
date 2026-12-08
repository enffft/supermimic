"""Short, independent MuJoCo holds and button contact measurements."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import LegIK
from .scene import GROUND, LEGS, WALL
from .workspace import STATES


@dataclass
class ButtonEvents:
    """Count each physical threshold crossing once per task, with contact attribution."""

    count: int

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.pressed = np.zeros(self.count, dtype=bool)
        self.triggered = np.zeros(self.count, dtype=bool)

    def update(self, displacement, contact, threshold, manipulation_leg):
        above = displacement >= threshold
        attribution = contact.button_forces > 0.0
        if len(above):
            attribution[0] = contact.button_feet[0, manipulation_leg]
        new = above & ~self.pressed & ~self.triggered & attribution
        self.pressed[:] = above & attribution
        self.triggered |= new
        return new


def attitude_error(quaternion, reference):
    return 2.0 * np.arccos(np.clip(abs(np.dot(quaternion, reference)), 0.0, 1.0))


def verify_configuration(scene, candidate, state, *, feedforward, attempt_press=False):
    """Initialize once, then apply only bounded joint torques to a floating base."""
    idx = STATES.index(state)
    if idx == 2:
        raise ValueError("Start the physical test with the cap at rest in brace or prepress")
    if attempt_press and idx != 1:
        raise ValueError("A physical press attempt must start in prepress")
    cfg = scene.config["physics"]
    m, d = scene.model, scene.data
    leg = LEGS.index(candidate.manipulation_leg)
    fixed = candidate.contact_types[idx] > 0
    start = candidate.qpos[idx]
    mj.mj_resetData(m, d)
    scene.set_state(start)
    steps = round(cfg["hold_seconds"] / m.opt.timestep)
    events = ButtonEvents(len(scene.button))
    samples = []
    pair_counts = {}
    ik = LegIK(scene) if attempt_press else None
    for step in range(steps):
        holding = not attempt_press or (step + 1) * m.opt.timestep <= 0.32
        blend = 0.0 if holding else np.clip(((step + 1) * m.opt.timestep - 0.32) / 0.55, 0.0, 1.0)
        blend = blend**3 * (10.0 + blend * (-15.0 + 6.0 * blend))
        target = (1.0 - blend) * start[7:] + blend * candidate.qpos[-1, 7:]
        if attempt_press:
            # The diagnostic controls only the short normal approach. Correct for
            # measured floating-base drift rather than pinning the base or the cap.
            centers = candidate.foot_centers[1].copy()
            displacement_feedback = (
                scene.button_geometry.trigger + 0.00015 - d.qpos[scene.button_qadr[0]]
            )
            depth = np.clip(
                scene.button_geometry.trigger
                - cfg["press_depth_offset"]
                + 0.85 * displacement_feedback,
                0.0,
                scene.button_geometry.travel,
            )
            centers[leg] = scene.button_center[0] + scene.surface.normal_world * (
                scene.radius[leg]
                + (1.0 - blend) * scene.config["solver"]["prepress_clearance"]
                - blend * depth
            )
            rotation = Rotation.from_quat(d.qpos[3:7], scalar_first=True)
            q, ok = ik.solve(d.qpos[:3], rotation.as_matrix(), centers, previous=d.qpos[7:19])
            if ok[leg]:
                target[3 * leg : 3 * leg + 3] = q[leg]
        torque = cfg["kp"] * (target - d.qpos[7:19]) - cfg["kd"] * d.qvel[6:18]
        if feedforward:
            torque += (1.0 - blend) * candidate.estimated_joint_torques[
                idx
            ] + blend * candidate.estimated_joint_torques[-1]
        scene.apply_torque(torque)
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        contact = scene.sample_contacts(candidate.contact_types[idx if holding else 2])
        displacement = d.qpos[scene.button_qadr].copy()
        event = events.update(displacement, contact, scene.button_geometry.trigger, leg)
        scene.colors(events.triggered)
        foot = d.geom_xpos[scene.foot].copy()
        normal = scene.normals[candidate.contact_types[idx]]
        drift = foot - candidate.foot_centers[idx]
        slip = np.linalg.norm(drift - (drift * normal).sum(axis=1)[:, None] * normal, axis=1)
        support_legs = slice(0, 2) if candidate.brace_only else [candidate.support_leg]
        front_normal_force = contact.forces[:2, WALL] @ scene.surface.normal_world
        support_force = np.min(front_normal_force[support_legs])
        rear_contact = contact.active[2:, GROUND]
        expected = contact.active[np.arange(4), candidate.contact_types[idx]]
        fell = (
            d.qpos[2] < 0.17
            or contact.nonfoot_terrain_contact
            or attitude_error(d.qpos[3:7], start[3:7]) > np.deg2rad(45.0)
        )
        pairs = contact.unexpected_pairs
        for label in pairs:
            pair_counts[label] = pair_counts.get(label, 0) + 1
        samples.append(
            {
                "time": float(d.time),
                "qpos": d.qpos.copy(),
                "support_force": support_force,
                "front_normal_force": front_normal_force,
                "torque": d.qfrc_actuator[6:18].copy(),
                "displacement": displacement,
                "velocity": d.qvel[scene.button_vadr].copy(),
                "button_force": contact.button_forces,
                "button_event": event,
                "button_contact_point": contact.button_points,
                "expected_contacts": expected[fixed],
                "rear_contacts": rear_contact,
                "slip": slip[fixed],
                "fell": fell,
                "base_drift": np.linalg.norm(d.qpos[:3] - start[:3]),
                "attitude_drift": np.rad2deg(attitude_error(d.qpos[3:7], start[3:7])),
                "unexpected_contact": contact.unexpected_count,
                "unexpected_penetration": contact.peak_unexpected_penetration,
            }
        )
        if fell:
            break
    trace = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
    contact_fraction = trace["expected_contacts"].mean(axis=0)
    hold = (
        not attempt_press
        and not trace["fell"].any()
        and len(samples) == steps
        and trace["base_drift"].max() <= cfg["base_drift"]
        and trace["attitude_drift"].max() <= cfg["tilt_drift_deg"]
        and trace["slip"].max() <= cfg["support_slip"]
        and contact_fraction.min() >= cfg["contact_fraction"]
        and trace["support_force"].mean() >= 0.5 * candidate.support_normal_threshold
        and not trace["unexpected_contact"].any()
    )
    success = (
        attempt_press
        and events.triggered[0]
        and not events.triggered[1:].any()
        and not trace["fell"].any()
        and trace["base_drift"].max() <= cfg["base_drift"]
        and trace["attitude_drift"].max() <= cfg["tilt_drift_deg"]
        and trace["slip"].max() <= cfg["support_slip"]
        and contact_fraction.min() >= cfg["contact_fraction"]
        and not trace["unexpected_contact"].any()
    )
    event_indices = np.flatnonzero(trace["button_event"][:, 0])
    error = None
    if len(event_indices):
        point = trace["button_contact_point"][event_indices[0], 0, leg]
        error = np.linalg.norm(
            scene.surface.world_to_surface(point)[:2]
            - scene.surface.world_to_surface(scene.button_center[0])[:2]
        )
    report = {
        "state": state,
        "feedforward": feedforward,
        "attempt_press": attempt_press,
        "duration_s": float(d.time),
        "fell": bool(trace["fell"].any()),
        "kinematic_valid": candidate.kinematic_valid,
        "static_dynamics_valid": candidate.static_dynamics_valid,
        "physics_hold_valid": bool(hold),
        "physics_press_valid": bool(success),
        "support_contact_fraction": contact_fraction.tolist(),
        "rear_contact_fraction": trace["rear_contacts"].mean(axis=0).tolist(),
        "mean_support_normal_n": float(trace["support_force"].mean()),
        "front_normal_mean_n": trace["front_normal_force"].mean(axis=0).tolist(),
        "peak_base_drift_m": float(trace["base_drift"].max()),
        "peak_attitude_drift_deg": float(trace["attitude_drift"].max()),
        "peak_support_slip_m": float(trace["slip"].max()),
        "peak_joint_torque_nm": np.abs(trace["torque"]).max(axis=0).tolist(),
        "peak_torque_ratio": float((np.abs(trace["torque"]) / scene.torque_limits).max()),
        "unexpected_pairs": pair_counts,
        "unexpected_contact_steps": int(np.count_nonzero(trace["unexpected_contact"])),
        "peak_unexpected_penetration_m": float(trace["unexpected_penetration"].max()),
        "peak_button_displacement_m": trace["displacement"].max(axis=0).tolist(),
        "peak_button_force_n": trace["button_force"].max(axis=0).tolist(),
        "button_trigger_times_s": [
            trace["time"][events].tolist() for events in trace["button_event"].T
        ],
        "target_triggered": bool(events.triggered[0]),
        "wrong_button_triggered": bool(events.triggered[1:].any()),
        "button_tangent_error_m": float(error) if error is not None else None,
    }
    return report, trace
