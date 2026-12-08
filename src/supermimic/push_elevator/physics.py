"""Independent, unpinned MuJoCo playback with torque-limited joint PD."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import GROUND, PRESS, WALL


def measure_contacts(scene, kinds, manipulation_leg):
    m, d = scene.model, scene.data
    slide_force = np.zeros(2)
    contact_points = np.full((2, 3), np.nan)
    point_force = np.zeros(2)
    manipulation_foot = scene.foot[manipulation_leg]
    contacts = np.zeros(4, dtype=bool)
    foot_forces = np.zeros((4, 3))
    wrench = np.zeros(6)
    for i, ct in enumerate(d.contact):
        if ct.efc_address < 0:
            continue
        g1, g2 = ct.geom
        for b, button in enumerate(scene.button):
            if button in (g1, g2):
                mj.mj_contactForce(m, d, i, wrench)
                world_force = ct.frame.reshape(3, 3).T @ wrench[:3]
                axial = world_force[0]*(1. if button == g2 else -1.)
                slide_force[b] += axial
                if manipulation_foot in (g1, g2) and axial > point_force[b]:
                    contact_points[b] = ct.pos
                    point_force[b] = axial
        for leg, foot in enumerate(scene.foot):
            other = g1 if foot == g2 else g2 if foot == g1 else -1
            geom = {GROUND: scene.floor, WALL: scene.wall, PRESS: scene.button[0]}.get(kinds[leg], -2)
            if other == geom:
                mj.mj_contactForce(m, d, i, wrench)
                foot_forces[leg] += (ct.frame.reshape(3, 3).T @ wrench[:3])*(1. if foot == g2 else -1.)
                contacts[leg] = True
    return slide_force, contacts, foot_forces, contact_points


def replay(scene, reference, mode="full", feedforward=True):
    pc = scene.config["physics"]
    phases = reference["task_phase"]
    manipulation_leg = int(reference["manipulation_leg_id"])
    mode_phase = {"double_brace": "double_brace", "single_support": "reaching",
                  "press_segment": "pressing"}
    start, stop = 0, len(phases)-1
    static = mode in ("double_brace", "single_support")
    if mode != "full":
        phase_indices = np.flatnonzero(phases == mode_phase[mode])
        if static:
            start = (int(phase_indices[len(phase_indices)//2]) if mode == "double_brace"
                     else int(phase_indices[-1]))
            stop = start
        else:
            start, stop = int(phase_indices[0])-1, int(np.flatnonzero(phases == "retraction")[-1])
    m, d = scene.model, scene.data
    mj.mj_resetData(m, d)
    # Single reset per independent run. All state thereafter comes from mj_step.
    scene.set_state(reference["qpos"][start], None if static else reference["qvel"][start])
    step, dt = m.opt.timestep, float(reference["dt"])
    total = pc["segment_hold"] if static else (stop-start)*dt
    limits = m.actuator_ctrlrange
    records = []
    previous = np.zeros(2, dtype=bool)
    base_rot = Rotation.from_quat(reference["base_quat"], scalar_first=True)
    first_tracking_loss = None
    for i in range(round(total/step)+1):
        t = i*step
        fractional = min(stop, start+t/dt)
        frame = min(stop, int(fractional+1e-9))
        blend = fractional-frame
        right = min(stop, frame+1)
        joint = reference["joint_pos"][frame]*(1.-blend)+reference["joint_pos"][right]*blend
        vel = np.zeros(12) if static else reference["joint_vel"][frame]
        torque = pc["kp"]*(joint-d.qpos[7:19])+pc["kd"]*(vel-d.qvel[6:18])
        if feedforward:
            torque += reference["estimated_joint_torque"][frame]
        d.ctrl[:] = np.clip(torque, limits[:, 0], limits[:, 1])
        mj.mj_step(m, d)
        # mj_step integrates after computing previous-state contact kinematics.
        mj.mj_forward(m, d)
        kinds = reference["contact_type"][frame]
        force, contacts, foot_forces, points = measure_contacts(scene, kinds, manipulation_leg)
        apex = d.geom_xpos[scene.foot[manipulation_leg]] + [scene.radius[manipulation_leg], 0., 0.]
        error_at_button = apex-scene.button_center[0]-[d.qpos[19], 0., 0.]
        triggered = d.qpos[19:] >= scene.trigger
        events = triggered & ~previous
        previous = triggered.copy()
        error = np.linalg.norm(d.qpos[:3]-reference["base_pos"][frame])
        angle = (Rotation.from_quat(d.qpos[3:7], scalar_first=True)*base_rot[frame].inv()).magnitude()
        active = np.isin(kinds, (GROUND, WALL))
        support_ok = np.all(contacts[active])
        tracking_ok = (error <= pc["base_error"] and angle <= np.deg2rad(pc["posture_error_deg"]))
        unexpected = scene.unexpected(kinds)
        penetration = max((item[2] for item in unexpected), default=0.)
        if first_tracking_loss is None and not tracking_ok:
            first_tracking_loss = {"time_s": t, "phase": str(phases[frame]),
                                   "base_error_m": float(error), "attitude_error_deg": float(np.rad2deg(angle))}
        records.append((t+step, frame, d.qpos.copy(), d.qvel.copy(), force, triggered.copy(),
                        events, contacts, foot_forces, points, apex, error_at_button, float(error),
                        float(np.rad2deg(angle)), support_ok, tracking_ok, d.ctrl.copy(), penetration))
    keys = ("timestamps", "reference_frame", "qpos", "qvel", "button_contact_force",
            "button_triggered", "button_trigger_event", "contact_observed", "foot_contact_force_world",
            "button_contact_point_world", "manipulation_sphere_apex_world", "button_alignment_error_world",
            "base_error_m", "attitude_error_deg", "support_observed", "tracking_ok",
            "executed_joint_torque", "unexpected_penetration_m")
    data = {key: np.array(items) for key, items in zip(keys, zip(*records), strict=True)}
    data["task_phase"] = phases[data["reference_frame"]]
    data["button_displacement"] = data["qpos"][:, 19:]
    data["button_velocity"] = data["qvel"][:, 18:]
    data["wrong_button_triggered"] = data["button_triggered"][:, 1]
    data["wrong_button_trigger_event"] = data["button_trigger_event"][:, 1]
    target_events, wrong_events = data["button_trigger_event"].sum(axis=0)
    supported = float(data["support_observed"].mean())
    settle = max(1, round(pc["recovery_hold"]/step))
    expected = data["task_phase"] == "pressing"
    press_success = bool(np.any(data["button_trigger_event"][:, 0] & expected
                                & data["tracking_ok"] & data["support_observed"]
                                & (data["button_contact_force"][:, 0] > 0.)))
    settled = bool(data["support_observed"][-settle:].all() and data["tracking_ok"][-settle:].all())
    base_height = np.abs(data["qpos"][:, 2]-reference["base_pos"][data["reference_frame"], 2])
    release_valid = bool(target_events and data["button_displacement"][-1, 0] <= pc["release_tolerance"])
    support_success = bool(static and data["tracking_ok"].all()
                           and supported >= pc["support_fraction"] and settled)
    full_success = bool(mode == "full" and press_success and not wrong_events
                        and data["tracking_ok"].all() and settled
                        and supported >= pc["support_fraction"])
    segment_success = bool((support_success or (mode == "press_segment" and press_success
                                                and data["tracking_ok"].all() and release_valid)) and not wrong_events)
    wall_load = -data["foot_contact_force_world"][:, :, 0]
    wall_mask = reference["contact_type"][data["reference_frame"]] == WALL
    event_times = {
        name: data["timestamps"][data["button_trigger_event"][:, i]].tolist()
        for i, name in enumerate(("target", "wrong"))
    }
    trigger_rows = np.flatnonzero(data["button_trigger_event"][:, 0])
    trigger_alignment = None
    if len(trigger_rows):
        j = trigger_rows[0]
        ball_error = data["button_alignment_error_world"][j]
        contact_error = data["button_contact_point_world"][j, 0] - scene.button_center[0]
        trigger_alignment = {
            "sphere_apex_tangent_error_m": float(np.linalg.norm(ball_error[1:])),
            "sphere_apex_signed_normal_error_m": float(ball_error[0]),
            "contact_tangent_error_m": float(np.linalg.norm(contact_error[1:]))
            if np.isfinite(contact_error).all() else None,
        }
    return data, {
        "mode": mode, "start_reference_frame": start, "stop_reference_frame": stop,
        "feedforward": feedforward, "duration_s": float(data["timestamps"][-1]),
        "peak_button_displacement_m": data["button_displacement"].max(axis=0).tolist(),
        "peak_button_contact_force_n": data["button_contact_force"].max(axis=0).tolist(),
        "target_trigger_count": int(target_events), "wrong_trigger_count": int(wrong_events),
        "button_trigger_times_s": event_times, "press_valid": press_success, "release_valid": release_valid,
        "alignment_at_first_target_trigger": trigger_alignment,
        "support_observed_fraction": supported, "terminal_settled": settled,
        "support_valid": support_success, "physics_segment_valid": segment_success,
        "physics_full_valid": full_success, "first_tracking_loss": first_tracking_loss,
        "mean_wall_normal_force_n_per_foot": [float(wall_load[:, j][wall_mask[:, j]].mean())
                                               if wall_mask[:, j].any() else None for j in range(4)],
        "peak_base_height_error_m": float(base_height.max()),
        "peak_base_error_m": float(data["base_error_m"].max()),
        "peak_attitude_error_deg": float(data["attitude_error_deg"].max()),
        "peak_unexpected_penetration_m": float(data["unexpected_penetration_m"].max()),
        "peak_motor_ratio": float(np.max(np.abs(data["executed_joint_torque"])/limits[:, 1])),
    }
