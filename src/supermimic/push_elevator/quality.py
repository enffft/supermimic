"""Framewise geometry, contact and floating-base dynamics validation."""
from __future__ import annotations

import numpy as np

from .dynamics import ForceSolver, contact_points
from .motion import body_state
from .scene import FREE, PRESS, SPEC


def norm(values):
    return np.linalg.norm(values, axis=-1)


def screen(scene, motion, dynamics=True):
    q = scene.config["quality"]
    count = len(motion["qpos"])
    solver = ForceSolver(scene) if dynamics else None
    feet, body_p, body_q, body_v, body_w, com = [], [], [], [], [], []
    forces = np.zeros((count, 4, 3))
    torques = np.zeros((count, 12))
    residual = np.zeros((count, 6))
    use = np.zeros((count, 4))
    dynamics_ok = np.zeros(count, dtype=bool)
    depth = np.zeros(count)
    collision = []
    button_speed = motion["button_press_velocity_reference"]
    for i, (pos, vel, acc, kinds, press) in enumerate(zip(
        motion["qpos"], motion["qvel"], motion["qacc"], motion["contact_type"],
        motion["button_press_reference"], strict=True,
    )):
        scene.set_state(pos, vel, press)
        d = scene.data
        foot = d.geom_xpos[scene.foot].copy()
        bp, bq, bv, bw = body_state(scene, foot)
        feet.append(foot)
        body_p.append(bp)
        body_q.append(bq)
        body_v.append(bv)
        body_w.append(bw)
        com.append(d.subtree_com[scene.root].copy())
        unexpected = scene.unexpected(kinds)
        if unexpected:
            worst = max(unexpected, key=lambda ct: ct[2])
            depth[i] = worst[2]
            if depth[i] > q["unexpected_penetration"]:
                collision.append({"frame": i, "geoms": worst[:2], "penetration_m": worst[2]})
        if dynamics:
            button_force = max(0., scene.config["scene"]["spring"]*press
                               + scene.config["scene"]["damping"]*button_speed[i])
            f, tau, error, utilization = solver.evaluate(
                kinds, acc, button_force,
                weights=motion["contact_gain"][i],
            )
            forces[i], torques[i], residual[i], use[i] = f, tau, error, utilization
            dynamics_ok[i] = solver.feasible(tau, error, utilization)
    feet, body_v = np.array(feet), np.array(body_v)
    body_w = np.array(body_w)
    foot_vel = body_v[:, 1:]
    kinds = motion["contact_type"]
    mask = kinds != FREE
    support = mask & (kinds != PRESS)
    landed = support & ~np.r_[support[:1], support[:-1]]
    support_speed = np.max(norm(foot_vel)[support], initial=0.)
    landing_speed = np.max(norm(foot_vel)[landed], initial=0.)
    drift = np.zeros_like(feet)
    for i in range(1, count):
        keep = support[i] & support[i-1] & (kinds[i] == kinds[i-1])
        drift[i, keep] = drift[i-1, keep] + feet[i, keep] - feet[i-1, keep]
    joint_margin = np.minimum(motion["joint_pos"]-scene.limit[:, 0],
                              scene.limit[:, 1]-motion["joint_pos"]).min(axis=1)
    ik_error = norm(feet-motion["foot_target"]).max(axis=1)
    manip = int(motion["manipulation_leg_id"])
    contact = feet[:, manip] + [scene.radius[manip], 0., 0.]
    button_error = contact - scene.button_center[0]
    button_error[:, 0] -= motion["button_press_reference"]
    button_contact = kinds[:, manip] == PRESS
    tangent = float(norm(button_error[button_contact, 1:]).max(initial=0.))
    normal = float(np.abs(button_error[button_contact, 0]).max(initial=0.))
    joint_speed = np.abs(motion["joint_vel"]).max(axis=0)
    kinematic_ok = (motion["ik_valid"].all(axis=1) & (ik_error <= q["ik_error"])
                    & (joint_margin >= q["joint_margin"]) & (depth <= q["unexpected_penetration"])
                    & ((norm(foot_vel) <= q["support_speed"]) | ~support).all(axis=1)
                    & ((norm(foot_vel) <= q["landing_speed"]) | ~landed).all(axis=1)
                    & (np.abs(motion["joint_vel"]) <= q["joint_speed"]).all(axis=1))
    kinematic_ok[button_contact] &= (tangent <= q["tangent_error"]) & (normal <= q["normal_error"])
    kinematic_valid = bool(kinematic_ok.all() and button_contact.any()
                           and (motion["button_press_reference"] >= scene.trigger).any()
                           and np.isfinite(motion["qpos"]).all())
    dynamics_candidate = bool(kinematic_valid and dynamics and dynamics_ok.all())
    motion.update(
        foot_pos_world=feet, foot_vel_world=foot_vel, contact_point=contact_points(scene, feet, kinds),
        com_position=np.array(com), body_names=np.array(SPEC.tracked_body_names),
        body_pos_w=np.array(body_p), body_quat_w=np.array(body_q), body_lin_vel_w=body_v,
        body_ang_vel_w=body_w, estimated_contact_force=forces, estimated_joint_torque=torques,
        dynamics_residual=residual, friction_utilization=use, kinematic_valid=kinematic_valid,
        dynamics_candidate=dynamics_candidate, kinematic_frame_valid=kinematic_ok,
        dynamics_frame_feasible=dynamics_ok, unexpected_penetration=depth,
        button_tangent_error=norm(button_error[:, 1:]), button_normal_error=button_error[:, 0],
        manipulation_contact_point=contact,
    )
    phases = motion["task_phase"]
    phase_results = {}
    for phase in dict.fromkeys(phases.tolist()):
        idx = phases == phase
        selected = np.flatnonzero(idx)
        fails = np.flatnonzero(idx & ~kinematic_ok)
        failing_dynamics = np.flatnonzero(idx & ~dynamics_ok)
        phase_results[phase] = {
            "start_s": float(motion["timestamps"][selected[0]]),
            "end_s": float(motion["timestamps"][selected[-1]]),
            "frames": int(idx.sum()),
            "invalid_kinematic_frames": int(fails.size),
            "first_invalid_frame": int(fails[0]) if fails.size else None,
            "ik_invalid_frames": int((~motion["ik_valid"][idx].all(axis=1)).sum()),
            "minimum_joint_margin_rad": float(joint_margin[idx].min()),
            "peak_support_speed_m_s": float(norm(foot_vel[idx])[support[idx]].max(initial=0.)),
            "peak_joint_speed_rad_s": float(np.abs(motion["joint_vel"][idx]).max()),
            "max_fk_error_m": float(ik_error[idx].max()),
            "max_penetration_m": float(depth[idx].max()),
            "dynamics_feasible_fraction": float(dynamics_ok[idx].mean()) if dynamics else None,
            "first_infeasible_dynamics_frame": int(failing_dynamics[0]) if dynamics and failing_dynamics.size else None,
        }
    return {
        "kinematic_valid": kinematic_valid, "dynamics_candidate": dynamics_candidate,
        "invalid_frames": int((~kinematic_ok).sum()), "ik_error_m": float(ik_error.max()),
        "minimum_joint_margin_rad": float(joint_margin.min()),
        "max_penetration_m": float(depth.max()), "unexpected_collisions": collision,
        "peak_joint_speed_rad_s": joint_speed.tolist(),
        "support_speed_m_s": float(support_speed), "landing_speed_m_s": float(landing_speed),
        "support_slip_m": float(norm(drift).max()),
        "button_tangent_error_m": tangent, "button_normal_error_m": normal,
        "expected_button_trigger_count": int((motion["task_events"] == "expected_target_trigger").sum()),
        "dynamics_feasible_fraction": float(dynamics_ok.mean()) if dynamics else None,
        "max_force_residual_n": float(norm(residual[:, :3]).max()) if dynamics else None,
        "max_moment_residual_nm": float(norm(residual[:, 3:]).max()) if dynamics else None,
        "peak_friction_utilization": float(use.max()) if dynamics else None,
        "peak_joint_torque_nm": np.abs(torques).max(axis=0).tolist() if dynamics else None,
        "peak_torque_ratio": (np.abs(torques).max(axis=0)/solver.limits).tolist() if dynamics else None,
        "com_range_m": [np.min(com, axis=0).tolist(), np.max(com, axis=0).tolist()],
        "duration_s": float(motion["timestamps"][-1]), "phases": phase_results,
    }
