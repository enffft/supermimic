"""Annotate named, flat-ground Go2W references without advancing physics."""

from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from . import FIELDS, SWING
from .contact_force import FAILED, FAST, FLIGHT, QP, RELAXED, STATUS, ContactForce
from .dynamics import backend
from .trajectories import rotations, smootherstep

TORQUE_CONFIG = Path(__file__).with_name("torque_config.yaml")

LABELS = {
    "contact_weight": (("T", 4), "1", "smootherstep load envelope of active wheels"),
    "base_lin_acc": (("T", 3), "m/s^2", "world"),
    "base_ang_acc": (("T", 3), "rad/s^2", "world"),
    "leg_qdd": (("T", 12), "rad/s^2", "logical leg order"),
    "wheel_qdd": (("T", 4), "rad/s^2", "logical wheel order"),
    "contact_force": (("T", 4, 3), "N", "world xyz, logical wheel order"),
    "torque_leg_ff": (("T", 12), "Nm", "logical leg order"),
    "torque_wheel_ff": (("T", 4), "Nm", "logical wheel order"),
    "joint_torque": (("T", 16), "Nm", "logical leg then wheel order, unbounded"),
    "dynamics_residual": (("T", 6), "N, Nm", "world xyz force and moment about base origin"),
    "dynamics_residual_normalized": (
        ("T",),
        "1",
        "norm of residual divided by weight and weight times length",
    ),
    "torque_limit_violation": (("T", 16), "Nm", "positive excess beyond the actuator bounds"),
    "friction_violation": (("T", 4), "N", "maximum of friction pyramid or unilateral violation"),
    "contact_material_velocity": (("T", 4, 3), "m/s", "world xyz, J(q)v at the instant contact"),
    "slip_force_conflict": (("T", 4), "bool", "tangential force adds power to appreciable slip"),
    "solver_status": (("T",), "enum", "force allocation status, see manifest"),
    "solver_iterations": (("T",), "count", "total OSQP iterations"),
    "solver_primal_residual": (("T",), "1", "scaled OSQP residual, zero on direct path"),
    "solver_dual_residual": (("T",), "1", "scaled OSQP residual, zero on direct path"),
    "torque_valid": (("T",), "bool", "offline residual, support and actuator checks passed"),
}

ACCELERATIONS = {
    "base_lin_acc": "base_lin_vel",
    "base_ang_acc": "base_ang_vel",
    "leg_qdd": "leg_qd",
    "wheel_qdd": "wheel_qd",
}


def load_torque_config(path):
    config = yaml.safe_load(Path(path).read_text())
    for key in (
        "contact_loading_seconds",
        "contact_unloading_seconds",
        "normal_cap_weight_fraction",
    ):
        if key in config and (not np.isfinite(config[key]) or config[key] < 0):
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in (
        "characteristic_length",
        "force_regularization",
        "solver_tolerance",
        "friction_transition_speed",
        "residual_limit",
        "contact_height_tolerance_m",
        "slip_speed_m_s",
    ):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in (
        "force_smoothing",
        "torque_limit_tolerance_nm",
        "slip_force_tolerance_n",
        "friction",
    ):
        if config[key] is not None and (not np.isfinite(config[key]) or config[key] < 0):
            raise ValueError(f"{key} must be nonnegative and finite")
    if not isinstance(config["solver_max_iterations"], int) or config["solver_max_iterations"] < 1:
        raise ValueError("solver_max_iterations must be a positive integer")
    return config


class Annotator:
    def __init__(self, name="auto", config=None, robot=None):
        self.config = load_torque_config(TORQUE_CONFIG) if config is None else config
        self.backend = backend(name, robot)
        self.robot = r = self.backend.robot
        m = r.model
        self.mass = float(m.body_mass.sum())
        self.weight = self.mass * float(-m.opt.gravity[2])
        if self.weight <= 0 or np.any(m.opt.gravity[:2]):
            raise ValueError("Expected vertical gravity on the flat model")
        if np.any(m.jnt_stiffness) or np.any(m.body_gravcomp) or m.ntendon:
            raise ValueError("Unexpected passive dynamics on the Go2W model")
        self.damping = m.dof_damping[r.qvel].copy()
        self.frictionloss = m.dof_frictionloss[r.qvel].copy()
        if not (
            np.all(m.actuator_gear[r.actuators, 0] == 1)
            and np.all(m.actuator_ctrllimited[r.actuators])
        ):
            raise ValueError("Expected unit-gear actuators with finite control ranges")
        self.effort = m.actuator_ctrlrange[r.actuators].copy()
        limited = m.actuator_forcelimited[r.actuators]
        self.effort[limited, 0] = np.maximum(
            self.effort[limited, 0], m.actuator_forcerange[r.actuators[limited], 0]
        )
        self.effort[limited, 1] = np.minimum(
            self.effort[limited, 1], m.actuator_forcerange[r.actuators[limited], 1]
        )
        self.mu = self.config["friction"]
        if self.mu is None:
            self.mu = float(m.geom_friction[np.r_[r.floor, r.wheel_geoms], 0].min())
        self.allocator = ContactForce(
            self.weight, self.config["characteristic_length"], self.mu, self.config
        )

    def annotate(self, clip, accelerations=None, *, contact_weight=None):
        started = perf_counter()
        time = np.asarray(clip["time"], dtype=np.float64)
        if (
            time.ndim != 1
            or len(time) < 3
            or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError("Expected at least three finite, strictly increasing timestamps")
        required = (
            "base_pos",
            "base_quat",
            "base_lin_vel",
            "base_ang_vel",
            "leg_q",
            "leg_qd",
            "wheel_q",
            "wheel_qd",
            "contact_point",
            "contact_mask",
            "motion_phase",
            "wheel_rate_valid",
        )
        data = {}
        for key in required:
            shape = tuple(len(time) if dim == "T" else dim for dim in FIELDS[key][0])
            value = np.asarray(clip[key])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key}; expected finite shape {shape}")
            if key in ("contact_mask", "wheel_rate_valid", "motion_phase"):
                data[key] = value
            else:
                data[key] = value.astype(np.float64, copy=False)
        if (
            data["contact_mask"].dtype != bool
            or data["wheel_rate_valid"].dtype != bool
            or not np.isin(data["motion_phase"], [0, 1, SWING]).all()
            or not np.array_equal(data["contact_mask"], data["motion_phase"] != SWING)
            or np.any(data["wheel_rate_valid"] & ~data["contact_mask"])
        ):
            raise ValueError("Inconsistent planned contact metadata")
        if not np.allclose(np.linalg.norm(data["base_quat"], axis=1), 1.0, atol=1e-5, rtol=0):
            raise ValueError("Expected normalized wxyz quaternions")
        if contact_weight is None:
            contact_weight = support_weights(data["contact_mask"], time, self.config)
        if (
            contact_weight.shape != data["contact_mask"].shape
            or not np.isfinite(contact_weight).all()
            or np.any((contact_weight < 0) | (contact_weight > 1))
            or np.any(contact_weight[~data["contact_mask"]])
        ):
            raise ValueError("Invalid contact weights")
        cap_fraction = self.config.get("normal_cap_weight_fraction", 0)

        accel = differentiate(data, time) if accelerations is None else accelerations
        if any(
            accel[name].shape != data[source].shape or not np.isfinite(accel[name]).all()
            for name, source in ACCELERATIONS.items()
        ):
            raise ValueError("Invalid acceleration array")
        velocity = np.column_stack([data[key] for key in ACCELERATIONS.values()])
        acceleration = np.column_stack(list(accel.values()))
        q = np.column_stack((data["leg_q"], data["wheel_q"]))
        passive = -self.damping * velocity[:, 6:] - self.frictionloss * np.tanh(
            velocity[:, 6:] / self.config["friction_transition_speed"]
        )
        timings = dict(
            acceleration_seconds=perf_counter() - started,
            rnea_seconds=0.0,
            jacobian_seconds=0.0,
            fast_path_seconds=0.0,
            qp_seconds=0.0,
        )
        force = np.zeros((len(time), 4, 3))
        material_velocity = np.zeros_like(force)
        demand = np.zeros((len(time), 22))
        status = np.zeros(len(time), dtype=np.uint8)
        iterations = np.zeros(len(time), dtype=np.int32)
        primal, dual = np.zeros((2, len(time)))
        frame_ms = np.zeros(len(time))

        self.allocator.reset()
        previous_mask = None
        for i, contacts in enumerate(data["contact_mask"]):
            start = perf_counter()
            b, jac, rnea_end = self.backend.frame(
                data["base_pos"][i],
                data["base_quat"][i],
                q[i],
                velocity[i, :3],
                velocity[i, 3:6],
                velocity[i, 6:],
                acceleration[i, :3],
                acceleration[i, 3:6],
                acceleration[i, 6:],
                data["contact_point"][i],
                contacts,
            )
            jac_end = perf_counter()
            if previous_mask is not None and np.any(contacts != previous_mask):
                self.allocator.dual = None
            previous_mask = contacts
            b[6:] -= passive[i]
            cap = cap_fraction * contact_weight[i] if cap_fraction else None
            solved = self.allocator.solve(jac, b, self.effort, contacts, normal_cap=cap)
            force[i] = solved.force
            demand[i] = b - jac.reshape(12, 22).T @ solved.force.ravel()
            material_velocity[i] = jac @ velocity[i]
            status[i], iterations[i] = solved.status, solved.iterations
            primal[i], dual[i] = solved.primal, solved.dual
            timings["rnea_seconds"] += rnea_end - start
            timings["jacobian_seconds"] += jac_end - rnea_end
            timings["fast_path_seconds"] += solved.fast_seconds
            timings["qp_seconds"] += solved.qp_seconds
            frame_ms[i] = 1000 * (perf_counter() - start)

        residual, torque = demand[:, :6], demand[:, 6:]
        normalized = np.linalg.norm(residual * self.allocator.scale / self.weight, axis=1)
        over = np.maximum.reduce(
            (self.effort[:, 0] - torque, torque - self.effort[:, 1], np.zeros_like(torque))
        )
        friction = np.maximum.reduce(
            (
                np.abs(force[:, :, :2]).sum(-1) - self.mu * force[:, :, 2],
                -force[:, :, 2],
                np.zeros(force.shape[:2]),
            )
        )
        vx = material_velocity[:, :, :2]
        speed = np.linalg.norm(vx, axis=-1)
        aligned_force = (vx * force[:, :, :2]).sum(-1) / np.maximum(speed, 1e-30)
        conflict = (speed > self.config["slip_speed_m_s"]) & (
            aligned_force > self.config["slip_force_tolerance_n"]
        )
        active = data["contact_mask"]
        bad_contact = active & (
            np.abs(data["contact_point"][..., 2]) > self.config["contact_height_tolerance_m"]
        )
        valid = (
            ~np.isin(status, [RELAXED, FAILED])
            & (normalized <= self.config["residual_limit"])
            & (over.max(axis=1) <= self.config["torque_limit_tolerance_nm"])
            & (friction.max(axis=1) <= self.allocator.tolerance * self.weight)
            & ~bad_contact.any(axis=1)
            & ~conflict.any(axis=1)
            & (
                np.abs(q[:, :12] - self.robot.hard.mean(axis=1))
                <= (np.ptp(self.robot.hard, axis=1) / 2 + 1e-5)
            ).all(axis=1)
        )
        if "ik_failed" in clip:
            valid &= ~np.asarray(clip["ik_failed"]).any(axis=1)
        labels = dict(
            **accel,
            contact_weight=contact_weight,
            contact_force=force,
            torque_leg_ff=torque[:, :12],
            torque_wheel_ff=torque[:, 12:],
            joint_torque=torque,
            dynamics_residual=residual,
            dynamics_residual_normalized=normalized,
            torque_limit_violation=over,
            friction_violation=friction,
            contact_material_velocity=material_velocity,
            slip_force_conflict=conflict,
            solver_status=status,
            solver_iterations=iterations,
            solver_primal_residual=primal,
            solver_dual_residual=dual,
            torque_valid=valid,
        )
        if not all(np.isfinite(value).all() for value in labels.values()):
            raise FloatingPointError("Nonfinite inverse dynamics result")
        timings["annotation_seconds"] = perf_counter() - started
        return labels, timings, frame_ms


def support_weights(mask, time, config):
    """Ramp inside contact runs. Clip edges without a transition remain loaded."""
    weight = mask.astype(np.float64)
    loading = config.get("contact_loading_seconds", 0)
    unloading = config.get("contact_unloading_seconds", 0)
    for wheel in range(mask.shape[1]):
        changes = np.flatnonzero(mask[1:, wheel] != mask[:-1, wheel]) + 1
        for start, end in zip(np.r_[0, changes], np.r_[changes, len(time)]):
            if not mask[start, wheel]:
                continue
            if start and loading:
                touchdown = 0.5 * (time[start - 1] + time[start])
                weight[start:end, wheel] *= smootherstep((time[start:end] - touchdown) / loading)
            if end < len(time) and unloading:
                liftoff = 0.5 * (time[end - 1] + time[end])
                weight[start:end, wheel] *= smootherstep((liftoff - time[start:end]) / unloading)
    return np.clip(weight, 0, 1)


def differentiate(clip, time):
    return {
        name: np.gradient(np.asarray(clip[source], dtype=np.float64), time, axis=0, edge_order=2)
        for name, source in ACCELERATIONS.items()
    }


def diagnostics(clip):
    status = clip["solver_status"]
    mask = clip["contact_mask"]
    changed = np.r_[False, np.any(mask[1:] != mask[:-1], axis=1)]
    change_peak = np.abs(np.diff(clip["joint_torque"], axis=0))[changed[1:]]
    summary = {
        "valid_fraction": float(clip["torque_valid"].mean()),
        "residual_p95": float(np.quantile(clip["dynamics_residual_normalized"], 0.95)),
        "residual_max": float(clip["dynamics_residual_normalized"].max()),
        "effort_violation_fraction": float(
            (clip["torque_limit_violation"] > 0.01).any(axis=1).mean()
        ),
        "effort_violation_max_nm": float(clip["torque_limit_violation"].max()),
        "transition_torque_jump_max_nm": float(change_peak.max(initial=0.0)),
        "max_abs_acceleration": {key: float(np.abs(clip[key]).max()) for key in ACCELERATIONS},
        "slip_conflict_frames": int(clip["slip_force_conflict"].any(axis=1).sum()),
        "solver_counts": {label: int((status == code).sum()) for code, label in STATUS.items()},
    }
    if "lateral_residual" in clip and "rolling_residual" in clip and mask.any():
        quat = clip["base_quat"]
        yaw = np.arctan2(
            2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
        )
        # Wheel camber from the hip preserves the rolling direction for the yaw-only generator.
        if np.max(np.abs(quat[:, 1:3])) < 1e-6:
            axes = rotations(yaw)
            local = clip["contact_material_velocity"] @ axes
            # wheel_rates uses cross(wheel_axis, up), aligned with body +x.
            errors = local[:, :, :2] - np.stack(
                (clip["rolling_residual"], clip["lateral_residual"]), -1
            )
            summary["contact_velocity_consistency_rms_m_s"] = np.sqrt(
                np.mean(errors[mask] ** 2, axis=0)
            ).tolist()
    return summary
