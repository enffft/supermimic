"""Floating-base inverse dynamics for the M1 table B prior and physical samples."""

from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from supermimic.sugarv2.dynamic_priors import (
    ANCHOR_LIMIT, FLAG_ANCHOR_CLIPPED, FLAG_INVALID, FLAG_NO_SUPPORT,
    FLAG_OFFSET_CLIPPED, FLAG_PHYSICAL_CLIPPED, FLAG_SUPPORT_SWITCH, OFFSET_LIMIT_RAD,
    PRIOR_INDICES, VALID_MASK, PriorLabels, calibrated_anchor, control_fingerprint,
    prior_manifest, servo_parameters, validate_prior,
)
from supermimic.sugarv2.dynamic_reference import ATTACHED, JOINTS, REF_BALL, VELOCITIES
from supermimic.sugarv2.interaction_reference import DT

TABLE_B_SCHEMA = "m1_floating_base_contact_qp"
WHEEL_NAMES = ("FAR", "FBL", "RAR", "RBL")
UP = np.array([0., 0., 1.])


@dataclass(frozen=True)
class ContactQPConfig:
    ramp_frames: int = 5
    clearance_m: float = .015
    friction: float = .65
    max_normal_body_weights: float = 1.5
    moment_length_m: float = .45
    force_weight: float = .002
    continuity_weight: float = .02
    acceleration_smoothing_frames: float = 1.
    payload: bool = True


@dataclass(frozen=True)
class ContactLabels(PriorLabels):
    qacc: np.ndarray
    planned_support: np.ndarray
    support_weight: np.ndarray
    contact_force: np.ndarray
    contact_clearance: np.ndarray
    contact_velocity: np.ndarray
    tau_inverse_dynamics: np.ndarray
    tau_velocity_compensation: np.ndarray
    tau_total_feedforward: np.ndarray
    q_equivalent_offset: np.ndarray
    base_residual: np.ndarray
    payload_force: np.ndarray
    qp_status: np.ndarray
    fallback: np.ndarray


def contact_manifest(reference, model, definition, *, floor_height_m, config=ContactQPConfig(),
                     fingerprint=None, control=None):
    import osqp

    terrain = model.geom("terrain").id
    wheels = [model.geom(f"robot/{name}_FOOT_LINK_collision").id for name in WHEEL_NAMES]
    return {
        **prior_manifest(reference, model, definition, floor_height_m=floor_height_m,
                         fingerprint=fingerprint),
        "schema": TABLE_B_SCHEMA,
        "revision": 1,
        "control_sha256": control or control_fingerprint(model, definition),
        "contact_qp": asdict(config),
        "control_dt": DT,
        "solver": {"name": "osqp", "version": osqp.__version__, "absolute_tolerance": 2e-5,
                   "relative_tolerance": 1e-6, "max_iter": 2000},
        "tcp_offset": reference.record["grasp_center_tool_m"],
        "ball_mass": reference.record["scene"]["ball_mass"],
        "friction_model": model.geom_friction[[terrain, *wheels]].tolist(),
        "geom_priority": model.geom_priority[[terrain, *wheels]].tolist(),
        "explicit_contact_pairs": {
            name: getattr(model, name).tolist()
            for name in ("pair_geom1", "pair_geom2", "pair_friction")
        },
        "passive": {
            name: getattr(model, name)[:(30 if name.startswith("dof") else 25)].tolist()
            for name in ("dof_damping", "dof_frictionloss", "jnt_stiffness", "body_gravcomp")
        },
        "spring_reference": model.qpos_spring[:31].tolist(),
        "disable_flags": int(model.opt.disableflags),
        "enable_flags": int(model.opt.enableflags),
    }


def support_weights(mask, ramp_frames):
    alpha = np.ones(mask.shape, dtype=np.float64)
    for column, planned in enumerate(mask.T):
        starts, ends = np.flatnonzero(np.diff(np.r_[False, planned, False])).reshape(-1, 2).T
        for start, end in zip(starts, ends, strict=True):
            i = np.arange(start, end)
            # A clip boundary is not a physical takeoff or landing.
            up = (i - start + 1) if start else ramp_frames
            down = (end - i) if end < len(planned) else ramp_frames
            x = np.clip(np.minimum(up, down) / ramp_frames, 0., 1.)
            alpha[i, column] = x * x * (3. - 2. * x)
    return alpha * mask


def reference_kinematics(model, frames, qids, dofs, config):
    count = len(frames)
    qpos = np.broadcast_to(model.qpos0, (count, model.nq)).copy()
    qpos[:, :7] = frames[:, :7]
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=-1, keepdims=True)
    qpos[:, qids] = frames[:, JOINTS]
    qvel = np.zeros((count, model.nv))
    qvel[:, :3] = frames[:, 7:10]
    # The reference supplies world angular velocity. MuJoCo free joints use
    # body angular velocity. Differentiate in world coordinates then rotate.
    def derivative(values):
        if config.acceleration_smoothing_frames:
            values = gaussian_filter1d(values, config.acceleration_smoothing_frames,
                                       axis=0, mode="nearest")
        return np.gradient(values, DT, axis=0, edge_order=2)

    omega = frames[:, 10:13].astype(np.float64)
    angular_acc = derivative(omega)
    qacc = np.zeros_like(qvel)
    qacc[:, :3] = derivative(qvel[:, :3])
    for i, quat in enumerate(qpos[:, 3:7]):
        inverse = quat * [1., -1., -1., -1.]
        mujoco.mju_rotVecQuat(qvel[i, 3:6], omega[i], inverse)
        mujoco.mju_rotVecQuat(qacc[i, 3:6], angular_acc[i], inverse)
    qvel[:, dofs] = frames[:, VELOCITIES]
    qacc[:, dofs] = derivative(qvel[:, dofs])
    return qpos, qvel, qacc


def _force_limits(model, joints, motors):
    lower, upper = np.full((2, len(joints)), np.inf)
    lower *= -1
    for indices, limited, bounds in (
        (motors, model.actuator_forcelimited, model.actuator_forcerange),
        (joints, model.jnt_actfrclimited, model.jnt_actfrcrange),
    ):
        use = limited[indices].astype(bool)
        lower[use] = np.maximum(lower[use], bounds[indices[use], 0])
        upper[use] = np.minimum(upper[use], bounds[indices[use], 1])
    return lower, upper


class _ContactQP:
    def __init__(self, friction, force_limit, config):
        import osqp

        self.config = config
        self.force_limit = force_limit
        self.weight = np.array([1., 1., 1., *([1. / config.moment_length_m] * 3)])
        pyramid = np.zeros((16, 12))
        for i in range(4):
            pyramid[4*i:4*i+4, 3*i:3*i+3] = [
                [x, y, -friction[i]] for x, y in ((1, 1), (-1, 1), (1, -1), (-1, -1))
            ]
        self.constraints = np.vstack((np.eye(12)[2::3], pyramid, np.ones((24, 12))))
        self.lower = np.r_[np.zeros(4), np.full(16, -np.inf), np.zeros(24)]
        self.upper = np.zeros_like(self.lower)
        self.last = np.zeros(12)
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.csc_matrix(np.triu(np.ones((12, 12))) + 12 * np.eye(12)),
            q=np.zeros(12), A=sparse.csc_matrix(self.constraints), l=self.lower, u=self.upper,
            verbose=False, eps_abs=2e-5, eps_rel=1e-6, max_iter=2000, check_termination=10,
        )
        self.a_mask = self.constraints != 0
        self.p_mask = np.triu(np.ones((12, 12), dtype=bool))

    def solve(self, jac, demand, alpha, low, high):
        w = self.weight[:, None] * jac[:6]
        config = self.config
        p = w.T @ w + (config.force_weight + config.continuity_weight) * np.eye(12)
        q = -(w.T @ (self.weight * demand[:6]) + config.continuity_weight * self.last)
        self.upper[:4] = alpha * self.force_limit
        self.lower[20:] = demand[6:] - high
        self.upper[20:] = demand[6:] - low
        self.constraints[20:] = jac[6:]
        self.solver.update(Px=p.T[self.p_mask.T], q=q,
                           Ax=self.constraints.T[self.a_mask.T], l=self.lower, u=self.upper)
        result = self.solver.solve(raise_error=False)
        status = str(result.info.status)
        if result.info.status_val not in (1, 2) or not np.isfinite(result.x).all():
            self.last.fill(0.)
            self.solver.warm_start(x=self.last, y=np.zeros_like(self.lower))
            return self.last.copy(), status
        force = result.x.copy()
        force.reshape(4, 3)[alpha == 0] = 0.
        check = self.constraints @ force
        if (np.any(check < self.lower - .01) or np.any(check > self.upper + .01)):
            self.last.fill(0.)
            self.solver.warm_start(x=self.last, y=np.zeros_like(self.lower))
            return self.last.copy(), "constraint residual"
        self.last = force
        return force, status


def reference_payload(model, reference, config):
    frames = reference.frames
    payload = np.zeros((len(frames), 3))
    if config.payload:
        attach = frames[:, ATTACHED].ravel().astype(bool)
        ball_pos = frames[:, REF_BALL].astype(np.float64)
        # Differentiate only within each attached interval. Release itself is not
        # a rigid-body acceleration of the carried payload.
        for start, end in np.flatnonzero(np.diff(np.r_[False, attach, False])).reshape(-1, 2):
            acc = np.zeros((end-start, 3))
            if end - start >= 3:
                v = np.gradient(ball_pos[start:end], DT, axis=0, edge_order=2)
                v = gaussian_filter1d(v, max(config.acceleration_smoothing_frames, .01),
                                      axis=0, mode="nearest")
                acc = np.gradient(v, DT, axis=0, edge_order=2)
            payload[start:end] = (acc - model.opt.gravity) * reference.record["scene"]["ball_mass"]
    return payload


def wheel_friction(model, wheel_geoms, ground, config):
    friction = []
    for wheel in wheel_geoms:
        pair = np.flatnonzero(((model.pair_geom1 == wheel) & (model.pair_geom2 == ground))
                              | ((model.pair_geom1 == ground) & (model.pair_geom2 == wheel)))
        pair_geoms = np.array([wheel, ground])
        priority = model.geom_priority[pair_geoms]
        slider = model.geom_friction[pair_geoms, 0]
        mu = (model.pair_friction[pair[0], :2].min() if pair.size else
              slider[priority.argmax()] if priority[0] != priority[1] else slider.max())
        friction.append(min(config.friction, mu))
    return friction


class ContactInverseDynamics:
    """Shared B-table and actual-state generalized dynamics and contact solve."""

    def __init__(self, model, config=ContactQPConfig()):
        self.model = model
        self.data = mujoco.MjData(model)
        joints, motors, self.kp, self.kd = servo_parameters(model)
        self.qids = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.robot = np.r_[np.arange(6), self.dofs]
        self.low, self.high = _force_limits(model, joints, motors)
        body = model.body("robot/BASE_LINK").id
        self.tool = model.body("robot/piper_x_gripper_base").id
        self.wheel_geoms = np.array([model.geom(f"robot/{name}_FOOT_LINK_collision").id for name in WHEEL_NAMES])
        self.wheel_bodies = model.geom_bodyid[self.wheel_geoms]
        self.ground = model.geom("terrain").id
        self.weight = -model.opt.gravity[2] * model.body_subtreemass[body]
        self.friction = wheel_friction(model, self.wheel_geoms, self.ground, config)
        self.solver = _ContactQP(self.friction, self.weight * config.max_normal_body_weights, config)
        self.mass = np.empty((model.nv, model.nv))
        self.jac = np.zeros((3, model.nv))
        self.force_map = np.zeros((30, 12))
        self.velocity = np.zeros((4, 3))

    def prepare(self, qpos, qvel):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_fwdVelocity(self.model, self.data)

    def solve(self, qpos, qvel, qacc, points, support, payload, ball, *, independent=False, prepared=False):
        if not prepared:
            self.prepare(qpos, qvel)
        model, data, jac, robot = self.model, self.data, self.jac, self.robot
        mujoco.mj_fullM(model, data, self.mass)
        demand = (self.mass @ qacc + data.qfrc_bias - data.qfrc_passive)[robot]
        # The free sphere has a separate block in M. Transmit its load to the
        # wrist once, as in table B, without using simulated equality forces.
        if payload.any():
            mujoco.mj_jac(model, data, jac, None, np.asarray(ball, dtype=np.float64), self.tool)
            demand += jac[:, robot].T @ payload
        for wheel, body in enumerate(self.wheel_bodies):
            mujoco.mj_jac(model, data, jac, None, points[wheel], int(body))
            self.force_map[:, 3*wheel:3*wheel+3] = jac[:, robot].T
            self.velocity[wheel] = jac @ qvel
        if independent:
            self.solver.last.fill(0.)
            self.solver.solver.warm_start(x=self.solver.last, y=np.zeros_like(self.solver.lower))
        solution, status = self.solver.solve(self.force_map, demand, support, self.low, self.high)
        return (solution.reshape(4, 3), status, demand, demand - self.force_map @ solution,
                self.velocity.copy())


def equivalent_feedforward(total, kp, anchor, center, scale):
    offset = np.clip(total / kp, -OFFSET_LIMIT_RAD, OFFSET_LIMIT_RAD)
    neutral = calibrated_anchor(anchor, center, scale)
    compensated = calibrated_anchor(anchor + offset, center, scale)
    return (compensated - neutral) * kp, offset, neutral, compensated


def annotate_contact_prior(model, reference, definition, *, floor_height_m, config=ContactQPConfig()):
    """Solve one QP per reference frame and preserve both raw and executable feed-forward."""
    frames = reference.frames
    with np.load(Path(reference.path) / "episode.npz", allow_pickle=False) as episode:
        planned = episode["contact_mask"]
    if planned.shape != (len(frames), 4) or planned.dtype != bool or len(frames) < 3:
        raise ValueError("Expected the reference's FAR/FBL/RAR/RBL boolean contact plan")
    if (config.ramp_frames < 1 or config.clearance_m <= 0 or config.friction <= 0
            or config.max_normal_body_weights <= 0 or config.moment_length_m <= 0
            or config.force_weight <= 0 or config.continuity_weight < 0
            or config.acceleration_smoothing_frames < 0):
        raise ValueError("Invalid contact QP parameters")

    joints, _, kp, kd = servo_parameters(model)
    dofs = model.jnt_dofadr[joints]
    root = model.joint("robot/root").id
    if model.jnt_qposadr[root] != 0 or model.jnt_dofadr[root] != 0 or len(set(dofs)) != 24:
        raise ValueError("Unexpected M1 generalized coordinate layout")
    robot = np.r_[np.arange(6), dofs]
    qpos, qvel, qacc = reference_kinematics(model, frames, model.jnt_qposadr[joints], dofs, config)
    p = np.asarray(PRIOR_INDICES)
    velocity_ff = kd[p] * qvel[:, dofs[p]]
    data = mujoco.MjData(model)
    wheel_geoms = [model.geom(f"robot/{name}_FOOT_LINK_collision").id for name in WHEEL_NAMES]
    ground = model.geom("terrain").id
    if (model.geom_type[ground] != mujoco.mjtGeom.mjGEOM_PLANE
            or not np.allclose(model.geom_quat[ground], [1, 0, 0, 0])
            or abs(model.geom_pos[ground, 2] - floor_height_m) > 1e-5
            or np.any(model.geom_type[wheel_geoms] != mujoco.mjtGeom.mjGEOM_CYLINDER)):
        raise ValueError("B prior requires the compiled horizontal floor and four cylindrical treads")
    sizes = model.geom_size[wheel_geoms]
    inverse_dynamics = ContactInverseDynamics(model, config)
    count = len(frames)
    clearance = np.empty((count, 4))
    alpha = support_weights(planned, config.ramp_frames)
    force = np.zeros((count, 4, 3))
    velocity = np.empty_like(force)
    residual = np.empty((count, 6))
    inverse = np.empty((count, 24))
    payload = reference_payload(model, reference, config)
    status = np.empty(count, dtype="<U32")
    flags = np.zeros(count, dtype=np.uint8)
    failed = np.zeros(count, dtype=bool)

    # Compute geometry first so a geometrical lift also ramps out, even if the
    # requested contact plan disagrees with FK.
    points = np.empty_like(force)
    for i in range(count):
        data.qpos[:] = qpos[i]
        mujoco.mj_kinematics(model, data)
        mat = data.geom_xmat[wheel_geoms].reshape(4, 3, 3)
        axis = mat[:, :, 2]
        radial = -UP + axis * axis[:, 2, None]
        radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-9)
        # Match the reference tread point interpolation near zero camber,
        # while using the exact lowest point for clearance.
        axial = -np.clip(axis[:, 2] / .0035, -1., 1.) * sizes[:, 1]
        tread = data.geom_xpos[wheel_geoms] + sizes[:, :1] * radial
        points[i] = tread + axial[:, None] * axis
        clearance[i] = tread[:, 2] - sizes[:, 1] * np.abs(axis[:, 2]) - floor_height_m
    usable = planned & (clearance <= config.clearance_m)
    alpha = np.minimum(alpha, support_weights(usable, config.ramp_frames))
    bits = (usable * (1 << np.arange(4))).sum(1).astype(np.uint8)

    for i in range(count):
        force[i], status[i], _, remaining, velocity[i] = inverse_dynamics.solve(
            qpos[i], qvel[i], qacc[i], points[i], alpha[i], payload[i], frames[i, REF_BALL],
        )
        failed[i] = status[i] not in ("solved", "solved inaccurate")
        residual[i], inverse[i] = remaining[:6], remaining[6:]

    total = inverse[:, p] + velocity_ff
    center = np.asarray(definition["action_default_position"])[p]
    scale = np.asarray(definition["action_scale"])[p]
    q_ref = frames[:, JOINTS][:, p]
    projected, offset, neutral, compensated = equivalent_feedforward(total, kp[p], q_ref, center, scale)
    flags[(offset != total / kp[p]).any(1)] |= FLAG_OFFSET_CLIPPED
    anchor_clipped = (np.abs((q_ref - center) / scale) > ANCHOR_LIMIT)
    anchor_clipped |= (np.abs((q_ref + offset - center) / scale) > ANCHOR_LIMIT)
    flags[anchor_clipped.any(1)] |= FLAG_ANCHOR_CLIPPED
    bounds = np.asarray([definition["action_lower"], definition["action_upper"]])[:, p]
    flags[((compensated < bounds[0]) | (compensated > bounds[1])
           | (neutral < bounds[0]) | (neutral > bounds[1])).any(1)] |= FLAG_PHYSICAL_CLIPPED
    flags[bits == 0] |= FLAG_NO_SUPPORT
    flags[failed] |= FLAG_INVALID
    for switch in np.flatnonzero(bits[1:] != bits[:-1]) + 1:
        flags[max(0, switch - 2):switch + 3] |= FLAG_SUPPORT_SWITCH
    valid = np.where(failed | (bits == 0), 0, VALID_MASK).astype(np.int32)
    # A failed frame selects A for the entire reference, preserving continuity.
    fallback = np.full(count, failed.any(), dtype=bool)
    return ContactLabels(projected.astype(np.float32), valid, bits, flags,
                         qacc[:, robot], planned, alpha, force, clearance, velocity,
                         inverse, velocity_ff, total, projected / kp[p], residual,
                         payload, status, fallback)


def validate_contact_labels(labels, count, kp, path):
    validate_prior(labels, count, kp, path)
    for name, shape in {
        "qacc": (30,), "planned_support": (4,), "support_weight": (4,),
        "contact_force": (4, 3), "contact_clearance": (4,), "contact_velocity": (4, 3),
        "tau_inverse_dynamics": (24,), "tau_velocity_compensation": (18,),
        "tau_total_feedforward": (18,), "q_equivalent_offset": (18,), "base_residual": (6,),
        "payload_force": (3,),
    }.items():
        value = getattr(labels, name)
        if value.shape != (count, *shape) or not np.isfinite(value).all():
            raise ValueError(f"{path}: invalid B label {name}")
    if (labels.planned_support.dtype != bool or labels.fallback.dtype != bool
            or labels.fallback.shape != (count,) or labels.qp_status.shape != (count,)):
        raise ValueError(f"{path}: invalid B contact plan or status")
    weight = labels.support_weight
    supported = (labels.support_bits[:, None] & (1 << np.arange(4))) != 0
    if (np.any((weight < 0.) | (weight > 1.)) or np.any(weight[~labels.planned_support])
            or not np.array_equal(weight > 0., supported)
            or np.any(labels.contact_force[~supported])):
        raise ValueError(f"{path}: inconsistent B contact support")
    failed = ~np.isin(labels.qp_status, ("solved", "solved inaccurate"))
    if (not np.array_equal(failed, (labels.flags & FLAG_INVALID) != 0)
            or not np.all(labels.fallback == failed.any())
            or not np.allclose(labels.tau_total_feedforward,
                               labels.tau_inverse_dynamics[:, PRIOR_INDICES] + labels.tau_velocity_compensation)
            or not np.allclose(labels.q_equivalent_offset * kp, labels.tau_total_pre, atol=1e-5)):
        raise ValueError(f"{path}: inconsistent B execution fields")
