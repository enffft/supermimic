"""Full-frame centroidal screening using the MuJoCo model's rigid inertias."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .trajectories import derivative


def cross_matrix(vector):
    x, y, z = np.moveaxis(vector, -1, 0)
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*x.shape, 3, 3)


def allocate_pair(points, com, force, moment, mu):
    """Solve the rank-five point-contact system and intersect friction intervals."""
    axis = points[:, 1] - points[:, 0]
    length = np.linalg.norm(axis, axis=1)
    if np.any(length <= 1e-8):
        raise ValueError("Coincident points cannot form a diagonal contact pair")
    direction = axis / length[:, None]
    about_first = moment + np.cross(com - points[:, 0], force)
    unsupported = np.sum(direction * about_first, axis=1)
    second = -np.cross(direction, about_first) / length[:, None]
    base = np.stack([force - second, second], axis=1)
    slope = direction[:, None] * np.array([-1., 1.])[None, :, None]

    # Inner friction pyramid |fx| + |fy| <= mu*fz plus unilateral normal.
    facets = np.array([[1, 1, -mu], [1, -1, -mu], [-1, 1, -mu], [-1, -1, -mu], [0, 0, -1]])
    a = (slope @ facets.T).reshape(len(force), -1)
    b = (-base @ facets.T).reshape(len(force), -1)
    safe_a = np.where(abs(a) > 1e-10, a, 1.)
    lower = np.max(np.where(a < -1e-10, b / safe_a, -np.inf), axis=1)
    upper = np.min(np.where(a > 1e-10, b / safe_a, np.inf), axis=1)
    feasible = (lower <= upper + 1e-9) & np.all((abs(a) > 1e-10) | (b >= -1e-9), axis=1)
    minimum_norm = .5 * np.sum(direction * force, axis=1)
    parameter = np.where(feasible, np.clip(minimum_norm, lower, upper), minimum_norm)
    return base + parameter[:, None, None] * slope, unsupported, feasible


def allocate_contacts(points, mask, com, force, moment, mu, moment_length):
    forces = np.zeros_like(points)
    unsupported = np.zeros(len(points))
    pair_interval = np.zeros(len(points), dtype=bool)
    rank = np.zeros(len(points), dtype=np.int8)
    condition = np.zeros(len(points))
    for active in np.unique(mask, axis=0):
        selected = np.flatnonzero(np.all(mask == active, axis=1))
        count = int(active.sum())
        if count == 0:
            continue
        p = points[selected][:, active]
        if count == 2:
            candidate, unsupported[selected], pair_interval[selected] = allocate_pair(
                p, com[selected], force[selected], moment[selected], mu)
        relative = p - com[selected, None]
        shape = (len(selected), count, 3, 3)
        linear = np.broadcast_to(np.eye(3), shape)
        angular = cross_matrix(relative) / moment_length
        mapping = np.concatenate([linear, angular], axis=2).transpose(0, 2, 1, 3).reshape(len(selected), 6, -1)
        singular = np.linalg.svd(mapping, compute_uv=False)
        rank[selected] = (singular > singular[:, :1] * 1e-8).sum(axis=1)
        positive = np.take_along_axis(singular, (rank[selected] - 1)[:, None], axis=1)[:, 0]
        condition[selected] = singular[:, 0] / positive
        if count != 2:
            required = np.c_[force[selected], moment[selected] / moment_length]
            inverse = np.linalg.pinv(mapping, rcond=1e-8)
            candidate = (inverse @ required[..., None]).reshape(-1, count, 3)
        for column, wheel in enumerate(np.flatnonzero(active)):
            forces[selected, wheel] = candidate[:, column]
    return forces, unsupported, pair_interval, rank, condition


def angular_rate(axes, dt):
    """World angular velocity via SO(3) increments, including segment boundaries."""
    increment = axes[1:] @ axes[:-1].swapaxes(-1, -2)
    rates = Rotation.from_matrix(increment.reshape(-1, 3, 3)).as_rotvec().reshape(*increment.shape[:-2], 3) / dt
    return np.concatenate([1.5 * rates[:1] - .5 * rates[1:2],
                           .5 * (rates[:-1] + rates[1:]),
                           1.5 * rates[-1:] - .5 * rates[-2:-1]])


def angular_momentum(axes, inertia, omega):
    local = np.einsum("...ji,...j->...i", axes, omega)
    return np.einsum("...ij,...j->...i", axes, inertia * local)


def mount_reaction(force, rotational_moment, centers, mount):
    """World reaction exerted by the arm (and attached payload) on the base."""
    return -force.sum(axis=1), -(rotational_moment + np.cross(centers - mount[:, None], force)).sum(axis=1)


def robot_states(robot, clip):
    model = robot.model
    body = np.arange(robot.base, model.nbody)
    body = body[model.body_mass[body] > 0]
    mount_id = model.body("piper_x_base_link").id
    n = len(clip["time"])
    centers = np.empty((n, len(body), 3))
    axes = np.empty((n, len(body), 3, 3))
    mount = np.empty((n, 3))
    qpos = np.empty((n, model.nq))
    for i in range(n):
        robot.set_pose(np.r_[clip["base_pos"][i], clip["base_quat"][i]], clip["leg_q"][i],
                       clip["wheel_q"][i], clip["arm_q"][i], clip["gripper_q"][i])
        centers[i] = robot.data.xipos[body]
        axes[i] = robot.data.ximat[body].reshape(-1, 3, 3)
        mount[i] = robot.data.xpos[mount_id]
        qpos[i] = robot.data.qpos
    arm = np.array([model.body(int(index)).name.startswith("piper_x_") for index in body])
    return centers, axes, mount, arm, model.body_mass[body], model.body_inertia[body], qpos


def torques(robot, clip, qpos, force, payload_force, payload_moment, dt):
    """Unconstrained M*qacc + bias minus contact J.T*f, in MuJoCo DOF order."""
    model, data = robot.model, mj.MjData(robot.model)
    steps = np.empty((len(qpos) - 1, model.nv))
    for i in range(len(steps)):
        mj.mj_differentiatePos(model, steps[i], dt, qpos[i], qpos[i + 1])
    velocity = np.vstack([1.5 * steps[0] - .5 * steps[1], .5 * (steps[:-1] + steps[1:]),
                          1.5 * steps[-1] - .5 * steps[-2]])
    wheel_dofs = model.jnt_dofadr[robot.wheel_joints]
    velocity[:, wheel_dofs] = clip["wheel_qd"]
    acceleration = derivative(velocity, dt)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros_like(jacp)
    generalized = np.empty_like(velocity)
    center_pose = clip.get("grasp_center_pose_actual_world", clip["ee_pose_actual_world"])
    for i in range(len(qpos)):
        data.qpos[:] = qpos[i]
        data.qvel[:] = velocity[i]
        data.qacc[:] = acceleration[i]
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_comVel(model, data)
        mj.mj_rne(model, data, 1, generalized[i])
        for wheel in np.flatnonzero(clip["contact_mask"][i]):
            mj.mj_jac(model, data, jacp, None, clip["contact_point"][i, wheel], robot.wheel_bodies[wheel])
            generalized[i] -= jacp.T @ force[i, wheel]
        if clip["object_attached_reference"][i].any():
            mj.mj_jac(model, data, jacp, jacr, center_pose[i, :3], robot.tool)
            generalized[i] += jacp.T @ payload_force[i] + jacr.T @ payload_moment[i]
    return generalized[:, 6:], generalized[:, :6]


def locations(mask, dt):
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [{"first_frame": int(a), "last_frame": int(b - 1),
             "start_s": a * dt, "end_s": (b - 1) * dt} for a, b in runs]


def screen(robot, clip, scene, dt, config):
    """Report model residuals for every frame and flag mass-boundary impulses separately."""
    mu = float(config.get("friction", .6))
    scale = float(config.get("moment_length_m", .45))
    force_tolerance = float(config.get("force_tolerance_n", .1))
    moment_tolerance = float(config.get("moment_tolerance_nm", .10))
    if min(mu, scale, force_tolerance, moment_tolerance) <= 0:
        raise ValueError("Dynamics scales, friction and tolerances must be positive")
    center, axes, mount, arm, mass, inertia, qpos = robot_states(robot, clip)
    gravity = robot.model.opt.gravity.copy()
    velocity = derivative(center, dt)
    acceleration = derivative(velocity, dt)
    omega = angular_rate(axes, dt)
    intrinsic = angular_momentum(axes, inertia, omega)
    angular_acceleration = derivative(omega, dt)
    spin_moment = angular_momentum(axes, inertia, angular_acceleration) + np.cross(omega, intrinsic)
    body_force = mass[None, :, None] * (acceleration - gravity)
    arm_force, arm_moment = mount_reaction(body_force[:, arm], spin_moment[:, arm], center[:, arm], mount)
    attached = clip["object_attached_reference"]
    change = np.flatnonzero(np.any(attached[1:] != attached[:-1], axis=1)) + 1
    boundary = np.zeros(len(center), dtype=bool)
    boundary[change] = True
    boundary[change - 1] = True
    com = np.empty_like(mount)
    com_velocity = np.empty_like(mount)
    momentum = np.empty_like(mount)
    momentum_rate = np.empty_like(mount)
    total_force = body_force.sum(axis=1)
    system_mass = mass.sum() + scene["ball_mass"] * attached.sum(axis=1)
    payload_force = np.zeros_like(mount)
    payload_moment = np.zeros_like(mount)
    tcp_velocity = clip.get("grasp_center_velocity_world", clip["ee_velocity_world"])
    tcp_acceleration = derivative(tcp_velocity, dt)
    for lo, hi in zip(np.r_[0, change], np.r_[change, len(center)]):
        subset = slice(lo, hi)
        payload = np.flatnonzero(attached[lo])
        total_mass = system_mass[lo]
        weighted_center = np.einsum("j,tjk->tk", mass, center[subset])
        weighted_velocity = np.einsum("j,tjk->tk", mass, velocity[subset])
        payload_spin = np.zeros((hi - lo, 3))
        if len(payload):
            ball = scene["balls"][payload[0]]
            ball_mass = scene["ball_mass"]
            ball_inertia = .4 * ball_mass * ball["radius"]**2
            point = clip["ball_reference_positions"][subset, payload[0]]
            # The reference load stays rigidly attached to the pad TCP.
            tcp_omega = tcp_velocity[subset, 3:]
            point_velocity = tcp_velocity[subset, :3]
            weighted_center += ball_mass * point
            weighted_velocity += ball_mass * point_velocity
            payload_spin = ball_inertia * tcp_omega
            payload_force[subset] = ball_mass * (tcp_acceleration[subset, :3] - gravity)
            payload_moment[subset] = ball_inertia * tcp_acceleration[subset, 3:]
            total_force[subset] += payload_force[subset]
            arm_force[subset] -= payload_force[subset]
            arm_moment[subset] -= payload_moment[subset] + np.cross(point - mount[subset], payload_force[subset])
        com[subset] = weighted_center / total_mass
        com_velocity[subset] = weighted_velocity / total_mass
        orbital = np.cross(center[subset] - com[subset, None], mass[None, :, None] * velocity[subset])
        momentum[subset] = (intrinsic[subset] + orbital).sum(axis=1)
        if len(payload):
            momentum[subset] += payload_spin + np.cross(point - com[subset], ball_mass * point_velocity)
        if hi - lo >= 3:
            momentum_rate[subset] = derivative(momentum[subset], dt)
        elif hi - lo == 2:
            momentum_rate[subset] = (momentum[lo + 1] - momentum[lo]) / dt
            boundary[subset] = True
        else:
            momentum_rate[subset] = 0.
            boundary[subset] = True

    mask = clip["contact_mask"]
    points = clip["contact_point"]
    contact, axis, pair_interval, rank, condition = allocate_contacts(
        points, mask, com, total_force, momentum_rate, mu, scale)
    force_error = np.linalg.norm(contact.sum(axis=1) - total_force, axis=1)
    moment_error = np.linalg.norm(np.cross(points - com[:, None], contact).sum(axis=1) - momentum_rate, axis=1)
    normal = contact[..., 2]
    tangent = np.linalg.norm(contact[..., :2], axis=2)
    utilization = tangent / (mu * np.maximum(normal, 1e-9))
    unilateral = np.all(normal >= -1e-8, axis=1)
    friction = np.all(tangent <= mu * normal + 1e-8, axis=1)
    checked = ~boundary
    diagonal = mask.sum(axis=1) == 2
    balance = (force_error <= force_tolerance) & (moment_error <= moment_tolerance)
    valid = checked & balance & unilateral & friction & (~diagonal | pair_interval)
    arrays = {
        "com_pos": com, "com_vel": com_velocity, "com_acc": total_force / system_mass[:, None] + gravity,
        "reference_system_mass_kg": system_mass, "centroidal_angular_momentum": momentum,
        "centroidal_angular_momentum_rate": momentum_rate, "arm_mount_world": mount,
        "arm_reaction_force_world": arm_force, "arm_reaction_torque_world": arm_moment,
        "contact_force_world": contact, "contact_force_valid_mask": mask & valid[:, None],
        "contact_normal_force": normal, "friction_utilization": utilization,
        "force_balance_residual": force_error, "moment_balance_residual": moment_error,
        "normalized_wrench_residual_n": np.hypot(force_error, moment_error / scale),
        "diagonal_axis_moment_residual": axis, "diagonal_force_feasible": diagonal & valid,
        "contact_matrix_rank": rank, "contact_matrix_condition": condition,
        "dynamics_sample_mask": np.ones(len(center), dtype=bool),
        "dynamics_balance_check_mask": checked, "dynamics_mass_boundary_mask": boundary,
        "dynamics_frame_passed": valid, "dynamics_validation_level": np.asarray("full_frame_point_contact"),
    }
    torque_summary = {}
    if config.get("estimate_joint_torque", False):
        torque, base_residual = torques(robot, clip, qpos, contact, payload_force, payload_moment, dt)
        arrays.update(estimated_joint_torque=torque, floating_base_residual=base_residual)
        actuator_names = [robot.model.joint(int(robot.model.dof_jntid[i])).name
                          for i in range(6, robot.model.nv)]
        torque_summary = {
            "joint_order": actuator_names,
            "peak_abs_by_joint_nm_or_n": np.max(abs(torque[checked]), axis=0).tolist(),
            "peak_floating_base_residual_components": np.max(abs(base_residual[checked]), axis=0).tolist(),
            "hardware_limits_validated": False,
        }
    summary = {
        "analytical_dynamics_checked": True,
        "analytical_dynamics_screen_passed": bool(valid[checked].all()),
        "analytical_dynamics_repaired": False,
        "validation_level": arrays["dynamics_validation_level"].item(),
        "model_mass_kg": float(mass.sum()), "arm_mass_kg": float(mass[arm].sum()),
        "sample_count": len(center), "evaluated_balance_frames": int(checked.sum()),
        "mass_boundary_frames": np.flatnonzero(boundary).tolist(), "passed_frames": int(valid.sum()),
        "friction_assumption": mu, "moment_length_m": scale, "force_tolerance_n": force_tolerance,
        "moment_tolerance_nm": moment_tolerance,
        "force_residual_peak_n": float(force_error[checked].max()),
        "moment_residual_peak_nm": float(moment_error[checked].max()),
        "friction_utilization_peak": float(utilization[checked & mask.any(axis=1)].max(initial=0.)),
        "diagonal_axis_peak_nm": float(np.max(abs(axis[diagonal & checked]), initial=0.)),
        "diagonal_axis_rms_nm": float(np.sqrt(np.mean(axis[diagonal & checked]**2))) if np.any(diagonal & checked) else 0.,
        "peak_arm_reaction_force_n": float(np.linalg.norm(arm_force, axis=1).max()),
        "peak_arm_reaction_moment_nm": float(np.linalg.norm(arm_moment, axis=1).max()),
        "friction_sensitivity_same_candidate": {str(value): int(np.count_nonzero(
            checked & np.all(tangent <= value * normal + 1e-8, axis=1))) for value in (.4, .6, .8)},
        "failure_windows": {
            "diagonal_axis_moment": locations(checked & diagonal & (abs(axis) > moment_tolerance), dt),
            "diagonal_friction_interval": locations(checked & diagonal & ~pair_interval, dt),
            "normal_force": locations(checked & ~unilateral, dt),
            "circular_friction": locations(checked & ~friction, dt),
            "balance": locations(checked & ~balance, dt),
        },
        "estimated_joint_loads": torque_summary,
    }
    return arrays, summary
