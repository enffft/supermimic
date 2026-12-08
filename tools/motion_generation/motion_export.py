"""Pack the legacy 79-D M1 format using the training URDF and Link7 FK."""

import numpy as np

from .m1_kinematics import LegKinematics, URDFModel, matrix_to_quaternion_xyzw, rotation_log_vector
from .piper_kinematics import PiperKinematics

FRAME_DIM = 79
LEG_ORDER = ("FAR", "FBL", "RAR", "RBL")
FOOT_EXPORT_ORDER = ("FBL", "FAR", "RBL", "RAR")


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    result = np.empty_like(values)
    if values.shape[0] == 1:
        result[0] = 0.0
        return result
    result[:-1] = (values[1:] - values[:-1]) / dt
    result[-1] = result[-2]
    return result


def _body_frame_linear_velocity(positions: np.ndarray, rotations: np.ndarray, dt: float) -> np.ndarray:
    world_velocity = _finite_difference(positions, dt)
    return np.einsum("nij,nj->ni", np.transpose(rotations, (0, 2, 1)), world_velocity)


def _body_frame_point_velocity(
    world_points: np.ndarray, rotations: np.ndarray, dt: float
) -> np.ndarray:
    world_velocity = _finite_difference(world_points, dt)
    return np.einsum("nij,nkj->nki", np.transpose(rotations, (0, 2, 1)), world_velocity)


def _body_frame_angular_velocity(rotations: np.ndarray, dt: float) -> np.ndarray:
    result = np.zeros((rotations.shape[0], 3), dtype=np.float64)
    for index in range(rotations.shape[0] - 1):
        relative = rotations[index].T @ rotations[index + 1]
        result[index] = rotation_log_vector(relative) / dt
    if rotations.shape[0] > 1:
        result[-1] = result[-2]
    return result


def pack_frames(base_positions, base_rotations, leg_positions, arm_positions, dt):
    model = URDFModel()
    legs = LegKinematics(model)
    piper = PiperKinematics(model)
    count = len(base_positions)
    leg_arm_q = np.concatenate((leg_positions, arm_positions), axis=1)
    joint_vel = _finite_difference(leg_arm_q, dt)
    foot_local = np.empty((count, 4, 3), dtype=np.float64)
    for frame in range(count):
        leg_q = leg_positions[frame].reshape(4, 3)
        leg_by_name = dict(zip(LEG_ORDER, leg_q))
        foot_local[frame] = np.asarray([legs.leg_fk(leg_by_name[name], name) for name in FOOT_EXPORT_ORDER])
    ee_local = np.asarray([piper.piper_fk(q)[0] for q in arm_positions])
    foot_world = base_positions[:, None] + np.einsum("nij,nkj->nki", base_rotations, foot_local)
    ee_world = base_positions + np.einsum("nij,nj->ni", base_rotations, ee_local)
    foot_vel = _body_frame_point_velocity(foot_world, base_rotations, dt)
    ee_vel = _body_frame_linear_velocity(ee_world, base_rotations, dt)
    base_lin_vel = _body_frame_linear_velocity(base_positions, base_rotations, dt)
    base_ang_vel = _body_frame_angular_velocity(base_rotations, dt)
    quaternions = np.asarray([matrix_to_quaternion_xyzw(rotation) for rotation in base_rotations])
    # Quaternions q and -q represent the same attitude.  Keep a continuous
    # sign along each clip so long yaw references do not create a false jump.
    for frame in range(1, len(quaternions)):
        if float(quaternions[frame - 1] @ quaternions[frame]) < 0.0:
            quaternions[frame] *= -1.0
    frames = np.concatenate((
        base_positions,
        quaternions,
        leg_arm_q,
        foot_local.reshape(count, 12),
        ee_local,
        base_lin_vel,
        base_ang_vel,
        joint_vel,
        foot_vel.reshape(count, 12),
        ee_vel,
    ), axis=1).astype(np.float32)
    if frames.shape[1] != FRAME_DIM:
        raise AssertionError(f"Internal AMP packer produced {frames.shape[1]} values")
    return frames


def validate_frames(frames: np.ndarray) -> None:
    """Perform only the requested lightweight export checks."""

    array = np.asarray(frames)
    if array.ndim != 2 or array.shape[1] != FRAME_DIM:
        raise ValueError(f"Expected motion frames with shape (N, 79), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Motion frames contain non-finite values")
    quaternion_norms = np.linalg.norm(array[:, 3:7], axis=1)
    if np.max(np.abs(quaternion_norms - 1.0)) > 1.0e-5:
        raise ValueError("Root quaternions are not normalized")
