"""Versioned approximate M1 feed-forward labels for dynamic references.

The first prior deliberately reuses the proven gravity and wheel-support
approximation from ``ball_teacher.reference_motor_targets``.  It is a useful
position-servo feed-forward label, not a full inverse-dynamics solution.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import JAW_NAMES
from supermimic.sugarv2.ball_teacher import WHEELS
from supermimic.sugarv2.dynamic_reference import JOINTS, ROOT, VELOCITIES


PRIOR_VERSION = "m1_bias_support_total_v2"
ANCHOR_LIMIT = 0.97
OFFSET_LIMIT_RAD = 0.22
SUPPORT_CLEARANCE_M = 0.009
POSITION_INDICES = tuple(i for i in range(22) if i not in WHEELS)
PRIOR_INDICES = tuple(i for i in POSITION_INDICES if i < 16) + tuple(range(16, 22))


@dataclass(frozen=True)
class PriorLabels:
    """Approximate total feed-forward and its frame-level audit fields."""

    tau_total_pre: np.ndarray  # [N, 18], N m
    valid_bits: np.ndarray  # [N], int32 with low 18 bits
    support_bits: np.ndarray  # [N], FAR/FBL/RAR/RBL
    flags: np.ndarray  # [N], see FLAG_* constants below


FLAG_OFFSET_CLIPPED = 1 << 0
FLAG_ANCHOR_CLIPPED = 1 << 1
FLAG_PHYSICAL_CLIPPED = 1 << 2
FLAG_NO_SUPPORT = 1 << 3
FLAG_INVALID = 1 << 4
FLAG_SUPPORT_SWITCH = 1 << 5
VALID_MASK = (1 << len(PRIOR_INDICES)) - 1


def calibrated_anchor(target, center, scale):
    """Shared NumPy/Torch calibration before the online feedback."""
    return center + ((target - center) / scale).clip(-ANCHOR_LIMIT, ANCHOR_LIMIT) * scale


def servo_parameters(model):
    names = M1_JOINTS + JAW_NAMES
    joints = np.asarray([model.joint(f"robot/{name}").id for name in names])
    motors = []
    for name, joint in zip(names, joints, strict=True):
        match = np.flatnonzero((model.actuator_trnid[:, 0] == joint)
                               & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(match) != 1:
            raise ValueError(f"Expected one direct actuator for {name}")
        motors.append(int(match[0]))
    motors = np.asarray(motors)
    gain = model.actuator_gainprm[motors, 0]
    bias = model.actuator_biasprm[motors, :3]
    position = np.ones(len(joints), dtype=bool)
    position[list(WHEELS)] = False
    gear = model.actuator_gear[motors]
    if (model.nu != len(joints)
            or (model.actuator_gaintype[motors] != mujoco.mjtGain.mjGAIN_FIXED).any()
            or (model.actuator_biastype[motors] != mujoco.mjtBias.mjBIAS_AFFINE).any()
            or (model.actuator_dyntype[motors] != mujoco.mjtDyn.mjDYN_NONE).any()
            or not np.allclose(gear[:, 0], 1.) or not np.allclose(gear[:, 1:], 0.)
            or not np.isfinite(gain).all() or not np.isfinite(bias).all() or (gain <= 0).any()
            or not np.allclose(bias[:, 0], 0.) or not np.allclose(bias[:, 1], -gain * position)
            or (bias[:, 2] > 0).any() or not np.allclose(bias[~position, 2], -gain[~position])):
        raise ValueError("Expected 24 fixed-gain M1 position and wheel speed servos with unit gear")
    return joints, motors, gain, -bias[:, 2]


def action_fingerprint(definition):
    keys = ("action_default_position", "action_scale", "action_lower", "action_upper",
            "observation_position_center", "observation_position_scale")
    return _json_hash({key: definition[key] for key in keys if key in definition})


def control_fingerprint(model, definition):
    joints, motors, _, _ = servo_parameters(model)
    limits = {field: getattr(model, field)[index].tolist() for index, fields in (
        (joints, ("jnt_range", "jnt_limited", "jnt_actfrcrange", "jnt_actfrclimited")),
        (motors, ("actuator_ctrlrange", "actuator_ctrllimited", "actuator_forcerange", "actuator_forcelimited",
                  "actuator_gainprm", "actuator_biasprm")),
    ) for field in fields}
    return _json_hash(dict(model=model_fingerprint(model), limits=limits, timestep=model.opt.timestep,
                           action=action_fingerprint(definition)))


def cache_location(directory, manifest):
    return (Path(directory) / manifest["schema"] / manifest["action_definition_sha256"]
            / _json_hash(manifest))



def _json_hash(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_fingerprint(model) -> str:
    """Hash named M1 robot/control data, independent of parked scene objects."""
    joint_ids = np.asarray([model.joint(f"robot/{name}").id for name in M1_JOINTS[:22]], dtype=np.int32)
    motors = np.asarray([np.flatnonzero(model.actuator_trnid[:, 0] == joint).item() for joint in joint_ids],
                        dtype=np.int32)
    body_ids = [i for i in range(model.nbody)
                if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)) == "robot"
                or (name is not None and name.startswith("robot/"))]
    geom_ids = [i for i in range(model.ngeom)
                if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)) is not None
                and name.startswith("robot/")]
    terrain = model.geom("terrain").id
    payload = {
        "mujoco": mujoco.__version__,
        "gravity": np.asarray(model.opt.gravity).tolist(),
        "joint_order": list(M1_JOINTS[:22]),
        "joint_range": np.asarray(model.jnt_range[joint_ids]).tolist(),
        "joint_limited": np.asarray(model.jnt_limited[joint_ids]).tolist(),
        "joint_type": np.asarray(model.jnt_type[joint_ids]).tolist(),
        "joint_bodyid": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(x))
                         for x in model.jnt_bodyid[joint_ids]],
        "joint_pos": np.asarray(model.jnt_pos[joint_ids]).tolist(),
        "joint_axis": np.asarray(model.jnt_axis[joint_ids]).tolist(),
        "actuator_trntype": np.asarray(model.actuator_trntype[motors]).tolist(),
        "actuator_gaintype": np.asarray(model.actuator_gaintype[motors]).tolist(),
        "actuator_biastype": np.asarray(model.actuator_biastype[motors]).tolist(),
        "actuator_dyntype": np.asarray(model.actuator_dyntype[motors]).tolist(),
        "actuator_gainprm": np.asarray(model.actuator_gainprm[motors, :3]).tolist(),
        "actuator_biasprm": np.asarray(model.actuator_biasprm[motors, :3]).tolist(),
        "actuator_gear": np.asarray(model.actuator_gear[motors]).tolist(),
        "dof_armature": np.asarray(model.dof_armature[model.jnt_dofadr[joint_ids]]).tolist(),
        "body_names": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in body_ids],
        "body_mass": np.asarray(model.body_mass[body_ids]).tolist(),
        "body_inertia": np.asarray(model.body_inertia[body_ids]).tolist(),
        "body_ipos": np.asarray(model.body_ipos[body_ids]).tolist(),
        "body_iquat": np.asarray(model.body_iquat[body_ids]).tolist(),
        "body_pos": np.asarray(model.body_pos[body_ids]).tolist(),
        "body_quat": np.asarray(model.body_quat[body_ids]).tolist(),
        "base_subtree_mass": float(model.body_subtreemass[model.body("robot/BASE_LINK").id]),
        "geom_names": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in geom_ids],
        "geom_type": np.asarray(model.geom_type[geom_ids]).tolist(),
        "geom_size": np.asarray(model.geom_size[geom_ids]).tolist(),
        "geom_pos": np.asarray(model.geom_pos[geom_ids]).tolist(),
        "geom_quat": np.asarray(model.geom_quat[geom_ids]).tolist(),
        "terrain": {"type": int(model.geom_type[terrain]), "pos": np.asarray(model.geom_pos[terrain]).tolist(),
                    "quat": np.asarray(model.geom_quat[terrain]).tolist()},
    }
    return _json_hash(payload)


def prior_manifest(reference, model, action_definition, *, floor_height_m=0.0, fingerprint=None) -> dict:
    """Build cache identity from immutable source bytes and control semantics."""
    path = Path(reference.path)
    episode = path / "episode.npz"
    record = path / "record.json"
    return {
        "schema": PRIOR_VERSION,
        "reference_id": str(reference.record["id"]),
        "reference_frames": int(len(reference.frames)),
        "episode_sha256": _file_hash(episode),
        "record_sha256": _file_hash(record),
        "model_fingerprint": fingerprint or model_fingerprint(model),
        "action_definition_sha256": action_fingerprint(action_definition),
        "joint_order": list(M1_JOINTS[:22]),
        "prior_order": list(PRIOR_INDICES),
        "wheel_order": list(WHEELS),
        "mujoco_version": mujoco.__version__,
        "support_clearance_m": SUPPORT_CLEARANCE_M,
        "floor_height_m": float(floor_height_m),
        "offset_limit_rad": OFFSET_LIMIT_RAD,
        "anchor_limit": ANCHOR_LIMIT,
    }


def annotate_reference_prior(model, reference, action_definition, *, floor_height_m=0.0) -> PriorLabels:
    """Compute A labels using the audited gravity/support approximation.

    The labels are converted through the same symmetric action anchor, 0.97
    normalized anchor clip. Physical target limits are applied after feedback.
    Wheel commands are excluded from the 18D position-servo torque vector.
    """
    joints, _, gains, damping = servo_parameters(model)
    ids = joints[:22]
    qadr = model.jnt_qposadr[ids]
    dof = model.jnt_dofadr[ids]
    kp, kd = gains[:22], damping[:22]
    base = model.body("robot/BASE_LINK").id
    wheel_bodies = [model.body(f"robot/{leg}_FOOT_LINK").id for leg in ("FAR", "FBL", "RAR", "RBL")]
    wheel_geoms = [model.geom(f"robot/{leg}_FOOT_LINK_collision").id for leg in ("FAR", "FBL", "RAR", "RBL")]

    center = np.asarray(action_definition["action_default_position"], dtype=np.float64)
    scale = np.asarray(action_definition["action_scale"], dtype=np.float64)
    lower = np.asarray(action_definition["action_lower"], dtype=np.float64)
    upper = np.asarray(action_definition["action_upper"], dtype=np.float64)
    if any(value.shape != (22,) for value in (center, scale, lower, upper)):
        raise ValueError("M1 prior labels require 22-entry motor center, scale and physical limits")
    if (not np.isfinite(np.stack((center, scale, lower, upper))).all() or (scale <= 0).any()
            or (lower > upper).any()):
        raise ValueError("Invalid action definition for M1 prior labels")

    p = np.asarray(PRIOR_INDICES, dtype=np.int32)

    data = mujoco.MjData(model)
    jacobian = np.empty((3, model.nv), dtype=np.float64)
    centers = np.empty((4, 3), dtype=np.float64)
    depths = np.empty(4, dtype=np.float64)
    frame_count = len(reference.frames)
    torque = np.zeros((frame_count, len(p)), dtype=np.float32)
    valid = np.zeros(frame_count, dtype=np.int32)
    support_bits = np.zeros(frame_count, dtype=np.uint8)
    flags = np.zeros(frame_count, dtype=np.uint8)

    for frame_index, frame in enumerate(reference.frames):
        root = frame[ROOT]
        data.qpos[:7] = root[:7]
        data.qvel[:] = 0.
        data.qvel[:3] = root[7:10]
        omega_quat = root[3:7].copy()
        omega_quat[1:] *= -1.
        mujoco.mju_rotVecQuat(data.qvel[3:6], root[10:13].copy(), omega_quat)
        q_ref = np.asarray(frame[JOINTS][:22], dtype=np.float64)
        qd_ref = np.asarray(frame[VELOCITIES][:22], dtype=np.float64)
        data.qpos[qadr] = q_ref
        data.qvel[dof] = qd_ref
        mujoco.mj_forward(model, data)

        centers[:] = data.geom_xpos[wheel_geoms]
        axes = data.geom_xmat[wheel_geoms].reshape(4, 3, 3)[:, :, 2]
        sizes = model.geom_size[wheel_geoms]
        depths[:] = sizes[:, 0] * np.sqrt(np.maximum(0., 1. - axes[:, 2] ** 2)) + sizes[:, 1] * np.abs(axes[:, 2])
        support = centers[:, 2] - depths < floor_height_m + SUPPORT_CLEARANCE_M
        support_bits[frame_index] = np.uint8(sum((1 << i) for i, value in enumerate(support) if value))
        force = np.zeros(4, dtype=np.float64)
        if support.any():
            xy = centers[support, :2] - data.subtree_com[base, :2]
            weights = np.linalg.lstsq(np.vstack((xy.T, np.ones(int(support.sum())))), (0., 0., 1.), rcond=None)[0]
            weights = weights.clip(0., 1.)
            if weights.sum() > 0.:
                force[support] = -model.opt.gravity[2] * model.body_subtreemass[base] * weights / weights.sum()
        if not force.any():
            flags[frame_index] |= FLAG_NO_SUPPORT

        required = np.asarray(data.qfrc_bias[dof], dtype=np.float64)
        for wheel, body in enumerate(wheel_bodies):
            point = centers[wheel].copy()
            point[2] -= depths[wheel]
            mujoco.mj_jac(model, data, jacobian, None, point, body)
            required -= jacobian[2, dof] * force[wheel]
        required += kd * qd_ref

        raw_offset = required[p] / kp[p]
        if not np.isfinite(raw_offset).all():
            flags[frame_index] |= FLAG_INVALID
            continue
        offset = np.clip(raw_offset, -OFFSET_LIMIT_RAD, OFFSET_LIMIT_RAD)
        if np.any(offset != raw_offset):
            flags[frame_index] |= FLAG_OFFSET_CLIPPED
        q0_norm = (q_ref[p] - center[p]) / scale[p]
        qa_norm = (q_ref[p] + offset - center[p]) / scale[p]
        q0 = calibrated_anchor(q_ref[p], center[p], scale[p])
        qa = calibrated_anchor(q_ref[p] + offset, center[p], scale[p])
        if np.any(np.abs(q0_norm) > ANCHOR_LIMIT) or np.any(np.abs(qa_norm) > ANCHOR_LIMIT):
            flags[frame_index] |= FLAG_ANCHOR_CLIPPED
        if np.any((q0 < lower[p]) | (q0 > upper[p]) | (qa < lower[p]) | (qa > upper[p])):
            flags[frame_index] |= FLAG_PHYSICAL_CLIPPED
        torque[frame_index] = (kp[p] * (qa - q0)).astype(np.float32)
        if not np.isfinite(torque[frame_index]).all():
            torque[frame_index] = 0.
            flags[frame_index] |= FLAG_INVALID
        elif not flags[frame_index] & FLAG_NO_SUPPORT:
            valid[frame_index] = VALID_MASK

    for switch in np.flatnonzero(support_bits[1:] != support_bits[:-1]) + 1:
        flags[max(0, switch - 2):switch + 3] |= FLAG_SUPPORT_SWITCH
    return PriorLabels(torque, valid, support_bits, flags)


def validate_prior(labels, frame_count, kp, path):
    for name, shape, dtype in (
        ("tau_total_pre", (frame_count, len(PRIOR_INDICES)), np.float32),
        ("valid_bits", (frame_count,), np.int32),
        ("support_bits", (frame_count,), np.uint8),
        ("flags", (frame_count,), np.uint8),
    ):
        value = getattr(labels, name)
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f"{path}: invalid {name} shape or dtype")
    torque = labels.tau_total_pre
    if not np.isfinite(torque).all() or (np.abs(torque) > OFFSET_LIMIT_RAD * kp + 1e-4).any():
        raise ValueError(f"{path}: nonfinite or out-of-range feed-forward")
    if (labels.support_bits > 15).any() or (labels.flags >= 64).any():
        raise ValueError(f"{path}: unknown prior flags")
    excluded = (labels.flags & (FLAG_INVALID | FLAG_NO_SUPPORT)) != 0
    if np.any(labels.valid_bits != np.where(excluded, 0, VALID_MASK)):
        raise ValueError(f"{path}: prior valid bits disagree with support and error flags")
    if np.any((labels.support_bits == 0) & ~excluded):
        raise ValueError(f"{path}: valid prior has no support")


def write_prior_cache(path, labels: PriorLabels, manifest: dict, kp, *, validate=validate_prior) -> None:
    """Publish the data and its manifest together without replacing a valid entry."""
    path = Path(path)
    validate(labels, manifest["reference_frames"], kp, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prior-", dir=path.parent) as temporary:
        entry = Path(temporary) / "entry"
        entry.mkdir()
        data = entry / "labels.npz"
        with data.open("wb") as stream:
            np.savez_compressed(stream, **vars(labels))
            stream.flush()
            os.fsync(stream.fileno())
        complete = {**manifest, "arrays_sha256": _file_hash(data)}
        with (entry / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(complete, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            entry.rename(path)
        except OSError:
            if not path.is_dir():
                raise
            load_prior_cache(path, manifest, kp, label_type=type(labels), validate=validate)


def load_prior_cache(path, expected_manifest, kp, *, label_type=PriorLabels, validate=validate_prior):
    path = Path(path)
    data = path / "labels.npz"
    manifest = json.loads((path / "manifest.json").read_text())
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            raise ValueError(f"{path}: prior manifest mismatch for {key}")
    digest = _file_hash(data)
    if manifest.get("arrays_sha256") != digest:
        raise ValueError(f"{path}: prior cache checksum mismatch")
    with np.load(data, allow_pickle=False) as archive:
        labels = label_type(*(archive[key].copy() for key in label_type.__dataclass_fields__))
    validate(labels, expected_manifest["reference_frames"], kp, path)
    return labels, digest
