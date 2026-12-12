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
import tempfile

import mujoco
import numpy as np

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_teacher import WHEELS
from supermimic.sugarv2.dynamic_reference import JOINTS, ROOT, VELOCITIES


PRIOR_VERSION = "m1_bias_support_total_v1"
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


def prior_manifest(reference, model, action_definition, *, floor_height_m=0.0) -> dict:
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
        "model_fingerprint": model_fingerprint(model),
        "action_definition_sha256": _json_hash(action_definition),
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
    normalized anchor clip, and physical target limits used at execution.
    Wheel commands are excluded from the 18D position-servo torque vector.
    """
    names = M1_JOINTS[:22]
    ids = np.asarray([model.joint(f"robot/{name}").id for name in names], dtype=np.int32)
    qadr = np.asarray(model.jnt_qposadr[ids], dtype=np.int32)
    dof = np.asarray(model.jnt_dofadr[ids], dtype=np.int32)
    motors = np.asarray([np.flatnonzero(model.actuator_trnid[:, 0] == joint).item() for joint in ids],
                        dtype=np.int32)
    if (np.asarray(model.actuator_trntype[motors]) != mujoco.mjtTrn.mjTRN_JOINT).any():
        raise ValueError("Approximate prior requires one joint transmission per M1 motor")
    if (np.asarray(model.actuator_gaintype[motors]) != mujoco.mjtGain.mjGAIN_FIXED).any():
        raise ValueError("Approximate prior requires fixed-gain M1 position servos")
    if (np.asarray(model.actuator_biastype[motors]) != mujoco.mjtBias.mjBIAS_AFFINE).any():
        raise ValueError("Approximate prior requires affine position-servo velocity bias")
    if (np.asarray(model.actuator_dyntype[motors]) != mujoco.mjtDyn.mjDYN_NONE).any():
        raise ValueError("Approximate prior does not support actuator activation dynamics")
    gears = np.asarray(model.actuator_gear[motors])
    if not np.allclose(gears[:, 0], 1.) or not np.allclose(gears[:, 1:], 0.):
        raise ValueError("Approximate prior currently requires unit direct-joint actuator gears")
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

    kp = np.asarray(model.actuator_gainprm[motors, 0], dtype=np.float64)
    kd = -np.asarray(model.actuator_biasprm[motors, 2], dtype=np.float64)
    p = np.asarray(PRIOR_INDICES, dtype=np.int32)
    if (kp[p] <= 0).any() or not np.isfinite(kp[p]).all() or not np.isfinite(kd[p]).all():
        raise ValueError("All 18 position-servo joints must have finite positive proportional gains")

    data = mujoco.MjData(model)
    jacobian = np.empty((3, model.nv), dtype=np.float64)
    centers = np.empty((4, 3), dtype=np.float64)
    depths = np.empty(4, dtype=np.float64)
    frame_count = len(reference.frames)
    torque = np.zeros((frame_count, len(p)), dtype=np.float32)
    valid = np.zeros(frame_count, dtype=np.int32)
    support_bits = np.zeros(frame_count, dtype=np.uint8)
    flags = np.zeros(frame_count, dtype=np.uint8)
    low_mask = (1 << len(p)) - 1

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
        if not support.any():
            flags[frame_index] |= FLAG_NO_SUPPORT
            continue

        force = np.zeros(4, dtype=np.float64)
        xy = centers[support, :2] - data.subtree_com[base, :2]
        weights = np.linalg.lstsq(np.vstack((xy.T, np.ones(int(support.sum())))), (0., 0., 1.), rcond=None)[0]
        weights = weights.clip(0., 1.)
        if weights.sum() <= 0.:
            flags[frame_index] |= FLAG_NO_SUPPORT
            continue
        force[support] = -model.opt.gravity[2] * model.body_subtreemass[base] * weights / weights.sum()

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
        q0_anchor = center[p] + np.clip(q0_norm, -ANCHOR_LIMIT, ANCHOR_LIMIT) * scale[p]
        qa_anchor = center[p] + np.clip(qa_norm, -ANCHOR_LIMIT, ANCHOR_LIMIT) * scale[p]
        if np.any(np.abs(q0_norm) > ANCHOR_LIMIT) or np.any(np.abs(qa_norm) > ANCHOR_LIMIT):
            flags[frame_index] |= FLAG_ANCHOR_CLIPPED
        q0 = np.clip(q0_anchor, lower[p], upper[p])
        qa = np.clip(qa_anchor, lower[p], upper[p])
        if np.any(q0 != q0_anchor) or np.any(qa != qa_anchor):
            flags[frame_index] |= FLAG_PHYSICAL_CLIPPED
        torque[frame_index] = (kp[p] * (qa - q0)).astype(np.float32)
        if np.isfinite(torque[frame_index]).all():
            valid[frame_index] = low_mask
        else:
            torque[frame_index] = 0.
            flags[frame_index] |= FLAG_INVALID

    return PriorLabels(torque, valid, support_bits, flags)


def write_prior_cache(path, labels: PriorLabels, manifest: dict) -> None:
    """Publish immutable arrays first and the ready manifest last."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = path.with_suffix(".json")
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to replace existing prior cache: {path}")
    if labels.tau_total_pre.ndim != 2 or labels.tau_total_pre.shape[1] != 18:
        raise ValueError("tau_total_pre must have shape [frames, 18]")
    n = len(labels.tau_total_pre)
    if any(len(value) != n for value in (labels.valid_bits, labels.support_bits, labels.flags)):
        raise ValueError("Prior sidecar arrays have inconsistent frame counts")
    if not np.isfinite(labels.tau_total_pre).all():
        raise ValueError("Prior labels contain non-finite values")
    valid_mask = (1 << 18) - 1
    undefined_valid = np.uint64(0xFFFFFFFF ^ valid_mask)
    if ((labels.valid_bits.astype(np.uint64) & undefined_valid) != 0).any() or (labels.support_bits > 15).any():
        raise ValueError("Prior valid/support bit fields contain undefined bits")

    temporary_data = None
    temporary_manifest = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".npz.tmp", delete=False) as stream:
            temporary_data = Path(stream.name)
            np.savez_compressed(stream, tau_total_pre=labels.tau_total_pre.astype(np.float32, copy=False),
                                valid_bits=labels.valid_bits.astype(np.int32, copy=False),
                                support_bits=labels.support_bits.astype(np.uint8, copy=False),
                                flags=labels.flags.astype(np.uint8, copy=False))
            stream.flush()
            os.fsync(stream.fileno())
        digest = _file_hash(temporary_data)
        complete = {**manifest, "arrays_sha256": digest, "frames": n}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{manifest_path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_manifest = Path(stream.name)
            json.dump(complete, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_data, path)
        temporary_data = None
        os.replace(temporary_manifest, manifest_path)
        temporary_manifest = None
    finally:
        for temporary in (temporary_data, temporary_manifest):
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def load_prior_cache(path, expected_manifest: dict, *, frame_count: int) -> PriorLabels:
    """Load only a complete sidecar matching the current source and semantics."""
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Prior cache is incomplete: {path}")
    manifest = json.loads(manifest_path.read_text())
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            raise ValueError(f"Prior cache manifest mismatch for {key}: {path}")
    if manifest.get("frames") != frame_count or _file_hash(path) != manifest.get("arrays_sha256"):
        raise ValueError(f"Prior cache frame count or checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        labels = PriorLabels(*(archive[key].copy() for key in ("tau_total_pre", "valid_bits", "support_bits", "flags")))
    if labels.tau_total_pre.shape != (frame_count, 18) or not np.isfinite(labels.tau_total_pre).all():
        raise ValueError(f"Invalid prior cache arrays: {path}")
    undefined_valid = np.uint64(0xFFFFFFFF ^ ((1 << 18) - 1))
    if ((labels.valid_bits.astype(np.uint64) & undefined_valid) != 0).any() or (labels.support_bits > 15).any():
        raise ValueError(f"Invalid prior cache bit fields: {path}")
    return labels
