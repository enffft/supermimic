#!/usr/bin/env python3
"""Set the learned torque center and per-joint scales from the verified A labels."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml

from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.dynamic_actions import residual_action_definition
from supermimic.sugarv2.dynamic_execution import ExecutionSpec, STANDING_RESIDUAL_TORQUE, TORQUE_JOINT_NAMES
from supermimic.sugarv2.dynamic_learning import TrainingConfig
from supermimic.sugarv2.dynamic_priors import (
    PRIOR_INDICES, VALID_MASK, annotate_reference_prior, cache_location, control_fingerprint,
    load_prior_cache, model_fingerprint, prior_manifest, servo_parameters,
)
from supermimic.sugarv2.dynamic_reference import JOINTS, ROOT, VELOCITIES, Reference
from supermimic.sugarv2.dynamic_train import checkpoint

PHASES = ("standing", "turning", "wheel_lift", "crouching", "grasping", "carrying")


def standing_label(model, drives, birth):
    frame = birth.frames[:1].copy()
    frame[:, 7:13] = 0.
    frame[:, JOINTS.start:JOINTS.start + 22] = drives["action_default_position"]
    frame[:, VELOCITIES] = 0.
    floor = birth.record["scene"]["floor_height"]
    result = annotate_reference_prior(model, SimpleNamespace(frames=frame), drives, floor_height_m=floor)
    if result.support_bits[0] != 15 or result.valid_bits[0] != VALID_MASK:
        raise ValueError("Verified birth pose must have four nominal supports for standing calibration")
    return frame[0], result.tau_total_pre[0]


def verify_standing(model, drives, frame, torque):
    joints, motors, kp, _ = servo_parameters(model)
    p = list(PRIOR_INDICES)
    data = mujoco.MjData(model)
    data.qpos[:7] = frame[ROOT][:7]
    data.qpos[model.jnt_qposadr[joints]] = frame[JOINTS]
    control = np.array(drives["action_default_position"])
    control[p] += torque / kp[p]
    data.ctrl[motors[:22]] = np.clip(control, drives["action_lower"], drives["action_upper"])
    data.ctrl[motors[22:]] = min(JAW_TRAVEL * .985, float(frame[JOINTS][-2:].mean()))
    try:
        ball = model.joint("ball/ball")
    except KeyError:
        pass
    else:
        start = int(ball.qposadr[0])
        data.qpos[start:start + 2] = [100., -100.]
    before = data.qpos[:3].copy()
    mujoco.mj_step(model, data, nstep=round(10 / model.opt.timestep))
    upright = 2. * np.sum(data.qpos[4:6] ** 2)
    result = dict(seconds=float(data.time), base_start_m=before.tolist(), base_final_m=data.qpos[:3].tolist(),
                  planar_drift_m=float(np.linalg.norm(data.qpos[:2] - before[:2])),
                  final_tilt_rad=float(np.arccos(np.clip(1. - upright, -1., 1.))))
    if not np.isfinite(data.qpos).all() or data.qpos[2] < before[2] - .12 or upright > .293:
        raise ValueError(f"Standing replay lost height or balance: {result}")
    return result


def summarize(residual, mask=None):
    data = residual if mask is None else residual[mask]
    absolute = np.abs(data)
    p95, p99, p995 = np.quantile(absolute, [.95, .99, .995], axis=0)
    return dict(frames=len(data), mean=data.mean(0).tolist(), std=data.std(0).tolist(), p95_abs=p95.tolist(),
                p99_abs=p99.tolist(), p995_abs=p995.tolist(), max_abs=absolute.max(0).tolist())


def calibrate(args):
    meta = checkpoint(args.checkpoint, metadata_only=True)
    cfg = TrainingConfig.from_dict(yaml.safe_load(args.learning_config.read_text()))
    drives = residual_action_definition(meta["action_definition"])
    model = mujoco.MjModel.from_xml_path(meta["source_scene"])
    spec = ExecutionSpec.from_model(drives, model, "cpu", cfg.action, cfg.dynamics_prior.torque_bound_factor)
    birth = Reference.load(Path(drives["birth_reference"]))
    frame, center = standing_label(model, drives, birth)
    stand = verify_standing(model, drives, frame, center)
    fingerprint = model_fingerprint(model)
    paths = [Path(path) for path in meta["references"]][:args.limit_refs]
    records = [json.loads((path / "record.json").read_text()) for path in paths]
    capacity = sum(record["length"] for record in records)
    residual = np.empty((capacity, 18), dtype=np.float32)
    phase_mask = np.empty(capacity, dtype=np.uint8)
    count = valid = 0
    for path, record in zip(paths, records, strict=True):
        proxy = SimpleNamespace(path=path, record=record, frames=range(record["length"]))
        manifest = prior_manifest(proxy, model, drives, fingerprint=fingerprint,
                                  floor_height_m=record["scene"]["floor_height"])
        labels, _ = load_prior_cache(cache_location(args.cache, manifest), manifest, spec.kp.numpy())
        keep = labels.valid_bits == VALID_MASK
        with np.load(path / "episode.npz", allow_pickle=False) as archive:
            phase = archive["task_phase"]
            planned_support = archive["contact_mask"].astype(bool)
            standing = ((np.linalg.norm(archive["base_lin_vel"], axis=1) < .025)
                        & (np.linalg.norm(archive["base_ang_vel"], axis=1) < .08)
                        & np.isin(phase, ("PREPARE", "FINISH")))
            masks = (standing, np.abs(archive["base_ang_vel"][:, 2]) > .20, ~planned_support.all(1),
                     np.isin(phase, ("DESCEND", "PRE_GRASP")), phase == "GRASP",
                     np.isin(phase, ("LIFT", "TRANSPORT")))
        size = int(keep.sum())
        residual[valid:valid + size] = labels.tau_total_pre[keep] - center
        phase_mask[valid:valid + size] = sum((mask[keep].astype(np.uint8) << i) for i, mask in enumerate(masks))
        valid += size
        count += 1
    if not valid:
        raise ValueError("No valid torque labels")
    residual, phase_mask = residual[:valid], phase_mask[:valid]
    global_stats = summarize(residual)
    phase_stats = {name: summarize(residual, (phase_mask & (1 << i)) != 0)
                   for i, name in enumerate(PHASES) if (phase_mask & (1 << i)).any()}
    initial = np.maximum(1.2 * np.array(global_stats["p99_abs"]), .005 * spec.kp.numpy())
    scale = initial.copy()
    for stats in phase_stats.values():
        scale = np.maximum(scale, 1.05 * np.asarray(stats["p995_abs"]))
    bound = spec.torque_bound.numpy()
    low, high = np.maximum(center - scale, -bound), np.minimum(center + scale, bound)
    offset_low, offset_high = low - center, high - center

    def coverage(selection):
        covered = (residual[selection] >= offset_low) & (residual[selection] <= offset_high)
        return dict(per_joint=covered.mean(0).tolist(), all_18=float(covered.all(1).mean()),
                    all_elements=float(covered.mean()))

    global_stats["coverage"] = coverage(slice(None))
    for i, name in enumerate(PHASES):
        if name in phase_stats:
            phase_stats[name]["coverage"] = coverage((phase_mask & (1 << i)) != 0)
    calibration = dict(version=STANDING_RESIDUAL_TORQUE, control=control_fingerprint(model, drives),
                       joint_names=list(TORQUE_JOINT_NAMES), kp=spec.kp.tolist(), torque_bound=bound.tolist(),
                       torque_default=center.tolist(), torque_residual_scale=scale.tolist())
    report = dict(calibration=calibration, references=count, total_frames=capacity, valid_frames=valid,
                  standing_replay=stand, standing_reference=str(birth.path),
                  default_position_offset_rad=(center / spec.kp.numpy()).tolist(), scale_initial=initial.tolist(),
                  torque_min=low.tolist(), torque_max=high.tolist(), global_statistics=global_stats, phases=phase_stats)
    with args.output.open("x") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(json.dumps(dict(references=count, frames=valid, coverage=global_stats["coverage"], standing=stand)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--learning-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit-refs", type=int)
    calibrate(p.parse_args())


if __name__ == "__main__":
    main()
