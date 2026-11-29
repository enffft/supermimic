"""Generate and audit diverse M1 SE(2) clips with the Ball Collection V3 planner."""

import argparse
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from tools.ball_collection.experiments import reference_from_base
from tools.ball_collection.generate import artifact_metadata
from tools.ball_collection.kinematics import ArmIK, LegIK, URDFModel
from tools.ball_collection.quality_check import audit
from tools.ball_collection.scene import Robot, freeze
from tools.ball_collection.synthesis import synthesize
from tools.ball_collection.trajectories import integrate, smootherstep


def commands(seed):
    rng = np.random.default_rng(seed)
    # Preserve signed axis coverage and allocate examples to each combination.
    ranges = np.array(((.10, .55), (.035, .15), (.10, .40)))
    for axes in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        for signs in product((-1, 1), repeat=len(axes)):
            for level in range(4):
                twist = np.zeros(3)
                for axis, sign in zip(axes, signs):
                    fraction = (level + rng.uniform(.12, .88)) / 4
                    speed = np.interp(fraction, (0., 1.), ranges[axis])
                    twist[axis] = sign * min(speed, .45) if axis == 0 and sign < 0 else sign * speed
                if len(axes) > 1:
                    twist /= max(1., np.linalg.norm(twist / (.55, .15, .40)) / 1.10)
                yield twist
    for twist in ((0., 0., 0.), (.55, 0., 0.), (-.45, 0., 0.), (0., .15, 0.),
                  (0., -.15, 0.), (0., 0., .40), (0., 0., -.40)):
        yield np.asarray(twist)


def reference(twist, dt, arm):
    time = np.arange(301) * dt
    ramp = smootherstep(np.minimum(time, time[-1] - time) / 1.20)
    vx, vy, wz = (ramp[:, None] * twist).T
    yaw = integrate(wz, dt)
    co, si = np.cos(yaw), np.sin(yaw)
    xy = integrate(np.c_[co * vx - si * vy, si * vx + co * vy], dt)
    return reference_from_base(dt, np.c_[xy, np.full(len(time), .43)], np.zeros(len(time)), yaw, arm)


def build(config, output, seed):
    output.mkdir(parents=True, exist_ok=False)
    scene = freeze(config["scene"])
    scene["balls"] = []
    scene["obstacles_enabled"] = False
    scene["basket_pose"][:2] = [100., 100.]
    robot = Robot(scene)
    arm, leg = ArmIK(robot), LegIK(URDFModel())
    dt = config["motion"]["dt"]
    if not np.isclose(dt, .02) or config["contact"]["gait"] != "diagonal":
        raise ValueError("The WBC prior requires 50 Hz and V3 diagonal contact planning")
    keys = ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "base_command_body",
            "leg_q", "leg_qd", "wheel_q", "wheel_qd", "arm_q", "arm_qd", "contact_mask")
    records, clips = [], []
    with (output / "attempts.jsonl").open("w", buffering=1) as progress:
        for command in commands(seed):
            record = {"command": command.tolist()}
            try:
                clip, _ = synthesize(
                    robot, leg, arm, reference(command, dt, arm), [], scene, dt, config["contact"],
                )
                quality, _ = audit(robot, arm, clip, scene, [], dt)
                record.update(passed=quality["geometric_checks_passed"],
                              slip_rms_m_s=quality["independent_lateral_slip_rms_m_s"],
                              max_joint_speed_ratio=quality["max_joint_speed_limit_ratio"],
                              diagonal_frames=quality["diagonal_support_frames"],
                              collisions=quality["collision_pairs"])
                if record["passed"]:
                    records.append(record)
                    clips.append([clip[key].astype(np.float32) if key != "contact_mask" else clip[key]
                                  for key in keys])
            except ValueError as exc:
                record.update(passed=False, error=str(exc))
            progress.write(json.dumps(record, allow_nan=False) + "\n")
    if not clips:
        raise RuntimeError("No references passed the V3 geometry audit")
    arrays = {key: np.stack(values) for key, values in zip(keys, zip(*clips))}
    arrays["command"] = np.asarray([record["command"] for record in records], dtype=np.float32)
    np.savez_compressed(output / "references.npz", **arrays, dt=np.float32(dt))
    manifest = {
        **artifact_metadata(config, scene), "seed": seed, "clips": len(clips),
        "frames": int(np.prod(arrays["base_pos"].shape[:2])),
        "bounds": [arrays["command"].min(0).tolist(), arrays["command"].max(0).tolist()],
        "diagonal_frames": sum(record["diagonal_frames"] for record in records),
        "max_clip_slip_rms_m_s": max(record["slip_rms_m_s"] for record in records),
        "references_sha256": hashlib.sha256((output / "references.npz").read_bytes()).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(yaml.safe_load(args.config.read_text()), args.output_dir, args.seed)


if __name__ == "__main__":
    main()
