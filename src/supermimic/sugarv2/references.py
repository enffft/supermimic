"""Import audited Ball Collection V3 references at their original control rate."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.robots.mjlab_assets import load_robot_spec_model
from supermimic.robots.spec import M1_AMP_JOINTS, M1_JOINTS, get_robot_spec

LEGS = ("FAR", "FBL", "RAR", "RBL")
WHEEL_NAMES = tuple(f"{leg}_FOOT_JOINT" for leg in LEGS)


def pilot_index(dataset):
    rows = [json.loads(line) for line in (dataset / "dataset_index.jsonl").read_text().splitlines()]
    if not rows or not all(row["independent_audit_passed"] for row in rows):
        raise ValueError("Expected independently audited pilot references")
    return rows


def m1_joint_array(leg, wheel, arm):
    """Reorder V3 leg blocks plus wheels to SuperMimic's per-leg interleaving."""
    if leg.shape[-1] != 12 or wheel.shape[-1] != 4 or arm.shape[-1] != 6:
        raise ValueError("Unexpected Ball Collection V3 joint layout")
    names = M1_AMP_JOINTS[:12] + WHEEL_NAMES + M1_AMP_JOINTS[12:]
    return np.concatenate((leg, wheel, arm), axis=-1)[..., [names.index(name) for name in M1_JOINTS]]


def load_reference(source):
    with np.load(source, allow_pickle=False) as clip:
        if len(clip["time"]) < 2 or not np.allclose(np.diff(clip["time"]), .02, atol=1e-9):
            raise ValueError(f"{source}: expected 50 Hz reference")
        reference = {out: np.asarray(clip[src], dtype=np.float32) for out, src in (
            ("root_pos_w", "base_pos"), ("root_quat_w", "base_quat"),
            ("root_lin_vel_w", "base_lin_vel"), ("root_ang_vel_w", "base_ang_vel"),
        )}
        reference["joint_pos"] = m1_joint_array(clip["leg_q"], clip["wheel_q"], clip["arm_q"]).astype(np.float32)
        reference["joint_vel"] = m1_joint_array(clip["leg_qd"], clip["wheel_qd"], clip["arm_qd"]).astype(np.float32)
    if not all(np.isfinite(values).all() for values in reference.values()):
        raise ValueError(f"{source}: nonfinite reference")
    return reference


@torch.inference_mode()
def convert(dataset, out):
    rows = pilot_index(dataset)
    robot = get_robot_spec("m1_piper")
    model = load_robot_spec_model(robot.name)
    fk = G1Kinematics(model, device="cpu")
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) - 1
                for name in robot.tracked_body_names]
    if min(body_ids) < 0:
        raise ValueError("Compiled model is missing tracked bodies")
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        source = dataset / row["npz_path"]
        reference = load_reference(source)
        quaternion = torch.from_numpy(reference["root_quat_w"])
        qpos = torch.from_numpy(np.column_stack((reference["root_pos_w"], quaternion, reference["joint_pos"])))
        angular_body = quat_apply_inverse(quaternion, torch.from_numpy(reference["root_ang_vel_w"]))
        qvel = torch.from_numpy(np.column_stack((reference["root_lin_vel_w"], angular_body, reference["joint_vel"])))
        bodies = fk(qpos, qvel)
        for name, key in (("body_pos_w", "pos"), ("body_quat_w", "quat"),
                          ("body_lin_vel_w", "lin_vel"), ("body_ang_vel_w", "ang_vel")):
            reference[name] = bodies[key][:, body_ids].numpy()
        output = out / f"{row['episode_id']}.npz"
        np.savez_compressed(output, **reference, fps=np.float32(50), dt=np.float32(.02),
                            frame_dt=np.float32(.02), joint_names=np.asarray(M1_JOINTS),
                            body_names=np.asarray(robot.tracked_body_names),
                            wheel_joint_names=np.asarray(WHEEL_NAMES), source=np.asarray(str(source.resolve())),
                            source_hash=np.asarray(hashlib.sha256(source.read_bytes()).hexdigest()))
        print(f"{output.name} {len(qpos)} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    convert(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
