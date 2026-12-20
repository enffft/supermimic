#!/usr/bin/env python3
"""Audit generator defaults, actuator mapping, and archived motion coverage."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import torch

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import JAW_NAMES, reference_joints
from supermimic.sugarv2.command_latent import INPUT_CLIP, motor_coordinates
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics import OBSERVATION_NAMES, proprioception
from supermimic.sugarv2.tracking_control import PROPRIO_CENTER, PROPRIO_SCALE, policy_action_bounds
from tools.ball_collection.kinematics import stand_pose
from tools.ball_collection.scene import HOME_ARM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = balanced_layouts(args.clean, "train", None, 731)
    records = [json.loads((Path(row["path"]) / "record.json").read_text()) for row in rows]
    generator_default = np.r_[
        np.column_stack((stand_pose(.43, 0.).reshape(4, 3), np.zeros(4))).flatten(),
        HOME_ARM, .05,
    ]
    with TemporaryDirectory(prefix="m1-stance-audit-") as temporary:
        directory = Path(temporary)
        lane = assets(args.controller).open([Path(rows[0]["path"])], directory / "scene.xml",
                                            [0], with_tables=False)
        try:
            spec = lane.bank.execution_spec
            center, scale = (x.numpy() for x in motor_coordinates(spec))
            default, lower, upper = (x.numpy() for x in policy_action_bounds(spec))
            np.testing.assert_allclose(default, generator_default, atol=2e-7)
            joint_details = []
            urdf = ET.parse("resources/robots/zg_m1_piper_x/zg_m1_piper_x.urdf").getroot()
            for i, name in enumerate((*M1_JOINTS, *JAW_NAMES)):
                joint = lane.model.joint("robot/" + name)
                actuator = int(lane.motors[i])
                original = urdf.find(f"joint[@name='{name}']")
                joint_details.append({
                    "name": name, "actor_index": min(i, 22), "joint_id": joint.id,
                    "qpos_address": int(joint.qposadr[0]), "dof_address": int(joint.dofadr[0]),
                    "axis": joint.axis.tolist(), "joint_range": joint.range.tolist(),
                    "joint_limited": bool(joint.limited[0]),
                    "actuator_ctrlrange": lane.model.actuator_ctrlrange[actuator].tolist(),
                    "actuator_forcerange": lane.model.actuator_forcerange[actuator].tolist(),
                    "urdf_limit": original.find("limit").attrib if original.find("limit") is not None else None,
                    "unit": "rad/s" if i in (3, 7, 11, 15) else "m" if i >= 22 else "rad",
                })
            result = {"generator_default": generator_default.tolist(), "motor_center": center.tolist(),
                      "motor_scale": scale.tolist(), "policy_default": default.tolist(),
                      "policy_lower": lower.tolist(), "policy_upper": upper.tolist(),
                      "old_actor_center": center.tolist(),
                      "policy_negative_scale": [a - b for a, b in zip(default.tolist(), lower.tolist(), strict=True)],
                      "policy_positive_scale": [b - a for a, b in zip(default.tolist(), upper.tolist(), strict=True)],
                      "joints": joint_details}
        finally:
            lane.close()
        ref_count = sum(record["length"] for record in records)
        expert_count = sum(row["frames"] for row in rows if row["success"])
        reference = np.memmap(directory / "ref.dat", mode="w+", dtype=np.float32, shape=(ref_count, 23))
        expert = np.memmap(directory / "expert.dat", mode="w+", dtype=np.float32, shape=(expert_count, 23))
        birth, proprio, ri, ei = [], [], 0, 0
        for row, record in zip(rows, records, strict=True):
            n = record["length"]
            with np.load(Path(row["path"]) / "episode.npz") as clip:
                joints, velocities = reference_joints(clip, slice(None), n)
                command = joints[:, :23].copy()
                command[:, [3, 7, 11, 15]] = velocities[:, [3, 7, 11, 15]]
                command[:, -1] = joints[:, -2:].mean(-1)
                reference[ri:ri+n] = command
                birth.append(command[0])
                ri += n
                root = np.column_stack([clip[key] for key in ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel")])
                velocities[:, -2:] = clip["gripper_qd"]
                proprio.append(proprioception(*[torch.from_numpy(x[::20]).float()
                                                for x in (root, joints, velocities)]))
            if row["success"]:
                with np.load(args.clean / f"{row['episode_id']:05d}.npz") as episode:
                    actual = episode["motor23"] * scale + center
                    expert[ei:ei+len(actual)] = actual
                    ei += len(actual)
        assert ri == ref_count and ei == expert_count
        np.testing.assert_allclose(np.asarray(birth), np.broadcast_to(generator_default, (len(birth), 23)), atol=2e-6)
        for name, data in (("reference", reference), ("successful_controller", expert)):
            statistics = []
            for i in range(23):
                column = data[:, i]
                statistics.append({"min_p1_p50_p99_max": np.quantile(column, [0, .01, .5, .99, 1]).tolist(),
                                   "within_policy_fraction": float(np.mean((column >= lower[i]-2e-6) &
                                                                            (column <= upper[i]+2e-6)))})
            result[name] = {"frames": len(data), "channels": statistics}
        obs = torch.cat(proprio)
        nc, ns = obs.new_tensor(PROPRIO_CENTER), obs.new_tensor(PROPRIO_SCALE)
        clipped = ((obs - nc).abs() / ns > INPUT_CLIP).float().mean(0)
        result["reference_proprioception_every_20_frames"] = {
            "samples": len(obs), "clip_threshold": INPUT_CLIP, "channels": [
                {"name": name, "mean": float(obs[:, i].mean()), "std": float(obs[:, i].std()),
                 "legacy_center": float(nc[i]), "legacy_scale": float(ns[i]), "clip_fraction": float(clipped[i])}
                for i, name in enumerate(OBSERVATION_NAMES)
            ],
        }
        result["training_layouts"] = len(rows)
        result["successful_controller_layouts"] = sum(row["success"] for row in rows)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
