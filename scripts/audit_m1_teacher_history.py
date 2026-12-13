"""Reproduce the 1049 teacher and isolate changes to its motor prior at inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw
from supermimic.sugarv2.ball_task import JAW_TRAVEL, unilab_environment_factory
from supermimic.sugarv2.ball_teacher import (
    WHEELS,
    Teacher,
    TeacherTask,
    evaluate,
    motor_envelope,
    reference_split,
    teacher_action,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(task, model, variant):
    # Keep the historical observation, PD gains, timing of goals and previous action.
    def control(task, model, state):
        ids, frame = task.clip_id, task.frame(task.env)
        if variant == "original":
            return teacher_action(task, model, state)
        index = (frame + int(variant != "current")).minimum(task.length[ids] - 1)
        prior = task.data["control"][ids, index]
        if variant == "prior_only":
            return prior
        q = task.data["joints"][ids, index]
        raw = (q - task.q_center) / task.q_scale
        raw[:, task.wheel_idx] = task.data["velocities"][ids, index][:, task.wheel_idx] / 9
        raw = torch.cat((raw[:, :22], (q[:, -2:].mean(1, keepdim=True) * (2 / JAW_TRAVEL) - 1)), 1)
        raw = raw.clamp(-0.97, 0.97)
        if variant == "raw_only":
            return raw
        if variant in ("no_pd", "raw_anchor"):
            prior[:, :-1] = raw[:, :-1]
        if variant in ("no_preload", "raw_anchor"):
            prior[:, -1] = raw[:, -1]
        action = model(
            task.normalize(state),
            task.env.action_manager.action,
            task.goals(state, ids, frame),
            prior,
        ).tanh()
        if variant == "no_leg_feedback":
            legs = [i for i in range(16) if i not in WHEELS]
            action[:, legs] = prior[:, legs]
        elif variant == "no_wheel_feedback":
            action[:, list(WHEELS)] = prior[:, list(WHEELS)]
        elif variant == "no_arm_feedback":
            action[:, 16:22] = prior[:, 16:22]
        elif variant == "no_jaw_feedback":
            action[:, -1] = prior[:, -1]
        return action

    return evaluate(task, model, action_fn=control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher",
        type=Path,
        default=Path("logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt"),
    )
    parser.add_argument("--scenes", type=Path, default=Path("logs/m1_unilab_physics_benchmark"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--assisted-only", action="store_true", help="Use only the historical assisted scene")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.teacher, map_location="cpu", weights_only=True)
    meta = saved["metadata"]
    dataset = args.dataset or Path(meta["dataset"])
    _, scene, _, learn, refs = reference_split(dataset, meta["seed"])
    envelope = motor_envelope(learn)
    assert [r.episode for r in refs] == meta["eval_references"]
    np.testing.assert_allclose(envelope, [meta["motor_center"], meta["motor_scales"]])
    model = Teacher().eval()
    model.load_state_dict(saved["teacher"])
    data = {
        "iteration": saved["iteration"],
        "sha256": digest(args.teacher),
        "torch": str(torch.__version__),
        "mujoco": mujoco.__version__,
        "index_sha256": digest(dataset / "dataset_index.jsonl"),
        "starts": [
            {
                "id": r.episode,
                "grasp_frame": r.grasp_frame,
                "base_ball_xy_m": float(np.linalg.norm(r.root[0, :2] - r.ball[0, :2])),
            }
            for r in refs
        ],
    }
    for start, ref in zip(data["starts"], refs, strict=True):
        root = ref.root[: ref.grasp_frame + 1]
        yaw = heading_yaw(torch.from_numpy(root[:, 3:7])).numpy()
        start.update(
            yaw_travel_rad=float(np.abs(np.diff(np.unwrap(yaw))).sum()),
            path_m=float(np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum()),
            j4_rad=float(ref.joints[ref.grasp_frame, 19]),
        )
    for assist in (True,) if args.assisted_only else (False, True):
        name = "assisted_scene" if assist else "scene"
        path = args.scenes / name / "scene.xml"
        results = data[name] = {"sha256": digest(path)}
        task = TeacherTask(
            refs,
            scene,
            "cpu",
            meta["seed"] + 1000,
            len(refs),
            envelope,
            deterministic=True,
            carry_progress="reference_path",
            assist_hold=assist,
            environment_factory=unilab_environment_factory(path, [min(os.sched_getaffinity(0))]),
        )
        try:
            variants = (
                ["original", "prior_only", "raw_only"]
                if assist
                else [
                    "original",
                    "prior_only",
                    "raw_only",
                    "current",
                    "no_pd",
                    "no_preload",
                    "raw_anchor",
                    "no_leg_feedback",
                    "no_wheel_feedback",
                    "no_arm_feedback",
                    "no_jaw_feedback",
                ]
            )
            for variant in variants:
                result = results[variant] = compare(task, model, variant)
                print(
                    name, variant, result["grasped"], result["placed"], result["fallen"], flush=True
                )
        finally:
            task.env.close()
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
