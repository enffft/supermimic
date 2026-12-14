"""Bounded input sensitivity analysis for the recurrent Student."""

import json

import numpy as np
import torch

from supermimic.kinematics.rotations import quat_from_rotvec, quat_mul, rot6d_from_quat
from supermimic.sugarv2.ball_teacher import WHEELS
from supermimic.sugarv2.dynamic_wheels import LEG_INDICES
from supermimic.sugarv2.student_bc import LAST_ACTION
from supermimic.sugarv2.student_disturbance import motor_units
from supermimic.sugarv2.student_fit import load_student


@torch.inference_mode()
def sensitivity(args):
    torch.set_num_threads(1)
    model, metadata, spec = load_student(args.checkpoint, "cpu")
    paths = args.data / "episodes.jsonl"
    selected = []
    for count in range(1, 5):
        rows = [
            row
            for row in map(json.loads, paths.read_text().splitlines())
            if row["split"] == "validation" and row["ball_count"] == count
        ]
        selected.extend(rows[:6])
    units = motor_units(spec)
    output = {}
    for mode in ("previous_leg", "previous_wheel", "base_attitude_velocity"):
        action, torque, motor = [], [], []
        for row in selected:
            if metadata["layout_splits"][row["layout"]] != "validation":
                raise ValueError("Input probe requires validation layouts")
            with np.load(args.data / f"{row['episode_id']:05d}.npz", allow_pickle=False) as trace:
                start, stop = 32, min(row["frames"], 150)
                frames = np.linspace(start, stop - 1, 8, dtype=int)
                obs = torch.from_numpy(trace["obs"])
                q = torch.from_numpy(trace["state"][frames, 3:7])
            history = obs[frames[:, None] - 32 + np.arange(32)]
            _, hidden = model(history)
            current = obs[frames, None]
            prediction = model(current, hidden)[0][:, 0]
            baseline = model.execute(prediction, spec)
            for sign in (-1.0, 1.0):
                changed = current.clone()
                if mode == "base_attitude_velocity":
                    shift = torch.tensor([0.02, -0.02, 0.08]) * sign
                    changed[:, 0, 1:7] = rot6d_from_quat(
                        quat_mul(quat_from_rotvec(shift).expand_as(q), q)
                    )
                    changed[:, 0, 7:13] += sign * torch.tensor([0.05, -0.05, 0.0, 0.0, 0.0, 0.1])
                else:
                    group = list(LEG_INDICES if mode == "previous_leg" else WHEELS)
                    alternating = torch.as_tensor([1.0, -1.0] * (len(group) // 2))
                    magnitude = 0.04 if mode == "previous_leg" else 0.60
                    columns = [LAST_ACTION.start + i for i in group]
                    changed[:, 0, columns] = (
                        changed[:, 0, columns] + sign * magnitude * alternating / units[group]
                    ).clamp(-1.0, 1.0)
                response = model(changed, hidden)[0][:, 0]
                delta = (response - prediction).numpy()
                action.append(delta[:, :23])
                torque.append(delta[:, 23:])
                motor.append(((model.execute(response, spec) - baseline) * units).numpy())
        groups = {
            "leg_rad": list(LEG_INDICES),
            "wheel_rad_s": list(WHEELS),
            "arm_rad": list(range(16, 22)),
            "jaw_m": [22],
        }
        measurements = {}
        for kind, values in (("action", action), ("motor", motor)):
            raw = np.concatenate(values)
            measurements[kind] = {
                key: float(np.sqrt(np.mean(raw[:, ids] ** 2))) for key, ids in groups.items()
            }
        measurements["torque_rms_nm"] = float(np.sqrt(np.mean(np.concatenate(torque) ** 2)))
        output[mode] = measurements
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {
                "scenes": len(selected),
                "paired_samples_per_probe": 8 * 2 * len(selected),
                "response": output,
            },
            stream,
            indent=2,
        )
        stream.write("\n")
