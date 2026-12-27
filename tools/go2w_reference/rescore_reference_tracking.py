"""Rescore the retained V9 expanded evaluation, using its recorded state."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from reference_source import aligned_source, TOOL_DIR


def run(args):
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.reference_tracking import ReferenceBank, reference_error_step, tracking_reward

    torch.set_num_threads(1)
    old = json.loads((TOOL_DIR / "reference_tracking_config.json").read_text())
    new = json.loads((TOOL_DIR / "reference_tracking_huber_config.json").read_text())
    with np.load(args.recordings / "physical.npz") as physical, np.load(args.recordings / "telemetry.npz") as basic:
        slices = json.loads(physical["fields_json"].item())
        q = torch.from_numpy(physical["values"])
        other = torch.from_numpy(basic["values"])
        commands = torch.from_numpy(basic["commands"])
        dt = float(basic["dt"])
        ends = basic["first_done"]
    def field(name):
        start, stop = slices[name]
        return q[..., start:stop]

    selected = ((0, .30), (0, -.30), (1, .20), (1, -.20), (2, .40), (2, -.40))
    indices = []
    for axis, speed in selected:
        target = torch.zeros(3)
        target[axis] = speed
        indices.append((commands == target).all(-1).nonzero().flatten())
    indices = torch.cat(indices)
    stop = round(5.2 / dt)
    assert (ends[indices] >= stop).all()
    q, other, commands = q[:stop, indices], other[:stop, indices], commands[indices]
    default = torch.tensor([-.1, .9, -1.8, .1, .9, -1.8] * 2)
    bank = ReferenceBank.load(args.motion_bank, default, "cpu")
    ids = torch.tensor([bank.lookup(row) for row in commands])
    references = bank.sequence(ids, torch.zeros_like(ids), stop + 1).transpose(0, 1)
    position, quat = field("base_position"), field("base_quat_wxyz")
    rotations = Rotation.from_quat(quat[..., [1, 2, 3, 0]].numpy().reshape(-1, 4))
    euler = rotations.as_euler("xyz")
    euler[:, 2] = 0.
    level_rotation = torch.tensor(Rotation.from_euler("xyz", euler).as_matrix(), dtype=q.dtype)
    level_rotation = level_rotation.reshape(*quat.shape[:-1], 3, 3)
    vertical = torch.diff(position[..., 2], dim=0, prepend=position[:1, ..., 2]) / dt
    xyz_velocity = torch.cat((other[..., :2], vertical[..., None]), -1)
    body_velocity = torch.einsum("...ji,...j->...i", level_rotation, xyz_velocity)
    gravity = -level_rotation[..., 2, :]
    angular = torch.cat((torch.zeros_like(body_velocity[..., :2]), other[..., 2:3]), -1)
    joints, rates = field("joint_position"), field("joint_velocity")
    state = torch.cat((position[..., 2:3], gravity, body_velocity, angular,
                       joints[..., :12] - default, rates), -1)
    pose = other[..., 3:6]
    contacts = other[..., 6:10]
    centers = field("wheel_center_body").reshape(*pose.shape[:-1], 4, 3)
    origin = torch.zeros_like(pose[0])
    stationary = state[0].clone()
    stationary[:, 4:10] = 0.
    stationary[:, 22:] = 0.
    report = {}
    for name in ("actual", "frozen"):
        err = torch.zeros_like(origin)
        last = origin
        metrics = []
        for i in range(stop):
            current, target = references[i:i+2]
            actual, actual_pose, wheel, contact = (state[i], pose[i], centers[i], contacts[i]) if name == "actual" else (
                stationary, origin, centers[0], contacts[0])
            err = reference_error_step(err, pose_delta(last, actual_pose), current, target, dt, new["reference_error_tau"])
            last = actual_pose
            if (i + 1) * dt < .8:
                continue
            old_score, old_terms = tracking_reward(actual, actual_pose, origin, target, default,
                                                   wheel_centers=wheel, contact_probability=contact, config=old)
            new_score, new_terms = tracking_reward(actual, actual_pose, origin, target, default, wheel_centers=wheel,
                                                   contact_probability=contact, reference_error=err, config=new)
            metrics.append(torch.stack((old_score, new_score, *old_terms.values(), *new_terms.values()), -1))
        value = torch.stack(metrics).mean(0).reshape(len(selected), -1, len(metrics[0][0])).mean(1)
        keys = ("exponential_reward", "huber_reward", *("old_score_" + k for k in old_terms),
                *("new_loss_" + k for k in new_terms))
        report[name] = [dict(axis=axis, command=command, **dict(zip(keys, row.tolist())))
                        for (axis, command), row in zip(selected, value)]
    from go2w_supermimic.core.reference_tracking import (
        BASE_ANG, BASE_LIN, CONTACT, HEIGHT, LEG_Q, LEG_QD, REL_POSE, WHEEL_CENTER, WHEEL_QD,
        wheel_centers_from_state,
    )
    # Use actual bank frames as controlled targets. Retain the component-wise
    # scores so these sweeps are reproducible independently of the trajectory replay.
    audit_cases = [(axis, sign * speed) for axis, speeds in enumerate(((.30,), (.05, .20), (.10, .40)))
                   for speed in speeds for sign in (-1, 1)]
    perturbations = []
    for axis, speed in audit_cases:
        command = torch.zeros(3)
        command[axis] = speed
        ref = bank.frame(torch.tensor([bank.lookup(command)]), torch.tensor([round(1.5 / dt)]))
        neutral_dir = 1 if axis == 0 else 0
        matches = torch.cat((ref[:, HEIGHT:HEIGHT+1], torch.tensor([[0., 0., -1.]]),
                             ref[:, BASE_LIN], ref[:, BASE_ANG], ref[:, LEG_Q],
                             ref[:, LEG_QD], ref[:, WHEEL_QD]), -1)
        velocity_column = [4, 5, 9][axis]
        for name in ("match", "small_bias", "motionless", "half_speed", "wrong_direction", "off_axis", "leg_error"):
            state = matches.clone()
            actual_pose = ref[:, REL_POSE].clone()
            if name == "small_bias":
                state[:, velocity_column] += .01
            elif name == "motionless":
                state[:, 4:10] = 0.
                state[:, 22:] = 0.
                actual_pose.zero_()
            elif name == "half_speed":
                state[:, velocity_column] *= .5
            elif name == "wrong_direction":
                state[:, velocity_column] *= -1.
            elif name == "off_axis":
                state[:, 4 + neutral_dir] = -2.
            elif name == "leg_error":
                state[:, 10:22] += .4
            state.requires_grad_()
            # Locally recompute centers for both rewards so that joint
            # perturbations include the accompanying center gradient.
            wheel = wheel_centers_from_state(state, default)
            wheel = wheel - wheel_centers_from_state(matches, default) + ref[:, WHEEL_CENTER].reshape(1, 4, 3)
            origin = torch.zeros_like(actual_pose)
            error = pose_delta(actual_pose, ref[:, REL_POSE])
            result = dict(axis=axis, command=speed, scenario=name)
            for label, config in (("old", old), ("huber", new)):
                score, components = tracking_reward(
                    state, actual_pose, origin, ref, default, wheel_centers=wheel,
                    contact_probability=ref[:, CONTACT], reference_error=error, config=config)
                gradient = torch.autograd.grad(score.sum(), state, retain_graph=label == "old")[0]
                result[label] = dict(score=float(score.detach()), target_velocity_gradient=float(gradient[0, velocity_column]),
                                     off_axis_gradient=float(gradient[0, 4 + neutral_dir]),
                                     leg_position_gradient_norm=float(gradient[0, 10:22].norm()),
                                     components={key: float(value.detach()) for key, value in components.items()})
            perturbations.append(result)
    report["controlled_perturbations"] = perturbations
    report["method"] = ("Fixed-command physical rollouts rescored against the reference on the 0.8–5.2 s window. "
                        "Vertical velocity reconstructed by a height difference; frozen state uses the first recorded "
                        "pose, joints and contact with velocities zeroed. Tracking terms only.")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--motion-bank", type=Path, default=Path("data/go2w_motion_bank"))
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        run(args)
