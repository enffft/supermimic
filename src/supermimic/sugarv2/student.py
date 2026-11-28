"""Train a privileged-state student to predict the frozen motion latent and jaws."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from supermimic.kinematics.rotations import quat_apply_inverse, yaw_quat


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def privileged_features(root, quat, linear, angular, joints, joint_vel, tcp, ball, basket, holding):
    """Current-state observations in body and local heading frames."""
    heading = yaw_quat(quat)
    gravity = torch.zeros_like(root)
    gravity[..., 2] = -1.
    return torch.cat((
        root[..., 2:3],
        quat_apply_inverse(quat, gravity),
        quat_apply_inverse(heading, linear),
        quat_apply_inverse(quat, angular),
        quat_apply_inverse(heading, ball - root),
        quat_apply_inverse(heading, basket - root),
        quat_apply_inverse(heading, tcp - root),
        joints, joint_vel, holding[..., None].to(root.dtype),
    ), dim=-1)


class Student(nn.Module):
    def __init__(self, input_size, latent_size, width=192):
        super().__init__()
        self.register_buffer("mean", torch.zeros(input_size))
        self.register_buffer("scale", torch.ones(input_size))
        self.trunk = nn.Sequential(nn.Linear(input_size, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU())
        self.output = nn.Linear(width, latent_size + 1)

    def forward(self, obs):
        commands = self.output(self.trunk((obs - self.mean) / self.scale))
        return commands[..., :-1].tanh(), commands[..., -1].sigmoid()


def load_student(path, device):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    student = Student(**payload["architecture"])
    student.load_state_dict(payload["student"])
    return student.to(device).eval(), payload


def main():
    from supermimic.sugarv2.training import train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.stride) < 1:
        parser.error("epochs and stride must be positive")
    torch.set_num_threads(2)
    train(args)


if __name__ == "__main__":
    main()
