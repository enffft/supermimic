"""Search base poses at prescribed contacts with native IK, FK and contact-force QP."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from ..scene import WALL
from .configuration import ContactConfiguration, rotation
from .plant import UP


@dataclass
class Candidate:
    configuration: ContactConfiguration
    score: float
    clearance_m: float
    joint_margin_rad: float
    friction_utilization: np.ndarray
    residual: np.ndarray

    def to_dict(self):
        return self.configuration.to_dict() | {
            "score": self.score,
            "clearance_m": self.clearance_m,
            "joint_margin_rad": self.joint_margin_rad,
            "friction_utilization": self.friction_utilization.tolist(),
            "equilibrium_residual": self.residual.tolist(),
        }


class Equilibrium:
    def __init__(self, plant):
        self.plant = plant
        self.count = Counter()

    def fit(self, positions, normals, mask, base_pose, previous):
        """Evaluate a caller-provided world contact set and seed base pose."""
        p = self.plant
        centers = positions + p.radius[:, None] * normals
        # Give the nominal contact a small compression into the native soft contact.
        centers -= 0.001 * normals * mask[:, None]
        pose, valid = p.ik.qpos(base_pose[:3], rotation(base_pose), centers, previous)
        if not valid.all():
            self.count["ik_rejected"] += 1
            return None
        return self.check(positions, normals, mask, pose, centers)

    def check(self, positions, normals, mask, pose, centers):
        p = self.plant
        p.place(pose)
        error = np.linalg.norm(p.data.geom_xpos[p.foot] - centers, axis=1).max()
        margin = np.min(np.minimum(pose[7:] - p.limit[:, 0], p.limit[:, 1] - pose[7:]))
        if error > 0.002 or margin < p.config["solver"]["joint_margin"]:
            self.count["fk_or_joint_margin"] += 1
            return None
        clearance = p.clearance()
        if p.contacts()[2] or clearance < 0.003:
            self.count["collision_or_clearance"] += 1
            return None
        kinds = p.kinds(normals, mask)
        result = p.forces.evaluate(kinds, p.physics["minimum_normal_force"])
        if not result.valid:
            self.count["equilibrium"] += 1
            return None
        self.count["accepted"] += 1
        score = (
            result.friction_utilization.max()
            + 0.6 * np.linalg.norm(result.torque / p.torque_bounds[:, 1]) / np.sqrt(12)
            - 2.0 * min(clearance, 0.08)
        )
        configuration = ContactConfiguration(
            positions.copy(),
            normals.copy(),
            mask.copy(),
            pose[:7],
            pose[7:],
            result.forces,
            result.torque,
        )
        return Candidate(
            configuration,
            float(score),
            float(clearance),
            float(margin),
            result.friction_utilization,
            result.residual,
        )

    def sample(
        self, positions, normals, mask, reference, bases, rotations, *, budget=30, max_results=None
    ):
        """Score batched IK, then verify the most promising poses in MuJoCo and QP."""
        p = self.plant
        n = len(bases)
        positions = np.broadcast_to(positions, (n, 4, 3))
        normals = np.broadcast_to(normals, (n, 4, 3))
        centers = positions + (p.radius - 0.001 * mask)[:, None] * normals
        joints, valid = p.ik.solve(bases, rotations.as_matrix(), centers, reference[7:])
        joints = joints.reshape(n, 12)
        feasible = valid.all(axis=1)
        self.count["sampled"] += n
        self.count["ik_rejected"] += int((~feasible).sum())
        distance = np.linalg.norm(bases - reference[:3], axis=1)
        distance += 0.12 * np.linalg.norm(joints - reference[7:], axis=1)
        quats = rotations.as_quat(scalar_first=True)
        indices = np.flatnonzero(feasible)
        results = []
        for i in indices[np.argsort(distance[indices])[:budget]]:
            item = self.check(
                positions[i], normals[i], mask, np.r_[bases[i], quats[i], joints[i]], centers[i]
            )
            if item:
                results.append(item)
                if max_results and len(results) >= max_results:
                    break
        return sorted(results, key=lambda item: item.score)

    def solve(
        self,
        contact_positions,
        contact_normals,
        contact_mask,
        reference=None,
        *,
        seed=709,
        power=9,
        spread=(0.24, 0.20, 0.19, 0.65, 0.85, 0.35),
        budget=30,
        max_results=None,
        samples=None,
    ):
        """Generate alternatives for one fixed contact set, without moving its feet."""
        ref = self.plant.bank_pose if reference is None else reference
        if samples is None:
            samples = qmc.Sobol(6, scramble=True, seed=seed).random_base2(power)
        points = (np.vstack((np.full(6, 0.5), samples)) - 0.5) * spread
        bases = ref[:3] + points[:, :3]
        rotations = Rotation.from_euler("xyz", rotation(ref).as_euler("xyz") + points[:, 3:])
        return self.sample(
            contact_positions,
            contact_normals,
            contact_mask,
            ref,
            bases,
            rotations,
            budget=budget,
            max_results=max_results,
        )


def wall_goals(plant, count, seed):
    """Generate distinct 90-degree region and rear-floor contact sets."""
    points = qmc.Sobol(8, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(count))))[
        :count
    ]
    plant.place(plant.bank_pose)
    soles = plant.data.geom_xpos[plant.foot].copy()
    normals = np.array([plant.normal, plant.normal, UP, UP])
    for row in points:
        positions = soles.copy()
        uv = plant.lower + (0.12 + 0.66 * row[:4].reshape(2, 2)) * (plant.upper - plant.lower)
        positions[:2] = plant.origin + np.column_stack((uv, [0.0, 0.0])) @ plant.frame.T
        positions[2:, 0] += (row[4:6] - 0.65) * 0.23
        positions[2:, 1] += (row[6:] - 0.5) * 0.12
        positions[2:, 2] = 0
        yield positions, normals


def is_wall(plant, state):
    return plant.kinds(state.contact_normals, state.contact_mask) == WALL
