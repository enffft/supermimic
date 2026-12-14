"""Continuous foot-space paths and geometric checks for individual contact changes."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .configuration import ContactConfiguration, rotation
from .plant import UP


def smooth(t):
    return t * t * t * (10 + t * (-15 + 6 * t))


@dataclass
class Transition:
    start: ContactConfiguration
    end: ContactConfiguration
    lift: ContactConfiguration
    land: ContactConfiguration
    swing_leg: int
    clearance: float
    seconds: tuple[float, float, float] = (0.55, 0.65, 0.40)

    def reverse(self):
        return Transition(
            self.end,
            self.start,
            self.land,
            self.lift,
            self.swing_leg,
            self.clearance,
            self.seconds[::-1],
        )

    def to_dict(self):
        return {
            name: getattr(self, name).to_dict() for name in ("start", "end", "lift", "land")
        } | {"swing_leg": self.swing_leg, "clearance": self.clearance, "seconds": self.seconds}

    @classmethod
    def from_dict(cls, record):
        return cls(
            **{
                name: ContactConfiguration.from_dict(record[name])
                for name in ("start", "end", "lift", "land")
            },
            swing_leg=record["swing_leg"],
            clearance=record["clearance"],
            seconds=tuple(record["seconds"]),
        )

    def reference(self, plant, phase, t):
        a, b = ((self.start, self.lift), (self.lift, self.land), (self.land, self.end))[phase]
        t = smooth(float(np.clip(t, 0, 1)))
        ra, rb = rotation(a.base_pose), rotation(b.base_pose)
        rb = ra * Rotation.from_rotvec((ra.inv() * rb).as_rotvec() * t)
        position = (1 - t) * a.base_pose[:3] + t * b.base_pose[:3]
        a_feet = a.contact_positions + plant.radius[:, None] * a.contact_normals
        b_feet = b.contact_positions + plant.radius[:, None] * b.contact_normals
        centers = (1 - t) * a_feet + t * b_feet
        if phase == 1:
            i = self.swing_leg
            # Retreat from the wall and raise off the floor while the other soles stay fixed.
            normals = a.contact_normals[i] + b.contact_normals[i]
            if np.isclose(normals @ UP, 0):
                normals += UP
            centers[i] += (
                np.sin(np.pi * t) ** 2 * self.clearance * normals / np.linalg.norm(normals)
            )
        scale = (1 - t) * a.contact_mask.astype(float) + t * b.contact_mask
        # Small common preload for supporting feet. Scale the swing foot only.
        normals = a.contact_normals if phase < 2 else b.contact_normals
        centers -= 0.001 * normals * scale[:, None]
        joints = (1 - t) * a.joint_positions + t * b.joint_positions
        tau = (1 - t) * a.feedforward_torques + t * b.feedforward_torques
        pose = np.r_[position, rb.as_quat(scalar_first=True), joints]
        active = plant.kinds(normals, scale > 1e-5)
        return pose, centers, active, scale, tau


def geometry_valid(plant, edge, *, samples=9):
    """Check actual model FK and clearance along the foot path in separate scratch state."""
    q = edge.start.joint_positions
    lowest = 1.0
    for phase in range(3):
        for t in np.linspace(0, 1, samples):
            ref, feet, _, _, _ = edge.reference(plant, phase, t)
            pose, valid = plant.ik.qpos(ref[:3], rotation(ref), feet, q)
            if not valid.all():
                return False, "path_ik"
            q = pose[7:]
            plant.place(pose)
            clearance = plant.clearance()
            lowest = min(lowest, clearance)
            if clearance < 0.003 or plant.contacts()[2]:
                return False, "path_collision"
    return True, lowest


class TransitionSolver:
    def __init__(self, equilibrium):
        self.equilibrium = equilibrium
        self.plant = equilibrium.plant
        self.samples = qmc.Sobol(6, scramble=True, seed=53).random_base2(8)

    def solve(self, a, b, leg, *, swings=(0.055, 0.085, 0.035)):
        """Move the body to unload one foot, swing, then establish the new support."""
        if not (
            np.allclose(
                np.delete(a.contact_positions, leg, 0), np.delete(b.contact_positions, leg, 0)
            )
            and np.allclose(
                np.delete(a.contact_normals, leg, 0), np.delete(b.contact_normals, leg, 0)
            )
            and a.contact_mask.all()
            and b.contact_mask.all()
        ):
            raise ValueError("An edge must preserve its other three contacts")
        flat = np.allclose(a.contact_normals, UP) and np.allclose(b.contact_normals, UP)
        if flat:
            swings = (0.037, 0.052, 0.026)
        mask = np.ones(4, dtype=bool)
        mask[leg] = False
        options = []
        for c in (a, b):
            ref = c.pose.copy()
            support_center = c.contact_positions[mask].mean(axis=0)
            if np.allclose(c.contact_normals[mask], UP):
                # Move away from the swing-side edge of the support triangle.
                ref[:2] += (support_center[:2] - ref[:2]) * 0.66
            candidates = self.equilibrium.solve(
                c.contact_positions,
                c.contact_normals,
                mask,
                ref,
                samples=self.samples,
                spread=(0.20, 0.17, 0.12, 0.23, 0.32, 0.27)
                if flat
                else (0.20, 0.17, 0.14, 0.56, 0.82, 0.44),
                budget=25,
                max_results=7,
            )
            if not candidates:
                self.equilibrium.count["edge_support_rejected"] += 1
                return None
            if flat:
                candidates.sort(
                    key=lambda item: (
                        np.linalg.norm(item.configuration.base_pose[:3] - ref[:3])
                        + 0.20 * np.linalg.norm(item.configuration.base_pose[3:7] - ref[3:7])
                        + 0.025 * item.score
                    )
                )
            options.append(candidates[:3])
        distance = np.linalg.norm(a.contact_positions[leg] - b.contact_positions[leg])
        for left in options[0]:
            for right in options[1]:
                for clearance in swings:
                    edge = Transition(
                        a,
                        b,
                        left.configuration,
                        right.configuration,
                        leg,
                        clearance,
                        (0.62, max(0.52, distance * 1.8), 0.48),
                    )
                    valid, detail = geometry_valid(self.plant, edge)
                    if valid:
                        self.equilibrium.count["edges_accepted"] += 1
                        return edge
                    self.equilibrium.count[detail] += 1
        return None


def audit_swing_support(plant, edges):
    """Check remaining-support static wrench feasibility along the selected swing paths."""
    audit = []
    for index, edge in enumerate(edges):
        samples = []
        for t in np.linspace(0, 1, 5):
            pose, feet, kinds, _, _ = edge.reference(plant, 1, t)
            projected, valid = plant.ik.qpos(pose[:3], rotation(pose), feet, pose[7:])
            ok = False
            if valid.all():
                plant.place(projected)
                result = plant.forces.evaluate(kinds, plant.physics["minimum_normal_force"])
                ok = result.valid
            samples.append({"fraction": float(t), "ik": bool(valid.all()), "static_balance": ok})
        audit.append({"edge_index": index, "swing_leg": edge.swing_leg, "samples": samples})
    return audit
