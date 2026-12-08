"""Analytic Go2 leg IK with continuous branch selection and MuJoCo FK checks."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import LEGS, SPEC


def orientation(roll=0., nose_up=0., yaw=0.):
    return Rotation.from_euler("xyz", [roll, -nose_up, yaw], degrees=True)


class LegIK:
    def __init__(self, scene):
        m = scene.model
        self.anchor = np.array([m.body(k+"_hip").pos for k in LEGS])
        self.hip_offset = np.array([m.body(k+"_thigh").pos[1] for k in LEGS])
        self.thigh = np.array([-m.body(k+"_calf").pos[2] for k in LEGS])
        x, _, z = m.geom_pos[scene.foot].T
        self.calf = np.hypot(x, z)
        self.calf_offset = np.arctan2(-x, -z)
        self.limits = scene.limit.reshape(4, 3, 2)
        self.default = np.asarray(SPEC.default_joint_pos).reshape(4, 3)

    def solve(self, base, rotation, feet, previous=None):
        """Return angles and a validity mask. Leading dimensions can be batched."""
        target = (feet - np.asarray(base)[..., None, :]) @ rotation - self.anchor
        x, y, z = np.moveaxis(target, -1, 0)
        previous = self.default if previous is None else np.asarray(previous).reshape(4, 3)
        radial = y*y + z*z - self.hip_offset**2
        candidates, valid, violations = [], [], []
        for sign in (-1, 1):
            planar = sign*np.sqrt(np.maximum(radial, 0.))
            hip = np.arctan2(z, y) - np.arctan2(planar, self.hip_offset)
            cosine = (x*x + planar*planar - self.thigh**2 - self.calf**2)/(2*self.thigh*self.calf)
            calf = -np.arccos(np.clip(cosine, -1, 1))
            thigh = np.arctan2(-x, -planar) - np.arctan2(self.calf*np.sin(calf),
                                                        self.thigh+self.calf*np.cos(calf))
            q = np.stack((hip, thigh, calf-self.calf_offset), axis=-1)
            q += 2*math.pi*np.round((previous-q)/(2*math.pi))
            # Wrap around the authored limit interval before testing the branch.
            q += 2*math.pi*np.round((self.limits.mean(axis=-1)-q)/(2*math.pi))
            lo, hi = np.moveaxis(self.limits, -1, 0)
            violation = np.maximum(lo-q, 0) + np.maximum(q-hi, 0)
            candidates.append(q)
            violations.append(violation.sum(axis=-1))
            valid.append((radial >= 0) & (np.abs(cosine) <= 1)
                         & (violation.max(axis=-1) <= 1e-8))
        score = [np.sum((q-previous)**2, axis=-1)+1000*(~ok)+violation
                 for q, ok, violation in zip(candidates, valid, violations, strict=True)]
        first = score[0] <= score[1]
        return np.where(first[..., None], *candidates), np.where(first, *valid)

    def qpos(self, position, rotation, targets, previous=None):
        q, valid = self.solve(position, rotation.as_matrix(), targets, previous)
        return np.r_[position, rotation.as_quat(scalar_first=True), q.ravel()], valid
