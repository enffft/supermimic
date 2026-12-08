"""Constrained point forces and floating-base inverse dynamics in MuJoCo."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.optimize import minimize

from .scene import GROUND, NORMALS, PRESS

# Local force coordinates (n, t1, t2) use an inscribed friction pyramid.
WALL_BASIS = np.array([[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
GROUND_BASIS = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
SIGNS = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])


def contact_points(scene, feet, kinds):
    return feet - scene.radius[:, None] * NORMALS[kinds]


class ForceSolver:
    def __init__(self, scene):
        self.scene = scene
        self.acceleration = np.zeros(scene.model.nv)
        self.inertial_load = np.zeros(scene.model.nv)
        self.jac = np.zeros((3, scene.model.nv))
        self.limits = scene.model.actuator_ctrlrange[:, 1]

    def evaluate(self, kinds, acceleration=None, button_force=0., weights=None):
        s = self.scene
        m, d = s.model, s.data
        feet = d.geom_xpos[s.foot]
        points = contact_points(s, feet, kinds)
        load = (d.qfrc_bias[:18]-d.qfrc_passive[:18]).copy()
        if acceleration is not None:
            self.acceleration[:18] = acceleration
            mj.mj_mulM(m, d, self.inertial_load, self.acceleration)
            load += self.inertial_load[:18]
            load[6:] += m.dof_frictionloss[6:18]*np.tanh(d.qvel[6:18]/.05)
        fixed = np.zeros((4, 3))
        active = [i for i, kind in enumerate(kinds) if kind]
        blocks, friction, bounds = [], [], []
        for i in active:
            kind = kinds[i]
            basis = GROUND_BASIS if kind == GROUND else WALL_BASIS
            mj.mj_jac(m, d, self.jac, None, points[i], m.geom_bodyid[s.foot[i]])
            blocks.append(self.jac[:, :18].T @ basis.T)
            mu = s.friction[kind]
            friction.append(np.column_stack((np.full(4, mu), SIGNS)))
            upper = np.inf if weights is None else 350.*weights[i]
            bounds.extend([(0., upper), (None, None), (None, None)])
            if kind == PRESS:
                bounds[-3] = (button_force, button_force)
        if not active:
            return fixed, load[6:], load[:6], np.zeros(4)

        a = np.concatenate(blocks, axis=1)
        # Track the floating base wrench with a convex quadratic objective.
        # The small regularization selects a solution away from large internal forces.
        scale = np.array([1., 1., 1., 4., 4., 4.])
        jac_base = scale[:, None]*a[:6]
        h = jac_base.T@jac_base + 3.e-5*np.eye(a.shape[1])
        linear = jac_base.T@(scale*load[:6])
        inequalities = np.zeros((4*len(active)+24, a.shape[1]))
        for j, block in enumerate(friction):
            inequalities[4*j:4*j+4, 3*j:3*j+3] = block
        inequalities[-24:-12] = a[6:]
        inequalities[-12:] = -a[6:]
        rhs = np.r_[np.zeros(4*len(active)), load[6:]-self.limits, -load[6:]-self.limits]
        x0 = np.zeros(a.shape[1])
        for j, i in enumerate(active):
            if kinds[i] == PRESS:
                x0[3*j] = button_force
            elif kinds[i] == GROUND:
                x0[3*j] = min(bounds[3*j][1], max(load[2], 0.)/sum(kinds == GROUND))
        if all(hi == lo for lo, hi in bounds[::3]):
            # Zero-capacity transitions cannot transmit tangential forces either.
            x = x0
        else:
            result = minimize(lambda x: .5*x@h@x-linear@x, x0, jac=lambda x: h@x-linear,
                              constraints=[{"type": "ineq", "fun": lambda x: inequalities@x-rhs,
                                            "jac": lambda x: inequalities}],
                              bounds=bounds, method="SLSQP",
                              options={"ftol": 1e-8, "maxiter": 80})
            x = result.x
        remainder = load-a@x
        utilization = np.zeros(4)
        for (n, y, z), i in zip(x.reshape(-1, 3), active, strict=True):
            basis = GROUND_BASIS if kinds[i] == GROUND else WALL_BASIS
            fixed[i] = np.array([n, y, z])@basis
            utilization[i] = np.hypot(y, z)/max(s.friction[kinds[i]]*n, 1e-8)
            if n < -1e-7:
                utilization[i] = np.inf
        return fixed, remainder[6:], remainder[:6], utilization

    def feasible(self, torque, residual, utilization):
        q = self.scene.config["quality"]
        return (np.linalg.norm(residual[:3]) <= q["residual_force"]
                and np.linalg.norm(residual[3:]) <= q["residual_moment"]
                and np.all(np.abs(torque) <= self.limits + 1e-5)
                and utilization.max() <= 1.+1e-5)
