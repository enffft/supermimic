"""Point-contact QP with floating-base balance and actuator limits."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.optimize import minimize

from .scene import GROUND, PRESS, WALL

GROUND_BASIS = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
SIGNS = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])


@dataclass
class ForceResult:
    valid: bool
    status: str
    forces: np.ndarray
    torque: np.ndarray
    residual: np.ndarray
    friction_utilization: np.ndarray
    normal_force: np.ndarray


class ForceSolver:
    def __init__(self, scene):
        self.scene = scene
        self.jac = np.zeros((3, scene.model.nv))
        self.surface_basis = scene.surface.frame[:, [2, 0, 1]].T

    def evaluate(
        self,
        kinds,
        support_min,
        button_force=0.0,
        *,
        load=None,
        normal_bounds=None,
        soft_balance=False,
    ):
        """Solve contact forces for a static or supplied generalised load.

        Dynamic tracking can trade base wrench error against feasibility. Force and
        torque bounds are hard in both modes. The residual is returned in both modes.
        """
        s = self.scene
        m, d = s.model, s.data
        cfg = s.config["solver"]
        if load is None:
            load = (d.qfrc_bias[:18] - d.qfrc_passive[:18]).copy()
        active = np.flatnonzero(kinds)
        bases = []
        matrix = np.empty((18, 3 * len(active)))
        cones = np.zeros((4 * len(active), matrix.shape[1]))
        bounds, initial = [], []
        for j, i in enumerate(active):
            kind = kinds[i]
            basis = GROUND_BASIS if kind == GROUND else self.surface_basis
            bases.append(basis)
            point = d.geom_xpos[s.foot[i]] - s.radius[i] * basis[0]
            mj.mj_jac(m, d, self.jac, None, point, m.geom_bodyid[s.foot[i]])
            cols = slice(3 * j, 3 * j + 3)
            matrix[:, cols] = self.jac[:, :18].T @ basis.T
            cones[4 * j : 4 * j + 4, cols] = np.column_stack(
                (np.full(4, s.friction[kind] * (1.0 - cfg["friction_reserve"])), SIGNS)
            )
            minimum = {GROUND: 2.0, WALL: support_min, PRESS: button_force}[kind]
            maximum = button_force if kind == PRESS else np.inf
            if normal_bounds is not None:
                minimum, maximum = normal_bounds[i]
            bounds.extend([(minimum, maximum), (None, None), (None, None)])
            n0 = (
                max(minimum, load[2] / np.count_nonzero(kinds == GROUND))
                if kind == GROUND
                else minimum
            )
            initial.extend((n0, 0.0, 0.0))

        limits = s.torque_bounds * cfg["max_torque_ratio"]
        inequalities = np.concatenate((cones, matrix[6:], -matrix[6:]))
        rhs = np.r_[np.zeros(len(cones)), load[6:] - limits[:, 1], limits[:, 0] - load[6:]]
        equality = matrix[:6]
        # Forces are optimized in units of roughly one-half body weight.
        scale = 75.0
        cost = np.tile([1.0, 2.0, 2.0], len(active))
        constraints = [
            {
                "type": "ineq",
                "fun": lambda x: inequalities @ x - rhs / scale,
                "jac": lambda x: inequalities,
            }
        ]
        hessian = np.diag(cost)
        linear = np.zeros(len(cost))
        if soft_balance:
            weighted = equality * np.array([12, 12, 12, 70, 70, 70])[:, None]
            hessian += weighted.T @ weighted
            linear = weighted.T @ (load[:6] / scale * [12, 12, 12, 70, 70, 70])
            # Normalise the objective for SLSQP's absolute convergence tolerance.
            conditioning = np.diag(hessian).max()
            hessian /= conditioning
            linear /= conditioning
        else:
            constraints.insert(
                0,
                {
                    "type": "eq",
                    "fun": lambda x: equality @ x - load[:6] / scale,
                    "jac": lambda x: equality,
                },
            )
        result = minimize(
            lambda x: 0.5 * np.dot(x, hessian @ x) - linear @ x,
            np.asarray(initial) / scale,
            jac=lambda x: hessian @ x - linear,
            method="SLSQP",
            constraints=constraints,
            bounds=[
                (lo / scale if lo is not None else None, hi / scale if hi is not None else None)
                for lo, hi in bounds
            ],
            options={"maxiter": 35, "ftol": 1.0e-9},
        )
        x = result.x * scale
        remainder = load - matrix @ x
        forces = np.zeros((4, 3))
        normal, utilization = np.zeros(4), np.zeros(4)
        for i, f, basis in zip(active, x.reshape(-1, 3), bases, strict=True):
            forces[i] = f @ basis
            normal[i] = f[0]
            utilization[i] = np.linalg.norm(f[1:]) / max(s.friction[kinds[i]] * f[0], 1.0e-9)
        valid = (
            result.success
            and np.all(np.isfinite(x))
            and (
                soft_balance
                or (
                    np.linalg.norm(remainder[:3]) <= cfg["residual_force"]
                    and np.linalg.norm(remainder[3:6]) <= cfg["residual_moment"]
                )
            )
            and np.min(inequalities @ x - rhs) >= -1.0e-5
            and all(
                lo - 1.0e-5 <= val <= hi + 1.0e-5
                for val, (lo, hi) in zip(x[::3], bounds[::3], strict=True)
            )
            and utilization.max() <= 1.0 - cfg["friction_reserve"] + 1.0e-5
        )
        return ForceResult(
            bool(valid),
            str(result.message),
            forces,
            remainder[6:],
            remainder[:6],
            utilization,
            normal,
        )
