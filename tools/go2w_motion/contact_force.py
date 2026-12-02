"""Force allocation on a horizontal plane with a conservative friction pyramid."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

FAST, QP, RELAXED, FAILED, FLIGHT = range(5)
STATUS = {
    FAST: "least_squares",
    QP: "qp",
    RELAXED: "effort_relaxed",
    FAILED: "qp_failed",
    FLIGHT: "flight",
}


@dataclass
class ForceResult:
    force: np.ndarray
    status: int
    iterations: int = 0
    primal: float = 0.0
    dual: float = 0.0
    fast_seconds: float = 0.0
    qp_seconds: float = 0.0


class ContactForce:
    def __init__(self, weight, length, mu, config):
        self.weight = weight
        self.scale = np.r_[np.ones(3), np.full(3, 1 / length)]
        self.mu = mu
        self.force_reg = config["force_regularization"]
        self.smooth_reg = config["force_smoothing"]
        self.tolerance = config["solver_tolerance"]
        self.max_iter = config["solver_max_iterations"]
        self.identity = np.eye(12)
        self.previous = np.zeros(12)
        self.solver = None
        self.hessian_rows, self.hessian_cols = np.nonzero(np.tril(np.ones((12, 12))))
        self.friction = np.zeros((16, 12))
        pyramid = np.array([[1, 1, -mu], [1, -1, -mu], [-1, 1, -mu], [-1, -1, -mu]])
        for wheel in range(4):
            self.friction[4 * wheel : 4 * wheel + 4, 3 * wheel : 3 * wheel + 3] = pyramid
        self.reset()

    def reset(self):
        self.previous.fill(0)
        self.dual = None

    def _qp(self, hessian, gradient, constraints, lower, upper):
        # Store the same CSC pattern for every frame, even if entries are zero.
        if self.solver is None:
            p = sparse.csc_matrix(
                (
                    hessian[self.hessian_cols, self.hessian_rows],
                    (self.hessian_cols, self.hessian_rows),
                ),
                shape=(12, 12),
            )
            count = len(constraints)
            a = sparse.csc_matrix(
                (constraints.T.ravel(), np.tile(np.arange(count), 12), np.arange(13) * count),
                shape=constraints.shape,
            )
            self.solver = osqp.OSQP()
            self.solver.setup(
                P=p,
                q=gradient,
                A=a,
                l=lower,
                u=upper,
                eps_abs=self.tolerance,
                eps_rel=self.tolerance,
                max_iter=self.max_iter,
                verbose=False,
                polishing=False,
            )
        else:
            self.solver.update(
                Px=hessian[self.hessian_cols, self.hessian_rows],
                Ax=constraints.T.ravel(),
                q=gradient,
                l=lower,
                u=upper,
            )
        dual = np.zeros(len(lower)) if self.dual is None else self.dual
        self.solver.warm_start(x=self.previous, y=dual)
        return self.solver.solve(raise_error=False)

    def _project(self, solution, active, normal_cap):
        projected = solution.reshape(4, 3).copy()
        projected[~active] = 0
        projected[:, 2] = np.clip(projected[:, 2], 0, normal_cap)
        magnitude = np.abs(projected[:, :2]).sum(axis=1)
        projected[:, :2] *= np.minimum(1, self.mu * projected[:, 2] / np.maximum(magnitude, 1e-30))[
            :, None
        ]
        return projected.ravel()

    def solve(self, jacobian, target, effort, active, *, force_qp=False, normal_cap=None):
        """Solve in units of robot weight. Demand and final forces use SI units."""
        start = perf_counter()
        enabled = np.repeat(active, 3)
        self.previous[~enabled] = 0
        if not active.any():
            self.reset()
            return ForceResult(np.zeros((4, 3)), FLIGHT, fast_seconds=perf_counter() - start)
        if normal_cap is None:
            normal_cap = np.full(4, np.inf)
        self.previous[:] = self._project(self.previous, active, normal_cap)

        mapping = jacobian.reshape(12, 22).T
        base = self.scale[:, None] * mapping[:6]
        hessian = base.T @ base + (self.force_reg + self.smooth_reg) * self.identity
        gradient = -(
            base.T @ (target[:6] / self.weight * self.scale) + self.smooth_reg * self.previous
        )
        lo, hi = effort.T
        effort_lo = (target[6:] - hi) / self.weight
        effort_hi = (target[6:] - lo) / self.weight
        bound_lo = np.where(enabled, np.tile([-np.inf, -np.inf, 0.0], 4), 0.0)
        bound_hi = np.where(enabled, np.inf, 0.0)
        bound_hi[2::3] = np.where(active, normal_cap, 0.0)
        constraints = np.vstack((self.identity, self.friction, mapping[6:]))
        lower = np.r_[bound_lo, np.full(16, -np.inf), effort_lo]
        upper = np.r_[bound_hi, np.zeros(16), effort_hi]
        candidate = np.zeros(12)
        block = hessian[np.ix_(enabled, enabled)]
        candidate[enabled] = cho_solve(
            cho_factor(block, check_finite=False), -gradient[enabled], check_finite=False
        )
        tol = self.tolerance
        applied = constraints @ candidate
        if not force_qp and np.all(applied >= lower - tol) and np.all(applied <= upper + tol):
            self.dual = None
            self.previous = self._project(candidate, active, normal_cap)
            return ForceResult(
                self.previous.reshape(4, 3) * self.weight, FAST, fast_seconds=perf_counter() - start
            )

        fast_seconds = perf_counter() - start
        qp_start = perf_counter()
        status = QP
        iterations = 0
        result = self._qp(hessian, gradient, constraints, lower, upper)
        if result.info.status_val not in (1, 2):
            iterations += result.info.iter
            self.dual = None
            lower[-16:], upper[-16:] = -np.inf, np.inf
            result = self._qp(hessian, gradient, constraints, lower, upper)
            status = RELAXED
        iterations += result.info.iter
        if result.info.status_val in (1, 2) and np.isfinite(result.x).all():
            self.previous = self._project(result.x, active, normal_cap)
            self.dual = result.y.copy() if status == QP else None
        else:
            status = FAILED
            self.previous = self._project(candidate, active, normal_cap)
            self.dual = None
        return ForceResult(
            self.previous.reshape(4, 3) * self.weight,
            status,
            iterations,
            result.info.prim_res,
            result.info.dual_res,
            fast_seconds,
            perf_counter() - qp_start,
        )
