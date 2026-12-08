"""URDF-backed position IK for the six-joint Piper arm."""

from __future__ import annotations

import numpy as np

from .m1_kinematics import KinematicsError, URDFModel
from .m1_profiling import profiled


class PiperKinematics:
    """Piper FK and damped-least-squares position IK.

    The current AMP files store the EE position at the fixed finger-link
    origin (``piper_x_link7``/``piper_x_link8``), whose origins coincide in the
    checked-in URDF.  That frame is therefore used for export instead of the
    ``piper_x_gripper_base`` link used by the simulator's force bookkeeping.
    """

    JOINT_NAMES = tuple(f"piper_x_joint{i}" for i in range(1, 7))
    EE_LINK = "piper_x_link7"
    # Center of the distal grasp-pad face on J8.dae. The mesh is COLLADA
    # Z_UP/metres, with identity visual-scene node transforms; its distal pad
    # face is y=0.07153183 m and spans z=[-0.02449995,-0.00199997] m.
    LINK8_TIP_REFERENCE = "piper_x_link8_j8_distal_pad_face_center_v1"
    LINK8_TIP_LOCAL_M = np.asarray([0.0, 0.07153183, -0.01324996], dtype=np.float64)

    def __init__(self, model: URDFModel):
        self.model = model
        self.lower, self.upper = model.joint_limits(self.JOINT_NAMES)
        reference_q = np.clip(np.zeros(6, dtype=np.float64), self.lower, self.upper)
        ee_position, ee_rotation = self.fk(reference_q, self.EE_LINK)
        link8_position, link8_rotation = self.fk(reference_q, "piper_x_link8")
        if np.linalg.norm(ee_position - link8_position) > 1.0e-8:
            raise ValueError("Link7 and Link8 origin frames no longer coincide in the checked-in URDF")
        self._ee_to_link8_rotation = ee_rotation.T @ link8_rotation

    def fk(self, q: np.ndarray, link_name: str = EE_LINK) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (6,):
            raise ValueError(f"Expected six Piper joints, got {values.shape}")
        joint_positions = dict(zip(self.JOINT_NAMES, values))
        try:
            rotation, position = self.model.link_transform(link_name, joint_positions)
        except KeyError as exc:
            raise KeyError(f"Unknown Piper link: {link_name}") from exc
        return position.copy(), rotation.copy()

    def piper_fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Explicit alias used by the motion generator API."""

        return self.fk(q)

    def fk_link8_tip(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the URDF-derived Link8 distal pad-face center in Piper base."""
        link_position, link_rotation = self.fk(q, "piper_x_link8")
        tip_position = link_position + link_rotation @ self.LINK8_TIP_LOCAL_M
        return tip_position, link_rotation.copy()

    def link8_tip_from_ee_pose(self, ee_position_base, ee_rotation_base):
        """Transform the fixed Link8 contact point from a Link7 FK result."""
        position = np.asarray(ee_position_base, dtype=np.float64)
        rotation = np.asarray(ee_rotation_base, dtype=np.float64)
        if position.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("EE FK pose must be position [3] and rotation [3,3]")
        link8_rotation = rotation @ self._ee_to_link8_rotation
        return position + link8_rotation @ self.LINK8_TIP_LOCAL_M

    @staticmethod
    def jacobian_metrics(jacobian: np.ndarray) -> dict[str, float]:
        """Return position-task SVD metrics (the three non-zero candidates)."""
        singular = np.linalg.svd(np.asarray(jacobian, dtype=np.float64), compute_uv=False)
        singular = singular[singular > 1.0e-12]
        if singular.size == 0:
            return {"sigma_min": 0.0, "sigma_max": 0.0, "condition_number": float("inf"), "manipulability": 0.0}
        sigma_min = float(np.min(singular)); sigma_max = float(np.max(singular))
        return {"sigma_min": sigma_min, "sigma_max": sigma_max,
                "condition_number": float(sigma_max / max(sigma_min, 1.0e-12)),
                "manipulability": float(np.prod(singular))}

    def fk_and_jacobian(self, q: np.ndarray, link_name: str = EE_LINK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (6,):
            raise ValueError(f"Expected six Piper joints, got {values.shape}")
        joint_positions = dict(zip(self.JOINT_NAMES, values))
        rotation, position, jacobian = self.model.link_transform_and_jacobian(
            link_name, joint_positions, self.JOINT_NAMES
        )
        return position.copy(), rotation.copy(), jacobian

    @profiled("ik.arm")
    def piper_ik(
        self,
        target_position_in_base: np.ndarray,
        q_seed: np.ndarray,
        *,
        tolerance: float = 3.0e-5,
        max_iterations: int = 160,
        damping: float = 0.035,
        finite_difference: float = 1.0e-6,
        max_step: float = 0.16,
        return_info: bool = False,
        raise_on_failure: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, float, int]:
        """Solve EE position only, keeping the previous frame as the seed."""

        target = np.asarray(target_position_in_base, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Piper IK target must be a finite three-vector")
        q = np.asarray(q_seed, dtype=np.float64).copy()
        if q.shape != (6,):
            raise ValueError(f"Expected six Piper seed joints, got {q.shape}")
        q = np.clip(q, self.lower, self.upper)

        for iteration in range(1, max_iterations + 1):
            current, _, jacobian = self.fk_and_jacobian(q)
            error = target - current
            error_norm = float(np.linalg.norm(error))
            if error_norm <= tolerance:
                return (q, error_norm, iteration) if return_info else q

            metrics = self.jacobian_metrics(jacobian)
            # Smooth adaptive damping: retain the historical value in the
            # well-conditioned region and increase it only as sigma_min falls.
            adaptive = float(damping) * max(1.0, min(8.0, 0.035 / max(metrics["sigma_min"], 0.004)))
            system = jacobian @ jacobian.T + (adaptive * adaptive) * np.eye(3)
            delta = jacobian.T @ np.linalg.solve(system, error)
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > max_step:
                delta *= max_step / delta_norm
            q = np.clip(q + delta, self.lower, self.upper)

        residual = float(np.linalg.norm(target - self.fk(q)[0]))
        if not raise_on_failure:
            return (q, residual, max_iterations) if return_info else q
        raise KinematicsError(
            f"Piper position IK did not converge: residual={residual:.6g} m, "
            f"target={target.tolist()}, q={q.tolist()}"
        )

    def piper_ik_multiseed(
        self,
        target_position_in_base: np.ndarray,
        seeds: list[np.ndarray] | tuple[np.ndarray, ...],
        *,
        tolerance: float = 5.0e-4,
        max_iterations: int = 100,
    ) -> tuple[np.ndarray, float, int, int, list[dict[str, float | int | bool]]]:
        """Evaluate a small deterministic seed set for position reachability.

        The best returned solution minimizes residual first, then prefers the
        larger joint-limit margin and fewer iterations. A single local IK
        failure is therefore not treated as proof of an unreachable point.
        """
        unique = {}
        for seed in seeds:
            value = np.asarray(seed, dtype=np.float64)
            if value.shape != (6,) or not np.isfinite(value).all():
                continue
            value = np.clip(value, self.lower, self.upper)
            unique[tuple(np.round(value, 8))] = value
        if not unique:
            raise ValueError("piper_ik_multiseed requires at least one finite six-joint seed")
        rows = []
        best = None
        for seed_index, seed in enumerate(unique.values()):
            q, error, iterations = self.piper_ik(
                target_position_in_base,
                seed,
                tolerance=tolerance,
                max_iterations=max_iterations,
                return_info=True,
                raise_on_failure=False,
            )
            margin = float(np.min(np.minimum(q - self.lower, self.upper - q)))
            row = {
                "seed_index": int(seed_index),
                "residual_m": float(error),
                "iterations": int(iterations),
                "joint_margin_rad": margin,
                "success": bool(float(error) <= tolerance),
            }
            rows.append(row)
            key = (float(error), -margin, int(iterations))
            if best is None or key < best[0]:
                best = (key, q.copy(), float(error), int(iterations), int(seed_index))
        return best[1], best[2], best[3], best[4], rows
