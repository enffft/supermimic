"""URDF-backed kinematics for the M1 wheel-legged platform.

The generator deliberately uses the checked-in M1 URDF as its morphology
source.  No leg lengths, mirror signs, or mounting offsets are duplicated in
this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from tools.motion_generation.m1_profiling import profiled


DEFAULT_URDF_PATH = (
    Path(__file__).resolve().parents[2]
    / "resources"
    / "robots"
    / "zg_m1_piper_x"
    / "zg_m1_piper_x.urdf"
)


class KinematicsError(RuntimeError):
    """Raised when a requested kinematic target cannot be reached reliably."""


def _as_vector(value: str | np.ndarray | list[float], size: int) -> np.ndarray:
    if isinstance(value, str):
        result = np.fromstring(value, sep=" ", dtype=np.float64)
    else:
        result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,):
        raise ValueError(f"Expected a vector of length {size}, got {result.shape}")
    return result


def rpy_to_matrix(rpy: str | np.ndarray | list[float]) -> np.ndarray:
    """Convert URDF roll-pitch-yaw to a rotation matrix."""

    roll, pitch, yaw = _as_vector(rpy, 3)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm <= 1.0e-12:
        return np.eye(3)
    axis = axis / norm
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3) * np.cos(angle)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * skew
    )


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to Isaac Gym's ``x,y,z,w`` order."""

    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = 2.0 * np.sqrt(max(1.0e-16, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]))
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
            w = (matrix[2, 1] - matrix[1, 2]) / scale
        elif index == 1:
            scale = 2.0 * np.sqrt(max(1.0e-16, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]))
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
            w = (matrix[0, 2] - matrix[2, 0]) / scale
        else:
            scale = 2.0 * np.sqrt(max(1.0e-16, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]))
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
            w = (matrix[1, 0] - matrix[0, 1]) / scale
    quaternion = np.array([x, y, z, w], dtype=np.float64)
    return quaternion / max(np.linalg.norm(quaternion), 1.0e-12)


def rotation_log_vector(rotation: np.ndarray) -> np.ndarray:
    """Return the axis-angle vector of a small rotation matrix."""

    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(cosine))
    if angle < 1.0e-8:
        return 0.5 * np.array(
            [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
        )
    sine = np.sin(angle)
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
    ) / (2.0 * sine)
    return axis * angle


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    joint_type: str
    origin_xyz: np.ndarray
    origin_rotation: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


class URDFModel:
    """Small dependency-free URDF tree evaluator for the checked-in robot."""

    def __init__(self, urdf_path: str | Path = DEFAULT_URDF_PATH, *, wheel_links=None):
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"URDF does not exist: {self.urdf_path}")

        root = ET.parse(self.urdf_path).getroot()
        self.links = {link.attrib["name"] for link in root.findall("link")}
        self.joints: dict[str, JointSpec] = {}
        self.children: dict[str, list[JointSpec]] = {}
        child_links = set()
        for element in root.findall("joint"):
            origin = element.find("origin")
            origin_xyz = _as_vector(origin.attrib.get("xyz", "0 0 0"), 3) if origin is not None else np.zeros(3)
            origin_rotation = (
                rpy_to_matrix(origin.attrib.get("rpy", "0 0 0"))
                if origin is not None
                else np.eye(3)
            )
            axis_element = element.find("axis")
            axis = (
                _as_vector(axis_element.attrib.get("xyz", "0 0 0"), 3)
                if axis_element is not None
                else np.zeros(3)
            )
            limit = element.find("limit")
            lower = float(limit.attrib["lower"]) if limit is not None and "lower" in limit.attrib else 0.0
            upper = float(limit.attrib["upper"]) if limit is not None and "upper" in limit.attrib else 0.0
            parent = element.find("parent").attrib["link"]
            child = element.find("child").attrib["link"]
            spec = JointSpec(
                name=element.attrib["name"],
                parent=parent,
                child=child,
                joint_type=element.attrib["type"],
                origin_xyz=origin_xyz,
                origin_rotation=origin_rotation,
                axis=axis,
                lower=lower,
                upper=upper,
            )
            self.joints[spec.name] = spec
            self.children.setdefault(parent, []).append(spec)
            child_links.add(child)

        roots = self.links - child_links
        if len(roots) != 1:
            raise ValueError(f"Expected one URDF root link, got {sorted(roots)}")
        self.root_link = roots.pop()
        self._joint_path_by_link: dict[str, tuple[JointSpec, ...]] = {self.root_link: ()}

        def cache_paths(parent: str) -> None:
            for joint in self.children.get(parent, ()):
                self._joint_path_by_link[joint.child] = self._joint_path_by_link[parent] + (joint,)
                cache_paths(joint.child)

        cache_paths(self.root_link)
        self.wheel_radius = self._find_wheel_radius(root, wheel_links)

    @staticmethod
    def _find_wheel_radius(root: ET.Element, wheel_links=None) -> float:
        radii = []
        for link in root.findall("link"):
            name = link.get("name", "")
            if not (name.endswith("_FOOT_LINK") if wheel_links is None else name in wheel_links):
                continue
            for collision in link.findall("collision"):
                cylinder = collision.find("geometry/cylinder")
                if cylinder is not None and "radius" in cylinder.attrib:
                    radii.append(float(cylinder.attrib["radius"]))
        if not radii:
            raise ValueError("Could not find a wheel cylinder radius in the URDF")
        if max(radii) - min(radii) > 1.0e-8:
            raise ValueError(f"Wheel radii disagree in the URDF: {radii}")
        return radii[0]

    def joint_limits(self, joint_names: list[str] | tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        lower = np.array([self.joints[name].lower for name in joint_names], dtype=np.float64)
        upper = np.array([self.joints[name].upper for name in joint_names], dtype=np.float64)
        return lower, upper

    def link_transforms(self, joint_positions: dict[str, float] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        positions = joint_positions or {}
        transforms: dict[str, tuple[np.ndarray, np.ndarray]] = {
            self.root_link: (np.eye(3), np.zeros(3))
        }

        def visit(parent: str) -> None:
            parent_rotation, parent_position = transforms[parent]
            for joint in self.children.get(parent, []):
                rotation = parent_rotation @ joint.origin_rotation
                position = parent_position + parent_rotation @ joint.origin_xyz
                if joint.joint_type in {"revolute", "continuous"}:
                    rotation = rotation @ axis_angle_to_matrix(joint.axis, float(positions.get(joint.name, 0.0)))
                transforms[joint.child] = (rotation, position)
                visit(joint.child)

        visit(self.root_link)
        return transforms

    def link_transform(
        self, link_name: str, joint_positions: dict[str, float] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate one cached root-to-link path without traversing other limbs."""

        try:
            path = self._joint_path_by_link[link_name]
        except KeyError as exc:
            raise KeyError(f"Unknown or unreachable URDF link: {link_name}") from exc
        positions = joint_positions or {}
        rotation = np.eye(3)
        position = np.zeros(3)
        for joint in path:
            position = position + rotation @ joint.origin_xyz
            rotation = rotation @ joint.origin_rotation
            value = float(positions.get(joint.name, 0.0))
            if joint.joint_type in {"revolute", "continuous"}:
                rotation = rotation @ axis_angle_to_matrix(joint.axis, value)
            elif joint.joint_type == "prismatic":
                position = position + rotation @ (joint.axis * value)
        return rotation, position

    def link_transform_and_jacobian(
        self,
        link_name: str,
        joint_positions: dict[str, float] | None = None,
        variable_joint_names: tuple[str, ...] | list[str] = (),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate one cached URDF path and a geometric point-position Jacobian."""

        try:
            path = self._joint_path_by_link[link_name]
        except KeyError as exc:
            raise KeyError(f"Unknown or unreachable URDF link: {link_name}") from exc
        positions = joint_positions or {}
        variables = tuple(variable_joint_names)
        variable_indices = {name: index for index, name in enumerate(variables)}
        joint_origins = np.zeros((len(variables), 3), dtype=np.float64)
        joint_axes = np.zeros((len(variables), 3), dtype=np.float64)
        joint_types = [None] * len(variables)
        rotation = np.eye(3)
        position = np.zeros(3)
        for joint in path:
            joint_position = position + rotation @ joint.origin_xyz
            joint_rotation = rotation @ joint.origin_rotation
            value = float(positions.get(joint.name, 0.0))
            if joint.joint_type in {"revolute", "continuous"}:
                if joint.name in variable_indices:
                    variable_index = variable_indices[joint.name]
                    joint_origins[variable_index] = joint_position
                    joint_axes[variable_index] = joint_rotation @ joint.axis
                    joint_types[variable_index] = "revolute"
                rotation = joint_rotation @ axis_angle_to_matrix(joint.axis, value)
                position = joint_position
            elif joint.joint_type == "prismatic":
                if joint.name in variable_indices:
                    variable_index = variable_indices[joint.name]
                    joint_origins[variable_index] = joint_position
                    joint_axes[variable_index] = joint_rotation @ joint.axis
                    joint_types[variable_index] = "prismatic"
                rotation = joint_rotation
                position = joint_position + joint_rotation @ (joint.axis * value)
            else:
                rotation = joint_rotation
                position = joint_position
        jacobian = np.zeros((3, len(variables)), dtype=np.float64)
        for index, joint_type in enumerate(joint_types):
            if joint_type == "revolute":
                axis = joint_axes[index]
                offset = position - joint_origins[index]
                jacobian[:, index] = np.array([
                    axis[1] * offset[2] - axis[2] * offset[1],
                    axis[2] * offset[0] - axis[0] * offset[2],
                    axis[0] * offset[1] - axis[1] * offset[0],
                ])
            elif joint_type == "prismatic":
                jacobian[:, index] = joint_axes[index]
        return rotation, position, jacobian

    def link_position(self, link_name: str, joint_positions: dict[str, float] | None = None) -> np.ndarray:
        try:
            return self.link_transform(link_name, joint_positions)[1]
        except KeyError as exc:
            raise KeyError(f"Unknown or unreachable URDF link: {link_name}") from exc


class LegKinematics:
    """Numerical DLS IK for the three articulated joints of each M1 leg."""

    LEG_NAMES = ("FAR", "FBL", "RAR", "RBL")
    FOOT_EXPORT_ORDER = ("FBL", "FAR", "RBL", "RAR")

    def __init__(self, model: URDFModel):
        self.model = model
        self.joint_names = {
            leg: tuple(f"{leg}_{suffix}_JOINT" for suffix in ("ABAD", "HIP", "KNEE"))
            for leg in self.LEG_NAMES
        }
        self.foot_links = {leg: f"{leg}_FOOT_LINK" for leg in self.LEG_NAMES}
        all_joint_names = [name for leg in self.LEG_NAMES for name in self.joint_names[leg]]
        self.lower, self.upper = model.joint_limits(all_joint_names)

    def leg_fk(self, q: np.ndarray, leg_name: str) -> np.ndarray:
        leg = leg_name.upper()
        if leg not in self.joint_names:
            raise KeyError(f"Unknown M1 leg: {leg_name}")
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (3,):
            raise ValueError(f"Expected three leg joints, got {values.shape}")
        joints = dict(zip(self.joint_names[leg], values))
        return self.model.link_position(self.foot_links[leg], joints)

    def leg_fk_and_jacobian(self, q: np.ndarray, leg_name: str) -> tuple[np.ndarray, np.ndarray]:
        leg = leg_name.upper()
        if leg not in self.joint_names:
            raise KeyError(f"Unknown M1 leg: {leg_name}")
        values = np.asarray(q, dtype=np.float64)
        if values.shape != (3,):
            raise ValueError(f"Expected three leg joints, got {values.shape}")
        joints = dict(zip(self.joint_names[leg], values))
        _, position, jacobian = self.model.link_transform_and_jacobian(
            self.foot_links[leg], joints, self.joint_names[leg]
        )
        return position.copy(), jacobian

    @staticmethod
    def jacobian_metrics(jacobian: np.ndarray) -> dict[str, float]:
        singular = np.linalg.svd(np.asarray(jacobian, dtype=np.float64), compute_uv=False)
        singular = singular[singular > 1.0e-12]
        if singular.size == 0:
            return {"sigma_min": 0.0, "sigma_max": 0.0, "condition_number": float("inf"), "manipulability": 0.0}
        sigma_min = float(np.min(singular)); sigma_max = float(np.max(singular))
        return {"sigma_min": sigma_min, "sigma_max": sigma_max,
                "condition_number": float(sigma_max / max(sigma_min, 1.0e-12)),
                "manipulability": float(np.prod(singular))}

    @profiled("ik.leg")
    def leg_ik(
        self,
        target_wheel_center_in_base: np.ndarray,
        leg_name: str,
        q_seed: np.ndarray | None = None,
        *,
        tolerance: float = 2.0e-5,
        max_iterations: int = 120,
        damping: float = 0.025,
        finite_difference: float = 1.0e-6,
        max_step: float = 0.18,
        return_info: bool = False,
        failure_info: dict | None = None,
    ) -> np.ndarray | tuple[np.ndarray, float, int]:
        leg = leg_name.upper()
        if leg not in self.joint_names:
            raise KeyError(f"Unknown M1 leg: {leg_name}")
        target = np.asarray(target_wheel_center_in_base, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Leg IK target must be a finite three-vector")
        index = self.LEG_NAMES.index(leg)
        lower = self.lower[index * 3 : index * 3 + 3]
        upper = self.upper[index * 3 : index * 3 + 3]
        q = np.zeros(3, dtype=np.float64) if q_seed is None else np.asarray(q_seed, dtype=np.float64).copy()
        if q.shape != (3,):
            raise ValueError(f"Expected a three-joint IK seed, got {q.shape}")
        q = np.clip(q, lower, upper)

        for iteration in range(1, max_iterations + 1):
            current, jacobian = self.leg_fk_and_jacobian(q, leg)
            error = target - current
            error_norm = float(np.linalg.norm(error))
            if error_norm <= tolerance:
                if failure_info is not None:
                    margin = np.minimum(q - lower, upper - q)
                    failure_info.update({
                        "success": True,
                        "residual_m": error_norm,
                        "iterations": int(iteration),
                        "joint_position_rad": q.copy(),
                        "joint_margin_rad": float(np.min(margin)),
                        "joint_limit_violation_rad": float(max(
                            0.0, np.max(lower - q), np.max(q - upper))),
                    })
                return (q, error_norm, iteration) if return_info else q

            metrics = self.jacobian_metrics(jacobian)
            adaptive = float(damping) * max(1.0, min(8.0, 0.025 / max(metrics["sigma_min"], 0.003)))
            system = jacobian @ jacobian.T + (adaptive * adaptive) * np.eye(3)
            delta = jacobian.T @ np.linalg.solve(system, error)
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > max_step:
                delta *= max_step / delta_norm
            q = np.clip(q + delta, lower, upper)

        residual = float(np.linalg.norm(target - self.leg_fk(q, leg)))
        if failure_info is not None:
            margin = np.minimum(q - lower, upper - q)
            failure_info.update({
                "success": False,
                "failure_reason": "ik_not_converged",
                "residual_m": residual,
                "iterations": int(max_iterations),
                "joint_position_rad": q.copy(),
                "joint_margin_rad": float(np.min(margin)),
                "joint_limit_violation_rad": float(max(
                    0.0, np.max(lower - q), np.max(q - upper))),
            })
        raise KinematicsError(
            f"{leg} leg IK did not converge: residual={residual:.6g} m, target={target.tolist()}, q={q.tolist()}"
        )
