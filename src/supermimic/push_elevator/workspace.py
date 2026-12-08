"""Bounded, button-conditioned search for three stationary Go2 configurations."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .dynamics import ForceSolver
from .kinematics import LegIK
from .scene import FREE, GROUND, LEGS, PRESS, WALL, Scene

STATES = ("brace", "prepress", "press")


@dataclass
class SupportConfiguration:
    manipulation_leg: str
    qpos: np.ndarray
    foot_centers: np.ndarray
    contact_types: np.ndarray
    contact_points: np.ndarray
    contact_normals: np.ndarray
    estimated_contact_forces: np.ndarray
    estimated_joint_torques: np.ndarray
    com_positions: np.ndarray
    joint_margin: float
    torque_ratio: float
    friction_margin: float
    support_normal_force: float
    dynamics_residual: np.ndarray
    quality_score: float
    reach_reserve: float
    robustness: float
    support_normal_threshold: float
    kinematic_valid: bool = True
    static_dynamics_valid: bool = True
    physics_hold_valid: bool = False
    physics_press_valid: bool = False

    @property
    def support_leg(self):
        return 1 - LEGS.index(self.manipulation_leg)

    @property
    def base_position_world(self):
        return self.qpos[:, :3]

    @property
    def base_quaternion_world(self):
        return self.qpos[:, 3:7]

    @property
    def brace_only(self):
        return len(self.qpos) == 1

    @property
    def rear_foot_positions_world(self):
        return self.contact_points[0 if self.brace_only else 1, 2:]

    @property
    def support_foot_position_world(self):
        return self.contact_points[0 if self.brace_only else 1, self.support_leg]

    @property
    def manipulation_foot_goal_world(self):
        return self.foot_centers[2, LEGS.index(self.manipulation_leg)]

    @property
    def manipulation_prepress_world(self):
        return self.foot_centers[1, LEGS.index(self.manipulation_leg)]


@dataclass
class SolveResult:
    candidates: list[SupportConfiguration]
    failure_reason: str | None
    solve_time_ms: float
    candidate_count: int
    ik_pass_count: int
    collision_pass_count: int
    qp_calls: int

    @property
    def valid(self):
        return bool(self.candidates)


def _candidate_geometry(scene, ik, target, leg, count, fallback=False):
    surface = scene.surface
    n = surface.normal_world
    u, _lateral, _ = surface.world_to_surface(target)
    angle = surface.slope_angle
    side = 1 - 2 * leg
    # Low-discrepancy local offsets around a target-conditioned hip and foothold
    # template. The fallback widens those offsets and shifts the front hip higher.
    sampler = qmc.Sobol(d=9, scramble=True, seed=41 if fallback else 17)
    samples = sampler.random_base2(int(np.ceil(np.log2(count))))[:count] - 0.5
    samples[0] = 0.0
    a, b, c, d, e, f, g, h, i = samples.T
    toe_limited = np.clip((80.0 - angle) / 20.0, 0.0, 1.0)
    high_target = np.clip((target[2] - 1.0) / 0.10, 0.0, 1.0)
    low_target = np.clip((0.75 - target[2]) / 0.30, 0.0, 1.0)
    shallow = np.clip((50.0 - angle) / 20.0, 0.0, 1.0)
    shallow_long = shallow * np.clip((u - 0.86) / 0.14, 0.0, 1.0)
    pitch_center = np.clip(
        angle * 0.77
        + (target[2] - 0.8) * 32.0
        + 5.0
        + 8.0 * toe_limited
        + 4.0 * high_target
        - 8.0 * low_target
        + 19.0 * shallow
        - 4.0 * shallow_long,
        15.0,
        82.0,
    )
    pitch = pitch_center + (24.0 if fallback else 16.0) * a
    roll = side * (-2.0 + 12.0 * b)
    rotation = Rotation.from_euler("xyz", np.c_[roll, -pitch, np.zeros(count)], degrees=True)
    matrices = rotation.as_matrix()
    hip = (
        target
        + np.c_[
            -(
                0.245
                + 0.085 * toe_limited
                - 0.030 * high_target
                + 0.02 * shallow
                + 0.055 * shallow_long
                + 0.14 * c
                + (0.025 if fallback else 0.0)
            ),
            side * (-0.035 + 0.105 * d) + np.zeros(count),
            np.full(
                count,
                -np.clip(0.235 + 0.76 * (target[2] - 0.85), 0.13, 0.335)
                + 0.080 * toe_limited * (1.0 - low_target)
                + 0.07 * shallow
                + 0.061 * shallow_long,
            )
            + (0.16 if fallback else 0.105) * e
            + (0.022 if fallback else 0.0),
        ]
    )
    base = hip - np.einsum("nij,j->ni", matrices, ik.anchor[leg])
    # Both surface contacts clear the adjacent cap in the up-slope coordinate.
    # Generate rear feet independently of the front contact positions.
    foot = np.empty((count, 4, 3))
    front_u = u - np.clip(0.22 + 0.20 * f, 0.13, 0.32)
    for j in (0, 1):
        v = base[:, 1] + (1 - 2 * j) * (0.145 + 0.105 * g)
        foot[:, j] = surface.surface_to_world(front_u, v, scene.radius[j])
    rear_x = base[:, 0] - (0.04 + 0.052 * high_target + 0.07 * toe_limited + 0.16 * h)
    if surface.slope_angle > 0.0:
        toe_x = surface.origin_world[0] + scene.radius[2] * (n[2] - 1.0) / (-n[0])
        rear_x = np.minimum(rear_x, toe_x - 0.025 - 0.035 * (h + 0.5))
    for j in (2, 3):
        foot[:, j] = np.c_[
            rear_x + side * (1 - 2 * (j - 2)) * 0.040 * i,
            base[:, 1] + (1 - 2 * (j - 2)) * (0.155 + 0.09 * i),
            np.full(count, scene.radius[j]),
        ]
    prepress, press = foot.copy(), foot.copy()
    radius = scene.radius[leg]
    prepress[:, leg] = target + (radius + scene.config["solver"]["prepress_clearance"]) * n
    press[:, leg] = target + (radius - scene.button_geometry.trigger) * n
    return base, matrices, rotation.as_quat(scalar_first=True), np.stack((foot, prepress, press), 1)


def _chain_bound(scene, ik, target, leg):
    """Necessary sagittal reach from a rear sphere resting before the ramp toe."""
    surface = scene.surface
    normal = surface.normal_world
    if surface.slope_angle == 0.0:
        return None
    rear_z = scene.radius[2:]
    toe_x = surface.origin_world[0] + (normal[2] * rear_z - rear_z) / (-normal[0])
    press = target + (scene.radius[leg] - scene.button_geometry.trigger) * normal
    span = np.hypot(np.maximum(press[0] - toe_x, 0.0), press[2] - rear_z)
    links = np.sqrt((ik.thigh + ik.calf) ** 2 + ik.hip_offset**2)
    # Full hip-to-hip lengths make this bound valid for either rear foot.
    bound = links[leg] + links[2:] + np.linalg.norm(ik.anchor[leg] - ik.anchor[2:], axis=1)
    if np.all(span > bound + 1.0e-6):
        return f"press target exceeds rear-to-front chain bound by {min(span - bound):.3f} m"
    return None


def solve_support_configuration(
    surface_geometry,
    button_position_world,
    button_geometry,
    manipulation_leg_id,
    robot_model: Scene,
    *,
    support_min=None,
    brace_only=False,
):
    """Solve for brace, unloaded prepress and loaded press in one matching scene."""
    start = perf_counter()
    scene = robot_model
    cfg = scene.config["solver"]
    surface = surface_geometry
    leg = LEGS.index(manipulation_leg_id)
    if leg > 1:
        raise ValueError("Use FL or FR for manipulation")
    if (
        scene.wall < 0
        or scene.button_geometry != button_geometry
        or scene.surface.slope_angle != surface.slope_angle
        or scene.surface.friction != surface.friction
        or scene.surface.valid_support_region != surface.valid_support_region
        or not np.allclose(scene.surface.origin_world, surface.origin_world)
        or not np.allclose(scene.button_center[0], button_position_world)
    ):
        raise ValueError("The model and goal geometry must describe the same scene")
    if surface.slope_angle == 0.0:
        return SolveResult(
            [],
            "horizontal surface coincides with the floor at its toe",
            1000.0 * (perf_counter() - start),
            0,
            0,
            0,
            0,
        )
    ik, forces = LegIK(scene), ForceSolver(scene)
    minimum = cfg["support_normal_min"] if support_min is None else support_min
    if minimum <= 0.0:
        raise ValueError("Active support requires a positive normal force")
    kinds = np.array([[WALL, WALL, GROUND, GROUND]] * 3)
    kinds[1, leg], kinds[2, leg] = FREE, PRESS
    if brace_only:
        kinds = kinds[:1]
    pose_count = len(kinds)
    hold_state = 0 if brace_only else 1
    normals = scene.normals[kinds]
    checked, ik_pass, collision_pass, qp_calls = 0, 0, 0, 0
    candidates = []
    diagnostics = {
        "collision": 0,
        "brace equilibrium": 0,
        "prepress equilibrium": 0,
        "press equilibrium": 0,
        "elevated press equilibrium": 0,
        "perturbation": 0,
    }

    def finish(reason=None):
        return SolveResult(
            candidates,
            reason,
            1000.0 * (perf_counter() - start),
            checked,
            ik_pass,
            collision_pass,
            qp_calls,
        )

    target = np.asarray(button_position_world)
    nominal_button_force = button_geometry.trigger * button_geometry.spring
    if brace_only:
        u, v, _ = surface.world_to_surface(target)
        # Center the brace search on a reachable area below the panel; the
        # physical target retains its original dimensions and position.
        ground_reach = 0.82 + 0.11 * surface.slope_angle / 90.0
        target = surface.surface_to_world(min(u, ground_reach), v, button_geometry.protrusion)
    else:
        bound = _chain_bound(scene, ik, target, leg)
        if bound:
            return finish(bound)

    def pose(qpos, centers, contact, depth):
        scene.set_state(qpos, press=depth)
        return np.max(
            np.linalg.norm(scene.data.geom_xpos[scene.foot] - centers, axis=1)
        ) < 1.0e-6 and not any(c[2] > cfg["collision_tolerance"] for c in scene.unexpected(contact))

    def equilibrium(contact, force=0.0):
        nonlocal qp_calls
        qp_calls += 1
        return forces.evaluate(contact, minimum, force)

    for fallback, count in enumerate((cfg["candidate_budget"], cfg["fallback_budget"])):
        if not count:
            continue
        base, matrices, quat, feet = _candidate_geometry(
            scene, ik, target, leg, count, bool(fallback)
        )
        feet = feet[:, :pose_count]
        checked += count
        surface_coords = surface.world_to_surface(feet[:, 0, :2])
        region = surface.contains(surface_coords[..., 0], surface_coords[..., 1], 0.025).all(axis=1)
        rear_clearance = (surface.signed_distance(feet[:, 0, 2:]) > scene.radius[2:] + 0.004).all(
            axis=1
        )
        adjacent_clearance = np.ones(count, dtype=bool)
        for center in scene.button_center:
            d = surface.world_to_surface(feet[:, 0, :2] - center + surface.origin_world)
            adjacent_clearance &= (
                np.linalg.norm(d[..., :2], axis=-1)
                > button_geometry.radius + scene.radius[:2] + 0.010
            ).all(axis=1)
        angles, reachable = ik.solve(base[:, None], matrices[:, None], feet)
        margin = np.minimum(angles - ik.limits[..., 0], ik.limits[..., 1] - angles).min(
            axis=(1, 2, 3)
        )
        hip = base + matrices @ ik.anchor[leg]
        reach = np.hypot(ik.thigh[leg] + ik.calf[leg], ik.hip_offset[leg]) - np.linalg.norm(
            feet[:, -1, leg] - hip, axis=1
        )
        accepted = (
            reachable.all(axis=(1, 2))
            & (margin >= cfg["joint_margin"])
            & region
            & rear_clearance
            & adjacent_clearance
        )
        ik_pass += int(accepted.sum())
        score = (
            np.minimum(margin, 0.6)
            + np.minimum(reach, 0.12) * 1.2
            - 0.25 * np.abs(feet[:, 0, 2:, 0].mean(axis=1) - base[:, 0])
        )
        for index in np.flatnonzero(accepted)[np.argsort(-score[accepted])]:
            qpos = np.c_[
                np.broadcast_to(np.r_[base[index], quat[index]], (pose_count, 7)),
                angles[index].reshape(pose_count, 12),
            ]
            centers = feet[index]
            depths = [0.0, 0.0, button_geometry.trigger][:pose_count]
            if not all(
                pose(q, f, k, d) for q, f, k, d in zip(qpos, centers, kinds, depths, strict=True)
            ):
                diagnostics["collision"] += 1
                continue
            collision_pass += 1
            loads, coms = [], []
            for state, q in enumerate(qpos):
                scene.set_state(q, press=depths[state])
                nominal = nominal_button_force if state == 2 else 0.0
                load = equilibrium(kinds[state], nominal)
                if not load.valid:
                    diagnostics[STATES[state] + " equilibrium"] += 1
                    break
                loads.append(load)
                coms.append(scene.data.subtree_com[scene.root].copy())
            if len(loads) < pose_count:
                continue
            perturbations = []
            if not brace_only:
                elevated = equilibrium(
                    kinds[2], nominal_button_force * cfg["elevated_press_factor"]
                )
                if not elevated.valid:
                    diagnostics["elevated press equilibrium"] += 1
                    continue
                perturbations.append(elevated)
            for sign in (-1.0, 1.0):
                perturbed = centers[hold_state].copy()
                support_legs = slice(0, 2) if brace_only else 1 - leg
                perturbed[support_legs] += (
                    sign * cfg["support_perturbation"] * surface.tangent_up_world
                )
                rot = Rotation.from_euler("x", sign * cfg["base_perturbation"], degrees=True)
                rot = Rotation.from_quat(quat[index], scalar_first=True) * rot
                qp, valid = ik.qpos(base[index], rot, perturbed, previous=angles[index, hold_state])
                perturbed_margin = np.minimum(
                    qp[7:] - scene.limit[:, 0], scene.limit[:, 1] - qp[7:]
                ).min()
                if (
                    not valid.all()
                    or perturbed_margin < cfg["joint_margin"]
                    or not pose(qp, perturbed, kinds[hold_state], 0.0)
                ):
                    break
                test = equilibrium(kinds[hold_state])
                if not test.valid:
                    break
                perturbations.append(test)
            if len(perturbations) < (2 if brace_only else 3):
                diagnostics["perturbation"] += 1
                continue

            all_loads = [*loads, *perturbations]
            ratios = np.array([np.max(np.abs(x.torque) / scene.torque_limits) for x in all_loads])
            usage = np.array([x.friction_utilization.max() for x in all_loads])
            robustness = 1.0 - max(ratios[pose_count:].max(), usage[pose_count:].max())
            costs = [
                ratios.max(),
                usage.max(),
                1.0 - min(margin[index] / 0.60, 1.0),
                1.0 - np.clip(reach[index] / 0.12, 0.0, 1.0),
                1.0 - robustness,
            ]
            candidates.append(
                SupportConfiguration(
                    manipulation_leg_id,
                    qpos,
                    centers,
                    kinds.copy(),
                    centers - scene.radius[:, None] * normals,
                    normals.copy(),
                    np.array([load.forces for load in loads]),
                    np.array([load.torque for load in loads]),
                    np.array(coms),
                    float(margin[index]),
                    float(ratios.max()),
                    float(1.0 - usage.max()),
                    float(
                        min(
                            np.min(
                                load.normal_force[:2]
                                if brace_only
                                else load.normal_force[[1 - leg]]
                            )
                            for load in loads
                        )
                    ),
                    np.array([x.residual for x in loads]),
                    float(np.dot(cfg["score_weights"], costs)),
                    float(reach[index]),
                    float(robustness),
                    float(minimum),
                )
            )
            if len(candidates) >= 2 * cfg["candidate_count"]:
                break
        if len(candidates) >= cfg["candidate_count"]:
            break
    candidates.sort(key=lambda candidate: candidate.quality_score)
    del candidates[cfg["candidate_count"] :]
    if candidates:
        return finish()
    if not ik_pass:
        return finish("no candidate passed IK, joint margin and contact placement")
    rejected = ", ".join(f"{key}: {count}" for key, count in diagnostics.items() if count)
    return finish(f"no candidate passed physical screening ({rejected})")


def solve(scene, leg="FL", *, support_min=None, brace_only=False):
    return solve_support_configuration(
        scene.surface,
        scene.button_center[0],
        scene.button_geometry,
        leg,
        scene,
        support_min=support_min,
        brace_only=brace_only,
    )
