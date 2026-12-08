"""Enumerate whole-body contact configurations before synthesizing motion."""
from __future__ import annotations

from itertools import product

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .dynamics import ForceSolver
from .kinematics import LegIK
from .scene import FREE, GROUND, PRESS, WALL, Scene


def configuration_grid(scene):
    c = scene.config["scan"]
    keys = ("base_heights", "nose_up_degrees", "roll_degrees", "base_wall_distances",
            "rear_offsets", "rear_half_widths", "wall_foot_heights", "wall_half_widths")
    grid = np.array(list(product(*(c[key] for key in keys))))
    z, pitch, roll, dist, rear, rear_y, wall_z, wall_y = grid.T
    base = np.column_stack((-dist, np.zeros_like(z), z))
    rot = Rotation.from_euler("xyz", np.column_stack((roll, -pitch, np.zeros_like(z))), degrees=True)
    feet = np.zeros((len(z), 4, 3))
    feet[:, :2, 0] = -scene.radius[:2]
    feet[:, 0, 1], feet[:, 1, 1] = wall_y, -wall_y
    feet[:, :2, 2] = wall_z[:, None]
    feet[:, 2:, 0] = (-dist+rear)[:, None]
    feet[:, 2, 1], feet[:, 3, 1] = rear_y, -rear_y
    feet[:, 2:, 2] = scene.radius[2:]
    return grid, base, rot, feet


def make_press_foot(scene, leg=0, travel=0.):
    foot = scene.button_center[0].copy()
    foot[0] += travel - scene.radius[leg]
    return foot


def move_panel(scene, height, lateral):
    """Relocate the panel and both buttons together for a scan cell."""
    m = scene.model
    shift = np.array([0., lateral, height])-np.r_[0., scene.button_center[0, 1:]]
    for name in ("panel", "panel_collision"):
        m.geom(name).pos[:] += shift
    for idx, name in enumerate(("up", "down")):
        m.body("button_"+name).pos[:] += shift
        scene.button_center[idx] += shift
    mj.mj_setConst(m, scene.data)


def check_pose(scene, forces, position, quat, angles, kinds, press=0.):
    scene.set_state(np.r_[position, quat, angles.ravel()], press=press)
    if scene.unexpected(kinds):
        return None
    f, torque, residual, util = forces.evaluate(
        kinds, button_force=press*scene.config["scene"]["spring"],
    )
    if not forces.feasible(torque, residual, util):
        return None
    return f, torque, util


def scan(config, source, nominal_only=False):
    scene = Scene(config, source)
    ik, solver = LegIK(scene), ForceSolver(scene)
    grid, base, rot, brace = configuration_grid(scene)
    matrices, quats = rot.as_matrix(), rot.as_quat(scalar_first=True)
    joint_margin = config["quality"]["joint_margin"]
    double = np.array([WALL, WALL, GROUND, GROUND])
    single = np.array([FREE, WALL, GROUND, GROUND])
    pressing = np.array([PRESS, WALL, GROUND, GROUND])
    c = config["scan"]
    nominal = config["scene"]
    press = config["motion"]["press_depth"]
    brace_q, ok = ik.solve(base, matrices, brace)
    margin = np.minimum(brace_q-ik.limits[..., 0], ik.limits[..., 1]-brace_q).min(axis=(1, 2))
    indices = np.flatnonzero(ok.all(axis=1) & (margin >= joint_margin))
    if not len(indices):
        raise RuntimeError("Workspace grid does not contain an IK-valid double brace")
    # Precompute forces for the unchanged wall/rear geometry with the panel
    # parked out of the robot workspace. Recheck collisions after relocating it.
    move_panel(scene, nominal["button_height"], 2.)
    dbl = []
    sgl = {}
    for i in indices:
        if check_pose(scene, solver, base[i], quats[i], brace_q[i], double) is None:
            continue
        dbl.append(i)
        release = brace[i].copy()
        release[0, 0] -= .025
        released_q, released_ok = ik.solve(base[i], matrices[i], release)
        if released_ok.all() and check_pose(scene, solver, base[i], quats[i], released_q, single) is not None:
            sgl[i] = released_q

    cells = []
    best = []
    heights = sorted(set(c["button_heights"]) | {nominal["button_height"]})
    samples = [(nominal["button_height"], 0.)] if nominal_only else product(heights, c["lateral_offsets"])
    for height, offset in samples:
        lateral = nominal["button_y"]+offset
        move_panel(scene, height, lateral)
        feet = brace.copy()
        feet[:, 0] = make_press_foot(scene, travel=press)
        press_q, press_ok = ik.solve(base, matrices, feet)
        prepress = feet.copy()
        prepress[:, 0, 0] -= press + config["motion"]["prepress_clearance"]
        reach_q, reach_ok = ik.solve(base, matrices, prepress)
        valid_press = press_ok.all(axis=1) & reach_ok.all(axis=1)
        counts = {"double": 0, "single": 0, "pressing": 0, "press_ik": 0}
        ranked = []
        for i in dbl:
            scene.set_state(np.r_[base[i], quats[i], brace_q[i].ravel()])
            if scene.unexpected(double):
                continue
            counts["double"] += 1
            # A released left paw must clear the wall, with the right paw and both rear feet fixed.
            if i not in sgl:
                continue
            scene.set_state(np.r_[base[i], quats[i], sgl[i].ravel()])
            if scene.unexpected(single):
                continue
            counts["single"] += 1
            if not valid_press[i]:
                continue
            counts["press_ik"] += 1
            if check_pose(scene, solver, base[i], quats[i], reach_q[i], single) is None:
                continue
            solution = check_pose(scene, solver, base[i], quats[i], press_q[i], pressing, press)
            if solution is None:
                continue
            f, torque, util = solution
            jm = np.minimum(press_q[i]-ik.limits[..., 0], ik.limits[..., 1]-press_q[i]).min()
            if jm < joint_margin:
                continue
            counts["pressing"] += 1
            ratio = float(np.max(np.abs(torque)/solver.limits))
            # Reserve IK margin and favor centered, low-roll support configurations.
            score = .55*ratio + .15*util.max() - .40*min(margin[i], jm, .5)
            score += .002*abs(grid[i, 2]) + .25*abs(grid[i, 4])
            item = {
                "grid_index": int(i), "score": float(score), "height": height, "button_y": lateral,
                "base": base[i].tolist(), "nose_up_deg": grid[i, 1], "roll_deg": grid[i, 2],
                "brace_feet": brace[i].tolist(), "press_force": f.tolist(), "press_torque": torque.tolist(),
                "torque_ratio": ratio, "friction_utilization": float(util.max()),
                "joint_margin_rad": float(jm), "rear_wall_distance": float(-brace[i, 2, 0]),
            }
            ranked.append(item)
        ranked.sort(key=lambda item: item["score"])
        cell = {"height": height, "lateral_offset": offset, "button_y": lateral, **counts}
        if ranked:
            cell["best"] = ranked[0]
            if height == nominal["button_height"] and offset == 0:
                best = ranked[:100]
        cells.append(cell)
    return {"configurations": len(grid), "double_ik_count": len(indices), "cells": cells,
            "nominal_candidates": best}
