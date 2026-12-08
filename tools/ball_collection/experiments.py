"""Bounded locomotion A/B matrix and motion diagnostics for ball collection."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .analysis import write_analysis, write_contact_data
from .dynamics import screen
from .generate import CONFIG, artifact_metadata, export_motion
from .kinematics import ArmIK, LegIK, URDFModel
from .quality_check import audit
from .scene import HOME_ARM, Robot, freeze, write_json
from .synthesis import synthesize
from .trajectories import derivative, integrate, smootherstep


COMBINED_CASES = {
    "A1": (.35, 0., 0.), "A2": (0., .10, 0.), "A3": (0., 0., .40),
    "A4": (.30, .08, 0.), "A5": (.30, 0., .25), "A6": (.25, .08, .20),
    "A7": (-.25, -.08, -.20), "A8": (.25, .08, .20), "A9": (.20, 0., 0.),
    "A10": (.55, 0., 0.), "A11": (.20, .05, .15), "A12": (0., .15, 0.),
}


def combined_reference(name, config, arm):
    dt = config["dt"]
    time = np.arange(round(5.4 / dt) + 1) * dt
    envelope = smootherstep(np.minimum(time, time[-1] - time) / 1.20)
    twist = envelope[:, None] * np.asarray(COMBINED_CASES[name])
    if name == "A8":
        twist[:, 1:] *= 1. - smootherstep((time[:, None] - 2.) / 1.2)
    vx, vy, wz = twist.T
    yaw = integrate(wz, dt)
    cos, sin = np.cos(yaw), np.sin(yaw)
    xy = integrate(np.c_[cos * vx - sin * vy, sin * vx + cos * vy], dt)
    posture = smootherstep(np.minimum((time - .6) / 1.65, (4.8 - time) / 1.65)) if name == "A9" else 0.
    pitch = np.zeros(len(time)) + config["pick_pitch"] * posture
    height = np.full(len(time), .43) + (config["pick_height"] - .43) * posture
    return reference_from_base(dt, np.c_[xy, height], pitch, yaw, arm)


def reference_from_base(dt, pos, pitch, yaw, arm):
    count = len(pos)
    angles = np.c_[np.zeros(count), pitch, yaw]
    rotation = Rotation.from_euler("xyz", angles).as_matrix()
    tcp, axes = arm.evaluate(HOME_ARM)
    return {
        "time": dt * np.arange(count), "base_pos": pos, "base_rpy": angles, "base_rotation": rotation,
        "base_lin_vel": derivative(pos, dt), "ee_position": pos + rotation @ tcp, "ee_rotation": rotation @ axes,
        "gripper_q": np.full((count, 2), .05), "active_ball_id": np.full(count, -1),
        "task_phase": np.full(count, "LOCOMOTION"),
    }


def locomotion_reference(name, config, arm):
    dt = config["dt"]
    speed, turn = config["travel_speed"], config["turn_rate"]
    table = {
        "A1": (1., 0., 0.), "A2": (-1., 0., 0.),
        "A3": (0., 0., np.pi / 2), "A4": (0., 0., -np.pi / 2),
        "A5": (0., 0., np.pi), "A6": (0., 0., -np.pi),
        "A7": (0., .30, 0.), "A8": (0., -.30, 0.),
        "A9": (1.2, 0., np.pi / 2), "A10": (1.2, 0., -np.pi / 2),
        "A11": (1., 0., 0.), "A12": (0., 0., np.pi / 2),
    }
    x, y, angle = table[name]
    duration = 1.875 * max(abs(x) / speed, abs(y) / .085, abs(angle) / turn)
    u = np.linspace(0, 1, int(np.ceil(duration / dt)) + 1)
    progress = smootherstep(u)
    yaw = angle * progress
    pitch = np.zeros(len(u))
    height = np.full(len(u), .43)
    xy = progress[:, None] * np.array([x, y])
    if name in ("A9", "A10"):
        xy = x * np.c_[np.sin(abs(yaw)), np.sign(angle) * (1 - np.cos(yaw))]
    if name == "A11":
        posture = smootherstep(2 * np.minimum(u, 1 - u))
        height += (config["pick_height"] - .43) * posture
        pitch += config["pick_pitch"] * posture
    if name == "A12":
        straight = smootherstep(np.linspace(0, 1, 121)[1:])
        xy = np.concatenate([xy, straight[:, None] * [0., .55]])
        yaw = np.r_[yaw, np.full(len(straight), angle)]
        pitch = np.r_[pitch, np.zeros(len(straight))]
        height = np.r_[height, np.full(len(straight), .43)]
    pos = np.c_[xy, height]
    return reference_from_base(dt, pos, pitch, yaw, arm)


def locomotion(config, out, cases, *, combined=False):
    out.mkdir(parents=True, exist_ok=False)
    scene = freeze(config["scene"])
    # Locomotion trials have no interaction with the separate frozen task.
    scene["balls"] = []
    scene["basket_pose"][:2] = [100., 100.]
    scene["obstacles_enabled"] = False
    robot = Robot(scene)
    arm = ArmIK(robot)
    leg = LegIK(URDFModel())
    dt = config["motion"]["dt"]
    rows = []
    for name in cases:
        rolling = (f"rolling_{config['contact'].get('gait', 'crawl')}", config["contact"])
        for mode, contact in (rolling,) if combined else (("legacy_scrub", None), rolling):
            directory = out / name / mode
            directory.mkdir(parents=True)
            write_json(directory / "scene.json", scene)
            try:
                planner = combined_reference if combined else locomotion_reference
                reference = planner(name, config["motion"], arm)
                clip, timing = synthesize(robot, leg, arm, reference, [], scene, dt, contact)
                if combined:
                    diagnostics, dynamics = screen(robot, clip, scene, dt, config.get("dynamics", {}))
                    clip.update(diagnostics)
                    write_json(directory / "dynamics_summary.json", dynamics)
                np.savez_compressed(directory / "episode.npz", **clip)
                export_motion(clip, dt, directory / "motion.txt")
                with np.load(directory / "episode.npz", allow_pickle=False) as saved:
                    quality, _ = audit(robot, arm, dict(saved), scene, [], dt)
                stats = write_analysis(clip, [], directory)
                write_contact_data(clip, directory)
                row = {"case": name, "planner": mode, "quality": quality, "slip": stats["slip"],
                       "swing_count_per_leg": stats["swing_count_per_leg"], "timing": timing}
                if combined:
                    row.update(command=COMBINED_CASES[name],
                               peak_acceleration_m_s2=stats["accelerations"]["base_lin_vel"],
                               peak_jerk_m_s3=stats["base_linear_jerk_peak_m_s3"],
                               diagonal_axis_rms_nm=dynamics["diagonal_axis_rms_nm"],
                               peak_arm_reaction_force_n=dynamics["peak_arm_reaction_force_n"])
                write_json(directory / "contact_metrics.json", row)
                write_json(directory / "manifest.json", {
                    **artifact_metadata(config, scene), "stage": "locomotion", "case": name,
                    "contact_planner": mode, "physical_grasp_validated": False,
                    "kinematic_validation_status": quality["kinematic_validation_status"],
                })
                write_json(directory / "task_events.json", [])
                (directory / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            except ValueError as exc:
                row = {"case": name, "planner": mode, "error": str(exc)}
                write_json(directory / "contact_metrics.json", row)
            print(name, mode, row.get("error") or (
                row["quality"]["geometric_checks_passed"], row["quality"]["independent_support_min_m"],
                row["quality"]["independent_rolling_residual_m_s"], row["slip"]["rms_m_s"]), flush=True)
            rows.append(row)
    write_json(out / "comparison.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=[f"A{i}" for i in range(1, 13)])
    parser.add_argument("--combined", action="store_true", help="Use V3 body-twist trials")
    args = parser.parse_args()
    locomotion(yaml.safe_load(args.config.read_text()), args.output_dir,
               args.case or [f"A{i}" for i in range(1, 13)], combined=args.combined)


if __name__ == "__main__":
    main()
