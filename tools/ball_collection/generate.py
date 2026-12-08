"""Generate a one-to-six-ball reference or a single intermediate check."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from tools.motion_generation.m1_kinematics import URDFModel
from tools.motion_generation.motion_export import pack_frames, validate_frames

from .grasp import calibrate
from .kinematics import ArmIK, LegIK
from .quality_check import audit
from .scene import DEFAULT_URDF_PATH, MAX_BALLS, Robot, freeze, read_json, write_json
from .synthesis import synthesize
from .task_planner import plan_reference

CONFIG = Path(__file__).with_name("config.yaml")
CONTINUOUS_CONFIG = CONFIG.with_name("continuous_navigation.yaml")
ROOT = CONFIG.resolve().parents[2]
STAGES = ("scene", "grasp", "locomotion", "dynamic_grasp", "single_ball", "episode")


def git_value(*args):
    release_revision = ROOT / "SOURCE_REVISION"
    if release_revision.is_file():
        return release_revision.read_text().strip() if args == ("rev-parse", "HEAD") else ""
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def export_motion(clip, dt, path):
    quat = clip["base_quat"][:, [1, 2, 3, 0]]
    rotation = Rotation.from_quat(quat).as_matrix()
    frames = pack_frames(clip["base_pos"], rotation, clip["leg_q"], clip["arm_q"], dt)
    validate_frames(frames)
    # Keep the legacy Link7 origin and foot ordering for consumers of the 79-D format.
    payload = {"LoopMode": "Clamp", "FrameDuration": dt, "EnableCycleOffsetPosition": False,
               "EnableCycleOffsetRotation": False, "MotionWeight": 1., "Frames": frames.round(7).tolist()}
    with path.open("w") as target:
        json.dump(payload, target, separators=(",", ":"), allow_nan=False)
        target.write("\n")


def save_quality(path, quality, rows):
    write_json(path / "quality_summary.json", quality)
    if not rows:
        return
    with (path / "grasp_metrics.csv").open("w", newline="") as target:
        fields = list(rows[0])
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def artifact_metadata(config, scene, *, urdf=DEFAULT_URDF_PATH):
    unchanged_scene = {name: value for name, value in scene.items() if name != "task_order"}
    return {
        "generator_version": ("continuous-se2" if config.get("navigation", {}).get("mode", "v2") != "v2"
                              else "continuous-wheel-gait"),
        "quality_check_version": "independent-contact-fk",
        "git_commit": git_value("rev-parse", "HEAD"),
        "scene_hash": sha256(json.dumps(unchanged_scene, sort_keys=True).encode()).hexdigest(),
        "config_hash": sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "dt": config["motion"]["dt"],
        "robot_model_hash": sha256(urdf.read_bytes()).hexdigest(),
        "generator_source_hash": sha256(b"".join(
            source.read_bytes() for source in sorted(CONFIG.parent.glob("*.py")))).hexdigest(),
    }


def calibration_key(config):
    return {"config": config, "urdf_sha256": sha256(DEFAULT_URDF_PATH.read_bytes()).hexdigest(),
            "algorithm_sha256": sha256(b"".join(
                CONFIG.with_name(name).read_bytes() for name in ("grasp.py", "kinematics.py", "scene.py")
            )).hexdigest()}


def analyze_dynamics(robot, leg, arm, reference, clip, scene, events, config, contact, dt, audit_options):
    from .dynamics import screen
    from .dynamics_repair import roll_candidate

    arrays, summary = screen(robot, clip, scene, dt, config)
    trials = []
    if config["mode"] == "analytical_repair" and contact and contact.get("gait") == "diagonal":
        for magnitude in (1., 2.)[:max(0, int(config.get("max_repair_passes", 2)))]:
            trial = {"max_roll_degrees": magnitude, "accepted": False}
            trials.append(trial)
            candidate = roll_candidate(reference, clip, arrays, summary, dt, magnitude)
            try:
                new_clip, _ = synthesize(robot, leg, arm, candidate, events, scene, dt, contact)
            except ValueError as error:
                trial["synthesis_error"] = str(error)
                continue
            quality, _ = audit(robot, arm, new_clip, scene, events, dt, **audit_options)
            trial["geometric_checks_passed"] = quality["geometric_checks_passed"]
            trial["collision_pairs"] = quality["collision_pairs"]
            trial["slip_rms_m_s"] = quality["independent_lateral_slip_rms_m_s"]
            new_arrays, new_summary = screen(robot, new_clip, scene, dt, config)
            trial["diagonal_axis_rms_nm"] = new_summary["diagonal_axis_rms_nm"]
            trial["passed_frames"] = new_summary["passed_frames"]
            if (quality["geometric_checks_passed"]
                    and trial["slip_rms_m_s"] <= max(.005, np.sqrt(np.mean(
                        clip["lateral_slip_residual"][clip["contact_mask"]]**2)))
                    and new_summary["diagonal_axis_rms_nm"] < .95 * summary["diagonal_axis_rms_nm"]
                    and new_summary["passed_frames"] >= summary["passed_frames"]):
                trial["accepted"] = True
                clip, arrays, summary = new_clip, new_arrays, new_summary
                summary["analytical_dynamics_repaired"] = True
                break
    summary["repair_trials"] = trials
    clip.update(arrays)
    return clip, summary


class GeometryFailure(RuntimeError):
    """The saved reference did not pass the geometry audit."""


def failure_context(clip, events, frame):
    if not 0 <= frame < len(clip["time"]):
        return {}
    ball = int(clip["active_ball_id"][frame])
    marks = {e["name"]: e for e in events if e["ball_id"] == ball}
    prepare = marks.get("prepare")
    return {"frame": frame, "ball_id": ball, "phase": str(clip["task_phase"][frame]),
            "heading": float(clip["base_rpy"][prepare["frame"], 2]) if prepare else None,
            "basket_slot": marks.get("release", {}).get("basket_slot")}


def run(stage, config, output, frozen=None, calibration=None, *, export_mode="full_debug",
        model=None, avoid=None):
    start = perf_counter()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    scene = read_json(frozen) if frozen else freeze(config["scene"])
    if not 1 <= len(scene["balls"]) <= MAX_BALLS or [b["id"] for b in scene["balls"]] != list(range(len(scene["balls"]))):
        raise ValueError(f"Expected one to {MAX_BALLS} balls with contiguous zero-based IDs")
    if export_mode not in ("dataset", "full_debug"):
        raise ValueError(f"Unknown export mode: {export_mode}")
    timing = {"scene_generation_s": perf_counter() - start}
    tick = perf_counter()
    robot = Robot(scene, model=model)
    model_report = robot.report()
    timing["model_load_s"] = perf_counter() - tick
    output.mkdir(parents=True)
    (output / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(output / "scene.json", scene)
    write_json(output / "model_check.json", model_report)
    quality = {"kinematic_reference_generated": False,
               "kinematic_quality_checked": False, "physical_grasp_validated": False}
    dynamics = {**config.get("dynamics", {})}
    dynamics.setdefault("mode", "off")
    if dynamics["mode"] not in ("off", "analytical", "analytical_repair"):
        raise ValueError(f"Unknown dynamics mode: {dynamics['mode']}")
    dynamics_status = dict(analytical_dynamics_checked=False, analytical_dynamics_screen_passed=None,
                           analytical_dynamics_repaired=False)
    dynamics_summary = {}
    dt = config["motion"]["dt"]
    frame_count = 0
    duration = 0.
    if stage != "scene":
        leg = LegIK(URDFModel())
        motion = config["motion"]
        arm = ArmIK(robot, grasp_center=motion.get("grasp_center", "legacy_tcp"),
                    grasp_center_offset_tool_m=motion.get("grasp_center_offset_tool_m"))
        tick = perf_counter()
        key = calibration_key(config)
        if calibration is None:
            template = calibrate(robot, leg, arm, scene, config["motion"])
        else:
            cached = read_json(calibration)
            if cached["calibration_key"] != key:
                raise ValueError("Grasp template was generated with a different model, configuration or implementation")
            template = cached["template"]
        arm.neutral_gap = template.get("neutral_pad_gap_m", arm.neutral_gap)
        write_json(output / "grasp_template.json", {"calibration_key": key, "template": template})
        timing["grasp_template_load_or_search_s"] = perf_counter() - tick

        tick = perf_counter()
        reference, events = plan_reference(stage, scene, config["motion"], template, arm,
                                           config.get("navigation"), avoid=avoid)
        timing["base_and_task_path_s"] = perf_counter() - tick
        contact = config.get("contact") if config.get("contact_planner", "rolling_crawl") == "rolling_crawl" else None
        try:
            clip, timings = synthesize(robot, leg, arm, reference.copy(), events, scene, dt, contact)
        except ValueError as error:
            match = re.search(r"\bframe (\d+)", str(error), re.IGNORECASE)
            if match:
                write_json(output / "failure_context.json", failure_context(reference, events, int(match[1])))
            raise
        timing.update(timings)
        picks = len(scene["balls"]) if stage == "episode" else int(stage != "locomotion")
        places = picks if stage in ("single_ball", "episode") else 0
        audit_options = dict(expected_picks=picks, expected_places=places,
                             dynamic=stage in ("dynamic_grasp", "single_ball", "episode"))
        if dynamics["mode"] != "off":
            tick = perf_counter()
            clip, dynamics_summary = analyze_dynamics(
                robot, leg, arm, reference, clip, scene, events, dynamics, contact, dt, audit_options)
            dynamics_status = {name: dynamics_summary[name] for name in dynamics_status}
            write_json(output / "dynamics_summary.json", dynamics_summary)
            timing["analytical_dynamics_s"] = perf_counter() - tick
        frame_count = len(clip["time"])
        duration = float(clip["time"][-1])

        tick = perf_counter()
        write_json(output / "scene.json", scene)
        write_json(output / "task_events.json", events)
        write_json(output / "events.json", events)
        np.savez_compressed(output / "episode.npz", **clip)
        if stage in ("dynamic_grasp", "single_ball", "episode"):
            export_motion(clip, dt, output / "motion.txt")
        timing["export_s"] = perf_counter() - tick

        tick = perf_counter()
        with np.load(output / "episode.npz", allow_pickle=False) as saved:
            quality, rows = audit(robot, arm, dict(saved), scene, events, dt,
                                  **audit_options)
        quality["kinematic_reference_generated"] = True
        quality.update(dynamics_status, physics_replay_performed=False, physics_tracking_passed=None,
                       physical_place_validated=False)
        timing["saved_reference_audit_s"] = perf_counter() - tick
        timing["collision_audit_s"] = quality["collision_audit_s"]
        save_quality(output, quality, rows)
        if quality["first_collision_frames"]:
            first = min(hit["frame"] for hit in quality["first_collision_frames"].values())
            write_json(output / "failure_context.json", failure_context(clip, events, first))
        from .analysis import write_analysis, write_contact_data

        tick = perf_counter()
        write_analysis(clip, events, output, debug=export_mode == "full_debug")
        if export_mode == "full_debug":
            write_contact_data(clip, output)
        timing["analysis_export_s"] = perf_counter() - tick

    timing["total_s"] = perf_counter() - start
    write_json(output / "generation_timing.json", timing)
    write_json(output / "manifest.json", {
        **artifact_metadata(config, scene),
        "kinematic_validation_status": quality.get("kinematic_validation_status", "pending"),
        "stage": stage,
        "export_mode": export_mode,
        "git_branch": git_value("branch", "--show-current"),
        "generator_worktree_dirty": bool(git_value("status", "--porcelain", "--", "tools/ball_collection")),
        "generation_date_utc": datetime.now(timezone.utc).isoformat(),
        "model_source": model_report["urdf"],
        "go2w_reference": "8dbe2cdfdeb7246cd5782a397202deec42f580ef",
        "configuration": "config_snapshot.yaml",
        "random_seed": scene["seed"],
        "frame_duration_s": dt, "frame_count": frame_count, "episode_duration_s": duration,
        "total_runtime_s": timing["total_s"],
        "kinematic_reference_generated": quality["kinematic_reference_generated"],
        "kinematic_quality_checked": quality["kinematic_quality_checked"],
        "geometric_checks_passed": quality.get("geometric_checks_passed"),
        "navigation_mode": config.get("navigation", {}).get("mode", "v2"),
        "dynamics_mode": dynamics["mode"],
        "dynamics_validation_level": dynamics_summary.get("validation_level"),
        "dynamics_repair_passes": len(dynamics_summary.get("repair_trials", [])),
        **dynamics_status,
        "physics_replay_performed": False, "physics_tracking_passed": None,
        "physical_grasp_validated": False, "physical_place_validated": False,
    })
    print(f"{output} | {frame_count} frames | {duration:.2f} s | runtime {timing['total_s']:.2f} s")
    if stage != "scene" and not quality["geometric_checks_passed"]:
        raise GeometryFailure(f"Kinematic geometry audit failed. See {output / 'quality_summary.json'}")
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="Reuse previously frozen scene.json")
    parser.add_argument("--grasp-template", type=Path, help="Reuse a compatible grasp_template.json")
    parser.add_argument("--grasp-speed", type=float)
    parser.add_argument("--navigation", choices=("v2", "continuous_path", "combined_motion"))
    parser.add_argument("--place-speed", type=float)
    parser.add_argument("--grasp-tilt", type=float)
    parser.add_argument("--max-lateral-speed", type=float)
    parser.add_argument("--dynamics", choices=("off", "analytical", "analytical_repair"))
    parser.add_argument("--export-mode", default="full_debug", choices=("dataset", "full_debug"))
    parser.add_argument("--gait", choices=("crawl", "diagonal"), help="Pairing used during wheel repositioning")
    parser.add_argument("--legacy", action="store_true", help="Use the V1 timeline and fixed wheel centers")
    args = parser.parse_args()
    config = yaml.safe_load((args.config or (CONFIG if args.legacy else CONTINUOUS_CONFIG)).read_text())
    if args.gait:
        config.setdefault("contact", {})["gait"] = args.gait
    if args.legacy:
        config["motion"]["timeline"] = "legacy"
        config["contact_planner"] = "legacy_scrub"
        config.setdefault("navigation", {})["mode"] = "v2"
    if args.grasp_speed is not None:
        config["motion"]["grasp_speed"] = args.grasp_speed
    if args.navigation:
        config.setdefault("navigation", {})["mode"] = args.navigation
    if args.place_speed is not None:
        config.setdefault("navigation", {})["place_speed"] = args.place_speed
    if args.max_lateral_speed is not None:
        config.setdefault("navigation", {})["max_lateral_speed"] = args.max_lateral_speed
    if args.grasp_tilt is not None:
        config["motion"]["grasp_tilt"] = args.grasp_tilt
    if args.dynamics:
        config.setdefault("dynamics", {})["mode"] = args.dynamics
    run(args.stage, config, args.output_dir, args.scene, args.grasp_template, export_mode=args.export_mode)


if __name__ == "__main__":
    main()
