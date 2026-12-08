"""Generate, resume and independently audit a stratified ball collection dataset."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import yaml

from .generate import GeometryFailure, CONTINUOUS_CONFIG, artifact_metadata, run
from .quality_check import audit_episode, event_groups
from .scene import MAX_BALLS, build_model, freeze, read_json


def atomic_text(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def jsonlines(path, rows):
    atomic_text(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def task_slots(seed, count, low, high, balanced, max_scenes):
    rng = np.random.default_rng(seed)
    strata = np.arange(low, high + 1)
    if balanced:
        if count % len(strata):
            raise ValueError("Balanced episode count must be divisible by the number of ball counts")
        counts = np.repeat(strata, count // len(strata))
        rng.shuffle(counts)
    else:
        counts = rng.choice(strata, size=count)
    # Floyd sampling in NumPy avoids constructing the full 31-bit domain.
    scene_seeds = rng.choice(2**31, size=(count, max_scenes), replace=False)
    return [{"episode_id": f"ep_{i:03d}", "ball_count": int(balls), "scene_seeds": seeds.tolist()}
            for i, (balls, seeds) in enumerate(zip(counts, scene_seeds))]


def first_per_count(slots):
    by_count = {}
    for slot in slots:
        by_count.setdefault(slot["ball_count"], slot)
    return [by_count[count] for count in sorted(by_count)]


def all_attempts(root):
    paths = list((root / "episodes").glob("*/attempt.json")) + list((root / "rejected").glob("*/attempt.json"))
    return sorted((read_json(p) for p in paths), key=lambda r: (r["episode_id"], r["attempt"], r["started_utc"]))


def recover_interrupted(root):
    for path in (root / ".staging").iterdir():
        qualified = path / "qualified"
        record = qualified / "attempt.json"
        if record.is_file():
            row = read_json(record)
            target = root / "episodes" / row["episode_id"]
            if not target.exists():
                qualified.rename(target)
                shutil.rmtree(path)
                continue
        path = path.resolve()
        journal = path / "attempt.json"
        if journal.is_file():
            row = read_json(journal)
            if row["status"] != "rejected":
                row["status"] = "interrupted"
            atomic_json(journal, row)
        target = root / "rejected" / f"{path.name}_resumed"
        number = 1
        while target.exists():
            number += 1
            target = root / "rejected" / f"{path.name}_resumed_{number}"
        path.rename(target)


def model_key(scene):
    # Positions of mocap balls are initialized by Robot in new MjData.
    fixed_keys = ("ball_mass", "floor_height", "basket_pose", "basket_inner_size",
                  "basket_height", "basket_thickness")
    return tuple(json.dumps(scene[key]) for key in fixed_keys) + tuple(
        (ball["id"], ball["radius"]) for ball in scene["balls"])


def scene_fingerprint(scene):
    """Hash actual scene content independently of seed and task order."""
    geometry = {key: value for key, value in scene.items() if key not in ("seed", "task_order", "balls")}
    geometry["balls"] = sorted((tuple(ball["position"]), ball["radius"]) for ball in scene["balls"])
    return sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()


def retry_constraint(context, avoid):
    ball = context.get("ball_id", -1)
    if ball < 0:
        return False
    key, value = "heading", context.get("heading")
    if context.get("phase") in ("PLACE", "RELEASE", "TRANSITION") and context.get("basket_slot") is not None:
        key, value = "slot", context["basket_slot"]
    if value is None:
        return False
    constraints = avoid.setdefault(key, {}).setdefault(ball, [])
    if value in constraints:
        return False
    constraints.append(value)
    return True


def failure_details(path, error):
    q = read_json(path / "quality_summary.json") if (path / "quality_summary.json").is_file() else {}
    context = read_json(path / "failure_context.json") if (path / "failure_context.json").is_file() else {}
    details = {"error": str(error).split(" See ")[0], "error_type": type(error).__name__, "context": context}
    for key in ("collision_pairs", "first_collision_frames", "task_event_errors", "min_joint_margin_rad",
                "max_joint_speed_limit_ratio", "diagonal_com_distance_max_m", "independent_lateral_slip_peak_m_s"):
        if key in q:
            details[key] = q[key]
    return details


def produce_scene(root, slot, attempt, config, settings, models, used_geometry):
    episode = slot["episode_id"]
    seed = slot["scene_seeds"][attempt]
    stage = root / ".staging" / f"{episode}_{attempt:02d}"
    stage.mkdir()
    config = {**config, "scene": {**config["scene"], "seed": seed, "ball_count": slot["ball_count"]}}
    row = {"episode_id": episode, "ball_count": slot["ball_count"], "attempt": attempt + 1,
           "seed": seed, "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "passes": []}
    journal = stage / "attempt.json"
    atomic_json(journal, row)
    started = perf_counter()
    try:
        scene = freeze(config["scene"])
        fingerprint = scene_fingerprint(scene)
        row["scene_fingerprint"] = fingerprint
        if fingerprint in used_geometry:
            raise ValueError("Duplicate scene geometry")
    except ValueError as exc:
        row["passes"].append(failure_details(stage, exc))
    else:
        key = model_key(scene)
        if key not in models:
            models[key] = build_model(scene)
        avoid = {}
        for index in range(settings["max_replans"] + 1):
            candidate = stage / f"pass_{index}"
            tick = perf_counter()
            try:
                run("episode", config, candidate, model=models[key], avoid=avoid,
                    export_mode=settings["export_mode"])
            except (GeometryFailure, ValueError) as exc:
                detail = failure_details(candidate, exc)
                detail["wall_s"] = perf_counter() - tick
                row["passes"].append(detail)
                atomic_json(journal, row)
                if not retry_constraint(detail["context"], avoid):
                    break
            else:
                row["passes"].append({"status": "passed", "wall_s": perf_counter() - tick})
                row.update(status="qualified", wall_s=perf_counter() - started)
                atomic_json(candidate / "attempt.json", row)
                candidate.rename(stage / "qualified")
                (stage / "qualified").rename(root / "episodes" / episode)
                used_geometry.add(fingerprint)
                # Keep failed local passes and their ledger when a replan succeeds.
                if index:
                    (stage / "attempt.json").unlink()
                    stage.rename(root / "rejected" / f"{stage.name}_replanned")
                else:
                    shutil.rmtree(stage)
                return row
    row.update(status="rejected", wall_s=perf_counter() - started)
    atomic_json(journal, row)
    stage.rename(root / "rejected" / stage.name)
    return row


def episode_record(root, directory):
    manifest = read_json(directory / "manifest.json")
    attempt = read_json(directory / "attempt.json")
    q = read_json(directory / "quality_summary.json")
    a = read_json(directory / "analysis.json")
    timing = read_json(directory / "generation_timing.json")
    events = read_json(directory / "task_events.json")
    independent = directory / "independent_audit.json"
    audit_timing = directory / "independent_audit_timing.json"
    checked = read_json(independent)["quality"] if independent.is_file() else {}
    dynamics = directory / "dynamics_summary.json"
    d = read_json(dynamics) if dynamics.is_file() else {}
    count = attempt["ball_count"]
    path = directory.relative_to(root)
    event_fields = {"prepare": "prepare_start_frame", "safe_lift": "safe_lift_frame"}
    names = ("prepare", "grasp_start", "grasp_end", "safe_lift", "carry_ready", "place_start", "release", "settled")
    motions = [{**{event_fields.get(name, f"{name}_frame"): marks.get(name) for name in names}, "ball_id": ball}
               for ball, marks in event_groups(events).items()]
    torque = d.get("estimated_joint_loads", {}).get("peak_abs_by_joint_nm_or_n")
    return {
        "episode_id": directory.name, "scene_seed": attempt["seed"], "ball_count": count,
        "scene_attempt": attempt["attempt"], "replans": len(attempt["passes"]) - 1,
        "scene_fingerprint": attempt["scene_fingerprint"],
        **{f"{alias}_path": str(path / name) for alias, name in
           (("motion", "motion.txt"), ("npz", "episode.npz"), ("scene", "scene.json"),
            ("task_events", "task_events.json"), ("quality", "quality_summary.json"))},
        "generator_commit": manifest["git_commit"], "quality_status": q["kinematic_validation_status"],
        "kinematic_qualified": q["geometric_checks_passed"],
        "independent_audit_path": str(path / independent.name) if checked else None,
        "independent_audit_passed": checked.get("geometric_checks_passed"),
        **{key: manifest.get(key) for key in ("generator_source_hash", "scene_hash", "config_hash",
                                             "analytical_dynamics_checked", "analytical_dynamics_screen_passed",
                                             "physics_tracking_passed", "physical_grasp_validated",
                                             "physical_place_validated")},
        "frame_count": manifest["frame_count"], "dt": manifest["frame_duration_s"],
        "duration_s": a["duration_s"], "time_per_ball_s": a["duration_s"] / count,
        "travel_distance_m": a["travel_distance_m"],
        **{key: q[key] for key in ("completed_reference_picks", "completed_reference_places",
                                  "dynamic_grasp_reference_count", "moving_release_reference_count",
                                  "collision_pairs", "min_joint_margin_rad", "max_joint_speed_limit_ratio",
                                  "finger_ground_clearance_m", "piper_position_error_m",
                                  "independent_lateral_slip_rms_m_s", "independent_lateral_slip_peak_m_s",
                                  "diagonal_com_distance_max_m")},
        "grasp_forward_speed_min_m_s": min(g["mean_grasp_speed_m_s"] for g in a["grasp"]),
        **{key: a[key] for key in ("static_s", "navigation_or_idle_stop_time_s", "navigation_or_idle_stops",
                                  "in_place_turn_s", "moving_turn_s", "combined_motion_s",
                                  "continuous_translation_ratio", "base_linear_jerk_peak_m_s3", "diagonal_support_s")},
        "static_fraction": a["static_s"] / a["duration_s"],
        "base_acceleration_peak_m_s2": a["accelerations"]["base_lin_vel"],
        **{key: d.get(key) for key in ("force_residual_peak_n", "moment_residual_peak_nm", "diagonal_axis_peak_nm",
                                      "diagonal_axis_rms_nm", "friction_utilization_peak", "peak_arm_reaction_force_n",
                                      "peak_arm_reaction_moment_nm", "sample_count", "evaluated_balance_frames",
                                      "validation_level", "passed_frames")},
        "peak_estimated_joint_torque_nm": max(torque[:22]) if torque is not None else None,
        "generation_time_s": timing["total_s"] - timing["export_s"] - timing["saved_reference_audit_s"],
        "audit_time_s": timing["saved_reference_audit_s"],
        "export_time_s": timing["export_s"],
        "independent_audit_time_s": read_json(audit_timing)["wall_s"] if audit_timing.is_file() else None,
        "total_wall_time_s": attempt["passes"][-1]["wall_s"],
        "frames_generated_per_second": manifest["frame_count"] / attempt["passes"][-1]["wall_s"],
        "storage_bytes": sum(item.stat().st_size for item in directory.iterdir() if item.is_file()),
        "operations": motions,
    }


def summarize(rows):
    result = {}
    if rows:
        for name, value in rows[0].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                vals = [row[name] for row in rows if row.get(name) is not None]
                result[name] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)),
                                    p95=float(np.percentile(vals, 95)), min=min(vals), max=max(vals))
    return result


def publish(root, settings, slots):
    attempts = all_attempts(root)
    rows = [episode_record(root, p) for p in sorted((root / "episodes").iterdir())]
    jsonlines(root / "generation_attempts.jsonl", attempts)
    jsonlines(root / "dataset_index.jsonl", rows)
    if rows:
        with (root / "quality_table.csv.tmp").open("w", newline="") as file:
            fields = [key for key in rows[0] if key != "operations"]
            csv_writer = csv.DictWriter(file, fields, extrasaction="ignore")
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        (root / "quality_table.csv.tmp").replace(root / "quality_table.csv")
    counts = sorted({slot["ball_count"] for slot in slots})
    completed = [a for a in attempts if a["status"] != "interrupted"]

    def outcome(selected):
        first = [a for a in selected if a["attempt"] == 1]
        success = sum(a["status"] == "qualified" for a in selected)
        return dict(attempted_scenes=len(selected), qualified_episodes=success,
                    rejected_scenes=len(selected) - success,
                    replanned_scenes=sum(len(a["passes"]) > 1 for a in selected),
                    first_attempt_success_rate=(sum(a["status"] == "qualified" for a in first) / len(first)) if first else None,
                    first_pass_success_rate=(sum(a["status"] == "qualified" and len(a["passes"]) == 1 for a in first)
                                             / len(first)) if first else None,
                    final_scene_success_rate=success / len(selected) if selected else None)

    statistics = {
        **outcome(completed), "requested_episodes": len(slots),
        "independently_audited_episodes": sum(row["independent_audit_passed"] is not None for row in rows),
        "independent_audit_passed_episodes": sum(row["independent_audit_passed"] is True for row in rows),
        "ball_count_total": sum(row["ball_count"] for row in rows),
        "total_runtime_all_attempts_s": sum(row.get("wall_s", 0.) for row in completed),
        "storage_bytes": sum(row["storage_bytes"] for row in rows),
        "metrics": summarize(rows),
        "by_ball_count": {str(count): {
            **outcome([a for a in completed if a["ball_count"] == count]),
            "metrics": summarize([row for row in rows if row["ball_count"] == count]),
        } for count in counts},
    }
    statistics.update({key: sum(row[key] for row in rows) for key in (
        "completed_reference_picks", "completed_reference_places", "dynamic_grasp_reference_count",
        "moving_release_reference_count", "frame_count")})
    atomic_json(root / "dataset_statistics.json", statistics)
    atomic_json(root / "dataset_manifest.json", {
        "schema_version": 1, **settings, "requested_episodes": len(slots),
        "qualified_episodes": len(rows), "all_independent_audits_passed":
            bool(len(rows) == len(slots) and statistics["independent_audit_passed_episodes"] == len(rows)),
        "task_plan": "task_plan.json", "index": "dataset_index.jsonl", "attempts": "generation_attempts.jsonl",
        "statistics": "dataset_statistics.json",
    })
    return statistics


def run_batch(args):
    root = args.output_dir
    config = yaml.safe_load(args.config.read_text())
    slots = task_slots(args.dataset_seed, args.num_episodes, args.min_balls, args.max_balls,
                       args.balanced_counts, args.max_scene_attempts)
    source = artifact_metadata(config, {})
    settings = {name: source[name] for name in ("git_commit", "generator_source_hash", "config_hash", "robot_model_hash")}
    settings.update(dataset_seed=args.dataset_seed, export_mode=args.export_mode, max_replans=args.max_replans,
                    max_scene_attempts=args.max_scene_attempts, workers=1,
                    dynamics_mode=config.get("dynamics", {}).get("mode", "off"),
                    navigation_mode=config.get("navigation", {}).get("mode", "v2"),
                    contact_gait=config.get("contact", {}).get("gait"))
    root.mkdir(parents=True, exist_ok=args.resume or args.audit_only)
    with (root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = root / "task_plan.json"
        if not plan.exists():
            if args.audit_only:
                raise ValueError("Dataset task plan is missing")
            atomic_text(root / "dataset_config.yaml", yaml.safe_dump(config, sort_keys=False))
            atomic_json(plan, {"settings": settings, "slots": slots})
        else:
            previous = read_json(plan)
            # A documentation commit can advance HEAD without changing the generator.
            comparable = {key: value for key, value in settings.items() if key != "git_commit"}
            if comparable != {key: value for key, value in previous["settings"].items() if key != "git_commit"} or slots != previous["slots"]:
                raise ValueError("Resume configuration, source, or seed plan differs from the existing dataset")
            settings = previous["settings"]
        for name in ("episodes", "rejected", ".staging"):
            (root / name).mkdir(exist_ok=True)
        recover_interrupted(root)
        if args.audit_only:
            for episode in sorted((root / "episodes").iterdir()):
                if (episode / "independent_audit.json").exists():
                    continue
                tick = perf_counter()
                result = audit_episode(episode)
                atomic_json(episode / "independent_audit.json", result)
                atomic_json(episode / "independent_audit_timing.json", {"wall_s": perf_counter() - tick})
                print(f"Audit {episode.name}: {result['quality']['geometric_checks_passed']}", flush=True)
        else:
            history = all_attempts(root)
            models = {}
            used = {a["scene_fingerprint"] for a in history if a["status"] == "qualified"}
            selected = first_per_count(slots) if args.smoke else slots
            for slot in selected:
                if (root / "episodes" / slot["episode_id"]).exists():
                    continue
                failed = {r["attempt"] for r in history
                          if r["episode_id"] == slot["episode_id"] and r["status"] == "rejected"}
                for attempt in range(len(slot["scene_seeds"])):
                    if attempt + 1 in failed:
                        continue
                    row = produce_scene(root, slot, attempt, config, settings, models, used)
                    print(f"{slot['episode_id']} {slot['ball_count']} balls seed {row['seed']}: "
                          f"{row['status']} in {row['wall_s']:.2f}s, {len(row['passes'])} passes", flush=True)
                    publish(root, settings, slots)
                    if row["status"] == "qualified":
                        break
        stats = publish(root, settings, slots)
        print({k: stats[k] for k in ("qualified_episodes", "requested_episodes", "independent_audit_passed_episodes")})
        if args.audit_only:
            return stats["independent_audit_passed_episodes"] == len(slots)
        return all((root / "episodes" / slot["episode_id"]).exists() for slot in selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONTINUOUS_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=30)
    parser.add_argument("--min-balls", type=int, default=1)
    parser.add_argument("--max-balls", type=int, default=6)
    parser.add_argument("--balanced-counts", action="store_true")
    parser.add_argument("--dataset-seed", type=int, default=20261126)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)
    parser.add_argument("--export-mode", choices=("dataset", "full_debug"), default="dataset")
    parser.add_argument("--max-scene-attempts", type=int, default=5)
    parser.add_argument("--max-replans", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.min_balls <= args.max_balls <= MAX_BALLS:
        parser.error(f"Ball limits must lie in [1, {MAX_BALLS}]")
    if min(args.num_episodes, args.max_scene_attempts) < 1:
        parser.error("Episode count and scene attempt budget must be positive")
    if not run_batch(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
