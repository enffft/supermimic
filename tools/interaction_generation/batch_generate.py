"""Produce the audited Go2w Piper bottle Motion Bank one CPU episode at a time."""

import argparse
from collections import Counter
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import sys

from . import BOTTLE_TASKS
from .generate import BOTTLE_EXPERIMENT, available_memory_kib, run_worker, write_batch_json


def strata():
    floor_floor, floor_table, table_floor, table_table = BOTTLE_TASKS
    yield floor_floor, "upright", "floor", 20
    yield floor_floor, "lying", "floor", 10
    for level, upright, lying in (("low", 7, 3), ("middle", 6, 4), ("high", 7, 3)):
        yield floor_table, "upright", level, upright
        yield floor_table, "lying", level, lying
        yield table_floor, "upright", level, 10
    for transfer in ("low_to_high", "high_to_low", "approximately_equal"):
        yield table_table, "upright", transfer, 10


def read(path):
    return json.loads(path.read_text())


def layout_hash(scene):
    layout = [scene["robot_initial_pose"], scene["movable_objects"][0]["pose"],
              scene["task_goals"][0]["pose"], scene["static_entities"]]
    return sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def summarize(root, records):
    order = {task: index for index, task in enumerate(BOTTLE_TASKS)}
    accepted = sorted((row for row in records if row["quality_status"] == "PASS"),
                      key=lambda row: (order[row["task"]], row["episode_id"]))
    data = {}
    for task, orientation, tier, quota in strata():
        selected = [row for row in records if (row["task"], row["source_orientation"], row["height_transfer_type"])
                    == (task, orientation, tier)]
        good = [row for row in selected if row["quality_status"] == "PASS"]
        data[f"{task}/{orientation}/{tier}"] = dict(
            quota=quota, attempted=len(selected), accepted=len(good), rejected=len(selected) - len(good),
            acceptance_rate=len(good) / len(selected) if selected else 0.,
            failure_reasons=dict(Counter(row["reason"] for row in selected if row["quality_status"] != "PASS")))
    grouped = {}
    for task in BOTTLE_TASKS:
        rows = [row for row in records if row["task"] == task]
        good = [row for row in accepted if row["task"] == task]
        grouped[task] = dict(attempted=len(rows), accepted=len(good), rejected=len(rows) - len(good),
                             acceptance_rate=len(good) / len(rows) if rows else 0.,
                             failure_reasons=dict(Counter(row["reason"] for row in rows if row["quality_status"] != "PASS")))
        if good:
            worst = min(good, key=lambda row: row["min_clearance_m"])
            smallest_margin = min(good, key=lambda row: row["min_joint_margin_rad"])
            fastest_j2 = max(good, key=lambda row: row["j2_peak_rad_s"])
            typical = sorted(good, key=lambda row: row["duration_s"])[len(good) // 2]
            grouped[task].update(mean_duration_s=sum(row["duration_s"] for row in good) / len(good),
                                 min_clearance_m=worst["min_clearance_m"], min_clearance_episode=worst["episode_id"],
                                 min_joint_margin_episode=smallest_margin["episode_id"],
                                 typical_episode=typical["episode_id"], peak_j2_episode=fastest_j2["episode_id"],
                                 j2_peak_rad_s=fastest_j2["j2_peak_rad_s"],
                                 j2_peak_rad_s2=max(row["j2_peak_rad_s2"] for row in good))
    index = root / "index.jsonl"
    pending = index.with_suffix(".tmp")
    pending.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in accepted))
    pending.replace(index)
    write_batch_json(root / "summary.json", dict(accepted=len(accepted), attempted=len(records),
                     rejected=len(records) - len(accepted), tasks=grouped, strata=data, physics_validated=False))


def classify(result, episode, hashes):
    if (episode / "quality.json").exists():
        quality = read(episode / "quality.json")
        bottle = quality["bottle_transfer"]
        scene = read(episode / "scene.json")
        footprint = layout_hash(scene)
        if quality["collision_pairs"]:
            pair = next(iter(quality["collision_pairs"]))
            return "collision " + pair
        if quality["task_errors"]:
            return ", ".join(quality["task_errors"])
        if not quality["geometric_checks_passed"]:
            return "whole-body support, joint or geometry audit"
        if footprint in hashes:
            return "duplicate scene"
        if any(bottle[name]["internal_stop_s"] > 0 for name in ("approach", "placement")):
            return "internal approach stop"
        if (bottle["actual_base"]["transport_stops"] or bottle["nominal_base"]["reverse_m"] > .002
                or bottle["nominal_base"]["lateral_m"] > .002):
            return "unstructured loaded transport"
        if result["status"] == "PASS" and (episode / "manifest.json").exists():
            return ""
    reason = result.get("reason", result.get("status", "worker failed"))
    if "TCP IK residual" in reason:
        return "arm IK workspace"
    if "wheel" in reason.lower() and "workspace" in reason.lower():
        return "leg IK workspace"
    return reason


def record_attempt(root, task, orientation, tier, attempt, seed, stage, result, hashes):
    episode = stage / "episode"
    reason = classify(result, episode, hashes)
    episode_id = f"{orientation}-{tier}-{attempt:03d}"
    target = root / task / episode_id if not reason else root / "rejected" / task / episode_id
    row = dict(task=task, source_orientation=orientation, height_transfer_type=tier, attempt=attempt, seed=seed,
               episode_id=episode_id, directory=str(target.relative_to(root)), quality_status="REJECTED" if reason else "PASS",
               reason=reason)
    if not reason:
        scene, quality = read(episode / "scene.json"), read(episode / "quality.json")
        source, goal = scene["movable_objects"][0], scene["task_goals"][0]
        row.update(layout_hash=layout_hash(scene), robot_initial_pose=scene["robot_initial_pose"],
                   object_initial_pose=source["pose"], object_target_pose=goal["pose"],
                   source_support_height_m=source["support_height"], target_support_height_m=goal["support_height"],
                   duration_s=quality["episode_duration_s"], min_joint_margin_rad=quality["min_joint_margin_rad"],
                   min_clearance_m=quality["bottle_transfer"]["min_clearance_m"],
                   j2_peak_rad_s=quality["joint_peak_speed_rad_s"]["joint2"],
                   j2_peak_rad_s2=quality["joint_peak_acceleration_rad_s2"]["joint2"])
    target.parent.mkdir(parents=True, exist_ok=True)
    if not reason:
        (stage / "episode.log").replace(episode / "worker.log")
        write_batch_json(episode / "attempt.json", row)
        episode.rename(target)
        stage.rmdir()
        hashes.add(row["layout_hash"])
    else:
        write_batch_json(stage / "worker_result.json", result)
        write_batch_json(stage / "attempt.json", row)
        stage.rename(target)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("go2w_piper",), default="go2w_piper")
    parser.add_argument("--config", type=Path, default=BOTTLE_EXPERIMENT / "configs/bottle_randomization.yaml")
    parser.add_argument("--bottle-config", type=Path, default=BOTTLE_EXPERIMENT / "configs/bottle_transfer.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()
    if args.seed < 0 or args.timeout < 1:
        parser.error("Seed must be nonnegative and timeout positive")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.nice(10)

    from numpy.random import SeedSequence
    from tools.ball_collection.generate import git_value
    from tools.ball_collection.robot_description import robot_description

    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".worker.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("This bank already has a generator process")
    parameters = dict(robot_id=args.robot, seed=args.seed, timeout_s=args.timeout, workers=1, sample_rate_hz=50,
                      randomization_sha256=sha256(args.config.read_bytes()).hexdigest(),
                      motion_config_sha256=sha256(args.bottle_config.read_bytes()).hexdigest(),
                      strata=list(map(list, strata())), max_attempts_per_sample=5, physics_validated=False)
    manifest_file = root / "manifest.json"
    if manifest_file.exists():
        if read(manifest_file)["parameters"] != parameters:
            parser.error("Existing bank configuration differs. Choose a new output directory.")
    else:
        write_batch_json(manifest_file, dict(parameters=parameters,
                         starting_commit=git_value("rev-parse", "HEAD"),
                         validation="kinematic_only"))
        (root / "randomization.yaml").write_bytes(args.config.read_bytes())
        (root / "bottle_transfer.yaml").write_bytes(args.bottle_config.read_bytes())
    records = [read(path) for path in sorted(root.glob("**/attempt.json")) if ".pending" not in path.parts]
    accepted_rows = [row for row in records if row["quality_status"] == "PASS"]
    version = robot_description(args.robot).version
    if any(read(root / row["directory"] / "scene.json")["robot_configuration_version"] != version
           for row in accepted_rows):
        parser.error("Existing episodes use a different robot configuration. Choose a new output directory.")
    hashes = {row["layout_hash"] for row in accepted_rows}
    summarize(root, records)
    for index, (task, orientation, tier, requested) in enumerate(strata()):
        done = [row for row in records if (row["task"], row["source_orientation"], row["height_transfer_type"])
                == (task, orientation, tier)]
        accepted = sum(row["quality_status"] == "PASS" for row in done)
        seen = {row["attempt"] for row in done}
        for attempt in range(1, 5 * requested + 1):
            if accepted >= requested:
                break
            if attempt in seen:
                continue
            if available_memory_kib() < 3 * 1024**2:
                raise RuntimeError("MemAvailable below 3 GiB")
            seed = int(SeedSequence([args.seed, index, attempt]).generate_state(1)[0])
            stage = root / ".pending" / f"{task}-{orientation}-{tier}-{attempt:03d}"
            episode = stage / "episode"
            if stage.exists():
                result = dict(status="PASS" if (episode / "manifest.json").exists() else "FAILED",
                              reason="interrupted attempt")
            else:
                stage.mkdir(parents=True)
                command = [sys.executable, "-m", "tools.interaction_generation.generate", "--robot", args.robot,
                           "--task", task, "--seed", str(seed), "--preset", "randomized", "--source-orientation",
                           orientation, "--height-stratum", tier, "--randomization-config", str(args.config),
                           "--bottle-config", str(args.bottle_config), "--timeout", str(args.timeout),
                           "--output", str(episode)]
                result = run_worker(task, seed, episode, command, args.timeout)
            row = record_attempt(root, task, orientation, tier, attempt, seed, stage, result, hashes)
            records.append(row)
            accepted += row["quality_status"] == "PASS"
            summarize(root, records)
            print(f"{task} {orientation}/{tier} {accepted}/{requested} | {row['quality_status']} {row['reason']}",
                  flush=True)
    summary = read(root / "summary.json")
    raise SystemExit(any(row["accepted"] != row["quota"] for row in summary["strata"].values()))


if __name__ == "__main__":
    main()
