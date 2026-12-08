"""Generate bounded CPU-only M1 whole-body interaction episodes."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

from . import CONTACT_TASKS, PICK_TASKS, TASKS

VERSION = "0.3.0"


class EpisodeTimeout(RuntimeError):
    pass


def timeout(_signal, _frame):
    raise EpisodeTimeout("Episode exceeded its wall-clock budget")


def run_episode(task, seed, output, *, randomize=False, budget=90, frozen_ball=None, ball_config=None):
    import numpy as np
    import yaml

    from tools.ball_collection.generate import CONTINUOUS_CONFIG, artifact_metadata, export_motion, git_value, run
    from tools.ball_collection.kinematics import ArmIK, LegIK
    from tools.ball_collection.scene import Robot, read_json, write_json
    from tools.ball_collection.synthesis import synthesize
    from tools.motion_generation.m1_kinematics import URDFModel

    from .primitives import plan_task
    from .quality_check import audit_saved, event_frames, object_trace
    from .task_templates import instantiate

    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    start = perf_counter()
    config = yaml.safe_load((ball_config or CONTINUOUS_CONFIG).read_text())
    metadata = dict(task_type=task, seed=seed, generator_version=VERSION,
                    git_commit=git_value("rev-parse", "HEAD"), git_branch=git_value("branch", "--show-current"),
                    worktree_dirty=bool(git_value("status", "--porcelain")),
                    randomization_enabled=randomize, timeout_s=budget, physics_validated=False,
                    created_utc=datetime.now(timezone.utc).isoformat())
    signal.setitimer(signal.ITIMER_REAL, budget)
    phase = "scene"
    try:
        if task == "ball_collection":
            config["scene"]["seed"] = seed
            result = run("episode", config, output, frozen_ball, export_mode="dataset")
            original = read_json(output / "manifest.json")
            write_json(output / "manifest.json", {**metadata, **original, "seed": original["random_seed"],
                                                  "interaction_wrapper_version": VERSION,
                                                  "physics_validated": False, "collision_audit": "full"})
            from .quality_check import interaction_metrics

            with np.load(output / "episode.npz", allow_pickle=False) as archive:
                events = [{**e, "object_id": str(e["ball_id"])}
                          for e in read_json(output / "events.json")]
                metrics = interaction_metrics(dict(archive), events, config["motion"]["dt"])
            actual_seed = original["random_seed"]
            return dict(task=task, seed=actual_seed, status="PASS", directory=str(output),
                        duration_s=metrics["episode_duration_s"],
                        base_arm_overlap_ratio=metrics["base_arm_overlap_ratio"],
                        generation_time_s=perf_counter() - start, geometry_audit=True, attempts=1,
                        picks=result["completed_reference_picks"], places=result["completed_reference_places"])
        output.mkdir(parents=True)
        config["dynamics"] = {"mode": "off"}
        config["motion"]["travel_speed"] = .38
        if task == "object_collection":
            # Recover wheel stance between scattered pickups and the narrow basket runway.
            config["contact"].update(trigger_m=.039, preview_s=.42, lead_m=.085, swing_s=.40, settle_s=.06)
        scene = instantiate(task, seed, randomize)
        write_json(output / "scene.json", scene)
        (output / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        robot = Robot(scene)
        arm, leg = ArmIK(robot), LegIK(URDFModel())
        phase = "planning"
        clip, events = plan_task(scene, config, arm)
        write_json(output / "scene.json", scene)
        write_json(output / "events.json", events)
        phase = "synthesis"
        obstacle_parts = scene["movable_objects"]
        obstacles = ()
        if obstacle_parts:
            groups = event_frames(events)
            goals = {goal["entity_id"]: goal for goal in scene["task_goals"]}
            # Only reserve ground swing clearance at a location while the
            # object occupies it. Exact moving poses are audited after IK.
            centers = np.tile([obj["pose"][:2] for obj in obstacle_parts], (len(clip["time"]), 1, 1))
            radii = np.array([max(obj["parts"][0]["size"][:2]) for obj in obstacle_parts])
            active = np.ones(centers.shape[:2], dtype=bool)
            for index, obj in enumerate(obstacle_parts):
                marks = groups[obj["entity_id"]]
                if "grasp_end" in marks:
                    active[marks["grasp_end"]:marks["touchdown"], index] = False
                    centers[marks["touchdown"]:, index] = goals[obj["entity_id"]]["pose"][:2]
            obstacles = (centers, radii, active)
        dt = config["motion"]["dt"]
        clip, timing = synthesize(robot, leg, arm, clip, events, scene, dt, config["contact"],
                                  objects=object_trace, obstacles=obstacles)
        phase = "export"
        archive = output / "reference.npz"
        np.savez_compressed(archive, **clip)
        export_motion(clip, dt, output / "motion.txt")
        phase = "audit"
        audit_robot = Robot(scene, model=robot.model)
        with np.load(archive, allow_pickle=False) as saved:
            quality = audit_saved(dict(saved), scene, events, ArmIK(audit_robot), dt)
        write_json(output / "quality.json", quality)
        write_json(output / "stop_events.json", quality["stops"])
        status = "PASS" if quality["geometric_checks_passed"] else "PARTIAL"
        run_time = perf_counter() - start
        manifest = {**artifact_metadata(config, scene), **metadata,
                    "generator_source_hash": sha256(b"".join(
                        p.read_bytes() for directory in (CONTINUOUS_CONFIG.parent, Path(__file__).parent)
                        for p in sorted(directory.glob("*.py")))).hexdigest(),
                    "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
                    "configuration": "config_snapshot.yaml", "frame_count": len(clip["time"]),
                    "episode_duration_s": quality["episode_duration_s"], "generation_time_s": run_time,
                    "collision_audit": "full", "timing": timing,
                    "kinematic_validation_status": quality["kinematic_validation_status"],
                    "task_success_reference": quality["task_success_reference"],
                    "dynamics_validation_status": "not_run", "analytical_dynamics_checked": False}
        write_json(output / "manifest.json", manifest)
        return dict(task=task, seed=seed, status=status, directory=str(output), attempts=1,
                    generation_time_s=run_time, duration_s=quality["episode_duration_s"],
                    geometry_audit=quality["geometric_checks_passed"],
                    base_arm_overlap_ratio=quality["base_arm_overlap_ratio"])
    except FileExistsError:
        raise
    except (ValueError, RuntimeError) as exc:
        output.mkdir(parents=True, exist_ok=True)
        failure = dict(task=task, seed=seed, status="FAILED", directory=str(output), attempts=1,
                       generation_time_s=perf_counter() - start, stage=phase, reason=str(exc), geometry_audit=False)
        write_json(output / "failure.json", failure)
        if not (output / "manifest.json").exists():
            write_json(output / "manifest.json", {**metadata, "configuration": config,
                                                   "kinematic_validation_status": "failed",
                                                   "dynamics_validation_status": "not_run", **failure})
        return failure
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*TASKS, "all", "p0", "p1"), required=True)
    parser.add_argument("--preset", choices=("smoke", "randomized"), default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--frozen-ball-scene", type=Path)
    parser.add_argument("--ball-config", type=Path, help="Use a saved configuration for ball collection")
    args = parser.parse_args()
    if args.timeout <= 0 or args.seed < 0:
        parser.error("timeout must be positive and seed must be nonnegative")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    tasks = {"all": TASKS, "p0": ("ball_collection", *PICK_TASKS), "p1": CONTACT_TASKS}.get(args.task, (args.task,))
    if (args.frozen_ball_scene or args.ball_config) and "ball_collection" not in tasks:
        parser.error("--frozen-ball-scene and --ball-config require a ball collection run")

    # Apply before importing NumPy and SciPy in an episode worker.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if args.task in TASKS:
        if available_memory_kib() < 3 * 1024**2:
            parser.error("MemAvailable below 3 GiB")
        signal.signal(signal.SIGALRM, timeout)
        result = run_episode(args.task, args.seed, args.output, randomize=args.preset == "randomized",
                             budget=args.timeout, frozen_ball=args.frozen_ball_scene, ball_config=args.ball_config)
        print(json.dumps(result), flush=True)
        raise SystemExit(result["status"] != "PASS")

    args.output.mkdir(parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write_batch_json(args.output / "manifest.json", dict(tasks=list(tasks), seed=args.seed, git_commit=commit,
                     workers=args.workers, preset=args.preset, timeout_s=args.timeout, physics_validated=False))
    results = []
    for task in tasks:
        output = args.output / task
        command = [sys.executable, "-m", "tools.interaction_generation.generate", "--task", task,
                   "--seed", str(args.seed), "--preset", args.preset, "--output", str(output),
                   "--timeout", str(args.timeout)]
        if task == "ball_collection" and args.frozen_ball_scene is not None:
            command.extend(["--frozen-ball-scene", str(args.frozen_ball_scene)])
        if task == "ball_collection" and args.ball_config is not None:
            command.extend(["--ball-config", str(args.ball_config)])
        if available_memory_kib() < 3 * 1024**2:
            result = dict(task=task, seed=args.seed, status="NOT_RUN", attempts=0,
                          reason="MemAvailable below 3 GiB")
        else:
            result = run_worker(task, args.seed, output, command, args.timeout)
        results.append(result)
        print(json.dumps(result), flush=True)
        write_batch_json(args.output / "summary.json", results)
    raise SystemExit(any(result["status"] != "PASS" for result in results))


def write_batch_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def available_memory_kib():
    with open("/proc/meminfo", encoding="ascii") as source:
        return next(int(line.split()[1]) for line in source if line.startswith("MemAvailable:"))


def run_worker(task, seed, output, command, budget):
    """Run one model at a time in a fresh process and preserve its diagnostics."""
    log = output.with_suffix(".log")
    with log.open("x+") as stream:
        try:
            worker = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=budget + 10)
        except subprocess.TimeoutExpired:
            return dict(task=task, seed=seed, status="FAILED", attempts=1,
                        reason="Worker exceeded wall-clock budget", log=str(log))
        stream.seek(0)
        lines = stream.readlines()
    if lines:
        try:
            return json.loads(lines[-1])
        except json.JSONDecodeError:
            pass
    return dict(task=task, seed=seed, status="FAILED", attempts=1, worker_exit_code=worker.returncode, log=str(log))


if __name__ == "__main__":
    main()
