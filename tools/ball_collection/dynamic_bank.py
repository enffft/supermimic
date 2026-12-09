"""Generate and persist independently audited M1 single-ball episodes."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import yaml

from .batch_generate import atomic_json
from .generate import ROOT, analyze_dynamics
from .grasp import calibrate
from .kinematics import ArmIK, LegIK, URDFModel
from .navigation import heading
from .quality_check import audit, event_groups
from .scene import Robot, write_json
from .synthesis import synthesize
from .task_planner import plan_reference

DEFAULT_CONFIG = ROOT / "experiments/m1_motion_generation/20261209_dynamic_single_ball/randomization.yaml"


class Generator:
    """One process owns its model, mutable FK data and IK workspace."""

    def __init__(self, path):
        started = perf_counter()
        spec = yaml.safe_load(Path(path).read_text())
        self.baseline = yaml.safe_load((ROOT / spec["baseline"]).read_text())
        self.ranges = spec["ranges"]
        if "basket_slot_xy_m" in spec:
            self.baseline["motion"]["basket_slot_offsets_m"] = [spec["basket_slot_xy_m"]]
        self.version = sha256(json.dumps([self.baseline, self.ranges], sort_keys=True).encode()).hexdigest()
        sources = sorted(Path(__file__).parent.glob("*.py"))
        self.source = sha256(b"".join(item.read_bytes() for item in sources)).hexdigest()
        scene, _ = self.sample(0)
        self.robot = Robot(scene)
        self.leg = LegIK(URDFModel())
        motion = self.baseline["motion"]
        self.arm = ArmIK(self.robot, grasp_center=motion["grasp_center"],
                         grasp_center_offset_tool_m=motion["grasp_center_offset_tool_m"])
        self.template = calibrate(self.robot, self.leg, self.arm, scene, motion)
        self.arm.neutral_gap = self.template["neutral_pad_gap_m"]
        self.init_s = perf_counter() - started

    def sample(self, seed):
        cfg = self.baseline["scene"]
        rng = np.random.default_rng(seed)
        p = {key: float(rng.uniform(*limits)) for key, limits in self.ranges.items()}
        p["transport_turn_rad"] *= rng.choice([-1, 1])
        radius = cfg["ball_diameter"] / 2
        incoming = p["basket_incoming_heading_rad"]
        pick = incoming - p["transport_turn_rad"]
        yaw = pick - p["pick_bearing_rad"]
        basket = np.array([*cfg["basket_xy"], cfg["floor_height"], 1., 0., 0., 0.])
        ball = basket[:2] - p["basket_distance_m"] * heading(incoming)
        xy = ball - p["pick_distance_m"] * heading(pick)
        base = [*xy, cfg["floor_height"] + cfg["stand_height"],
                np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        scene = {key: cfg[key] for key in (
            "floor_height", "ball_mass", "basket_inner_size", "basket_height", "basket_thickness",
        )}
        scene.update(seed=seed, balls=[dict(id=0, position=[*ball, basket[2] + radius], radius=radius)],
                     robot_initial_pose=base, basket_pose=basket.tolist(), initial_yaw=yaw, task_order=[])
        return scene, p

    def generate_ball_task(self, scene, parameters, *, check_collisions=True):
        cfg = deepcopy(self.baseline)
        motion, navigation = cfg["motion"], cfg["navigation"]
        motion.update(travel_speed=parameters["travel_speed_m_s"], grasp_speed=parameters["grasp_speed_m_s"])
        navigation["place_speed"] = parameters["place_speed_m_s"]
        motion["arm_timing"].update({key: parameters[key] for key in motion["arm_timing"]})
        dt = motion["dt"]
        start = perf_counter()
        reference, events = plan_reference("single_ball", scene, motion, self.template, self.arm, navigation)
        plan_s = perf_counter() - start
        contact = cfg["contact"]
        clip, timing = synthesize(self.robot, self.leg, self.arm, reference.copy(), events, scene, dt, contact)
        timing["path_s"] = plan_s
        options = dict(expected_picks=1, expected_places=1, dynamic=True)
        start = perf_counter()
        clip, dynamics = analyze_dynamics(self.robot, self.leg, self.arm, reference, clip, scene, events,
                                         cfg["dynamics"], contact, dt, options)
        timing["dynamics_s"] = perf_counter() - start
        start = perf_counter()
        quality, _ = audit(self.robot, self.arm, clip, scene, events, dt,
                           check_collisions=check_collisions, **options)
        timing["audit_s"] = perf_counter() - start
        timing["collision_s"] = quality["collision_audit_s"]
        clip["task_mode_reference"] = (np.arange(len(clip["time"])) >= event_groups(events)[0]["safe_lift"]).astype(np.uint8)
        quality.update(physical_grasp_validated=False, physical_place_validated=False,
                       analytical_dynamics_screen_passed=dynamics["analytical_dynamics_screen_passed"])
        return clip, events, quality, timing

    def attempt(self, directory, seed):
        start, cpu = perf_counter(), process_time()
        scene, params = self.sample(seed)
        ref_id = f"{self.version[:12]}-{self.source[:12]}-{seed:016x}"
        row = dict(id=ref_id, seed=seed, config_version=self.version, generator_version=self.source,
                   parameters=params, scene=scene, accepted=False)
        output = Path(directory) / ref_id
        if (output / "record.json").is_file():
            return json.loads((output / "record.json").read_text())
        try:
            clip, events, quality, timing = self.generate_ball_task(scene, params)
            row.update(length=len(clip["time"]), events=event_groups(events)[0], quality=quality, timing=timing)
            if not quality["geometric_checks_passed"]:
                row["reason"] = (quality.get("task_event_errors") or quality.get("first_collision_frames")
                                 or "geometry_or_kinematics")
            else:
                save = perf_counter()
                temp = output.with_name(f".{ref_id}.{mp.current_process().pid}")
                temp.mkdir(parents=True)
                write_json(temp / "scene.json", scene)
                write_json(temp / "events.json", events)
                write_json(temp / "quality_summary.json", quality)
                np.savez_compressed(temp / "episode.npz", **clip)
                row["grasp_center_tool_m"] = self.arm.tcp.tolist()
                timing["serialize_s"] = perf_counter() - save
                row["accepted"] = True
        except ValueError as exc:
            row["reason"] = str(exc)
        row.update(total_s=perf_counter() - start, cpu_s=process_time() - cpu, worker_init_s=self.init_s,
                   worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   worker_pid=mp.current_process().pid)
        if row["accepted"]:
            write_json(temp / "record.json", row)
            temp.rename(output)
        return row


def initialize(config, cpu_ids):
    global worker
    if cpu_ids is not None:
        os.sched_setaffinity(0, cpu_ids)
    worker = Generator(config)


def generate(directory, seed):
    return worker.attempt(directory, seed)


class WorkerPool:
    """Bound in-flight work, preserve seed order and poll without blocking training."""

    def __init__(self, directory, config, workers, seed, *, attempts=None, cpu_ids=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.seed, self.limit = seed, None if attempts is None else seed + attempts
        self.executor = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                            initializer=initialize, initargs=(config, cpu_ids))
        self.pending = deque()
        self.capacity = workers * 2
        self.active = True
        self.fill()

    def fill(self):
        while len(self.pending) < self.capacity and (self.limit is None or self.seed < self.limit):
            self.pending.append(self.executor.submit(generate, self.directory, self.seed))
            self.seed += 1

    def poll(self, *, wait=False):
        for _ in range(len(self.pending)):
            if not wait and not self.pending[0].done():
                break
            result = self.pending[0].result()
            self.pending.popleft()
            with (self.directory / "attempts.jsonl").open("a") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            self.fill()
            yield result
            if wait:
                break

    @property
    def next_seed(self):
        return self.seed - len(self.pending)

    def stop_submitting(self):
        self.active = False
        for future in self.pending:
            future.cancel()

    def close(self):
        self.executor.shutdown(cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, help="Stop after this many qualified references")
    parser.add_argument("--attempts", type=int, required=True)
    args = parser.parse_args()
    if min(args.workers, args.attempts) < 1 or args.seed < 0 or (
            args.count is not None and not 1 <= args.count <= args.attempts):
        parser.error("Expected positive counts and budget >= count, with a non-negative seed")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    pool = WorkerPool(args.output, args.config, args.workers, args.seed, attempts=args.attempts)
    records, accepted = [], []
    try:
        while pool.pending and (args.count is None or len(accepted) < args.count):
            row, = pool.poll(wait=True)
            records.append(row)
            if row["accepted"]:
                accepted.append(row["id"])
            print(row["seed"], row["accepted"], round(row["total_s"], 3), row.get("reason", ""), flush=True)
    finally:
        wall = perf_counter() - start
        pool.close()
        atomic_json(args.output / "index.json", accepted)
        write_json(args.output / "summary.json", dict(
            accepted=len(accepted), attempted=len(records), wall_s=wall,
            qualified_per_s=len(accepted) / wall, cpu_cores=sum(row["cpu_s"] for row in records) / wall,
            next_seed=pool.next_seed, workers=args.workers))
    return 0 if args.count is None or len(accepted) == args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())
