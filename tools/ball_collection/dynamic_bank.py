"""Generate and persist independently audited M1 ball collection episodes."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import ctypes
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import signal
from time import perf_counter, process_time

import numpy as np
import yaml

from .batch_generate import atomic_json, scene_fingerprint
from .generate import ROOT, analyze_dynamics
from .grasp import calibrate
from .kinematics import ArmIK, LegIK, URDFModel
from .navigation import heading
from .quality_check import audit, event_groups
from .scene import Robot, load_mesh, write_json
from .synthesis import synthesize
from .task_planner import plan_reference

MAX_TASK_BALLS = 4
MULTIBALL_CONFIG = ROOT / "experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml"
DEFAULT_CONFIG = ROOT / "experiments/m1_motion_generation/20261209_dynamic_single_ball/randomization.yaml"


def read_config(path):
    spec = yaml.safe_load(Path(path).read_text())
    if "inherit" in spec:
        spec = {**read_config(ROOT / spec["inherit"]), **spec}
    return spec


def apply_reference_overrides(baseline, overrides):
    """Apply reference planner settings before grasp calibration."""
    for section, values in overrides.items():
        if section == "motion":
            if values.keys() - {"pick_height"}:
                raise ValueError("Only pick_height can be overridden in reference planner motion settings")
        elif section not in ("navigation", "contact"):
            raise ValueError(f"Invalid reference planner override: {section}")
        baseline[section].update(values)
    return baseline


def count_probabilities(spec):
    distribution = spec.get("ball_count_distribution", {1: 1.})
    probabilities = np.array([distribution.get(count, 0.) for count in range(1, MAX_TASK_BALLS + 1)])
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or probabilities.sum() <= 0:
        raise ValueError("Invalid ball_count_distribution")
    return probabilities / probabilities.sum()


class GenerationTimeout(RuntimeError):
    pass


def expire(_signal, _frame):
    raise GenerationTimeout("Generation exceeded its per-reference time budget")


class Generator:
    """One process owns its model, mutable FK data and IK workspace."""

    def __init__(self, path, *, reference_overrides=None):
        started = perf_counter()
        spec = read_config(path)
        if reference_overrides is not None:
            overrides = spec.setdefault("reference_overrides", {})
            for section, values in reference_overrides.items():
                overrides.setdefault(section, {}).update(values)
        self.probabilities = count_probabilities(spec)
        self.layout = spec.get("multi_ball_layout")
        self.baseline = apply_reference_overrides(
            yaml.safe_load((ROOT / spec["baseline"]).read_text()), spec.get("reference_overrides", {}),
        )
        self.ranges = spec["ranges"]
        self.single_slot = spec.get("basket_slot_xy_m")
        self.version = sha256(json.dumps([self.baseline, spec], sort_keys=True).encode()).hexdigest()
        sources = sorted(Path(__file__).parent.glob("*.py"))
        self.source = sha256(b"".join(item.read_bytes() for item in sources)).hexdigest()
        scene, _ = self.sample(0, count=1)
        capacity = MAX_TASK_BALLS if self.layout is not None else 1
        first = scene["balls"][0]
        self.parking = np.array([[40. + i, -40., first["position"][2]] for i in range(capacity)])
        scene["balls"].extend(dict(id=i, position=self.parking[i].tolist(), radius=first["radius"])
                              for i in range(1, capacity))
        self.robot = Robot(scene, audit_model=True)
        self.leg = LegIK(URDFModel())
        motion = self.baseline["motion"]
        self.arm = ArmIK(self.robot, grasp_center=motion["grasp_center"],
                         grasp_center_offset_tool_m=motion["grasp_center_offset_tool_m"])
        self.template = calibrate(self.robot, self.leg, self.arm, scene, motion)
        self.arm.neutral_gap = self.template["neutral_pad_gap_m"]
        self.mocap_ids = self.robot.balls.copy()
        # The model owns compiled meshes and ArmIK retains its two pad meshes.
        # Release the parsing cache and scratch allocations before starting continuous work.
        load_mesh.cache_clear()
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(0)
        self.init_s = perf_counter() - started

    def sample_count(self, seed):
        return 1 + int(np.random.default_rng([seed, 481]).choice(MAX_TASK_BALLS, p=self.probabilities))

    def sample(self, seed, count=None):
        cfg = self.baseline["scene"]
        rng = np.random.default_rng(seed)
        p = {key: float(rng.uniform(*limits)) for key, limits in self.ranges.items()}
        p["transport_turn_rad"] *= rng.choice([-1, 1])
        if count is None:
            count = self.sample_count(seed)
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
        if count > 1:
            self.sample_multiball(scene, p, rng, count)
        return scene, p

    def sample_multiball(self, scene, parameters, rng, count):
        layout = self.layout
        if layout is None:
            raise ValueError("Multi-ball generation requires multi_ball_layout")
        basket = np.asarray(scene["basket_pose"][:2])
        rotate = rng.uniform(-layout["basket_relative_yaw_rad"], layout["basket_relative_yaw_rad"])
        reflection = -1 if rng.random() < layout["mirror_probability"] else 1
        axis = heading(rotate)
        transform = np.array([axis, [-axis[1], axis[0]]])
        mirror = np.array([reflection, 1])
        robot = rng.uniform(-layout["robot_xy_jitter_m"], layout["robot_xy_jitter_m"], 2)
        robot = ((robot - basket) * mirror) @ transform + basket
        yaw = (np.pi if reflection < 0 else 0.) + rotate
        yaw += rng.uniform(-layout["robot_yaw_jitter_rad"], layout["robot_yaw_jitter_rad"])
        radius = scene["balls"][0]["radius"]
        template = np.asarray(layout["ball_xy"])
        if not count <= len(template) <= MAX_TASK_BALLS:
            raise ValueError("Multi-ball layout needs one XY template point per ball")
        # Retain the first approach, and vary which additional locations are present.
        selected = np.r_[0, rng.choice(np.arange(1, len(template)), count - 1, replace=False)]
        xy = template[selected] + rng.uniform(-layout["ball_xy_jitter_m"], layout["ball_xy_jitter_m"], (count, 2))
        xy = ((xy - basket) * mirror) @ transform + basket
        distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        if (np.any(distance[np.triu_indices(count, 1)] < layout["min_ball_spacing_m"])
                or np.any(np.linalg.norm(xy - robot, axis=-1) < layout["min_robot_distance_m"])
                or np.any(np.linalg.norm(xy - basket, axis=-1) < layout["min_basket_distance_m"])):
            raise ValueError("Multi-ball layout violates minimum placement clearance")
        scene["balls"] = [dict(id=i, position=[*point, scene["floor_height"] + radius], radius=radius)
                          for i, point in enumerate(xy)]
        scene["robot_initial_pose"] = [*robot, scene["robot_initial_pose"][2], np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        scene["initial_yaw"] = yaw
        for key in ("pick_distance_m", "pick_bearing_rad", "basket_distance_m",
                    "transport_turn_rad", "basket_incoming_heading_rad"):
            del parameters[key]
        relative = xy - robot
        bearing = np.arctan2(relative[:, 1], relative[:, 0]) - yaw
        parameters.update(mirror_x=reflection, ball_distances_m=np.linalg.norm(relative, axis=-1).tolist(),
                          ball_bearings_rad=((bearing + np.pi) % (2 * np.pi) - np.pi).tolist(),
                          basket_distances_m=np.linalg.norm(xy - basket, axis=-1).tolist())

    def generate_ball_task(self, scene, parameters, *, check_collisions=True):
        cfg = deepcopy(self.baseline)
        motion, navigation = cfg["motion"], cfg["navigation"]
        motion.update(travel_speed=parameters["travel_speed_m_s"], grasp_speed=parameters["grasp_speed_m_s"])
        navigation["place_speed"] = parameters["place_speed_m_s"]
        motion["arm_timing"].update({key: parameters[key] for key in motion["arm_timing"]})
        count = len(scene["balls"])
        if count > len(self.mocap_ids):
            raise ValueError("Requested ball count exceeds generation configuration")
        if count == 1 and self.single_slot is not None:
            motion["basket_slot_offsets_m"] = [self.single_slot]
        elif count > 1:
            mirror = parameters["mirror_x"]
            motion["basket_slot_offsets_m"] = [[mirror * x, y] for x, y in motion["basket_slot_offsets_m"]]
        robot, arm = self.robot, self.arm
        robot.balls = self.mocap_ids[:count]
        robot.data.mocap_pos[self.mocap_ids[count:]] = self.parking[count:]
        dt = motion["dt"]
        start = perf_counter()
        reference, events = plan_reference("episode", scene, motion, self.template, arm, navigation)
        plan_s = perf_counter() - start
        contact = cfg["contact"]
        clip, timing = synthesize(robot, self.leg, arm, reference.copy(), events, scene, dt, contact)
        timing["path_s"] = plan_s
        options = dict(expected_picks=count, expected_places=count, dynamic=True)
        start = perf_counter()
        clip, dynamics = analyze_dynamics(robot, self.leg, arm, reference, clip, scene, events,
                                         cfg["dynamics"], contact, dt, options)
        timing["dynamics_s"] = perf_counter() - start
        start = perf_counter()
        quality, _ = audit(robot, arm, clip, scene, events, dt,
                           check_collisions=check_collisions, **options)
        timing["audit_s"] = perf_counter() - start
        timing["collision_s"] = quality["collision_audit_s"]
        mode = np.zeros(len(clip["time"]), dtype=np.uint8)
        groups = event_groups(events)
        for ball in scene["task_order"]:
            marks = groups[ball]
            end = len(mode) if ball == scene["task_order"][-1] else marks["retract_end"] + 1
            mode[marks["safe_lift"]:end] = 1
        clip["task_mode_reference"] = mode
        quality.update(physical_grasp_validated=False, physical_place_validated=False,
                       analytical_dynamics_screen_passed=dynamics["analytical_dynamics_screen_passed"])
        return clip, events, quality, timing

    def attempt(self, directory, seed, count=None):
        start, cpu = perf_counter(), process_time()
        if count is None:
            count = self.sample_count(seed)
        ref_id = f"{self.version[:12]}-{self.source[:12]}-{count}-{seed:016x}"
        row = dict(id=ref_id, seed=seed, config_version=self.version, generator_version=self.source,
                   ball_count=count, accepted=False)
        output = Path(directory) / ref_id
        if (output / "record.json").is_file():
            return json.loads((output / "record.json").read_text())
        try:
            scene, params = self.sample(seed, count)
            row.update(parameters=params, scene=scene, layout_hash=scene_fingerprint(scene))
            clip, events, quality, timing = self.generate_ball_task(scene, params)
            row.update(length=len(clip["time"]), events=event_groups(events), quality=quality, timing=timing)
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
        except (ValueError, GenerationTimeout) as exc:
            row["reason"] = str(exc)
        status = Path("/proc/self/status").read_text().splitlines()
        rss_kib = next(int(line.split()[1]) for line in status if line.startswith("VmRSS:"))
        row.update(total_s=perf_counter() - start, cpu_s=process_time() - cpu, worker_init_s=self.init_s,
                   worker_rss_kib=rss_kib,
                   worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   worker_pid=mp.current_process().pid)
        if row["accepted"]:
            write_json(temp / "record.json", row)
            temp.rename(output)
        return row


def initialize(config, cpu_ids, budget, init_lock, stop):
    global worker, attempt_budget, stop_event
    if cpu_ids is not None:
        os.sched_setaffinity(0, cpu_ids)
    with init_lock:
        worker = Generator(config)
    attempt_budget = budget
    stop_event = stop
    signal.signal(signal.SIGALRM, expire)


def generate(directory, seed, count):
    if stop_event.is_set():
        return None
    if count is None:
        count = worker.sample_count(seed)
    signal.setitimer(signal.ITIMER_REAL, attempt_budget)
    try:
        return worker.attempt(directory, seed, count)
    except GenerationTimeout as error:
        return dict(seed=seed, ball_count=count, accepted=False, reason=str(error), worker_pid=os.getpid(),
                    total_s=attempt_budget, cpu_s=0., worker_peak_rss_kib=0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


class WorkerPool:
    """Bound in-flight work, preserve seed order and poll without blocking training."""

    def __init__(self, directory, config, workers, seed, *, attempts=None, cpu_ids=None, count=None, budget=120.,
                 managed=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.count = count
        self.seed, self.limit = seed, None if attempts is None else seed + attempts
        context = mp.get_context("spawn")
        self.stop, self.init_lock = context.Event(), context.Lock()
        self.executor = ProcessPoolExecutor(workers, mp_context=context, initializer=initialize,
                                            initargs=(config, cpu_ids, budget, self.init_lock, self.stop))
        self.pending = deque()
        self.capacity = workers * 2
        self.active = True
        self.managed = managed
        if not managed:
            self.fill()

    def fill(self, slots=None, *, count=None):
        limit = self.capacity if slots is None else min(slots, self.capacity)
        while len(self.pending) < limit and (self.limit is None or self.seed < self.limit):
            if self.managed:
                atomic_json(self.directory / "seed_cursor.json", self.seed + 1)
            self.pending.append(self.executor.submit(generate, self.directory, self.seed,
                                                     self.count if count is None else count))
            self.seed += 1

    def poll(self, *, wait=False):
        for _ in range(len(self.pending)):
            if not wait and not self.pending[0].done():
                break
            result = self.pending[0].result()
            self.pending.popleft()
            with (self.directory / "attempts.jsonl").open("a") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
            if not self.managed:
                self.fill()
            yield result
            if wait:
                break

    @property
    def next_seed(self):
        return self.seed if self.managed else self.seed - len(self.pending)

    def stop_submitting(self):
        self.active = False
        self.stop.set()
        for future in self.pending:
            future.cancel()

    def close(self):
        self.stop_submitting()
        self.executor.shutdown(cancel_futures=True)
        rows = []
        for future in self.pending:
            if not future.cancelled() and future.exception() is None:
                result = future.result()
                if result is not None:
                    rows.append(result)
        if rows:
            with (self.directory / "attempts.jsonl").open("a") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.pending.clear()
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ball-count", type=int, choices=range(1, MAX_TASK_BALLS + 1))
    parser.add_argument("--attempt-timeout", type=float, default=120.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, help="Stop after this many qualified references")
    parser.add_argument("--attempts", type=int, required=True)
    args = parser.parse_args()
    if args.attempt_timeout <= 0 or min(args.workers, args.attempts) < 1 or args.seed < 0 or (
            args.count is not None and not 1 <= args.count <= args.attempts):
        parser.error("Expected positive counts and budget >= count, with a non-negative seed")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    pool = WorkerPool(args.output, args.config, args.workers, args.seed, attempts=args.attempts, count=args.ball_count, budget=args.attempt_timeout)
    records, accepted = [], []
    try:
        while pool.pending and (args.count is None or len(accepted) < args.count):
            row, = pool.poll(wait=True)
            records.append(row)
            if row["accepted"]:
                accepted.append(row["id"])
            print(row["seed"], row.get("ball_count"), row["accepted"], round(row["total_s"], 3), row.get("reason", ""), flush=True)
    finally:
        wall = perf_counter() - start
        next_seed = pool.next_seed
        pool.close()
        atomic_json(args.output / "index.json", accepted)
        write_json(args.output / "summary.json", dict(
            accepted=len(accepted), attempted=len(records), wall_s=wall,
            qualified_per_s=len(accepted) / wall, cpu_cores=sum(row["cpu_s"] for row in records) / wall,
            next_seed=next_seed, workers=args.workers))
    return 0 if args.count is None or len(accepted) == args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())
