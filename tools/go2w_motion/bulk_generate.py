"""Generate stratified short Go2W motions and store offline torque labels in shards."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from . import CONFIG, FIELDS, SWING
from . import annotate as archive
from .annotate import BACKENDS, allocate_pool, annotation_manifest, commit, write_json
from .generate import synthesize
from .torque_annotator import (
    LABELS,
    TORQUE_CONFIG,
    Annotator,
    diagnostics,
    differentiate,
    load_torque_config,
    support_weights,
)
from .trajectories import smootherstep

BULK_CONFIG = Path(__file__).with_name("bulk_config.yaml")
CATEGORIES = (
    "standing",
    "rolling",
    "lateral",
    "yaw",
    "coupled",
    "acceleration",
    "deceleration",
    "transition",
)
AXES = dict(rolling=(0,), lateral=(1,), yaw=(2,))


def read_config(path):
    config = yaml.safe_load(Path(path).read_text())
    weights = config["category_weights"]
    if (
        set(weights) != set(CATEGORIES)
        or not np.isclose(sum(weights.values()), 1)
        or min(weights.values()) < 0
    ):
        raise ValueError("Category weights must sum to one")
    bounds = np.asarray(config["velocity_bounds"])
    resolution = np.asarray(config["velocity_resolution"])
    allowed = np.asarray([[-0.50, 1.00], [-0.50, 0.50], [-1.20, 1.20]])
    high = np.asarray(config["near_zero_bounds"])
    if (
        bounds.shape != (3, 2)
        or not np.isfinite(bounds).all()
        or not np.all(bounds[:, 0] >= allowed[:, 0])
        or not np.all(bounds[:, 1] <= allowed[:, 1])
        or resolution.shape != (3,)
        or not np.all((resolution > 0) & np.isfinite(resolution))
        or high.shape != (3,)
        or not np.all((resolution <= high) & (high < np.minimum(-bounds[:, 0], bounds[:, 1])))
        or not np.allclose(bounds / resolution[:, None], np.rint(bounds / resolution[:, None]))
    ):
        raise ValueError("Invalid integer velocity grid or near-zero bands")
    for name, limits in (
        ("swing_duration_range", (0.18, 0.32)),
        ("swing_height_range", (0.03, 0.05)),
        ("four_wheel_support_interval", (0.04, 0.10)),
    ):
        first, last = config[name]
        if not limits[0] <= first <= last <= limits[1]:
            raise ValueError(f"Out of range: {name}")
    duration = config["duration"]
    if (
        not 0.8 <= duration[0] <= duration[1] <= 2
        or config["dt"] != 0.02
        or not 0.30 <= config["context_seconds"] <= 2
        or not 0 < config["transition_ramp_seconds"] < duration[0]
        or not 0 <= config["near_zero_fraction"] <= 1
        or config["shard_clips"] < 1
        or config["window_stride"] < 1
        or config["independent_audit_every"] < 0
    ):
        raise ValueError("Invalid 50 Hz clip or shard configuration")
    return config


def jobs(config, count, seed, fixed_frames=None):
    """Use shuffled one-dimensional strata per family and deterministic category quotas."""
    rng = np.random.default_rng(seed)
    weights = np.array([config["category_weights"][name] for name in CATEGORIES])
    expected = count * weights
    quotas = expected.astype(int)
    quotas[np.argsort(-(expected - quotas), kind="stable")[: count - quotas.sum()]] += 1
    if count >= np.count_nonzero(weights):
        for missing in np.flatnonzero((weights > 0) & (quotas == 0)):
            donor = np.where(quotas > 1, quotas - expected, -np.inf).argmax()
            quotas[donor] -= 1
            quotas[missing] += 1
    resolution = np.asarray(config["velocity_resolution"])
    bounds = np.rint(np.asarray(config["velocity_bounds"]) / resolution[:, None]).astype(int)
    near = np.floor(np.asarray(config["near_zero_bounds"]) / resolution + 1e-9).astype(int)
    fraction = config["near_zero_fraction"]
    index = 0
    for category, size in zip(CATEGORIES, quotas):
        if size == 0:
            continue
        columns = []
        for axis, (lo, hi) in enumerate(bounds):
            grid = np.r_[np.arange(lo, 0), np.arange(1, hi + 1)]
            slow = grid[np.abs(grid) <= near[axis]]
            fast = grid[np.abs(grid) > near[axis]]
            coverage = grid if size >= len(grid) and AXES.get(category) == (axis,) else grid[:0]
            extra = size - len(coverage)
            slow_n = int(
                np.clip(
                    round(size * fraction) - np.count_nonzero(np.abs(coverage) <= near[axis]),
                    0,
                    extra,
                )
            )
            picks = []
            for group, n in ((slow, slow_n), (fast, extra - slow_n)):
                # Stratify each sign, including asymmetric longitudinal limits.
                negative = group[group < 0]
                positive = group[group > 0]
                negative_count = round(n * len(negative) / len(group))
                for side, count_side in (
                    (negative, negative_count),
                    (positive, n - negative_count),
                ):
                    if count_side:
                        bins = np.floor(
                            (np.arange(count_side) + rng.random(count_side))
                            * len(side)
                            / count_side
                        )
                        picks.append(side[bins.astype(int)])
            values = np.concatenate([coverage, *picks])
            columns.append(rng.permutation(values))
        for sample, command in enumerate(np.column_stack(columns)):
            axes = AXES.get(category)
            if category == "standing":
                axes = ()
            elif axes is None:
                options = (
                    ((0, 1), (0, 2), (1, 2), (0, 1, 2))
                    if category == "coupled"
                    else (
                        (0,),
                        (1,),
                        (2,),
                        (0, 1, 2),
                    )
                )
                axes = options[(sample if size > 1 else -1) % len(options)]
            nominal = np.zeros(3, dtype=int)
            nominal[list(axes)] = command[list(axes)]
            initial = nominal.copy()
            if category == "acceleration":
                initial[:] = 0
            elif category == "deceleration":
                nominal[:] = 0
            elif category == "transition":
                initial[list(axes)] = -np.sign(initial[list(axes)]) * np.maximum(
                    1, np.rint(abs(initial[list(axes)]) * 0.65).astype(int)
                )
                initial = np.clip(initial, bounds[:, 0], bounds[:, 1])
            gait = "diagonal"
            if fixed_frames is None:
                lo, hi = np.rint(np.asarray(config["duration"]) / config["dt"]).astype(int)
                frames = int(rng.integers(lo, hi + 1)) + 1
            else:
                frames = fixed_frames[index]
            parameter_seed = int(rng.integers(2**32))
            yield (
                index,
                category,
                gait,
                frames,
                initial * resolution,
                nominal * resolution,
                parameter_seed,
            )
            index += 1


def generate_job(annotator, config, kinematic, job):
    index, category, gait, frames, initial, nominal, seed = job
    started = perf_counter()
    dt = config["dt"]
    padding = round(config["context_seconds"] / dt)
    full_frames = frames + 2 * padding
    time = (np.arange(full_frames) - padding) * dt
    ramp = config["transition_ramp_seconds"]
    start = max(dt, ((frames - 1) * dt - ramp) / 2)
    blend = smootherstep((time - start) / ramp)
    trace = initial + blend[:, None] * (nominal - initial)
    planner = kinematic["planner"]
    params = planner["diagonal_swing_candidates" if gait == "diagonal" else "swing_candidates"]
    rng = np.random.default_rng(seed)
    nominal_parameters = params[seed % len(params)]
    effective = np.hypot(trace[:, 1], 0.26 * trace[:, 2]).max()
    low, high = config["swing_duration_range"]
    swing_center = np.interp(effective, [0.0, 0.30], [low + 0.02, nominal_parameters[0]])
    swing_duration = (
        rng.uniform(low, high) if rng.random() < 0.20 else rng.normal(swing_center, 0.025)
    )
    swing_duration = np.clip(round(swing_duration / dt) * dt, low, high)
    lift_low, lift_high = config["swing_height_range"]
    lift = np.clip(
        rng.normal(np.interp(effective, [0.0, 0.35], [lift_low, nominal_parameters[1]]), 0.004),
        lift_low,
        lift_high,
    )
    load = annotator.config.get("contact_loading_seconds", 0)
    unload = annotator.config.get("contact_unloading_seconds", 0)
    min_support, max_support = config["four_wheel_support_interval"]
    settle = max(
        round(rng.uniform(min_support, max_support) / dt) * dt,
        np.ceil((load + unload) / dt - 1e-9) * dt,
    )
    selected = [
        float(swing_duration),
        float(lift),
        nominal_parameters[2],
        float(settle),
        nominal_parameters[4],
    ]
    trigger = np.clip(
        0.58 * effective * (swing_duration + settle), 0.00035, planner["step_trigger"]
    )
    cfg = kinematic | {
        "dt": dt,
        "motion_duration": (full_frames - 1) * dt,
        "planner": planner | {"step_trigger": float(trigger)},
    }
    full = synthesize(
        annotator.robot, nominal, cfg, selected, trace=trace, gait=gait, fast_rolling=True
    )
    trim = slice(padding, padding + frames)
    clip = {
        key: value[trim].copy() if FIELDS[key][0][0] == "T" else value
        for key, value in full.items()
    }
    clip["time"] -= clip["time"][0]
    accel_start = perf_counter()
    acc = {key: array[trim] for key, array in differentiate(full, full["time"]).items()}
    accel_seconds = perf_counter() - accel_start
    generation_seconds = accel_start - started
    weights = support_weights(full["contact_mask"], full["time"], annotator.config)
    label, stage_times, frame_ms = annotator.annotate(clip, acc, contact_weight=weights[trim])
    clip.update(label)
    tolerance = kinematic["quality"]
    q = clip["leg_q"]
    reasons = []
    if (
        clip["ik_failed"].any()
        or clip["ik_error"].max() > tolerance["ik_error"]
        or (np.abs(np.diff(q, axis=0)) > tolerance["joint_step_reject"]).any()
    ):
        reasons.append("ik_or_joint_discontinuity")
    if ((q < annotator.robot.hard[:, 0] - 1e-5) | (q > annotator.robot.hard[:, 1] + 1e-5)).any():
        reasons.append("joint_limits")
    if (
        np.abs(clip["leg_qd"]).max() > tolerance["joint_velocity_reject"]
        or np.abs(clip["wheel_qd"]).max() > annotator.robot.wheel_rate_limit
    ):
        reasons.append("joint_velocity")
    if np.any(
        clip["contact_mask"] & (np.abs(clip["contact_point"][..., 2]) > tolerance["contact_height"])
    ):
        reasons.append("contact_height")
    if not all(np.isfinite(value).all() for value in clip.values()):
        raise FloatingPointError("Nonfinite generated clip")
    if reasons:
        clip["torque_valid"][:] = False
    motion = dict(
        motion_id=f"motion_{index:07d}",
        motion_category=category,
        initial_command=initial.tolist(),
        nominal_command=nominal.tolist(),
        gait=gait,
        planning_parameters=selected,
        nominal_gait_cycle_seconds=2 * float(swing_duration + settle) if effective else None,
        liftoff_frames=[
            np.flatnonzero(clip["contact_mask"][:-1, i] & ~clip["contact_mask"][1:, i]).tolist()
            for i in (0, 1)
        ],
        frame_count=frames,
        duration=float(clip["time"][-1]),
        trim_context_frames=padding,
        swing_at_crop_start=(clip["motion_phase"][0] == SWING).tolist(),
        swing_at_crop_end=(clip["motion_phase"][-1] == SWING).tolist(),
        quality_status="rejected" if reasons else "candidate",
        failure_reasons=reasons,
    )
    audit_start = perf_counter()
    interval = config["independent_audit_every"]
    if interval and index % interval == 0:
        bad = 0
        point_error = 0.0
        r = annotator.robot
        for frame in range(frames):
            r.set_pose(
                clip["base_pos"][frame],
                clip["base_quat"][frame],
                clip["leg_q"][frame],
                clip["wheel_q"][frame],
            )
            bad += bool(r.collisions(tolerance["collision_penetration"]))
            point_error = max(
                point_error,
                float(np.max(np.abs(r.contact_points() - clip["contact_point"][frame]))),
            )
        motion["independent_geometry_audit"] = {
            "collision_frames": bad,
            "max_contact_point_error_m": point_error,
        }
        if bad or point_error > tolerance["fk_error"]:
            motion["quality_status"] = "rejected"
            reasons.append("independent_geometry_audit")
            clip["torque_valid"][:] = False
    motion["dynamics"] = diagnostics(clip)
    stage_times["acceleration_seconds"] += accel_seconds
    stage_times["annotation_seconds"] += accel_seconds
    stage_times.update(
        kinematic_generation_seconds=generation_seconds,
        independent_audit_seconds=perf_counter() - audit_start,
    )
    return clip, motion, stage_times, frame_ms


def bulk_worker(args):
    config, kinematic, job = args
    return generate_job(archive._worker_annotator, config, kinematic, job)


def write_shard(output, number, items, rows):
    start = perf_counter()
    lengths = np.asarray([len(clip["time"]) for clip in items], dtype=np.int64)
    offsets = np.r_[0, lengths.cumsum()]
    arrays = dict(offsets=offsets, lengths=lengths)
    for key, (shape, *_) in (FIELDS | LABELS).items():
        values = [clip[key] for clip in items]
        array = np.concatenate(values) if shape[0] == "T" else np.stack(values)
        arrays[key] = array.astype(np.float32) if array.dtype.kind == "f" else array
    path = Path("shards") / f"shard_{number:05d}.npz"
    temporary = (output / path).with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(output / path)
    for i, row in enumerate(rows):
        row.update(file_path=path.as_posix(), shard_clip_index=i, frame_offset=int(offsets[i]))
    return perf_counter() - start


def generate_bulk(
    output,
    config_path,
    torque_path,
    name,
    count,
    seed=None,
    workers=1,
    *,
    fixed_frames=None,
    benchmark=False,
    resume=False,
):
    from contextlib import nullcontext
    from itertools import islice

    config = read_config(config_path)
    kinematic = yaml.safe_load(CONFIG.read_text())
    torque_cfg = load_torque_config(torque_path)
    if count < 1 or workers < 1:
        raise ValueError("Clip and worker counts must be positive")
    seed = config["seed"] if seed is None else seed
    annotator = Annotator(name, torque_cfg)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    (output / "shards").mkdir(exist_ok=resume)
    resolved_config = yaml.safe_dump(config | {"seed": seed}, sort_keys=False)
    manifest = annotation_manifest(annotator, torque_path)
    manifest.update(
        format="go2w_torque_shards",
        storage="uncompressed_npz_frame_arrays",
        generator_commit=commit(),
        generated_config_sha256=sha256(resolved_config.encode()).hexdigest(),
        kinematic_config_sha256=archive.digest(CONFIG),
        seed=seed,
        dt=config["dt"],
        motions=[],
        requested_clips=count,
    )
    manifest["window"]["stride"] = config["window_stride"]
    run_manifest = output / "generation.json"
    if resume:
        import json

        saved = json.loads(run_manifest.read_text())
        if saved != json_roundtrip(manifest):
            raise ValueError("Generation config, model, code or requested count differs")
        if (output / "complete.json").exists():
            raise FileExistsError("Dataset is already complete")
    else:
        (output / "generation_config.yaml").write_text(resolved_config)
        (output / "kinematic_config.yaml").write_bytes(CONFIG.read_bytes())
        (output / "torque_config.yaml").write_bytes(Path(torque_path).read_bytes())
        write_json(run_manifest, manifest)
    schedule = jobs(config, count, seed, fixed_frames)
    totals = dict(io_seconds=0.0)
    latencies = []
    started = perf_counter()
    context = allocate_pool(workers, name, torque_cfg) if workers > 1 else nullcontext()
    with context as pool:
        for number in range((count + config["shard_clips"] - 1) // config["shard_clips"]):
            chunk = list(islice(schedule, config["shard_clips"]))
            index_path = output / "shards" / f"shard_{number:05d}.json"
            if resume and index_path.exists():
                existing = json.loads(index_path.read_text())
                if (
                    existing["motion_range"] != [chunk[0][0], chunk[-1][0] + 1]
                    or existing["config_sha256"] != manifest["generated_config_sha256"]
                    or not (output / existing["motions"][0]["file_path"]).is_file()
                ):
                    raise ValueError(f"Invalid completed shard: {index_path}")
                manifest["motions"].extend(existing["motions"])
                for key, value in existing["timings"].items():
                    totals[key] = totals.get(key, 0.0) + value
                continue
            shard_start = perf_counter()
            shard_times = {}
            results = (
                pool.map(bulk_worker, ((config, kinematic, job) for job in chunk))
                if pool is not None
                else (generate_job(annotator, config, kinematic, job) for job in chunk)
            )
            clips, rows = [], []
            for clip, row, times, frame_ms in results:
                clips.append(clip)
                rows.append(row)
                for key, value in times.items():
                    shard_times[key] = shard_times.get(key, 0.0) + value
                if benchmark:
                    latencies.append(frame_ms)
            shard_times["io_seconds"] = write_shard(output, number, clips, rows)
            shard_times["total_seconds"] = perf_counter() - shard_start
            for key, value in shard_times.items():
                totals[key] = totals.get(key, 0.0) + value
            temporary = index_path.with_suffix(".partial-index")
            temporary.unlink(missing_ok=True)
            write_json(
                temporary,
                dict(
                    motion_range=[chunk[0][0], chunk[-1][0] + 1],
                    config_sha256=manifest["generated_config_sha256"],
                    motions=rows,
                    timings=shard_times,
                ),
            )
            temporary.replace(index_path)
            manifest["motions"].extend(rows)
    totals["last_session_seconds"] = perf_counter() - started
    manifest["timings"] = totals
    temporary = output / "manifest.partial"
    temporary.unlink(missing_ok=True)
    write_json(temporary, manifest)
    temporary.replace(output / "manifest.json")
    write_json(
        output / "complete.json",
        dict(motions=count, frames=sum(r["frame_count"] for r in manifest["motions"])),
    )
    return manifest, (np.concatenate(latencies) if latencies else None)


def json_roundtrip(value):
    import json

    return json.loads(json.dumps(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=BULK_CONFIG)
    parser.add_argument("--torque-config", type=Path, default=TORQUE_CONFIG)
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--clips", type=int, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result, _ = generate_bulk(
        args.output_dir,
        args.config,
        args.torque_config,
        args.backend,
        args.clips,
        args.seed,
        args.workers,
        resume=args.resume,
    )
    print(f"Generated {len(result['motions'])} clips into {args.output_dir}")


if __name__ == "__main__":
    main()
