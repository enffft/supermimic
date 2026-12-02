"""Annotate an existing kinematic Go2W Motion Bank in a separate directory."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from . import FIELDS, LEGS, MODEL, ROOT, TRAIN
from .contact_force import STATUS
from .quality_check import load_clip
from .torque_annotator import LABELS, TORQUE_CONFIG, Annotator, diagnostics, load_torque_config

BACKENDS = ("auto", "mujoco", "pinocchio")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def annotation_manifest(annotator, config_path):
    robot = annotator.robot
    return dict(
        validation_level="offline_inverse_dynamics",
        physics_validated=False,
        annotator_commit=commit(),
        model=str(MODEL.relative_to(ROOT)),
        model_sha256=digest(MODEL),
        wheel_mesh_sha256=digest(MODEL.parent / "assets/wheel.stl"),
        control_config_sha256=digest(TRAIN),
        torque_config_sha256=digest(Path(config_path)),
        backend=annotator.backend.name,
        backend_version=annotator.backend.version,
        osqp_version=version("osqp"),
        mass_kg=annotator.mass,
        gravity_m_s2=robot.model.opt.gravity.tolist(),
        leg_joint_names=robot.joint_names[:12],
        wheel_joint_names=robot.joint_names[12:],
        actuator_names=robot.actuator_names,
        wheel_order=LEGS,
        quaternion_order="wxyz",
        friction_coefficient=annotator.mu,
        joint_damping=annotator.damping.tolist(),
        joint_frictionloss=annotator.frictionloss.tolist(),
        torque_bounds_nm=annotator.effort.tolist(),
        joint_armature=robot.model.dof_armature[robot.qvel].tolist(),
        solver_status=STATUS,
        window=dict(frames=3, stride=1, torque_alignment="same frame, endpoint for causal windows"),
        fields={
            name: dict(shape=shape, units=units, description=description)
            for name, (shape, units, description) in (FIELDS | LABELS).items()
        },
    )


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def bank_job(annotator, source):
    clip = load_clip(source)
    labels, timings, _ = annotator.annotate(clip)
    return clip | labels, timings


_worker_annotator = None


def initialize_worker(backend, config):
    global _worker_annotator
    _worker_annotator = Annotator(backend, config)


def bank_worker(source):
    return bank_job(_worker_annotator, source)


def allocate_pool(workers, backend, config):
    # Spawn separate CPU processes, each with independent model/data and OSQP.
    import multiprocessing

    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(backend, config),
    )


def annotate_bank(source, output, name, config_path, workers=1, max_clips=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source):
        raise ValueError("Choose an output outside the source bank")
    if workers < 1 or (max_clips is not None and max_clips < 1):
        raise ValueError("Worker and clip counts must be positive")
    source_manifest = source / "manifest.json"
    prior = json.loads(source_manifest.read_text())
    if (
        prior.get("validation_level") != "kinematic_only"
        or prior.get("physics_validated") is not False
        or prior.get("model_sha256") != digest(MODEL)
        or prior.get("wheel_mesh_sha256") != digest(MODEL.parent / "assets/wheel.stl")
    ):
        raise ValueError("Expected a kinematic Motion Bank built for this flat MJCF and wheel mesh")
    config = load_torque_config(config_path)
    annotator = Annotator(name, config)
    manifest = prior | annotation_manifest(annotator, config_path)
    for key in ("quaternion_order", "leg_joint_names", "wheel_joint_names", "wheel_order"):
        if prior.get(key) != json.loads(json.dumps(manifest[key])):
            raise ValueError(f"Motion Bank {key} differs from the named robot contract")
    manifest.update(
        source_dir=str(source),
        source_manifest_sha256=digest(source_manifest),
        source_validation_level=prior["validation_level"],
        motions=[],
    )
    rows = prior["motions"][:max_clips]
    paths = [(source / row["file_path"]).resolve() for row in rows]
    if not paths or any(not path.is_relative_to(source) for path in paths):
        raise ValueError("Bank must contain clips inside its root")
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    (output / "torque_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if (source / "generation_config.yaml").is_file():
        (output / "generation_config.yaml").write_bytes(
            (source / "generation_config.yaml").read_bytes()
        )

    def save(row, result):
        clip, timings = result
        if row["quality_status"] == "rejected":
            clip["torque_valid"][:] = False
        if not np.allclose(np.diff(clip["time"]), prior["dt"], atol=1e-6, rtol=0):
            raise ValueError(f"Unexpected time grid in {row['motion_id']}")
        path = output / row["file_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **clip)
        manifest["motions"].append(row | dict(dynamics=diagnostics(clip), **timings))

    if workers == 1:
        for row, path in zip(rows, paths):
            save(row, bank_job(annotator, path))
    else:
        with allocate_pool(workers, name, config) as pool:
            for start in range(0, len(rows), 2 * workers):
                stop = start + 2 * workers
                for row, result in zip(rows[start:stop], pool.map(bank_worker, paths[start:stop])):
                    save(row, result)
    manifest["annotation_wall_seconds"] = perf_counter() - started
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--torque-config", type=Path, default=TORQUE_CONFIG)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-clips", type=int)
    args = parser.parse_args()
    result = annotate_bank(
        args.input_dir,
        args.output_dir,
        args.backend,
        args.torque_config,
        args.workers,
        args.max_clips,
    )
    print(f"Annotated {len(result['motions'])} clips into {args.output_dir}")


if __name__ == "__main__":
    main()
