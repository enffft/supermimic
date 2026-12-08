"""Runnable entry points for the stage-one experiments."""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .motion import construct, sample
from .physics import replay
from .quality import screen
from .scene import Scene, load_config, robot_path
from .workspace import scan

MODES = ("double_brace", "single_support", "press_segment", "full")


def save_json(path, value):
    with path.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def clip_path(output, name, suffix):
    return output / f"{name}.{suffix}"


def take(scene, candidate, mirror=False, dynamics=True):
    timeline, manip, support = construct(scene, candidate, mirror)
    motion = sample(scene, timeline, manip, support)
    result = screen(scene, motion, dynamics=dynamics)
    return motion, result


def generate(config, source, output, workspace, name, no_physics):
    scene = Scene(config, source)
    candidates = workspace["nominal_candidates"]
    if not candidates:
        raise RuntimeError("The configured nominal target has no screened workspace configuration")
    best = None
    attempts = []
    for candidate in candidates[:12]:
        trial, result = take(scene, candidate, dynamics=False)
        attempts.append({"grid_index": candidate["grid_index"], "invalid_frames": result["invalid_frames"]})
        score = (result["invalid_frames"], result["max_penetration_m"])
        if best is None or score < best[0]:
            best = (score, trial, candidate)
        if result["kinematic_valid"]:
            best = (score, trial, candidate)
            break
    _, motion, candidate = best
    result = screen(scene, motion)
    result["selection_attempts"] = attempts
    save_json(clip_path(output, name, "config.json"), config)
    save_json(clip_path(output, name, "support.json"), candidate)
    if not no_physics:
        outcomes = {}
        for mode in MODES:
            logs, outcomes[mode] = replay(scene, motion, mode)
            np.savez_compressed(clip_path(output, name, f"physics_{mode}.npz"), **logs)
        result["physics"] = outcomes
        motion["physics_segment_valid"] = any(o["physics_segment_valid"] for o in outcomes.values())
        motion["physics_full_valid"] = outcomes["full"]["physics_full_valid"]
    result["physics_segment_valid"] = bool(motion["physics_segment_valid"])
    result["physics_full_valid"] = bool(motion["physics_full_valid"])
    print(f"{name} | kinematic={result['kinematic_valid']} "
          f"dynamics={result['dynamics_candidate']} "
          f"segment={result['physics_segment_valid']} full={result['physics_full_valid']}")
    save_json(clip_path(output, name, "quality.json"), result)
    np.savez_compressed(output / f"{name}.npz", **motion)


def batch(output, source, name, count):
    with clip_path(output, name, "quality.json").open() as stream:
        if not json.load(stream)["kinematic_valid"]:
            raise ValueError("Batch generation requires a kinematically valid primary clip")
    with clip_path(output, name, "config.json").open() as stream:
        nominal = json.load(stream)
    with clip_path(output, name, "support.json").open() as stream:
        candidate = json.load(stream)
    target = output / "batch"
    target.mkdir(exist_ok=True)
    rng = np.random.default_rng(22)
    reports = []
    for i in range(count):
        config = deepcopy(nominal)
        config["scene"]["button_height"] += float(rng.uniform(-.025, .022))
        config["scene"]["button_y"] += float(rng.uniform(-.022, .022))
        config["motion"]["initial_distance"] = float(rng.uniform(.72, 1.18))
        config["motion"]["initial_yaw"] = float(rng.uniform(-10., 10.))
        config["motion"]["speed"] = float(rng.uniform(.82, 1.16))
        support = deepcopy(candidate)
        support["nose_up_deg"] += float(rng.uniform(-1.0, 1.0))
        support["roll_deg"] += float(rng.uniform(-1.0, 1.0))
        support["base"][2] += float(rng.uniform(-.004, .004))
        support["brace_feet"][0][2] += float(rng.uniform(-.014, .014))
        support["brace_feet"][1][2] += float(rng.uniform(-.014, .014))
        mirror = bool(i % 2)
        scene = Scene(config, source)
        motion, quality = take(scene, support, mirror)
        variant = f"go2_elevator_variant_{i+1:03d}"
        save_json(clip_path(target, variant, "config.json"), config)
        save_json(clip_path(target, variant, "support.json"), support)
        save_json(clip_path(target, variant, "quality.json"), quality)
        trajectory = target / f"{variant}.npz"
        if quality["kinematic_valid"]:
            np.savez_compressed(trajectory, **motion)
        else:
            trajectory.unlink(missing_ok=True)
        reports.append({
            "name": variant, "manipulation_leg": "FR" if mirror else "FL",
            "button_height": config["scene"]["button_height"],
            "button_y": config["scene"]["button_y"], "initial_distance": config["motion"]["initial_distance"],
            "initial_yaw": config["motion"]["initial_yaw"], "speed": config["motion"]["speed"],
            "kinematic_valid": quality["kinematic_valid"],
            "dynamics_candidate": quality["dynamics_candidate"],
            "dynamics_feasible_fraction": quality["dynamics_feasible_fraction"],
            "physics_segment_valid": False, "physics_full_valid": False,
            "invalid_frames": quality["invalid_frames"],
        })
        print(f"{variant} | kinematic={quality['kinematic_valid']} "
              f"dynamics_fraction={quality['dynamics_feasible_fraction']:.3f}", flush=True)
    save_json(target / "manifest.json", reports)


def plot_workspace(result, path):
    import matplotlib.pyplot as plt

    cells = result["cells"]
    heights = sorted({cell["height"] for cell in cells})
    lateral = sorted({cell["lateral_offset"] for cell in cells})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    grid = np.zeros((len(heights), len(lateral)), int)
    for cell in cells:
        grid[heights.index(cell["height"]), lateral.index(cell["lateral_offset"])] = cell["pressing"]
    image = axes[0].imshow(grid, cmap="viridis", origin="lower", aspect="auto")
    axes[0].set_xticks(range(len(lateral)), [f"{x*100:.0f}" for x in lateral])
    axes[0].set_yticks(range(len(heights)), [f"{x:.2f}" for x in heights])
    axes[0].set(xlabel="Lateral offset from nominal button (cm)", ylabel="Button height (m)")
    fig.colorbar(image, ax=axes[0], label="Feasible pressing configurations")
    center = [next(cell for cell in cells if cell["height"] == h and cell["lateral_offset"] == 0)
              for h in heights]
    for key, title in (("double", "Double brace"), ("single", "Single brace"), ("pressing", "Pressing")):
        axes[1].plot([c[key] for c in center], heights, marker="o", label=title)
    axes[1].set(xlabel="Feasible configurations at nominal lateral position", ylabel="Button height (m)")
    axes[1].legend()
    axes[1].grid(alpha=.22)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def load_clip(path, source):
    path = Path(path)
    name = path.name.split(".physics_")[0].removesuffix(".npz")
    state_config = path.with_suffix(".config.json")
    if not state_config.is_file():
        state_config = path.with_name(name+".config.json")
    with state_config.open() as stream:
        config = json.load(stream)
    with np.load(path, allow_pickle=False) as npz:
        return Scene(config, source), dict(npz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    workspace = sub.add_parser("scan")
    workspace.add_argument("--config", default="realistic")
    workspace.add_argument("--output", type=Path, required=True)
    workspace.add_argument("--nominal-only", action="store_true")
    gen = sub.add_parser("generate")
    gen.add_argument("--config", default="realistic")
    gen.add_argument("--workspace", type=Path, required=True)
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--name", default="go2_elevator_demo_000")
    gen.add_argument("--no-physics", action="store_true")
    variants = sub.add_parser("batch")
    variants.add_argument("--output", type=Path, required=True)
    variants.add_argument("--name", default="go2_elevator_demo_000")
    variants.add_argument("--count", type=int, default=16, choices=range(1, 21))
    physics = sub.add_parser("simulate")
    physics.add_argument("clip", type=Path)
    physics.add_argument("--output", type=Path, required=True)
    physics.add_argument("--mode", choices=MODES, default="full")
    physics.add_argument("--pd-only", action="store_true")
    viewer = sub.add_parser("play")
    viewer.add_argument("clip", nargs="+", type=Path)
    video = sub.add_parser("record")
    video.add_argument("clip", type=Path)
    video.add_argument("--output", type=Path, required=True)
    video.add_argument("--camera", choices=("third_person", "side", "front", "button"), required=True)
    video.add_argument("--phase")
    args = parser.parse_args()
    source = robot_path(args.robot_xml)
    if args.command == "scan":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = scan(load_config(args.config), source, args.nominal_only)
        save_json(args.output, result)
        if not args.nominal_only:
            plot_workspace(result, args.output.with_suffix(".png"))
    elif args.command == "generate":
        args.output.mkdir(parents=True, exist_ok=True)
        with args.workspace.open() as stream:
            generate(load_config(args.config), source, args.output, json.load(stream), args.name, args.no_physics)
    elif args.command == "batch":
        batch(args.output, source, args.name, args.count)
    elif args.command == "simulate":
        scene, clip = load_clip(args.clip, source)
        logs, result = replay(scene, clip, args.mode, feedforward=not args.pd_only)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **logs)
        save_json(args.output.with_suffix(".json"), result)
        save_json(args.output.with_suffix(".config.json"), scene.config)
        print(json.dumps(result, indent=2))
    elif args.command == "play":
        from .viewer import play
        play(lambda path: load_clip(path, source), args.clip)
    elif args.command == "record":
        from .viewer import record
        scene, clip = load_clip(args.clip, source)
        record(scene, clip, args.output, args.camera, phase=args.phase)


if __name__ == "__main__":
    main()
