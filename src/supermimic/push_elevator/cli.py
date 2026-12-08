"""Command-line experiments for the Go2 support configuration bank."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .configuration_bank import ConfigurationBank, TaskKey, compile_bank, scene_for
from .physics import verify_configuration
from .scene import load_config, robot_path
from .workspace import solve

DEFAULT_OUTPUT = Path("results/push_elevator_configuration")
BANK_NAME = "brace_bank.json.gz"


def write_json(path, data):
    def arrays(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Unsupported JSON value {type(value)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=arrays, indent=2, allow_nan=False) + "\n")


def validate(config, source, bank, output):
    c = config["curriculum"]
    nominal = c["nominal_surface_distance"]
    requested = [
        TaskKey(30, c["auxiliary_distances"][30][-1], 0.0, "FL", True),
        TaskKey(30, c["button_surface_distances"][0], 0.0, "FL"),
        TaskKey(30, nominal, 0.0, "FL"),
        TaskKey(40, nominal, 0.0, "FL"),
        TaskKey(60, nominal, 0.0, "FL"),
        TaskKey(80, nominal, 0.0, "FL"),
        TaskKey(90, nominal, 0.0, "FL"),
        TaskKey(90, nominal, 0.0, "FR"),
        TaskKey(90, c["button_surface_distances"][-1], 0.0, "FL"),
    ]
    checks = []
    for key in requested:
        result = bank.results.get(key)
        if not result or not result.valid:
            checks.append(
                {
                    "task": asdict(key),
                    "failure_reason": result.failure_reason if result else "absent",
                }
            )
            continue
        scene = scene_for(config, source, key)
        trace_saved = False
        for i, candidate in enumerate(result.candidates):
            candidate.physics_hold_valid = False
            candidate.physics_press_valid = False
            for ff in (False, True):
                holds = []
                states = ("brace",) if bank.brace_only else ("brace", "prepress")
                for state in states:
                    report, _ = verify_configuration(scene, candidate, state, feedforward=ff)
                    checks.append({"task": asdict(key), "candidate": i, **report})
                    holds.append(report["physics_hold_valid"])
                candidate.physics_hold_valid |= all(holds)
                if holds[-1] and not bank.brace_only:
                    report, trace = verify_configuration(
                        scene, candidate, "prepress", feedforward=ff, attempt_press=True
                    )
                    if report["physics_press_valid"] and not trace_saved:
                        trace_file = f"{key.slope}deg_{key.distance:.2f}m_{key.leg}_press.npz"
                        np.savez_compressed(output / trace_file, **trace)
                        report["trace"] = trace_file
                        trace_saved = True
                    checks.append({"task": asdict(key), "candidate": i, **report})
                    candidate.physics_press_valid |= report["physics_press_valid"]
    report_name = "brace_validation.json" if bank.brace_only else "physical_validation.json"
    write_json(output / report_name, checks)
    return checks


def compare_thresholds(config, source, output, *, brace_only):
    key = TaskKey(90, config["curriculum"]["nominal_surface_distance"], 0.0, "FL")
    rows = []
    for force in (2.0, 5.0, 10.0):
        result = solve(
            scene_for(config, source, key), key.leg, support_min=force, brace_only=brace_only
        )
        rows.append({"minimum_support_n": force, **asdict(result)})
    report_name = "brace_thresholds.json" if brace_only else "support_thresholds.json"
    write_json(output / report_name, rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", type=Path)
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("generate", help="Generate the nominal support bank")
    build.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build.add_argument("--representative", action="store_true")
    build.add_argument(
        "--interaction", action="store_true", help="Use the optional prepress and press screening"
    )
    for name, desc in (
        ("analyze", "Summarize bank feasibility and solve performance"),
        ("validate", "Run short true-physics PD and PD + inverse dynamics trials"),
        ("compare", "Render visual pose comparisons"),
        ("view", "Browse configurations in the MuJoCo Viewer"),
        ("smoke", "Run one small CPU RSL-RL PPO rollout and update"),
    ):
        command = sub.add_parser(name, help=desc)
        command.add_argument("--bank", type=Path, default=DEFAULT_OUTPUT / BANK_NAME)
        if name in ("validate", "compare", "smoke"):
            command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        if name == "view":
            command.add_argument("--slope", type=int, default=90)
            command.add_argument("--distance", type=float, default=1.0)
            command.add_argument("--lateral", type=float, default=0.0)
            command.add_argument("--leg", choices=("FL", "FR"), default="FL")
            command.add_argument("--frames", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "analyze":
        print(json.dumps(ConfigurationBank.load(args.bank).summary(), indent=2))
        return
    config = load_config(args.config)
    source = robot_path(args.robot_xml)
    if args.command == "generate":
        bank, elapsed = compile_bank(
            config, source, representative=args.representative, brace_only=not args.interaction
        )
        name = "representative" if args.representative else "configuration_bank"
        if bank.brace_only:
            name = "brace_representative" if args.representative else "brace_bank"
        bank.save(args.output / f"{name}.json.gz")
        summary = {**bank.summary(), "generation_wall_time_s": elapsed}
        write_json(args.output / f"{name}_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return

    bank = ConfigurationBank.load(args.bank)
    if args.command == "view":
        from .viewer import configuration_viewer

        key = TaskKey(
            args.slope,
            args.distance,
            args.lateral,
            args.leg,
            args.distance in config["curriculum"]["auxiliary_distances"].get(args.slope, ()),
        )
        configuration_viewer(config, source, bank, key, max_frames=args.frames)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "validate":
        checks = validate(config, source, bank, args.output)
        compare_thresholds(config, source, args.output, brace_only=bank.brace_only)
        bank.save(args.bank)
        holds = sum(r.get("physics_hold_valid", False) for r in checks)
        if bank.brace_only:
            print(f"{holds} successful double-front brace holds")
        else:
            presses = sum(r.get("physics_press_valid", False) for r in checks)
            print(f"{holds} successful holds; {presses} clean physical presses")
    elif args.command == "compare":
        from .viewer import render_comparisons

        render_comparisons(config, source, bank, args.output)
    elif args.command == "smoke":
        from .env import LocoManiVecEnv
        from .ppo import smoke

        keys = [TaskKey(s, 1.0, 0.0, "FL") for s in (30, 60, 90)]
        keys.append(TaskKey(30, 1.11, 0.0, "FL"))
        summary = smoke(LocoManiVecEnv(config, source, bank, keys, 16))
        name = "brace_ppo_smoke.json" if bank.brace_only else "ppo_smoke.json"
        write_json(args.output / name, summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
