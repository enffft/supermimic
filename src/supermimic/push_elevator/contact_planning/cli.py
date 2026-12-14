"""Plan, physically execute, inspect, and export Go2 contact sequences."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from ..scene import LEGS
from .configuration import ContactConfiguration, rotation
from .dataset import actual_events, add_contact_timing, planned_events
from .equilibrium import Equilibrium, is_wall, wall_goals
from .execution import Execution, hold_metrics, validate_hold
from .plant import UP, build_plant
from .reverse_search import ReverseSearch
from .transition import Transition, audit_swing_support
from .visualization import render_result, viewer

DEFAULT_OUTPUT = Path("results/go2_contact_planning_v1")
SCHEMA = "go2-contact-sequence/1"


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        path.write_bytes(
            gzip.compress(
                json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(), mtime=0
            )
        )
    else:
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())


def hold_candidates(plant, eq, output, requested_goals=None):
    mask = np.ones(4, dtype=bool)
    cases, accepted = [], []
    best = None

    def trial(item, label):
        nonlocal best
        configuration = item.configuration
        trace = validate_hold(plant, configuration, 6.0)
        explicit = hold_metrics(trace, plant.dt)
        passed = explicit["terminal_stable_s"] >= 5.0
        entry = {"id": label, "candidate": item.to_dict(), "explicit": explicit, "passed": passed}
        if passed or label.startswith("global"):
            offset_trace = validate_hold(plant, configuration, 6.0, mode="offset")
            entry["offset"] = hold_metrics(offset_trace, plant.dt)
            if len(trace) == len(offset_trace):
                entry["max_explicit_offset_joint_error_rad"] = float(
                    np.max(
                        np.abs(
                            np.asarray([row["pose"][7:] for row in trace])
                            - np.asarray([row["pose"][7:] for row in offset_trace])
                        )
                    )
                )
        cases.append(entry)
        if passed:
            accepted.append((entry, configuration))
        if best is None or explicit["terminal_stable_s"] > best[0]:
            best = (explicit["terminal_stable_s"], configuration)
        return passed

    goals = (
        [
            (np.asarray(item["contact_positions"]), np.asarray(item["contact_normals"]))
            for item in requested_goals
        ]
        if requested_goals
        else list(wall_goals(plant, 24, 701))
    )
    for i, (points, normals) in enumerate(goals):
        if points.shape != (4, 3) or normals.shape != (4, 3):
            raise ValueError("Expected four world points and four unit normals")
        if not np.isfinite(points).all() or not np.allclose(np.linalg.norm(normals, axis=1), 1):
            raise ValueError("Contact points must be finite and normals unit-length")
        candidates = eq.solve(points, normals, mask, seed=709 + i, power=10, budget=24)
        for j, candidate in enumerate(candidates[:2]):
            if trial(candidate, f"global-{i:02d}-{j}"):
                break
        if not candidates:
            cases.append(
                {
                    "id": f"global-{i:02d}",
                    "contact_positions": points.tolist(),
                    "contact_normals": normals.tolist(),
                    "passed": False,
                    "failure": "no_collision_free_equilibrium",
                }
            )
    if best is not None and not requested_goals:
        seed = best[1]
        perturbations = qmc.Sobol(14, scramble=True, seed=72).random_base2(7) - 0.5
        for i, row in enumerate(perturbations):
            points = seed.contact_positions.copy()
            points[:2, 1:] += row[:4].reshape(2, 2) * 0.030
            points[2:, :2] += row[4:8].reshape(2, 2) * 0.035
            local = (points[:2] - plant.origin) @ plant.frame
            if not ((local[:, :2] >= plant.lower) & (local[:, :2] <= plant.upper)).all():
                continue
            pose = seed.pose.copy()
            pose[:3] += row[8:11] * [0.025, 0.025, 0.040]
            pose[3:7] = Rotation.from_euler(
                "xyz",
                rotation(seed.pose).as_euler("xyz") + row[11:] * [0.13, 0.18, 0.10],
            ).as_quat(scalar_first=True)
            candidate = eq.fit(points, seed.contact_normals, mask, pose[:7], seed.joint_positions)
            if candidate:
                trial(candidate, f"local-{i:03d}")
            if len(accepted) >= 16:
                break
    write(
        output / "configurations" / "wall_candidates.json",
        {
            "schema": SCHEMA,
            "solver_counts": dict(eq.count),
            "cases": cases,
        },
    )
    print(f"Wall holds: {len(accepted)} passed / {len(cases)} tested or rejected", flush=True)
    return accepted


def plan(plant, args):
    output = args.output
    eq = Equilibrium(plant)
    if args.wall_bank:
        holds = [
            (case, ContactConfiguration.from_dict(case["candidate"]))
            for case in read(args.wall_bank)["cases"]
            if case["passed"]
        ]
    else:
        holds = hold_candidates(plant, eq, output, read(args.goals) if args.goals else None)
    if not holds:
        print("No free-release configuration passed a terminal five-second hold.", flush=True)
        return None
    search = ReverseSearch(
        eq,
        preferred_height=args.preferred_wall_height,
        first_front=None if args.first_front is None else LEGS.index(args.first_front),
        max_wall_height_gap=args.max_wall_height_gap,
    )
    p = plant
    p.place(p.start)
    feet = p.data.geom_xpos[p.foot].copy()
    feet[:, 2] = 0
    normal = np.tile(UP, (4, 1))
    reset_fit = search.fit_stance(feet, normal, p.start)
    chosen = None
    for entry, final in holds[: args.final_attempts]:
        node = search.search([final])
        partial = node.forward_edges()
        ground = not is_wall(p, node.configuration).any()
        bridge, connected = (
            search.floor_bridge(reset_fit[0].configuration, node.configuration)
            if ground and reset_fit
            else ([], False)
        )
        print(
            f"{entry['id']}: {len(partial)} reverse edges, {len(bridge)} approach edges, "
            f"connected={connected}",
            flush=True,
        )
        candidate = {
            "schema": SCHEMA,
            "seed": args.seed,
            "leg_order": LEGS,
            "control_dt_s": p.dt,
            "physics_dt_s": p.model.opt.timestep,
            "frame": "world",
            "status": ("reset_connected_kinematic_plan" if connected else "partial_kinematic_plan"),
            "normal_reset_pose": p.start.tolist(),
            "reset_connected": connected,
            "wall_candidate_id": entry["id"],
            "preferred_wall_height_m": args.preferred_wall_height,
            "requested_first_front": args.first_front,
            "max_wall_height_gap_m": args.max_wall_height_gap,
            "validated_wall": final.to_dict(),
            "reverse_edge_count": len(partial),
            "floor_edge_count": len(bridge),
            "search_counts": dict(eq.count),
            "edges": [edge.to_dict() for edge in [*bridge, *partial]],
        }
        if chosen is None or len(candidate["edges"]) > len(chosen["edges"]):
            chosen = candidate
        if connected:
            chosen = candidate
            break
    write(output / "contact_sequences" / "plan.json", chosen)
    write(
        output / "metrics" / "planned_support_audit.json",
        audit_swing_support(plant, [Transition.from_dict(edge) for edge in chosen["edges"]]),
    )
    return chosen


def select_execution(plant, edges, args):
    # The schedule and contact tolerances are fixed across tests. Sweep time scale
    # and how strongly stance IK uses observed rather than planned body pose.
    controller_settings = (
        (True, 1.0, 0.0),
        (False, 1.0, 0.0),
        (True, 0.65, 0.0),
        (True, 1.4, 0.0),
        (False, 0.75, 0.0),
        (True, 0.75, 1.0),
        (True, 1.0, 1.0),
        (True, 1.0, 0.6),
        (True, 0.7, 0.6),
        (True, 1.3, 1.0),
        (True, 0.7, 0.85),
        (True, 0.9, 0.85),
        (True, 0.8, 0.3),
        (True, 1.0, 0.3),
        (True, 0.55, 0.15),
        (True, 0.85, 0.15),
        (True, 0.65, 0.45),
    )
    cases, best = [], None
    indices = (
        [args.controller_index]
        if args.controller_index is not None
        else list(range(min(args.execution_attempts, len(controller_settings))))
    )
    for index in indices:
        feedback, scale, stance = controller_settings[index]
        run = Execution(
            plant,
            edges,
            feedback=feedback,
            time_scale=scale,
            stance_tracking=stance,
            clearance_guard=args.clearance_guard,
        )
        rows = run.run()
        last = rows[-1]
        metrics = hold_metrics(rows, plant.dt) | {
            "status": run.status,
            "controller_index": index,
            "controller": {
                "feedback": feedback,
                "time_scale": scale,
                "stance_tracking": stance,
                "clearance_guard": args.clearance_guard,
            },
            "completed_edges": run.completed,
            "last_edge_index": last["edge_index"],
            "last_phase_index": last["phase_index"],
            "last_base_xyz_m": last["pose"][:3],
            "last_foot_force_ground_n": last["force_ground"],
            "last_foot_force_wall_n": last["force_wall"],
            "peak_wall_force_n": np.max([r["force_wall"] for r in rows], axis=0).tolist(),
            "ik_invalid_steps": run.control.ik_invalid_steps,
        }
        print(
            f"Physical rollout {len(cases)}: {run.status}, {len(run.completed)}/{len(edges)} "
            f"edges, {last['time_s']:.2f}s",
            flush=True,
        )
        cases.append(metrics)
        rank = (run.status == "success", len(run.completed), last["phase_index"] or 0, len(rows))
        if best is None or rank > best[0]:
            best = (rank, len(cases) - 1, rows)
        if run.status == "success":
            break
    _, selected, rows = best
    add_contact_timing(rows, plant.dt)
    return selected, rows, cases


def execute(args, plant, document):
    output = args.output
    if not document or not document["reset_connected"]:
        print("No connected path to execute from the standing Reset.", flush=True)
        return None
    if not np.allclose(document["normal_reset_pose"], plant.start, atol=1e-7, rtol=0):
        raise ValueError("Plan was generated from a different standing Reset; pass its seed")
    edges = [Transition.from_dict(item) for item in document["edges"]]
    selected, rows, cases = select_execution(plant, edges, args)
    chosen = cases[selected]
    write(output / "metrics" / "execution.json", {"selected": selected, "trials": cases})
    write(
        output / "contact_sequences" / "planned_events.json",
        {
            "schema": SCHEMA,
            "event_time_basis": "nominal scheduling",
            "events": planned_events(edges, plant.dt, chosen["controller"]["time_scale"]),
        },
    )
    write(
        output / "contact_sequences" / "executed_events.json",
        {
            "schema": SCHEMA,
            "event_time_basis": "observed force intervals",
            "events": actual_events(plant, rows),
        },
    )
    write(
        output / "trajectories" / "physical_execution.json.gz",
        {
            "schema": SCHEMA,
            "selected_trial": selected,
            "control_dt_s": plant.dt,
            "initial_pose": plant.start.tolist(),
            "status": chosen["status"],
            "frames": rows,
        },
    )
    final = ContactConfiguration.from_dict(document["validated_wall"])
    hold_rows = validate_hold(plant, final, 6.0)
    write(
        output / "trajectories" / "wall_release.json.gz",
        {
            "schema": SCHEMA,
            "control_dt_s": plant.dt,
            "initial_pose": final.pose.tolist(),
            "validation": "isolated_free_base_release",
            "frames": hold_rows,
        },
    )
    if args.render:
        cameras = ("side", "oblique") if args.camera == "both" else (args.camera,)
        render_result(plant, edges, rows, final, hold_rows, output, views=cameras)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "plan", "execute", "render", "preview", "view"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--goals", type=Path, help="JSON list of caller-provided contact sets")
    parser.add_argument("--wall-bank", type=Path, help="Reuse a file of validated hold candidates")
    parser.add_argument("--preferred-wall-height", type=float, default=0.15)
    parser.add_argument("--first-front", choices=LEGS[:2], help="Optional first wall contact leg")
    parser.add_argument(
        "--max-wall-height-gap",
        type=float,
        help="Optional limit when both front goals are on the wall",
    )
    parser.add_argument(
        "--clearance-guard",
        type=float,
        default=0.0,
        help="Head-to-wall clearance feedback distance during wall support",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Standing Reset seed")
    parser.add_argument("--render", action="store_true", help="Render JPG and MP4 on execute/run")
    parser.add_argument("--camera", choices=("side", "oblique", "both"), default="both")
    parser.add_argument("--execution-attempts", type=int, default=17)
    parser.add_argument(
        "--controller-index",
        type=int,
        choices=range(17),
        help="Execute one specific controller from the reproducible sweep",
    )
    parser.add_argument("--final-attempts", type=int, default=4)
    args = parser.parse_args()
    if args.execution_attempts < 1 or args.final_attempts < 1:
        parser.error("Attempt limits must be positive")
    if not np.isfinite(args.clearance_guard) or args.clearance_guard < 0:
        parser.error("Clearance guard must be finite and nonnegative")
    if args.max_wall_height_gap is not None and (
        not np.isfinite(args.max_wall_height_gap) or args.max_wall_height_gap <= 0
    ):
        parser.error("Wall height gap must be finite and positive")
    if not np.isfinite(args.preferred_wall_height) or args.preferred_wall_height <= 0:
        parser.error("Preferred wall height must be finite and positive")
    visual = args.render or args.command in ("preview", "view", "render")
    path = args.plan_file or args.output / "contact_sequences" / "plan.json"
    document = None if args.command in ("plan", "run") else read(path)
    if document and document["schema"] != SCHEMA:
        parser.error(f"Expected contact sequence schema {SCHEMA}")
    env, plant = build_plant(seed=args.seed, visual=visual)
    try:
        if args.command in ("plan", "run"):
            document = plan(plant, args)
        if args.command in ("execute", "run"):
            execute(args, plant, document)
        if args.command in ("preview", "view", "render"):
            edges = [Transition.from_dict(item) for item in document["edges"]]
            if not edges:
                parser.error("This plan has no contact transitions to display")
            if args.command == "preview":
                viewer(plant, edges)
            elif args.command == "view":
                if not document["reset_connected"]:
                    parser.error("Physical mode requires a path connected to the standing Reset")
                if not np.allclose(document["normal_reset_pose"], plant.start, atol=1e-7, rtol=0):
                    parser.error("Use the standing Reset seed used for planning")
                metrics = read(args.output / "metrics" / "execution.json")
                params = metrics["trials"][metrics["selected"]]["controller"]
                viewer(plant, edges, run=Execution(plant, edges, **params))
            else:
                data = read(args.output / "trajectories" / "physical_execution.json.gz")
                hold = read(args.output / "trajectories" / "wall_release.json.gz")
                final = ContactConfiguration.from_dict(document["validated_wall"])
                cameras = ("side", "oblique") if args.camera == "both" else (args.camera,)
                render_result(
                    plant, edges, data["frames"], final, hold["frames"], args.output, views=cameras
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
