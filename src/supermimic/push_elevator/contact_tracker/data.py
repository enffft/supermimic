"""Pack ordered 90-degree contact events and verified physical reset states."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from ..contact_planning.cli import read, write
from ..contact_planning.execution import Execution
from ..contact_planning.plant import UP, build_plant
from ..contact_planning.transition import Transition
from ..scene import CONFIGS, ROOT
from ..teacher import proprio_frame

SOURCE = ROOT / "results/go2_contact_planning_v1"
ARCHIVE = ROOT / "results/go2_unified_contact_tracker_v1"
OUTPUT = ROOT / "results/go2_mani_contact_tracker"
GROUPS = ("autonomous", "transition_rsi", "single_front_rsi", "hold_rsi")
APPROACH, ADJUST, FIRST, SECOND, REFINE, HOLD = range(6)
PHASES = ("approach", "ground_adjustment", "first_wall", "second_wall", "wall_adjustment", "hold")
EVENT_FIELDS = ("position", "normal", "move", "duration", "stage", "source_edge")


def sole_points(feet, normal, radius, origin):
    sole = feet - radius[..., None] * normal
    surface = np.where(normal[..., :1] < -0.5, origin, 0.0)
    return sole - ((sole - surface) * normal).sum(-1, keepdims=True) * normal


def physical_trace(rows, plant):
    return {
        "state": np.asarray([row["pose"] + row["velocity"] for row in rows]),
        "target": np.asarray([row["target"] for row in rows])
        + np.asarray([row["total_actuator_bias_nm"] for row in rows]) / plant.kp,
        "feet": np.asarray([row["feet"] for row in rows]),
        "force": np.asarray([row["contact_force_world_by_surface"] for row in rows]),
    }


def event_sequence(edges, first):
    """Keep every contact change in order. Edge zero only changes the reference body pose."""
    events = []
    for index in range(1, len(edges)):
        edge = edges[index]
        leg = edge["swing_leg"]
        if leg < 0:
            continue
        stage = APPROACH if index < first - 4 else min(REFINE, ADJUST + max(0, index - first + 1))
        events.append(
            (
                edge["end"]["contact_positions"],
                edge["end"]["contact_normals"],
                np.arange(4) == leg,
                sum(edge["seconds"]),
                stage,
                index,
            )
        )
    events.append(
        (
            edges[-1]["end"]["contact_positions"],
            edges[-1]["end"]["contact_normals"],
            np.zeros(4, bool),
            0.0,
            HOLD,
            len(edges),
        )
    )
    return events


def place_with_target(plant, state, target):
    plant.place(state[:19])
    plant.data.qvel[:18] = state[19:]
    plant.data.ctrl[:] = target[plant.order]
    mj.mj_forward(plant.model, plant.data)


def takeover(plant, trace, index, wall):
    """Require a near-term pure position-PD takeover of logged equivalent commands."""
    state = trace["state"][index]
    place_with_target(plant, state, trace["target"][index])
    for j in range(index + 1, index + 6):
        if plant.step(trace["target"][j]):
            return False
        if (plant.contact_forces()[1, wall] @ plant.normal < 2.5).any():
            return False
        if np.max(np.abs(plant.data.qpos[:3] - trace["state"][j, :3])) > 0.04:
            return False
    return True


def pack(sequences):
    width = max(map(len, sequences))
    return {
        key: np.asarray(
            [[seq[min(i, len(seq) - 1)][column] for i in range(width)] for seq in sequences]
        )
        for column, key in enumerate(EVENT_FIELDS)
    }


@torch.inference_mode()
def build(config, output):
    cfg = yaml.safe_load(config.read_text())
    scale = float(cfg["action_scale_rad"])
    output.mkdir(parents=True, exist_ok=True)
    env, plant = build_plant()
    hold_events, labels, resets = [], [], []
    stats = {"routes": {}, "held_action_ranges": {}}
    lo, hi = plant.command_limits.T
    default = plant.task.default.cpu()
    default_np = default.numpy()

    def add_reset(
        route, group, cursor, label, state, target, proprio_history, position, normal, force
    ):
        if group == 3:
            hold_events.append([(position, normal, np.zeros(4, bool), 0.0, HOLD, -1)])
        labels.append(label)
        resets.append(
            (group, route, cursor, state, target, proprio_history, position, normal, force)
        )

    def history(states, targets):
        action = torch.tensor((targets - default_np) / scale, dtype=torch.float32)
        return proprio_frame(
            torch.tensor(states, dtype=torch.float32), default, action, torch.zeros_like(action)
        ).numpy()

    def covered(targets):
        return ((targets >= lo) & (targets <= hi) & (np.abs(targets - default_np) <= scale)).all(
            axis=-1
        )

    def measure_range(name, target):
        stats["held_action_ranges"][name] = {
            "targets": len(target),
            "max_residual_rad": float(np.abs(target - default_np).max()),
            "max_residual_by_joint_rad": np.abs(target - default_np).max(axis=0).tolist(),
            "outside_joint_range": int((~((target >= lo) & (target <= hi)).all(axis=-1)).sum()),
        }

    try:
        plans = [
            read(SOURCE / "contact_sequences" / name)
            for name in ("plan.json", "alternatives/fr.json")
        ]
        first_edges = [
            next(
                i
                for i, e in enumerate(p["edges"])
                if e["end"]["contact_normals"][e["swing_leg"]][0] < -0.5
            )
            for p in plans
        ]
        route_events = [
            event_sequence(p["edges"], first) for p, first in zip(plans, first_edges, strict=True)
        ]

        for route, (plan, first) in enumerate(zip(plans, first_edges, strict=True)):
            side = plan["requested_first_front"]
            edges = plan["edges"]
            if not np.allclose(plant.start, plan["normal_reset_pose"], atol=1e-7, rtol=0):
                raise ValueError("The physical standing reset differs from the planned reset")
            state = np.r_[plant.start, np.zeros(18)]
            initial = edges[0]["start"]
            place_with_target(plant, state, default_np)
            add_reset(
                route,
                0,
                0,
                side + "_standing",
                state,
                default_np,
                np.repeat(history(state[None], default_np[None]), 5, axis=0),
                initial["contact_positions"],
                initial["contact_normals"],
                plant.contact_forces(),
            )
            if route == 0:
                rows = read(SOURCE / "trajectories/physical_execution.json.gz")["frames"]
            else:
                # Reproduce exactly the archived FR trial once to recover its reset snapshots.
                trials = read(SOURCE / "metrics/route_comparison/fr.json")
                archived = trials["trials"][trials["selected"]]
                runner = Execution(
                    plant, [Transition.from_dict(edge) for edge in edges], **archived["controller"]
                )
                rows = runner.run()
                if runner.status != archived["status"] or len(runner.completed) != len(
                    archived["completed_edges"]
                ):
                    raise RuntimeError("Archived FR physical trial did not reproduce")
            trace = physical_trace(rows, plant)
            clean = np.asarray([not r["fallen"] and not r["collision_latched"] for r in rows])
            measure_range(side + "_physical_execution", trace["target"][clean])
            frame = history(trace["state"], trace["target"])
            picks = {1: [], 2: []}
            for j in range(8, len(rows) - 5, 4):
                row = rows[j]
                edge = int(row["edge_index"])
                if not clean[j] or not first - 2 <= edge <= first + 1:
                    continue
                wall = np.asarray(row["force_wall"]) >= 2.5
                ground = np.asarray(row["force_ground"]) > 0.1
                if wall.sum() > 1 or not (wall | ground).all() or max(row["slip"]) >= 0.18:
                    continue
                if not covered(trace["target"][j - 4 : j + 6]).all():
                    continue
                if not takeover(plant, trace, j, wall):
                    continue
                normal = np.where(wall[:, None], plant.normal, UP)
                point = sole_points(trace["feet"][j], normal, plant.radius, plant.origin)
                cursor = edge
                group = 1
                if wall.any():
                    wall_leg = int(np.flatnonzero(wall).item())
                    if wall_leg != edges[first]["swing_leg"]:
                        continue
                    first_point = np.asarray(edges[first]["end"]["contact_positions"])[wall_leg]
                    if np.linalg.norm(point[wall_leg] - first_point) > cfg["position_tolerance_m"]:
                        continue
                    cursor, group = first + 1, 2
                elif edge > first:
                    continue
                picks[group].append((cursor - 1, j, point, normal))

            stats["routes"][side] = {"planned_contact_events": len(route_events[route]) - 1}
            for group, candidates in picks.items():
                stats["routes"][side][GROUPS[group]] = len(candidates)
                for cursor, j, point, normal in candidates:
                    add_reset(
                        route,
                        group,
                        cursor,
                        f"{side}_{GROUPS[group]}_{j}",
                        trace["state"][j],
                        trace["target"][j],
                        frame[j - 4 : j + 1],
                        point,
                        normal,
                        trace["force"][j, :2],
                    )

        with np.load(ARCHIVE / "contact_data.npz", allow_pickle=False) as old:
            rows = old["reset_group"] == 3
            prior = old["reset_history"][rows].copy()
            physical = (lo + hi) / 2 + (hi - lo) / 2 * prior[..., -12:]
            # Save the original physical command independently of historical rounding.
            physical[:, -1] = old["reset_target"][rows]
            measure_range("five_second_hold_rsi", physical.reshape(-1, 12))
            if not covered(physical).all():
                raise ValueError(
                    "A verified hold position target is outside the new residual contract"
                )
            prior[..., -12:] = (physical - default_np) / scale
            state = old["reset_state"][rows]
            seq = old["reset_sequence"][rows]
            for i, point in enumerate(old["hold_relabel"]):
                place_with_target(plant, state[i], physical[i, -1])
                add_reset(
                    -1,
                    3,
                    0,
                    str(old["labels"][seq[i]]),
                    state[i],
                    physical[i, -1],
                    prior[i],
                    point,
                    old["normal"][seq[i], 0],
                    plant.contact_forces(),
                )
            hold_reference = {
                k: old[k].copy() for k in ("hold_original", "hold_relabel", "hold_initial")
            }
    finally:
        env.close()

    stats["action_scale_rad"] = scale
    stats["max_safe_residual_rad"] = max(
        d["max_residual_rad"] for d in stats["held_action_ranges"].values()
    )
    if scale < stats["max_safe_residual_rad"]:
        raise ValueError(f"Action scale is smaller than measured 90-degree motions: {stats}")
    group, route, cursor, state, target, prior, anchors, normals, force = map(
        np.asarray, zip(*resets, strict=True)
    )
    stats["reset_counts"] = dict(
        zip(GROUPS, np.bincount(group, minlength=len(GROUPS)).tolist(), strict=True)
    )
    if not all(stats["routes"][side][name] for side in ("FL", "FR") for name in GROUPS[1:3]):
        raise ValueError(f"Missing verified RSI for one of the routes: {stats}")

    # Many archived snapshots share an identical sequence. Store it once per route.
    unique = route_events + hold_events
    seq = route.copy()
    seq[group == 3] = np.arange(2, len(unique))
    np.savez_compressed(
        output / "contact_data.npz",
        **pack(unique),
        lengths=np.array(list(map(len, unique))),
        labels=np.asarray(labels),
        reset_sequence=seq,
        reset_group=group,
        reset_route=route,
        reset_cursor=cursor,
        reset_state=state,
        reset_history=prior,
        reset_anchor=anchors,
        reset_normal=normals,
        reset_target=target,
        reset_force=force,
        action_scale_rad=scale,
        **hold_reference,
    )
    write(output / "data_summary.json", stats)
    print(stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIGS / "ppo_contact_tracker.yaml")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.config, args.output)


if __name__ == "__main__":
    main()
