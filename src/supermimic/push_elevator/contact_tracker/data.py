"""Build time-indexed contact instructions and physically sampled reset states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..contact_planning.cli import read, write
from ..contact_planning.configuration import ContactConfiguration
from ..contact_planning.execution import validate_hold
from ..contact_planning.plant import UP, build_plant
from ..ppo_climbing import digest
from ..scene import ROOT
from ..teacher import proprio_frame
from ..unilab.feet import go2_feet_world

SOURCE = ROOT / "results/go2_contact_planning_v1"
OUTPUT = ROOT / "results/go2_unified_contact_tracker_v1"
DT = 0.02
FLOOR, APPROACH, ADJUST, FIRST, SECOND, REFINE, HOLD = range(7)
GROUPS = ("flat", "autonomous", "transition_rsi", "hold_rsi")
PHASES = (
    "gait",
    "approach_stop",
    "ground_adjustment",
    "first_wall",
    "second_wall",
    "wall_adjustment",
    "hold",
)
FRAME_FIELDS = (
    "anchor",
    "normal",
    "desired",
    "next_position",
    "next_normal",
    "next_time",
    "valid",
    "swing_mask",
    "age",
    "stage",
    "gate",
    "deadline",
)


def foot_points(feet, normal, radius, origin):
    point = feet - radius[..., None] * normal
    surface = np.where((normal[..., :1] < -0.5), origin, 0.0)
    return point - ((point - surface) * normal).sum(-1, keepdims=True) * normal


def flatten_trace(rows, plant):
    state = np.array([row["pose"] + row["velocity"] for row in rows])
    target = np.array([row["target"] for row in rows])
    target += np.array([row["total_actuator_bias_nm"] for row in rows]) / plant.kp
    return {
        "state": state,
        "target": target,
        "feet": np.array([row["feet"] for row in rows]),
        "surface_force": np.array([row["contact_force_world_by_surface"] for row in rows]),
    }


def histories(trace, plant):
    target = trace["target"]
    lo, hi = plant.command_limits.T
    action = (target - (lo + hi) / 2) / ((hi - lo) / 2)
    state = torch.from_numpy(trace["state"].astype(np.float32))
    frame = proprio_frame(
        state,
        plant.task.default.cpu(),
        torch.from_numpy(action).float(),
        torch.zeros_like(state[:, 7:19]),
    ).numpy()
    return np.stack(
        [frame[np.maximum(0, np.arange(len(frame)) + offset)] for offset in range(-4, 1)], axis=1
    )


def hindsight(anchor, normal, desired, stage, gate, deadline):
    """Keep observed contact edges intact. An airborne leg sees its next touchdown."""
    length = len(desired)
    times = np.arange(length)
    onset = desired.copy()
    onset[1:] &= (
        ~desired[:-1] | (anchor[1:] != anchor[:-1]).any(-1) | (normal[1:] != normal[:-1]).any(-1)
    )
    next_onset = np.full(4, length)
    last_change = np.full(4, -1000)
    index = np.empty((length, 4), dtype=int)
    for i in range(length - 1, -1, -1):
        index[i] = next_onset
        next_onset = np.where(onset[i], i, next_onset)
    age = np.empty_like(index)
    for i in range(length):
        changed = onset[i] | (~desired[i] & desired[max(0, i - 1)])
        last_change = np.where(changed, i, last_change)
        age[i] = i - last_change
    valid = (index < length) | desired
    future = np.where(index < length, index, times[:, None])
    legs = np.arange(4)
    return {
        "anchor": anchor,
        "normal": normal,
        "desired": desired,
        "next_position": anchor[future, legs],
        "next_normal": normal[future, legs],
        "next_time": np.where(index < length, index - times[:, None], 0),
        "valid": valid,
        "swing_mask": ~desired & valid,
        "age": age,
        "stage": stage,
        "gate": gate,
        "deadline": deadline,
    }


def measured_floor(trace, group, offset, stop_at=None):
    force = trace["surface_force"][:, 0, :, 2]
    desired = force > 0.1
    # First frame of each measured stance supplies its world anchor.
    points = trace["feet"].copy()
    points[..., :2] += offset
    points[..., 2] = 0
    anchors = points.copy()
    for i in range(1, len(points)):
        same = desired[i] & desired[i - 1]
        anchors[i, same] = anchors[i - 1, same]
    frames = [
        (p, np.broadcast_to(UP, (4, 3)), d, FLOOR, 0, 0)
        for p, d in zip(anchors, desired, strict=True)
    ]
    if group == 0 or stop_at is not None:
        # Final reset-to-stop target is the settled physical footprint.
        p = points[-20:].mean(0)
        frames.extend([(p, np.broadcast_to(UP, (4, 3)), np.ones(4, bool), APPROACH, 0, 0)] * 30)
        frames[-1] = (*frames[-1][:4], 1, 100)
    return frames


def add_wall(frames, edges, start):
    """Reuse the last ground placements and wall edges from the V1 graph."""
    current = frames[-1][0].copy()
    normals = frames[-1][1].copy()
    all_on = np.ones(4, bool)
    for edge in edges[start:]:
        leg = edge["swing_leg"]
        if leg < 0:
            continue
        end = edge["end"]
        point = np.array(end["contact_positions"][leg])
        normal = np.array(end["contact_normals"][leg])
        wall_count = int((normals[:, 0] < -0.5).sum())
        on_wall = normal[0] < -0.5
        stage = (FIRST + wall_count) if on_wall else ADJUST
        if np.linalg.norm(point - current[leg]) < 0.055 and not on_wall:
            continue
        frames.extend([(current, normals, all_on, stage, 0, 0)] * 9)
        swing = all_on.copy()
        swing[leg] = False
        frames.extend([(current, normals, swing, stage, 0, 0)] * (30 if on_wall else 18))
        current, normals = current.copy(), normals.copy()
        current[leg], normals[leg] = point, normal
        frames.extend([(current, normals, all_on, stage, 0, 0)] * 10)
        frames.append((current, normals, all_on, stage, 1, 90))
    frames.append((current, normals, all_on, HOLD, 2, 375))


def collect_loco(checkpoint):
    from ..terrain_cli import policy_loader
    from ..unilab.env import RslGo2Env, make_env

    specs = [
        (f"forward_{speed:.2f}_stop", (speed, 0.0, 0.0), ramp, 1.0)
        for speed in (0.25, 0.38, 0.52, 0.65)
        for ramp in (1.2, 1.8, 2.4)
    ]
    specs += [
        (name, cmd, 2.6, 0.65)
        for name, cmd in (
            ("backward", (-0.28, 0.0, 0.0)),
            ("left", (0.0, 0.24, 0.0)),
            ("right", (0.0, -0.24, 0.0)),
            ("yaw", (0.0, 0.0, 0.45)),
            ("forward_continuous", (0.55, 0.0, 0.0)),
        )
    ]
    n = len(specs)
    env = make_env(
        backend_type="mujoco",
        phase="loco",
        num_envs=n,
        full_start=True,
        fixed_command=(0.0, 0.0, 0.0),
        sim_dt=0.002,
    )
    try:
        env.reset()
        vector = RslGo2Env(env)
        actor = policy_loader(legacy=True)(vector, checkpoint)
        task = env.task
        traces = []
        initial = task.pose_state()
        for i in range(250):
            t = i * DT
            command = []
            for name, velocity, cruise, brake in specs:
                scale = min(1.0, max(0.0, (t - 0.35) / 0.35))
                if name != "forward_continuous":
                    scale *= max(0.0, min(1.0, (0.70 + cruise + brake - t) / brake))
                command.append(np.asarray(velocity) * scale)
            task.command.copy_(torch.as_tensor(np.array(command), dtype=torch.float32))
            obs = vector.get_observations()
            obs["task"][:, :3] = task.command
            _, _, done, _ = vector.step(actor(obs))
            if done.any():
                raise RuntimeError("Historical Loco fell or timed out while collecting")
            state = task.pose_state()
            feet, _ = go2_feet_world(state)
            traces.append(
                {
                    "state": state.numpy().copy(),
                    "target": task.previous_target.numpy().copy(),
                    "feet": feet.numpy().copy(),
                    "surface_force": task.contact_force.numpy().copy(),
                    "command": task.command.numpy().copy(),
                }
            )
        full = {key: np.stack([frame[key] for frame in traces], axis=1) for key in traces[0]}
        return specs, initial.numpy(), full
    finally:
        env.close()


def takeover(plant, trace, index, wall, steps, hold_target=None):
    """Replay logged equivalent commands in a free-base, pure position-PD plant."""
    plant.place(trace["state"][index, :19])
    plant.data.qvel[:18] = trace["state"][index, 19:]
    import mujoco as mj

    mj.mj_forward(plant.model, plant.data)
    for j in range(index + 1, index + steps + 1):
        target = trace["target"][index if hold_target is not None else j]
        if plant.step(target):
            return False
        force = plant.contact_forces()
        if (force[1, wall] @ plant.normal < 2.5).any():
            return False
        if hold_target is not None and (force[0, ~wall, 2] <= 0.1).any():
            return False
        state = np.r_[plant.data.qpos[:19], plant.data.qvel[:18]]
        if np.max(np.abs(state[:3] - trace["state"][min(j, len(trace["state"]) - 1), :3])) > 0.04:
            return False
        if hold_target is not None:
            velocity = go2_feet_world(torch.tensor(state[None], dtype=torch.float64))[1][0].numpy()
            axis = np.where(wall[:, None], plant.normal, UP)
            tangent = velocity - (velocity * axis).sum(-1, keepdims=True) * axis
            feet = plant.data.geom_xpos[plant.foot]
            error = np.linalg.norm(feet - plant.radius[:, None] * axis - hold_target, axis=-1)
            if (
                np.linalg.norm(tangent, axis=-1).max() >= 0.08
                or np.linalg.norm(state[19:22]) >= 0.10
                or np.linalg.norm(state[22:25]) >= 0.45
                or error.max() >= 0.076
            ):
                return False
    return True


def add_reset(resets, sequence, group, index, state, target, history):
    resets.append((sequence, group, index, state, target, history))


@torch.inference_mode()
def build(checkpoint, output):
    specs, initial, expert = collect_loco(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "loco_rollouts.npz",
        **expert,
        initial_state=initial,
        names=np.array([s[0] for s in specs]),
    )
    env, plant = build_plant()
    sequences, resets, labels, join_errors = [], [], [], []
    lo, hi = plant.command_limits.T
    plan = read(SOURCE / "contact_sequences/plan.json")
    alternate = read(SOURCE / "contact_sequences/alternatives/fr.json")
    edges = plan["edges"]
    first = next(
        i
        for i, edge in enumerate(edges)
        if np.array(edge["end"]["contact_normals"])[:, 0].min() < -0.5
    )
    base_pose = np.array(plan["normal_reset_pose"])
    floor_metrics = []
    for i, (name, _, _, _) in enumerate(specs):
        trace = {key: value[i] for key, value in expert.items()}
        history = histories(trace, plant)
        desired = trace["surface_force"][:, 0, :, 2] > 0.1
        airborne = ~desired
        diagonal = (desired.sum(axis=1) == 2) & (
            (desired[:, 0] & desired[:, 3]) | (desired[:, 1] & desired[:, 2])
        )
        floor_metrics.append(
            {
                "name": name,
                "diagonal_fraction": float(diagonal.mean()),
                "pair_air_fraction": [
                    float((airborne[:, a] & airborne[:, b]).mean()) for a, b in ((0, 3), (1, 2))
                ],
            }
        )
        offset = np.array([-4.0, float(base_pose[1])])
        frames = measured_floor(trace, 0, offset)
        if name == "forward_continuous":
            frames = frames[: len(trace["state"])]
            frames[-1] = (*frames[-1][:4], 3, 0)
        seq = len(sequences)
        sequences.append(frames)
        labels.append(name)
        standing = initial[i].copy()
        standing[:2] += offset
        add_reset(resets, seq, 0, 0, standing, plant.task.default.numpy(), history[0] * 0)
        for j in range(45, 185, 20):
            state = trace["state"][j].copy()
            state[:2] += offset
            add_reset(resets, seq, 0, j, state, trace["target"][j], history[j])
        if not name.startswith("forward_0"):
            continue
        stop = trace["feet"][-20:].mean(0)
        for route in (plan, alternate):
            local_edges = route["edges"]
            first_wall = next(
                k
                for k, e in enumerate(local_edges)
                if np.array(e["end"]["contact_normals"])[:, 0].min() < -0.5
            )
            start_edge = first_wall - 4
            join = np.asarray(local_edges[start_edge]["start"]["contact_positions"])
            offset = (join[:, :2] - stop[:, :2]).mean(0)
            # The expert stops with staggered forefeet. Reserve clearance for
            # its leading foot across the full measured braking trace.
            offset[0] = min(offset[0], -0.13 - trace["feet"][..., 0].max())
            frames = measured_floor(trace, 1, offset, stop_at=True)
            join_errors.append(np.linalg.norm(frames[-1][0] - join, axis=-1).tolist())
            seq = len(sequences)
            # Retain recent V1 single-foot transfers, then explicitly align any
            # foot left unmatched by those edges before asking it to bear on the wall.
            reference = local_edges[first_wall]["start"]
            changed = {edge["swing_leg"] for edge in local_edges[start_edge:first_wall]}
            adjustments = [
                {"swing_leg": leg, "end": reference} for leg in (2, 3, 0, 1) if leg not in changed
            ]
            add_wall(
                frames,
                local_edges[:first_wall] + adjustments + local_edges[first_wall:],
                start_edge,
            )
            sequences.append(frames)
            labels.append(name + "_" + route["requested_first_front"])
            standing = initial[i].copy()
            standing[:2] += offset
            add_reset(resets, seq, 1, 0, standing, plant.task.default.numpy(), history[0] * 0)

    verified = {"wall_hold_candidates": 0, "transition_rejected": 0, "hold_rejected": 0}
    for name in ("physical_execution", "guarded_second_swing"):
        rows = read(SOURCE / f"trajectories/{name}.json.gz")["frames"]
        trace = flatten_trace(rows, plant)
        history = histories(trace, plant)
        for j in range(8, len(rows) - 8, 4):
            row = rows[j]
            edge = int(row["edge_index"])
            if not first - 2 <= edge <= first + 1 or row["collision_latched"] or row["fallen"]:
                continue
            wall = np.asarray(row["force_wall"]) >= 2.5
            ground = np.asarray(row["force_ground"]) > 0.1
            if wall.sum() > 1 or not (wall | ground).all() or max(row["slip"]) > 0.18:
                continue
            if not (
                (trace["target"][j - 4 : j + 6] >= lo) & (trace["target"][j - 4 : j + 6] <= hi)
            ).all() or not takeover(plant, trace, j, wall, 5):
                verified["transition_rejected"] += 1
                continue
            normals = np.where(wall[:, None], plant.normal, UP)
            points = foot_points(trace["feet"][j], normals, plant.radius, plant.origin)
            stage = FIRST if wall.any() else APPROACH
            frames = [(points, normals, np.ones(4, bool), stage, 0, 0)] * 15
            add_wall(frames, edges, first + 1 if wall.any() else min(edge, first))
            seq = len(sequences)
            sequences.append(frames)
            labels.append(f"{name}_{j}_{'one_front' if wall.any() else 'pre_contact'}")
            add_reset(resets, seq, 2, 0, trace["state"][j], trace["target"][j], history[j])

    hold_original, hold_relabel, hold_cases, hold_initial = [], [], [], []
    for case in read(SOURCE / "configurations/wall_candidates.json")["cases"]:
        if not case["passed"]:
            continue
        configuration = ContactConfiguration.from_dict(case["candidate"])
        rows = validate_hold(plant, configuration, 6.0, mode="offset")
        trace = flatten_trace(rows, plant)
        history = histories(trace, plant)
        verified["wall_hold_candidates"] += 1
        normals = configuration.contact_normals
        points_world = foot_points(trace["feet"], normals, plant.radius, plant.origin)
        for j in range(4, len(rows) - 250):
            if not rows[j]["stable"]:
                continue
            window = points_world[j : j + 251]
            central = (window.max(0) + window.min(0)) / 2
            representative = np.linalg.norm(window - central, axis=(1, 2)).argmin()
            points = window[representative]
            if (
                not all(row["stable"] for row in rows[j : j + 251])
                or not (
                    (trace["target"][j - 4 : j + 1] >= lo) & (trace["target"][j - 4 : j + 1] <= hi)
                ).all()
                or not takeover(
                    plant, trace, j, np.array([1, 1, 0, 0], bool), 250, hold_target=points
                )
            ):
                verified["hold_rejected"] += 1
                continue
            seq = len(sequences)
            sequences.append([(points, normals, np.ones(4, bool), HOLD, 2, 375)])
            labels.append(f"wall_candidate_{case['id']}_{j}")
            add_reset(resets, seq, 3, 0, trace["state"][j], trace["target"][j], history[j])
            hold_original.append(configuration.contact_positions)
            hold_relabel.append(points)
            hold_initial.append(points_world[j])
            hold_cases.append(case["id"])
            if hold_cases.count(case["id"]) >= 5:
                break
    env.close()

    tracks = [
        hindsight(*(np.asarray(column) for column in zip(*frames, strict=True)))
        for frames in sequences
    ]
    width = max(map(len, sequences))
    packed = {
        key: np.stack(
            [value[key][np.minimum(np.arange(width), len(value[key]) - 1)] for value in tracks]
        )
        for key in FRAME_FIELDS
    }
    seq, group, frame, state, target, history = map(np.asarray, zip(*resets, strict=True))
    # Rebuild a physically correct repeated history at normal stationary resets.
    normal = (frame == 0) & (group < 2)
    q = torch.from_numpy(state[normal].astype(np.float32))
    default = plant.task.default.cpu()
    normalized = torch.from_numpy(
        ((target[normal] - (lo + hi) / 2) / ((hi - lo) / 2)).astype(np.float32)
    )
    history[normal] = proprio_frame(q, default, normalized, torch.zeros_like(normalized))[:, None]
    offsets = np.linalg.norm(np.asarray(hold_original) - np.asarray(hold_relabel), axis=-1)
    np.savez_compressed(
        output / "contact_data.npz",
        **packed,
        lengths=np.array(list(map(len, sequences))),
        labels=np.asarray(labels),
        reset_sequence=seq,
        reset_group=group,
        reset_frame=frame,
        reset_state=state,
        reset_target=target,
        reset_history=history,
        hold_original=hold_original,
        hold_relabel=hold_relabel,
        hold_initial=hold_initial,
        hold_cases=hold_cases,
    )
    write(
        output / "data_summary.json",
        {
            "control_dt_s": DT,
            "expert_checkpoint_sha256": digest(checkpoint),
            "loco_rollouts": floor_metrics,
            "sequence_count": len(sequences),
            "reset_counts": dict(
                zip(GROUPS, np.bincount(group, minlength=4).tolist(), strict=True)
            ),
            "join_foot_errors_m": join_errors,
            "hold_relabel_error_mean_m": offsets.mean(0).tolist(),
            "hold_relabel_error_max_m": offsets.max(0).tolist(),
            **verified,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
