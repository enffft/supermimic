"""Audit initial world targets and the first physical transfers without using training resets."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from supermimic.push_elevator.contact_planning.cli import read
from supermimic.push_elevator.contact_planning.execution import Execution
from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES, make_plant, plan_ground_bridge
from supermimic.push_elevator.ppo_climbing import ClimbingVector
from supermimic.push_elevator.unilab.feet import go2_feet_world


def starts(cfg, bank, sequences):
    results = {}
    for slope, sequence in zip(SLOPES, sequences["slopes"], strict=True):
        env, plant = make_plant(slope, cfg)
        try:
            rows = []
            targets = sequence["nodes"]
            base_x = np.asarray([node["pose"][0] for node in targets])
            for distance in np.linspace(*cfg["stand_distance_m"], 65):
                state = np.array(bank["standing_pose"])
                state[0] = -distance
                plant.place(state)
                feet = plant.data.geom_xpos[plant.foot].copy()
                found = np.flatnonzero(base_x > state[0] + cfg["sequence"]["nearest_ahead_m"])
                index = int(found[0] if len(found) else len(targets) - 1)
                centers = np.array(targets[index]["position"]) + np.array([0, 0, plant.radius[0]])
                error = centers - feet
                q, legal = plant.ik.solve(
                    state[:3],
                    Rotation.from_quat(state[3:7], scalar_first=True).as_matrix(),
                    centers,
                    state[7:],
                )
                q = q.reshape(-1)
                margin = np.minimum(q - plant.command_limits[:, 0], plant.command_limits[:, 1] - q)
                rows.append(
                    {
                        "distance_m": float(distance),
                        "active_index": index,
                        "feet_world": feet.tolist(),
                        "target_centers_world": centers.tolist(),
                        "error_xyz_m": error.tolist(),
                        "error_m": np.linalg.norm(error, axis=-1).tolist(),
                        "feet_outside_tolerance": int(
                            (
                                np.linalg.norm(error, axis=-1) > cfg["sequence"]["foot_tolerance_m"]
                            ).sum()
                        ),
                        "feet_move_over_4cm_x": int((abs(error[:, 0]) > 0.04).sum()),
                        "target_base_dx_m": float(base_x[index] - state[0]),
                        "fixed_base_ik_all_reachable": bool(legal.all()),
                        "fixed_base_command_margin_rad": float(margin.min()),
                        "fixed_base_residual_max_rad": float(abs(q - plant.offset).max()),
                        "standing_ground_geometry_valid": bool(
                            (
                                (feet[:, 2] - plant.radius >= -0.005)
                                & (feet[:, 2] - plant.radius <= 0.003)
                                & (feet[:, 0] < 0)
                            ).all()
                        ),
                    }
                )
            results[slope] = {
                "start_index_histogram": dict(Counter(r["active_index"] for r in rows)),
                "feet_outside_tolerance_histogram": dict(
                    Counter(r["feet_outside_tolerance"] for r in rows)
                ),
                "all_reachable": sum(r["fixed_base_ik_all_reachable"] for r in rows),
                "joint_command_margin_nonnegative": sum(
                    r["fixed_base_command_margin_rad"] >= 0 for r in rows
                ),
                "rows": rows,
            }
        finally:
            env.close()
    return results


def planned_commands(cfg, bank, mode):
    env, plant = make_plant(20, cfg)
    try:
        start, _, edges = plan_ground_bridge(plant, cfg, bank)
        plant.start = start
        # First edge is a body shift, followed by the three transfers to G3.
        execution = Execution(plant, edges[:4], time_scale=0.55, hold_s=1)
        execution.control.torque_mode = mode
        if mode == "offset":
            plant.command_limits[:, 0] = np.maximum(
                plant.command_limits[:, 0], plant.offset - cfg["action_scale_rad"]
            )
            plant.command_limits[:, 1] = np.minimum(
                plant.command_limits[:, 1], plant.offset + cfg["action_scale_rad"]
            )
        while execution.status == "running" and execution.index < len(execution.edges):
            execution.step()
        rows = execution.rows
        return {
            "status": execution.status,
            "completed_edges": execution.completed,
            "rows": rows,
            "swing_legs": [edge.swing_leg for edge in execution.edges],
        }
    finally:
        env.close()


@torch.inference_mode()
def evaluate_pd(cfg, commands, cut, *, initial_only=False):
    cfg = {**cfg, "stand_distance_m": [0.725, 0.725]}
    if initial_only:
        cfg["sequence"] = {**cfg["sequence"], "initial_single_foot_command": True}
    env = ppo.build_env(cfg, num_envs=1, backend="mujoco")
    try:
        task = env.task
        vector = ClimbingVector(env)
        previous = task.reward_sums[0].clone()
        steady = task.default.clone()
        initial = task.pose_state().clone()
        rows = []
        for i in range(env.max_episode_length):
            if i < cut:
                steady = torch.as_tensor(commands[i]["target"], dtype=task.default.dtype)
            encoded = task.targets.encode(steady[None])
            encoded = encoded.clamp(-1, 1)
            _, _, done, _ = vector.step(encoded)
            row_sum = task.reward_sums[0].clone()
            state = task.current_state
            # Auto-reset may clear contact forces after the terminal frame.
            ground, _ = task.contact_status()
            feet, velocity = go2_feet_world(state)
            rows.append(
                {
                    "time_s": (i + 1) * task.dt,
                    "forward_m": float(state[0, 0] - initial[0, 0]),
                    "foot_z_m": feet[0, :, 2].tolist(),
                    "feet_world": feet[0].tolist(),
                    "ground_load_n": ground[0].tolist(),
                    "slip_mps": velocity[0, :, :2].norm(dim=-1).tolist(),
                    "power_w": float((task.torque[0] * state[0, 25:]).abs().sum()),
                    "target_rad": task.targets.decode(encoded)[0].tolist(),
                    "active_index": int(task.active_index[0]) if not done.item() else None,
                    "reached_index": int(task.reached_index[0]) if not done.item() else None,
                    "reward": dict(
                        zip(task.reward_names, (row_sum - previous).tolist(), strict=True)
                    ),
                    "planned_phase": commands[i]["phase_index"] if i < cut else None,
                    "planned_edge": commands[i]["edge_index"] if i < cut else None,
                    "collision": bool(task.ended_collision[0]),
                }
            )
            previous = row_sum
            if done.item():
                break
        ret = sum(
            sum(row["reward"].values()) * cfg["ppo"]["gamma"] ** i for i, row in enumerate(rows)
        )
        return {
            "steps": len(rows),
            "command_steps": cut,
            "discounted_return": ret,
            "real_visit_count": int(task.node_visit_counts.sum()),
            "captured_snapshots": int(task.pspi.count.sum()),
            "collision": any(row["collision"] for row in rows),
            "maximum_forward_m": max(row["forward_m"] for row in rows),
            "rows": rows,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ppo.SETTINGS)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    bank = read(ppo.data_path(cfg))
    sequences = read(ppo.ROOT / cfg["ground_sequences"])
    result = {"starts": starts(cfg, bank, sequences)}
    explicit = planned_commands(cfg, bank, "explicit")
    offset = planned_commands(cfg, bank, "offset")
    result["controller"] = {"explicit": explicit, "offset": offset}
    commands = offset["rows"]
    # All branch tests restart at exactly the same nominal standing state.
    cut_b = next((i for i, r in enumerate(commands) if r["edge_index"] == 1), len(commands))
    cut_c = next(
        (
            i + 1
            for i, r in enumerate(commands)
            if r["edge_index"] == 1
            and r["phase_index"] == 1
            and max(r["feet"][leg][2] for leg in range(4)) > 0.035
        ),
        cut_b,
    )
    cut_d = next(
        (i for i, r in enumerate(commands) if r["edge_index"] == 1 and r["phase_index"] == 2), cut_c
    )
    cut_e = next((i for i, r in enumerate(commands) if r["edge_index"] == 2), len(commands))
    cuts = {
        "A_stand": 0,
        "B_body_shift": cut_b,
        "C_lift": cut_c,
        "D_swing_end": cut_d,
        "E_first_transfer": cut_e,
        "F_initial_spatial_goal": len(commands),
    }
    result["position_pd"] = {key: evaluate_pd(cfg, commands, cut) for key, cut in cuts.items()}
    result["single_foot_PD"] = {
        key: evaluate_pd(cfg, commands, cuts[key], initial_only=True)
        for key in ("A_stand", "C_lift", "E_first_transfer")
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.suffix == ".gz":
        with gzip.open(args.output, "wt") as stream:
            json.dump(result, stream, allow_nan=False)
    else:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
