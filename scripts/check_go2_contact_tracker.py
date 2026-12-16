"""Compare complete discounted returns and check the planned and terminal contacts."""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from supermimic.push_elevator.contact_planning.cli import read, write
from supermimic.push_elevator.contact_planning.execution import Execution
from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import (
    SLOPES,
    make_plant,
    plan_ground_bridge,
    verify,
)
from supermimic.push_elevator.contact_tracker.task import contact_rewards
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS


def discounted_reward(
    cfg,
    distance,
    loads,
    final,
    quality,
    joint_error,
    *,
    regularization=0,
    safety_at=None,
    successes_at=None,
    timed_out=True,
    local_successes=(),
    final_activation_at=None,
):
    w = cfg["rewards"]
    terms = contact_rewards(distance, loads, final, quality, joint_error, w)
    reward = (sum(terms) - regularization) * cfg["control_dt"]
    if safety_at is not None:
        reward = reward[: safety_at + 1].clone()
        reward[-1] = -w["safety"]
    elif timed_out:
        reward[-1] -= w["timeout"]
    if successes_at is not None:
        reward[successes_at] += w["success"]
    if final_activation_at is not None:
        reward[final_activation_at] += w["final_activation"]
    for step in local_successes:
        reward[step] += w["local_success"]
    discounts = cfg["ppo"]["gamma"] ** torch.arange(len(reward), dtype=reward.dtype)
    return {
        "discounted_return": float(reward @ discounts),
        "steps": len(reward),
        "reach_dense_return": float((terms[0][: len(reward)] * cfg["control_dt"]) @ discounts),
        "hold_dense_return": float((terms[1][: len(reward)] * cfg["control_dt"]) @ discounts),
    }


def synthetic_cases(cfg):
    steps = round(cfg["episode_seconds"] / cfg["control_dt"])
    final_step = 240
    # Matched prefixes isolate the effects of command completion, physical load and stability.
    cases = {
        "standing": (False, False, 0, False),
        "track_ground": (True, False, 0, False),
        "reach_final_without_front_load": (True, True, 0, False),
        "single_support": (True, True, 1, False),
        "dual_unstable": (True, True, 2, False),
        "dual_stable": (True, True, 2, True),
        "collision_with_local_contact": (True, True, 2, False),
    }
    result = {}
    for key, (move, final_active, front, stable) in cases.items():
        distance = torch.tensor([0.12, 0.12, 0.12, 0.12]).repeat(steps, 1)
        load = torch.ones(steps, 4, dtype=torch.bool)
        final = torch.zeros(steps, dtype=torch.bool)
        quality = torch.zeros(steps)
        joint_error = torch.full((steps,), 0.1)
        regs = torch.full((steps,), 0.02)
        if move:
            distance[:final_step] = torch.tensor([0.035, 0.04, 0.045, 0.05])
            distance[final_step:] = 0.05
            load[:final_step:4, 0] = False
            regs[:final_step] += 0.12
        if final_active:
            final[final_step:] = True
            distance[final_step:] = torch.tensor([0.08, 0.08, 0.10, 0.10])
            load[final_step:, :2] = False
            load[final_step:, :front] = True
            if front == 2:
                quality[final_step:] = 0.88 if stable else 0.18
                regs[final_step:] += 0.015 if stable else 0.12
        result[key] = discounted_reward(
            cfg,
            distance,
            load,
            final,
            quality,
            joint_error,
            regularization=regs,
            safety_at=final_step + 25 if key.startswith("collision") else None,
            successes_at=final_step + 249 if stable else None,
            timed_out=not stable,
            local_successes=range(29, final_step, 30) if move else (),
            final_activation_at=final_step - 1 if final_active else None,
        )
    lower = [
        result[key]["discounted_return"]
        for key in (
            "standing",
            "track_ground",
            "single_support",
            "dual_unstable",
            "dual_stable",
        )
    ]
    if not all(a < b for a, b in itertools.pairwise(lower)):
        raise RuntimeError(f"Unexpected synthetic return ordering: {lower}")
    return result


@torch.inference_mode()
def physical_ground_returns(cfg, slope, frames, reset_feet):
    level = SLOPES.index(slope)
    env = ppo.build_env(cfg, num_envs=1, backend="mujoco", evaluation=(level, "standing"))
    try:
        task = env.task
        task.start_x.fill_(frames[0]["pose"][0])
        task.start_feet[0] = torch.as_tensor(reset_feet)
        first = int(task.nearest_ground_command(task.terrain_level, task.start_x)[0])
        steps = env.max_episode_length

        def score(rows, *, inherited=None):
            task.active_index.fill_(first)
            task.reached_index.fill_(-1 if inherited is None else inherited)
            task.from_pool.fill_(inherited is not None)
            task.peak.zero_()
            commands = [first]
            observed_nodes = set()
            decoupled = 0
            distances, loads, stages, bonuses, reg = [], [], [], [], []
            previous = task.default.numpy()
            activation = None
            for i, frame in enumerate(rows[:steps]):
                points, normal = task.active_contacts(
                    task.goal, task.terrain_level, task.active_index
                )
                feet = torch.tensor([frame["feet"]])
                distance = (feet - GO2_FOOT_RADIUS * normal - points).norm(dim=-1)
                floor = torch.tensor([frame["force_ground"]])
                ramp = torch.tensor([frame["force_wall"]])
                before = int(task.active_index[0])
                final = bool(task.final_active()[0])
                loaded = floor >= cfg["rear_load_n"]
                if final:
                    loaded[:, :2] = ramp[:, :2] >= cfg["front_load_n"]
                distances.append(distance[0])
                loads.append(loaded[0])
                stages.append(final)
                # All these recorded examples stay on the floor.
                assert not frame["pairs"]
                visited, new_visit, activated, near = task.advance_sequence(
                    feet, torch.tensor([frame["pose"][0]]), floor, ramp, torch.tensor([True])
                )
                loaded_ground, front = task.support(floor, ramp)
                task.classify_progress(visited, near, loaded_ground, front, torch.tensor([True]))
                after = int(task.active_index[0])
                assert after >= before
                observed_nodes.add(task.pspi.nodes[int(task.node[0])])
                if after != before:
                    commands.append(after)
                    decoupled += int(not new_visit.item())
                if new_visit.item():
                    bonuses.append(i)
                if activated.item():
                    activation = i
                target = np.asarray(frame["target"])
                w = cfg["rewards"]
                slip = np.asarray(frame["slip"])
                reg.append(
                    w["power"] * np.abs(np.asarray(frame["torque"]) * frame["velocity"][6:]).sum()
                    + w["action_rate"] * np.mean((target - previous) ** 2)
                    + w["slip"] * float(slip[loaded[0].numpy()].mean())
                    if loaded.any()
                    else 0.0
                )
                previous = target
            return {
                **discounted_reward(
                    cfg,
                    torch.stack(distances),
                    torch.stack(loads),
                    torch.tensor(stages),
                    torch.zeros(steps),
                    torch.zeros(steps),
                    regularization=torch.tensor(reg, dtype=torch.float32),
                    local_successes=bonuses,
                    final_activation_at=activation,
                ),
                "active_index": int(task.active_index[0]),
                "reached_index": int(task.reached_index[0]),
                "local_success_count": len(bonuses),
                "activation_seconds": None if activation is None else (activation + 1) * task.dt,
                "command_indices": commands,
                "advances_without_new_visit": decoupled,
                "observed_nodes": sorted(observed_nodes),
                "timeout_seconds": steps * env.task.dt,
            }

        def freeze_after(step):
            frame = {**frames[step], "velocity": [0.0] * 18, "slip": [0.0] * 4}
            return [*frames[:step], *([frame] * (steps - step))]

        result = {
            "controller_ground_replay": score(frames),
            "freeze_initial_frame": score(freeze_after(0)),
            "freeze_during_approach_4p2s": score(freeze_after(210)),
            "freeze_during_approach_11s": score(freeze_after(550)),
        }
        replay = result["controller_ground_replay"]
        assert replay["activation_seconds"] is not None and replay["advances_without_new_visit"] > 0
        assert "near_wall" in replay["observed_nodes"]
        idle = result["freeze_initial_frame"]
        assert idle["local_success_count"] == 0 and idle["activation_seconds"] is None
        inherited = score(freeze_after(0), inherited=first)
        assert inherited["local_success_count"] == 0
        result["pspi_inherited_frozen_node"] = inherited
        result["replay_exceeds_all_frozen_returns"] = replay["discounted_return"] > max(
            case["discounted_return"] for key, case in result.items() if key.startswith("freeze")
        )
        return result
    finally:
        env.close()


def validate_slope(cfg, bank, slope):
    env, plant = make_plant(slope, cfg)
    try:
        reference = next(row["goals"][0] for row in bank["slopes"] if row["slope"] == slope)
        hold = verify(
            plant,
            np.array(reference["pose"]),
            None,
            np.array(reference["goal"]),
            np.array(reference["normal"]),
            cfg,
            target=np.array(reference["hold"]["target"]),
        )
        if hold["stable_seconds"] < 5.0 or hold["collision"]:
            raise RuntimeError(f"Invalid terminal brace at {slope}°")
        start, _, edges = plan_ground_bridge(plant, cfg, bank)
        plant.start = start
        plant.place(start)
        reset_feet = plant.data.geom_xpos[plant.foot].copy()
        execution = Execution(plant, edges, time_scale=0.55, hold_s=cfg["episode_seconds"])
        while execution.status == "running" and execution.index < len(edges):
            execution.step()
        arrival = len(execution.rows)
        if execution.index != len(edges):
            raise RuntimeError(f"{slope}° physical floor replay failed: {execution.status}")
        horizon = math.ceil(cfg["episode_seconds"] / plant.dt)
        for _ in range(max(round(1.0 / plant.dt), horizon - arrival)):
            if execution.step() is None:
                raise RuntimeError(f"{slope}° floor holding failed: {execution.status}")
        tail = execution.rows[arrival:]
        if min(min(row["force_ground"]) for row in tail) < cfg["rear_load_n"]:
            raise RuntimeError(f"{slope}° final floor stance lost loading")
        result = {
            "ground_replay": {
                "completed_edges_including_initial_body_shift": len(execution.completed),
                "arrival_seconds": arrival * plant.dt,
                "controller_time_scale": execution.time_scale,
                "minimum_tail_load_n": min(min(row["force_ground"]) for row in tail),
                "maximum_tail_base_speed_mps": max(row["base_speed"] for row in tail),
                "maximum_tail_spin_rad_s": max(row["angular_speed"] for row in tail),
                "collisions": sum(bool(row["pairs"]) for row in execution.rows),
                "final_base_x_m": execution.rows[-1]["pose"][0],
            },
            "terminal_fixed_pd": hold,
        }
        result["physical_ground_returns"] = physical_ground_returns(
            cfg, slope, execution.rows, reset_feet
        )
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ppo.SETTINGS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slope", type=int, choices=SLOPES)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    bank = read(ppo.data_path(cfg))
    document = {"synthetic_reward_cases": synthetic_cases(cfg), "physical": {}}
    for slope in SLOPES if args.slope is None else (args.slope,):
        document["physical"][slope] = validate_slope(cfg, bank, slope)
        print(f"{slope}° passed", flush=True)
    write(args.output, document)


if __name__ == "__main__":
    main()
