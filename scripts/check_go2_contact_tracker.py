"""Compare Mani rewards on physical traces and check pure PD at a hold reset."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from supermimic.push_elevator.contact_planning.cli import read, write
from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import OUTPUT, SOURCE
from supermimic.push_elevator.contact_tracker.playback import context
from supermimic.push_elevator.contact_tracker.task import OUTCOMES


def takeover(checkpoint, worlds, seed):
    results = {}
    samples = None
    for use_actor in (False, True):
        env, vector, actor = context(checkpoint, "hold_rsi", worlds, seed, 0.0, False, "mujoco")
        try:
            task = env.task
            if samples is None:
                samples = task.sample.clone()
            torch.testing.assert_close(task.sample, samples)
            obs = vector.get_observations()
            saved = task.previous_target.clone()
            baseline = task.encode(saved)
            action = actor(obs) if use_actor else baseline
            delta = (task.targets.decode(action) - saved).abs()
            assert (baseline.abs() <= 1).all()
            obs, _, _, _ = vector.step(action)
            _, ground, wall = task.contact_status()
            dual = (wall[:, :2] >= task.cfg["mani"]["minimum_normal_force"]).all(-1)
            loaded = dual & ground[:, 2:].all(-1)
            for _ in range(task.stable_steps - 1):
                action = actor(obs) if use_actor else baseline
                obs, _, _, _ = vector.step(action)
            outcomes = task.last_episode[:, OUTCOMES.index("stable_5s")]
            results["actor" if use_actor else "saved_pd"] = {
                "worlds": worlds,
                "distinct_snapshots": len(samples.unique()),
                "target_mae_rad": float(delta.mean()),
                "target_max_error_rad": float(delta.max()),
                "all_four_support_after_first_step": int(loaded.sum()),
                "stable_5s": int(outcomes.sum()),
                "contact_overflow": int(env.overflow),
            }
        finally:
            env.close()
    return results


def reward_comparison(cfg, edge):
    """Use measured poses, torques and surface forces versus zero motion at the same start."""
    env = ppo.build_env(cfg, num_envs=2, backend="mujoco", evaluation="autonomous")
    try:
        task = env.task
        rows = read(SOURCE / "trajectories/physical_execution.json.gz")["frames"]
        start = next(i for i, row in enumerate(rows) if row["edge_index"] == edge)
        initial = rows[start - 1]
        task.seq.zero_()
        task.cursor.fill_(edge - 1)
        anchor = task.events["position"][0, edge - 2]
        normal = task.events["normal"][0, edge - 2]
        task.anchor.copy_(anchor.expand_as(task.anchor))
        task.normal.copy_(normal.expand_as(task.normal))
        task.com[:] = task.default.new_tensor(initial["pose"][:3])
        quat = task.default.new_tensor(initial["pose"][3:7]).expand(2, 4)
        task._load_goal(torch.ones(2, dtype=torch.bool), quat)

        def target(row):
            return np.asarray(row["target"]) + np.asarray(row["total_actuator_bias_nm"]) / 40.0

        total = {}
        for i, row in enumerate(rows[start:], start):
            if row["edge_index"] != edge or row["collision_latched"] or row["fallen"]:
                break
            state = task.default.new_tensor(
                [row["pose"] + row["velocity"], initial["pose"] + [0.0] * 18]
            )
            forces = [sample["contact_force_world_by_surface"] for sample in (row, initial)]
            task.contact_force[:, :2] = task.default.new_tensor(forces)
            task.torque[:] = task.default.new_tensor([row["torque"], initial["torque"]])
            task.target_change[0] = task.default.new_tensor(target(row) - target(rows[i - 1]))
            task._score_step(state)
            for name, term in task.last_terms.items():
                total[name] = total.get(name, torch.zeros(2)) + term
            if task.cursor[0] >= edge:
                break

        cumulative = torch.stack(list(total.values())).sum(0)
        return {
            "contact_plan_edge_index": edge,
            "steps": i - start + 1,
            "measured_transfer": {
                "completed_event": bool(task.cursor[0] >= edge),
                "return": float(cumulative[0]),
                "reward_terms": {k: float(v[0]) for k, v in total.items()},
            },
            "stationary_counterfactual": {
                "completed_event": bool(task.cursor[1] >= edge),
                "return": float(cumulative[1]),
                "reward_terms": {k: float(v[1]) for k, v in total.items()},
            },
        }
    finally:
        env.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Randomly initialized Update 0")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, default=OUTPUT / "diagnostics.json")
    args = parser.parse_args()
    cfg = yaml.safe_load(ppo.SETTINGS.read_text())
    result = {
        "reward_comparison": [reward_comparison(cfg, edge) for edge in (5, 21)],
        "hold_takeover": takeover(args.checkpoint, args.worlds, args.seed),
    }
    write(args.output, result)
    print(result, flush=True)
    assert result["hold_takeover"]["saved_pd"]["stable_5s"] == args.worlds
    for probe in result["reward_comparison"]:
        assert probe["measured_transfer"]["completed_event"]
        assert not probe["stationary_counterfactual"]["completed_event"]
        assert probe["measured_transfer"]["return"] > probe["stationary_counterfactual"]["return"]


if __name__ == "__main__":
    main()
