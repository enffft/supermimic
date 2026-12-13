"""Collect representative first-episode trajectories from existing Go2 policies."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey

SLOPES = (15, 30, 40, 60, 90)


@torch.inference_mode()
def trace_pose(checkpoint, slope, start, worlds):
    payload = ppo.read_checkpoint(checkpoint)
    cfg = payload["run_config"]
    cfg["seed"] = 2027
    torch.manual_seed(2027)
    env = ppo.build_env(
        cfg, backend="mujoco", num_envs=worlds, reset=start, key=TaskKey(slope, 0.75, 0.0, "FL")
    )
    try:
        task = env.task
        vec = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, payload)
        obs = vec.get_observations()
        alive = torch.ones(worlds, dtype=torch.bool)
        surviving = torch.zeros(worlds, dtype=torch.long)
        trace = []
        read_step = task._manipulation

        def measure(state, gravity, feet, velocity, guide=None, loco=None):
            terms = read_step(state, gravity, feet, velocity, guide, loco)
            trace.append(
                {
                    "state": state.clone(),
                    "target": task.previous_target.clone(),
                    "history": task.history.clone(),
                    "feet": feet.clone(),
                    "region_distance": task.front_distance.clone(),
                    "force": task.preferred_support_force.clone(),
                    "region_force": task.region_loaded.clone(),
                    "ground": (task.contact_force[:, 0, :, 2] > 0.1).clone(),
                    "slip": task.slip.clone(),
                    "hold": task.hold.clone(),
                    "collision": task.collision_latched.clone(),
                }
            )
            return terms

        task._manipulation = measure
        for _ in range(500):
            a = actor(obs, stochastic_output=True)
            a[0] = actor(obs)[0]
            obs, _, done, _ = vec.step(a)
            surviving += alive.long()
            alive &= ~done
            if not alive.any():
                break
        hold = torch.stack([r["hold"] for r in trace])
        idx = torch.arange(len(trace))[:, None]
        hold.masked_fill_(idx >= surviving, -1)
        maximum = hold.amax(0)
        out = []
        # Keep one strong trajectory and one short or colliding trajectory.
        for kind, row in (("best", int(maximum.argmax())), ("failure", int(surviving.argmin()))):
            frames = [
                {k: v[row].tolist() for k, v in step.items()} for step in trace[: surviving[row]]
            ]
            # Stage labels reflect observed events, which can be simultaneous or absent.
            front = torch.tensor([r["feet"][:2] for r in frames])
            ground = torch.tensor([r["ground"][:2] for r in frames])
            wall_touch = torch.tensor([r["force"] for r in frames]) > 0.1
            loaded = torch.tensor([r["region_force"] for r in frames]) >= 2.5

            def first(event):
                return int(event.nonzero()[0]) if event.any() else None

            out.append(
                {
                    "label": kind,
                    "world": row,
                    "sampled": row != 0,
                    "best_hold_s": float(maximum[row]) * task.dt,
                    "events": {
                        "lift_2cm": [
                            first((front[:, i, 2] - front[0, i, 2] >= 0.02) & ~ground[:, i])
                            for i in range(2)
                        ],
                        "wall_contact": [first(wall_touch[:, i]) for i in range(2)],
                        "region_load": [first(loaded[:, i]) for i in range(2)],
                        "one_region_load": first(loaded.sum(1) == 1),
                        "dual_region_load": first(loaded.all(1)),
                        "first_stable_1s": first(hold[: len(frames), row] >= 50),
                    },
                    "frames": frames,
                }
            )
        return {
            "slope": slope,
            "start": start,
            "update": payload["update"],
            "dt": task.dt,
            "episodes": worlds,
            "max_hold_s_by_world": (maximum * task.dt).tolist(),
            "examples": out,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("slope", type=int, choices=SLOPES)
    parser.add_argument("start", type=int, choices=(0, 1, 2))
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", type=int, default=12)
    args = parser.parse_args()
    result = trace_pose(args.checkpoint, args.slope, args.start, args.worlds)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
