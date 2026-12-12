"""Harvest measured states and validate their release using the Mani RSI plant."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey

SLOPES = (15, 20, 30, 40, 50, 60, 70, 80, 90)


@torch.inference_mode()
def harvest(source, slope, worlds, seed):
    payload = ppo.read_checkpoint(source)
    cfg = payload["run_config"]
    key = TaskKey(slope, 0.75, 0.0, "FL")
    env = ppo.build_env(cfg, backend="mujoco", num_envs=worlds, key=key, reset=0)
    try:
        task = env.task
        vector = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, payload)
        obs = vector.get_observations()
        torch.manual_seed(seed)
        live = torch.ones(worlds, dtype=torch.bool)
        trace = []
        chosen = {}
        first_dual = torch.full((worlds,), -1)
        for step in range(500):
            action = actor(obs, stochastic_output=True)
            action[0] = actor(obs)[0]
            trace.append(
                (
                    task.pose_state(),
                    task.previous_target.clone(),
                    task.history.clone(),
                    task.approach_memory.clone(),
                    action.clone(),
                )
            )
            obs, _, done, _ = vector.step(action)
            live &= ~done
            both = task.dual_region_support & live & (first_dual < 0)
            first_dual[both] = step
            for row in (live & (task.hold >= 25)).nonzero().flatten().tolist():
                if row in chosen:
                    continue
                chosen[row] = (step + 1, int(first_dual[row]))
            if not live.any():
                break
        results = []
        for row, (brace, dual) in chosen.items():
            for kind, start in ((1, dual - 15), (2, brace - 1)):
                if start < 0:
                    continue
                state, target, history, memory, _ = trace[start]
                results.append(
                    (
                        {
                            "key": [slope, 0.75, 0.0, "FL"],
                            "kind": kind,
                            "state": state[row].tolist(),
                            "target": target[row].tolist(),
                            "history": history[row].tolist(),
                            "memory": memory[row].item(),
                            "source_world": row,
                            "source_step": start,
                        },
                        [entry[4][row] for entry in trace[start : start + 35]],
                    )
                )
        # Test the Configuration Bank joint pose as an additional separate candidate.
        state = torch.cat((task.bank.qpos[0], torch.zeros(18)))
        q = state[:19]
        target = q[7:19].clamp(task.targets.lower, task.targets.upper)
        from unilab.utils.math import quat_apply_inverse

        frame = torch.cat(
            (
                q[7:19] - task.default,
                torch.zeros(15),
                quat_apply_inverse(q[3:7], q.new_tensor([0, 0, -1])),
                (target - task.targets.midpoint) / task.targets.scale,
            )
        )
        results.append(
            (
                {
                    "key": [slope, 0.75, 0.0, "FL"],
                    "kind": 2,
                    "state": state.tolist(),
                    "target": target.tolist(),
                    "history": frame.expand(5, -1).tolist(),
                    "memory": 1.0,
                    "source_world": None,
                    "source_step": None,
                },
                [],
            )
        )
        return results
    finally:
        env.close()


@torch.inference_mode()
def validate(slope, candidates):
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, "brace")
    cfg["climbing"]["mani_rsi"]["use_rsi"] = False
    key = TaskKey(slope, 0.75, 0.0, "FL")
    with TemporaryDirectory(prefix="go2-rsi-bank-") as tmp:
        bank = Path(tmp) / "bank.json"
        bank.write_text(json.dumps({"schema": 1, "snapshots": []}))
        cfg["climbing"]["mani_rsi"]["state_bank"] = str(bank)
        env = ppo.build_env(cfg, backend="mujoco", num_envs=1, key=key, reset=0)
        try:
            task = env.task
            vector = ppo.DualHeadVector(env)
            accepted = []
            for snapshot, actions in candidates:
                bank.write_text(json.dumps({"schema": 1, "snapshots": [snapshot]}))
                task.fixed_reset = snapshot["kind"]
                task.init_regions()
                env.reset()
                torch.testing.assert_close(
                    task.pose_state()[0], torch.tensor(snapshot["state"]), atol=2e-6, rtol=0
                )
                torch.testing.assert_close(
                    task.history[0], torch.tensor(snapshot["history"]), atol=0, rtol=0
                )
                target = torch.tensor(snapshot["target"])
                torch.testing.assert_close(task.previous_target[0], target)
                stable = 0
                if snapshot["kind"] == 2:
                    # Constant command equal to the previously executed target.
                    actions = [(target - task.targets.midpoint) / task.targets.scale] * 12
                valid = True
                contacts = 0
                for action in actions:
                    _, _, done, _ = vector.step(action[None])
                    if bool(done[0]):
                        valid = False
                        break
                    stable += int(task.last_stats["stable"][0])
                    contacts += int(task.dual_region_support[0])
                if snapshot["kind"] == 2:
                    valid &= stable >= 10 and len(actions) == 12
                else:
                    valid &= contacts >= 8 and len(actions) == 35
                if valid:
                    accepted.append(snapshot)
            return accepted
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--slope", type=int, choices=SLOPES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = harvest(args.source, args.slope, args.worlds, args.seed)
    accepted = validate(args.slope, candidates)
    counts = {
        str(kind): {
            "candidates": sum(row["kind"] == kind for row, _ in candidates),
            "accepted": sum(row["kind"] == kind for row in accepted),
        }
        for kind in (1, 2)
    }
    args.output.write_text(
        json.dumps(
            {
                "schema": 1,
                "source_sha256": ppo.climbing.digest(args.source),
                "slope": args.slope,
                "counts": counts,
                "snapshots": accepted,
                "static_accepted": any(row["source_world"] is None for row in accepted),
            },
            indent=2,
        )
        + "\n"
    )
    print(args.slope, counts, flush=True)


if __name__ == "__main__":
    main()
