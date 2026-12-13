"""Paired 1s CPU rollouts. Keep the original reward, termination and action mapping."""

import argparse
import csv
from pathlib import Path

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.mani_rsi import foot_progress, tracking_multiplier

# All arms keep the original dense reach, approach reward, and safety terms.
ARMS = (
    ("A", 1.0, False, 5.0),
    ("B", 0.25, False, 5.0),
    ("C", 1.0, True, 5.0),
    ("D", 0.25, True, 5.0),
    ("E", 0.25, True, 10.0),
)


@torch.no_grad()
def run(payload, slope, start, seed):
    cfg = payload["run_config"]
    cfg["seed"] = 2027
    torch.manual_seed(2027)
    n = 32
    env = ppo.build_env(
        cfg, num_envs=n, backend="mujoco", reset=start, key=TaskKey(slope, 0.75, 0.0, "FL")
    )
    try:
        task = env.task
        if task.independent_progress or any(
            task.brace_reward[name] != value
            for name, value in {
                "near_tracking_scale": 1,
                "reach_sigma": 0.32,
                "progress_weight": 5,
            }.items()
        ):
            raise ValueError("Replay the original worst-foot baseline checkpoint to score A–E.")
        vec = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, payload)
        obs = vec.get_observations()
        torch.manual_seed(seed)
        age = torch.zeros(n, dtype=torch.long)
        alive = torch.ones(n, dtype=torch.bool)
        d0 = torch.zeros(n)
        closest = torch.full((n,), torch.inf)
        totals = {}
        best_worst = task.initial_reach.clone()
        best_per_foot = (-obs["mani_geometry"][:, 27:29] / 0.32).exp()
        gae = [torch.zeros(n) for _ in ARMS]
        clearance = task.clearance

        def split(*args):
            gap, closing = clearance(*args)
            margin = gap.new_tensor([0.10, 0.025, 0.025])
            cost = ((margin - gap) / margin).clamp(0, 1) * (1.5 + closing.clamp(0, 2).square())
            split.frac = cost[:, 0] / cost.sum(-1).clamp_min(1e-12)
            return gap, closing

        task.clearance = split
        original = task._manipulation

        def record(*args, **kwargs):
            terms = original(*args, **kwargs)
            record.head = terms["wall/clearance"] * split.frac
            record.d = task.front_distance.amax(1).clone()
            valid = alive & ~(task.fall | task.collision_latched | task.wrong)
            gain_worst = foot_progress(task.front_distance, best_worst, valid, 0.32, False)
            gain_feet = foot_progress(task.front_distance, best_per_foot, valid, 0.32, True)
            torch.testing.assert_close(5 * gain_worst[alive], terms["wall/progress"][alive])
            setback = task._toe_setback(args[0])
            record.deltas = {
                name: (tracking_multiplier(setback, mult) - 1) * task.unscaled_tracking.sum(-1)
                + weight * (gain_feet if independent else gain_worst)
                - terms["wall/progress"]
                for name, mult, independent, weight in ARMS
            }
            record.stable = task.last_stats["stable"].float()
            return terms

        task._manipulation = record
        for _ in range(500):
            on = (
                alive
                & (age < 50)
                & ((age > 0) | (obs["mani_geometry"][:, 0] <= 0.44) | (start != 0))
            )
            d0 = torch.where(on & (age == 0), obs["mani_geometry"][:, 27:29].amax(1), d0)
            a = actor(obs)
            if seed:
                a = torch.where(on[:, None], actor(obs, stochastic_output=True), a)
            obs, r, done, _ = vec.step(a)
            terms = {k: v for k, v in task.last_terms.items() if not k.startswith("loco/")}
            torch.testing.assert_close(sum(terms.values()), r.flatten(), atol=1e-5, rtol=1e-5)
            terms.update(total=r.flatten(), head_cost=record.head, stable_steps=record.stable)
            for i, (name, *_settings) in enumerate(ARMS):
                delta = record.deltas[name]
                terms[f"arm_{name}"] = r.flatten() + delta
                # Discounted prefix of the advantage difference on fixed trajectories
                # with the same critic and common bootstrap.
                gae[i] += delta * on * (0.99 * 0.95) ** age
            for k, v in terms.items():
                totals.setdefault(k, torch.zeros(n)).add_(v * on)
            closest = torch.where(on, closest.minimum(record.d), closest)
            age += on.long()
            alive &= ~done
            if not (alive & (age < 50)).any():
                break
        return [
            {
                "slope": slope,
                "start": start,
                "seed": seed,
                "world": i,
                "steps": int(age[i]),
                "initial": float(d0[i]),
                "gain": float(d0[i] - closest[i]),
                **{f"gae_delta_{arm[0]}": float(g[i]) for arm, g in zip(ARMS, gae, strict=True)},
                **{k: float(v[i]) for k, v in totals.items()},
            }
            for i in range(n)
            if age[i]
        ]
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("slope", type=int)
    p.add_argument("start", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    payload = ppo.read_checkpoint(args.checkpoint)
    rows = []
    for seed in [0, 7, 11, 19]:
        result = run(payload, args.slope, args.start, seed)
        if rows:
            assert [(r["world"], r["initial"]) for r in rows[: len(result)]] == [
                (r["world"], r["initial"]) for r in result
            ]
        rows.extend(result)
    with args.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
