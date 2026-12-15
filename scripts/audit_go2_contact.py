"""Read-only analysis of the archived 6 h run. Run from repository root."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RUN = Path("logs/go2_mani_contact_tracker_6h")
OUT = Path("results/go2_contact_audit")
GROUPS = ("autonomous", "transition_rsi", "single_front_rsi", "hold_rsi")


def save(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def probe():
    import torch

    from supermimic.push_elevator.contact_tracker import ppo

    checkpoints = [RUN / "checkpoint_000000.pt", *sorted(RUN.glob("*min.pt"))]
    results = []
    with torch.no_grad():
        for group in GROUPS:
            cfg = ppo.read_checkpoint(checkpoints[0])["run_config"]
            env = ppo.build_env(cfg, num_envs=16, backend="mujoco", evaluation=group)
            try:
                task = env.task
                initial = task.generator.get_state()
                env.reset()
                vector = ppo.shared.ClimbingVector(env)
                obs = vector.get_observations()
                prev = task.previous_target.clone()
                for path in checkpoints:
                    ck = ppo.read_checkpoint(path)
                    _, actor = ppo.load_actor(env, cfg, ck)
                    a = actor(obs)
                    q = task.targets.decode(a)
                    sigma = actor.bounded_log_std().exp() * 1.3
                    row = {
                        "group": group,
                        "update": ck["update"],
                        "distinct": task.sample.unique().numel(),
                        "mae": float((q - prev).abs().mean()),
                        "raw_rms": float(a.square().mean().sqrt()),
                        "sigma_distance": float(((q - prev) / sigma).norm(dim=1).mean()),
                        "clip": float((task.default + 1.3 * a != q).float().mean()),
                    }
                    for j in range(12):
                        row[f"a{j}"] = float(a[:, j].mean())
                        row[f"q{j}"] = float(q[:, j].mean())
                        row[f"prev{j}"] = float(prev[:, j].mean())
                    results.append(row)
                if group == "hold_rsi":
                    saved = task.targets.encode(prev)
                    sample_ids = task.sample.clone()
                    noise = torch.randn(a.shape, generator=torch.Generator().manual_seed(2026))
                    trials = []
                    for blend, std in [
                        (0, 0),
                        (0.025, 0),
                        (0.05, 0),
                        (0.1, 0),
                        (0.25, 0),
                        (1, 0),
                        (0, 0.005),
                        (0, 0.02),
                        (0, 0.05),
                        (0, -0.005),
                        (0, -0.02),
                        (0, -0.05),
                    ]:
                        task.generator.set_state(initial)
                        env.reset()
                        assert torch.equal(task.sample, sample_ids)
                        assert torch.equal(task.previous_target, prev)
                        task.last_episode_id.zero_()
                        task.climbing_metrics()
                        rng = torch.Generator().manual_seed(2026)
                        action = saved + blend * (a - saved) + noise * abs(std) / 1.3
                        live = torch.ones(16, dtype=torch.bool)
                        returns = torch.zeros(16)
                        total = torch.zeros_like(returns)
                        peak = torch.zeros_like(returns)
                        for t in range(350):
                            u = (
                                saved + torch.randn(a.shape, generator=rng) * abs(std) / 1.3
                                if std < 0
                                else (action if t == 0 else saved)
                            )
                            _, r, done, _ = vector.step(u)
                            total += live * r * 0.99**t
                            peak[live] = torch.where(
                                done, task.last_episode[:, -1], task.max_stable * task.dt
                            )[live]
                            if t < 250:
                                returns += live * r * 0.99**t
                            if t == 0:
                                support = int(task.engaged[:, 1].sum())
                            live &= ~done
                            if not live.any():
                                break
                        trials.append(
                            {
                                "blend": blend,
                                "noise_rad": abs(std),
                                "continuous": std < 0,
                                "support": support,
                                "success": int(task.last_episode[live.logical_not(), 5].sum()),
                                "discounted250": float(returns.mean()),
                                "discounted350": float(total.mean()),
                                "not_done": int(live.sum()),
                                "collisions": int(task.last_episode[~live, 7].sum()),
                                "stable2": int((peak >= 2).sum()),
                                "peak_mean_s": float(peak.mean()),
                            }
                        )
                    save("pulse.csv", trials)
                if group == "autonomous":
                    tests = []
                    for policy in ("default", "final"):
                        task.generator.set_state(initial)
                        env.reset()
                        task.last_episode_id.zero_()
                        obs = vector.get_observations()
                        returns = torch.zeros(16)
                        sums = torch.zeros(16)
                        route = task.seq.clone()
                        live = torch.ones(16, dtype=torch.bool)
                        cursor = task.cursor.clone()
                        for t in range(2000):
                            cursor[live] = task.cursor[live]
                            obs, r, done, _ = vector.step(
                                actor(obs) if policy == "final" else torch.zeros_like(a)
                            )
                            sums += live * r
                            returns += live * r * 0.99**t
                            live &= ~done
                            if not live.any():
                                break
                        assert not live.any()
                        for i in (0, 1):
                            mask = route == i
                            tests.append(
                                {
                                    "policy": policy,
                                    "route": i,
                                    "count": int(mask.sum()),
                                    "sum": float(sums[mask].mean()),
                                    "discounted": float(returns[mask].mean()),
                                    "cursor_min": int(cursor[mask].min()),
                                    "cursor_max": int(cursor[mask].max()),
                                    "timeouts": int(task.last_episode[mask, -2].sum()),
                                }
                            )
                    save("standing.csv", tests)
                    env.reset()
                    task.last_episode_id.zero_()
                    env.set_episode_length_buf(
                        torch.full_like(env.episode_length_buf, env.max_episode_length - 1)
                    )
                    _, _reward, done, extras = vector.step(torch.zeros_like(a))
                    assert (
                        int(done.sum()) == int(task.last_episode[:, -2].sum()) == 16
                        and not extras["timeout"].any()
                    )
            finally:
                env.close()
        save("checkpoints.csv", results)


def aggregate():
    rows = [json.loads(line) for line in (RUN / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(1, 1878))
    assert all(sum(r[g + "/steps"] for g in GROUPS) == 131072 for r in rows)
    keys = [k for k in rows[0] if k.startswith(("ppo/", "grad/", "parameter_change/"))]
    for i, r in enumerate(rows):
        r["lr_used"] = rows[i - 1]["ppo/learning_rate"] if i else 0.0001
        r["window"] = min(12, int(r["elapsed_seconds"] // 1800) + 1)
    save("updates.csv", [{k: r[k] for k in ("update", "window", "lr_used", *keys)} for r in rows])
    opt, groups, phases = [], [], []
    for w in range(13):
        rs = [r for r in rows if not w or r["window"] == w]
        mb = np.array([r["ppo/minibatches_accepted"] for r in rs])
        opt.append(
            dict(
                window=w,
                start=rs[0]["update"],
                end=rs[-1]["update"],
                accepted=mb.sum(),
                under32=int((mb < 32).sum()),
                coverage=np.minimum(mb, 32).mean() / 32,
                stops=int((mb < 160).sum()),
                stopped_median=float(np.median(mb[mb < 160])) if min(mb) < 160 else "",
                floor=sum(r["lr_used"] <= 1e-5 for r in rs),
                floor_stops=sum(r["lr_used"] <= 1e-5 and r["ppo/kl_early_stop"] for r in rs),
                **{k: np.mean([r[k] for r in rs]) for k in ["lr_used", *keys]},
            )
        )
        for g in GROUPS:

            def col(k, g=g, rs=rs):
                return np.array([r[g + "/" + k] for r in rs])

            n, s = col("episodes"), col("steps")
            d = {
                "window": w,
                "group": g,
                "episodes": int(n.sum()),
                "steps": int(s.sum()),
                "percent": 100 * s.sum() / (len(rs) * 131072),
                "expected_unique_steps": float(s @ np.minimum(32, mb) / 32),
            }
            for key in [
                k.split("/", 1)[1] for k in rows[0] if k.startswith(g + "/") and "/phase/" not in k
            ]:
                if key in ("episodes", "steps", "single_to_double_rate"):
                    continue
                if key in (
                    "first_front",
                    "second_front",
                    "stable_2s",
                    "stable_5s",
                    "success",
                    "fall",
                    "collision",
                    "head_collision",
                    "calf_collision",
                    "timeout",
                ):
                    d[key] = round(n @ col(key))
                else:
                    weight = n if key == "hold_peak_seconds" else s
                    d[key] = weight @ col(key) / max(1, weight.sum())
            groups.append(d)
            for name in (
                "approach",
                "ground_adjustment",
                "first_wall",
                "second_wall",
                "wall_adjustment",
                "hold",
            ):
                prefix = "phase/" + name + "/"
                a, b, c = [col(prefix + k) for k in ("entered", "completed", "timeout")]
                phases.append(
                    {
                        "window": w,
                        "group": g,
                        "phase": name,
                        "entered": int(a.sum()),
                        "completed": int(b.sum()),
                        "timeout": int(c.sum()),
                        "rate": b.sum() / max(1, a.sum()),
                        "seconds_if_completed": b @ col(prefix + "seconds") / max(1, b.sum()),
                    }
                )
    save("optimizer.csv", opt)
    save("groups.csv", groups)
    save("phases.csv", phases)
    bank = np.load("results/go2_mani_contact_tracker/contact_data.npz")
    events = []
    for i in range(2):
        anchor = bank["reset_anchor"][(bank["reset_group"] == 0) & (bank["reset_route"] == i)][
            0
        ].copy()
        for j in range(23):
            leg = bank["move"][i, j].argmax()
            new = bank["position"][i, j, leg]
            events.append(
                {
                    "route": i,
                    "edge": j + 1,
                    "leg": leg,
                    "distance": np.linalg.norm(new - anchor[leg]),
                    "seconds": bank["duration"][i, j],
                    "others_max": np.linalg.norm(bank["position"][i, j] - anchor, axis=1)[
                        np.arange(4) != leg
                    ].max(),
                }
            )
            anchor[leg] = new
    save("events.csv", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if not args.metrics_only:
        from supermimic.push_elevator.contact_tracker.ppo import SCHEMA

        if SCHEMA != "go2-mani-contact-tracker/1":
            parser.error(
                "Physical replay requires the historical tracker at f3e9f0c. Use --metrics-only here."
            )
    OUT.mkdir(parents=True, exist_ok=True)
    aggregate()
    if not args.metrics_only:
        probe()
