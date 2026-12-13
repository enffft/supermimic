"""CPU-only frozen-policy diagnostics. No optimizer touches the policy."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS, go2_feet_world


@torch.no_grad()
def collect(payload, slope, start):
    cfg = payload["run_config"]
    torch.manual_seed(2027)
    cfg["seed"] = 2027
    env = ppo.build_env(
        cfg, num_envs=32, backend="mujoco", reset=start, key=TaskKey(slope, 0.75, 0.0, "FL")
    )
    try:
        t = env.task
        vec = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, payload)
        obs = vec.get_observations()
        alive = torch.ones(32, dtype=torch.bool)
        samples = []
        for i in range(500):
            a = actor(obs)
            if i % 5 == 0:
                state = t.pose_state()
                feet = go2_feet_world(state)[0][:, :2]
                region = t.region.rows(t.key_index)
                sole = feet - GO2_FOOT_RADIUS * t.bank.normals[t.key_index, None]
                local = region.local(sole)
                uv = local[..., :2]
                err = torch.cat((uv - uv.clamp(region.lower, region.upper), local[..., 2:]), -1)
                z = actor.features(obs)
                g = obs["mani_geometry"]
                h = actor.mani_head[:2](torch.cat((z, g), 1))
                samples.append(
                    {
                        "world": torch.arange(32),
                        "alive": alive.clone(),
                        "z": z,
                        "g": g.clone(),
                        "h": h,
                        "q": state[:, 7:19].clone(),
                        "dq": state[:, 25:37].clone(),
                        "err": err.flatten(1),
                        "raw": obs["proprio"].clone(),
                        "cmd": obs["task"][:, :3].clone(),
                        "action": a,
                    }
                )
            obs, _, done, _ = vec.step(a)
            alive &= ~done
            if not alive.any():
                break
        data = {k: torch.stack([s[k] for s in samples]) for k in samples[0]}
        d = data["err"].view(len(samples), 32, 2, 3)
        worst = d.norm(dim=-1).amax(-1).masked_fill(~data["alive"], torch.inf)
        best = d[worst.argmin(0), torch.arange(32)]
        summary = {
            "mean_min_worst_m": worst.amin(0).mean().item(),
            "best_uvn_abs_m": best.abs().mean((0, 1)).tolist(),
            "best_u_signed_m": best[..., 0].mean().item(),
            "lower_u": region.lower[0, :, 0].tolist(),
        }
        print(slope, start, summary, flush=True)
        return {k: v[data["alive"]] for k, v in data.items()}, summary, actor, t.targets.scale
    finally:
        env.close()


def probe(rows, head, scale):
    x = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    train = x["world"] < 24
    z, g = x["z"], x["g"]
    full = torch.cat((z, g), 1)
    raw = torch.cat((x["raw"], x["cmd"], g), 1)
    y = torch.cat([x[k] for k in ["q", "dq", "err"]], 1)

    def scores(diff):
        return [e.square().mean().sqrt().item() for e in diff.split((12, 12, 6), 1)]

    out = {
        "n": len(z),
        "test": int((~train).sum()),
        "constant": scores(y[~train] - y[train].mean(0)),
    }
    for name, features in {"z": z, "g": g, "zg": full, "hidden": x["h"], "raw_g": raw}.items():
        a = features.double()
        a = (a - a[train].mean(0)) / a[train].std(0).clamp_min(1e-4)
        b = y.double() - y[train].double().mean(0)
        u = a[train]
        coef = torch.linalg.solve(u.T @ u + torch.eye(u.shape[1]) * 10, u.T @ b[train])
        out[name] = scores(a[~train] @ coef - b[~train])
    with torch.no_grad():
        torch.testing.assert_close(head(full).tanh(), x["action"], atol=2e-6, rtol=1e-5)
        for label, cols in {
            "z": slice(0, 512),
            "g": slice(512, None),
            "center_distance": slice(533, 541),
        }.items():
            changed = full.clone()
            changed[:, cols] = changed[:, cols].roll(len(z) // 3, 0)
            out["shuffle_rad_" + label] = (
                ((head(changed).tanh() - x["action"]) * scale).square().mean().sqrt().item()
            )
    # New supervised readouts only. Measure capacity for signed spatial error.
    for width in [256, 512]:
        errors = []
        for seed in range(3):
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(557, width), nn.SiLU(), nn.Linear(width, 6))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            inputs = full[train]
            target = x["err"][train]
            for _ in range(400):
                ids = torch.randint(len(inputs), (256,))
                loss = (model(inputs[ids]) - target[ids]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                errors.append(
                    (model(full[~train]) - x["err"][~train]).square().mean().sqrt().item()
                )
        out[f"error_m_{width}"] = errors
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = ppo.read_checkpoint(args.checkpoint)
    runs = [(15, 0), (40, 0), (60, 0), (90, 0), (15, 1), (15, 2), (60, 1), (60, 2)]
    rows = []
    result = {}
    for slope, start in runs:
        data, summary, actor, scale = collect(payload, slope, start)
        rows.append(data)
        result[f"{slope}_{start}"] = summary
    result["standing"] = probe(rows[:4], actor.mani_head, scale)
    result["mixed"] = probe(rows, actor.mani_head, scale)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
