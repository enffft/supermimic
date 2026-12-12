"""Run this diagnostic in a standalone process from the project root."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import torch
from unilab.utils.math import quat_apply

import supermimic.push_elevator.unilab.env as ue
from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.rewards import contact_slip
from supermimic.push_elevator.unilab.feet import go2_feet_world

old = ue.build_model


def variant(config, path, key, **kw):
    m, b = old(config, path, key, **kw)
    if mode != "base":
        x = ET.parse(path)
        opt = x.find("option")
        if mode == "ns":
            opt.set("noslip_iterations", "10")
        if mode == "imp":
            opt.attrib.update(cone="elliptic", impratio="10")
        x.write(path)
        m = mujoco.MjModel.from_xml_path(str(path))
    return m, b




@torch.inference_mode()
def run(s, n):
    p = ppo.read_checkpoint(Path("logs/go2_wall_brace_1165_120min/checkpoint_000676.pt"))
    cfg = p["run_config"]
    env = ppo.build_env(cfg, num_envs=n, backend=backend, key=TaskKey(s, 0.75, 0.0, "FL"), reset=0)
    try:
        print(s, mode, flush=True)
        t = env.task
        v = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, p)
        obs = v.get_observations()
        torch.manual_seed(2026)
        alive = t.mode.clone()
        res = torch.zeros_like(t.episode_outcomes())
        rec = t._update_step_outcomes
        hold = torch.zeros(n, 3, dtype=torch.int, device=env.device)
        peak = hold.clone()
        values = []

        def measure(state, feet):
            mani = t._climbing_reward_mask().clone()
            rec(state, feet)
            normal = t.bank.normals[t.key_index]
            ground = t.contact_force[:, 0, :, 2] > 0.1
            wall = (t.contact_force[:, 1] * normal[:, None]).sum(-1) > 0.1
            vel = go2_feet_world(state)[1]
            hip = state[:, 7:19:3]
            a, b, c = state[:, 25:37].reshape(n, 4, 3).unbind(-1)
            w = quat_apply(
                state[:, None, 3:7].expand(-1, 4, -1),
                state[:, None, 22:25]
                + torch.stack([a, (b + c) * hip.cos(), (b + c) * hip.sin()], -1),
            )
            pt = vel - 0.022 * torch.cross(
                w,
                torch.where(wall[:, :, None], normal[:, None], normal.new_tensor([0, 0, 1])),
                dim=-1,
            )
            sp = torch.stack(
                [contact_slip(x, normal, ground.float(), wall.float()).amax(-1) for x in (vel, pt)],
                -1,
            )
            g = t.cfg["mani"]
            ok = (
                mani
                & (t.region_loaded >= g["minimum_normal_force"]).all(-1)
                & ground[:, 2:].all(-1)
                & ~(t.collision_latched | t.wrong | t.fall)
                & (state[:, 19:22].norm(dim=-1) < g["maximum_base_speed"])
                & (state[:, 22:25].norm(dim=-1) < g["maximum_angular_speed"])
            )
            mask = torch.cat([sp < g["maximum_slip_speed"], ok[:, None]], -1) & ok[:, None]
            assert torch.equal(mask[:, 0], t.last_stats["stable"])
            hold.copy_(torch.where(alive[:, None], (hold + 1) * mask, hold))
            peak.copy_(peak.maximum(hold))
            values.append(sp[ok & alive])

        t._update_step_outcomes = measure
        for i in range(500):
            act = actor(obs, stochastic_output=n > 1)
            obs, _, done, _ = v.step(act)
            res[alive] = t.last_stats["climb_outcomes"][alive]
            alive &= ~done
            if not alive.any():
                break
        z = torch.cat(values)
        out = dict(zip(t.OUTCOMES, res.sum(0).tolist()))
        return dict(
            s=s,
            n=n,
            mode=mode,
            peak=peak.tolist(),
            end=hold.tolist(),
            count=len(z),
            bad=(z >= 0.08).sum(0).tolist(),
            q=torch.quantile(z, z.new_tensor([0.5, 0.95]), dim=0).tolist() if len(z) else [],
            out=out,
        )
    finally:
        env.close()


if __name__ == "__main__":
    ue.build_model = variant
    backend = sys.argv[1]
    assert backend in ("mjwarp", "mujoco")
    gpu = backend == "mjwarp"
    for s in map(int, sys.argv[2:]):
        for n in [64] if gpu else [1, 32]:
            for mode in ["base", "imp"] if gpu else ["base", "ns", "imp"]:
                x = run(s, n)
                prefix = "gpu" if gpu else "probe"
                Path(__file__).with_name(f"{prefix}-{s}-{n}-{mode}.json").write_text(json.dumps(x))
