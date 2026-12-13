"""Evaluate the first real episode at a fixed slope with substep collision and force diagnostics."""

import argparse
from pathlib import Path

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.mani_rsi import RESET_NAMES
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from supermimic.push_elevator.unilab.train import write_json


@torch.inference_mode()
def evaluate(args, start, sampled):
    payload = ppo.read_checkpoint(args.checkpoint)
    cfg = payload["run_config"]
    if ppo.task_class(cfg) is not ppo.ManiRSITask:
        raise ValueError("Expected a Mani RSI checkpoint")
    cfg["seed"] = args.seed
    torch.manual_seed(args.seed)
    # Use the same physical model, enabling collision count sensors only.
    from xml.etree import ElementTree as ET

    asset = ppo.climbing.ASSET
    geoms = tuple(
        g.attrib["name"]
        for g in ET.parse(asset).findall(".//geom")
        if g.get("group") == "3"
        and g.get("name", "").startswith("robot/")
        and "foot_collision" not in g.attrib["name"]
    )
    env = ppo.build_env(
        cfg,
        num_envs=args.worlds,
        backend="mujoco",
        reset=RESET_NAMES.index(start),
        key=TaskKey(args.slope, 0.75, 0.0, "FL"),
        audit_geoms=geoms,
    )
    try:
        task = env.task
        vector = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, payload)
        obs = vector.get_observations()
        root = task.pose_state()
        initial = task.switch_geometry(root, go2_feet_world(root)[0])
        alive = torch.ones_like(task.mode)
        peaks = torch.zeros_like(task.contact_force)
        first = torch.full_like(task.reset_kind, -1)
        pairs = [
            (surface, name) for surface in range(task.contact_force.shape[1]) for name in geoms
        ]
        columns = torch.tensor(
            [
                int(env.render_model.sensor(f"audit_{i}_{j}").adr[0])
                for i in range(task.contact_force.shape[1])
                for j in range(len(geoms))
            ]
        )
        first_pairs = [[] for _ in range(task.n)]
        result = torch.zeros_like(task.episode_outcomes())
        measure = task.measure
        manipulation = task._manipulation
        origin_feet = go2_feet_world(root)[0][:, :2]
        highest_u = torch.zeros(task.n, 2)
        first_lift = torch.full((task.n, 2), -1.0)
        first_region_touch = torch.full((task.n, 2), -1, dtype=torch.long)
        first_region_load = first_region_touch.clone()
        first_bilateral_load = torch.full((task.n,), -1, dtype=torch.long)
        body_hits = torch.zeros(task.n, 2, dtype=torch.bool)
        geom_columns = columns.reshape(-1, len(geoms))
        head_cols = geom_columns[
            :, [j for j, name in enumerate(geoms) if "/Head" in name]
        ].flatten()
        calf_cols = geom_columns[:, [j for j, name in enumerate(geoms) if "calf" in name]].flatten()

        def step_events(state, gravity, feet, velocity, guide=None, loco=None):
            terms = manipulation(state, gravity, feet, velocity, guide, loco)
            region = task.region.rows(task.key_index)
            sole = feet[:, :2] - GO2_FOOT_RADIUS * task.bank.normals[task.key_index, None]
            du = (region.local(feet[:, :2]) - region.local(origin_feet))[..., 0]
            highest_u.copy_(torch.where(alive[:, None], highest_u.maximum(du), highest_u))
            height = feet[:, :2, 2] - origin_feet[:, :, 2]
            lifted = (height >= 0.02) & ~(task.contact_count[:, 0, :2] > 0)
            first_lift.masked_scatter_(
                alive[:, None] & (first_lift < 0) & lifted,
                height[alive[:, None] & (first_lift < 0) & lifted],
            )
            inside = region.within(sole, task.climbing["normal_tolerance"])
            clean = alive & ~(task.wrong | task.fall | task.collision_latched)
            touch = inside & (task.contact_count[:, 1, :2] > 0)
            load = task.region_loaded >= task.cfg["mani"]["minimum_normal_force"]
            first_region_touch.masked_fill_(
                clean[:, None] & touch & (first_region_touch < 0), clock
            )
            first_region_load.masked_fill_(clean[:, None] & load & (first_region_load < 0), clock)
            first_bilateral_load.masked_fill_(
                clean & load.all(1) & (first_bilateral_load < 0), clock
            )
            return terms

        task._manipulation = step_events
        clock = 0

        def audit(*, interval_events=False, record_events=True):
            nonlocal clock
            measure(interval_events=interval_events, record_events=record_events)
            if not interval_events:
                return
            clock += 1
            sensor = torch.from_numpy(task.cpu_sensors.read())
            body_hits[:, 0] |= alive & (sensor[:, head_cols] > 0).any(1)
            body_hits[:, 1] |= alive & (sensor[:, calf_cols] > 0).any(1)
            counts = sensor.index_select(1, task.contact_columns).view(task.n, -1, 4, 4)
            peaks.copy_(
                torch.where(alive[:, None, None, None], peaks.maximum(counts[..., 1:].abs()), peaks)
            )
            new = alive & (first < 0) & task.substep_collision
            first[new] = clock
            for world in new.nonzero().flatten().tolist():
                violations = sensor[world, columns] > 0
                first_pairs[world] = [
                    pair for pair, hit in zip(pairs, violations, strict=True) if hit
                ]
                legs = counts[world, :, :, 0] > 0
                first_pairs[world].extend((1, f"rear foot {leg}") for leg in (2, 3) if legs[1, leg])
                first_pairs[world].extend(
                    (surface, f"foot {leg}")
                    for surface in range(2, legs.shape[0])
                    for leg in range(4)
                    if legs[surface, leg]
                    and not (surface == 2 and leg == 0 and task.attempt[world])
                )
                if sensor[world, task.self_contact] > 0:
                    first_pairs[world].append((-1, "self contact"))

        task.measure = audit
        for _ in range(round(args.seconds / task.dt)):
            action = actor(obs, stochastic_output=sampled)
            obs, _, done, _ = vector.step(action)
            result[alive] = task.last_stats["climb_outcomes"][alive]
            alive &= ~done
            if not alive.any():
                break
        worlds = []
        for row, values in enumerate(result.tolist()):
            worlds.append(
                {
                    "initial_toe_setback_m": float(initial.toe_setback[row]),
                    "initial_lateral_m": float(initial.lateral_error[row]),
                    "initial_yaw_error_deg": float(initial.yaw_error[row].rad2deg()),
                    "first_violation_substep": int(first[row]),
                    "first_violation_pairs": first_pairs[row],
                    "max_abs_force_component_N": float(peaks[row].max()),
                    "first_lift_m_over_initial_at_2cm_crossing": first_lift[row].tolist(),
                    "max_u_gain_m": highest_u[row].tolist(),
                    "first_region_touch_substep": first_region_touch[row].tolist(),
                    "first_region_load_substep": first_region_load[row].tolist(),
                    "first_bilateral_load_substep": int(first_bilateral_load[row]),
                    "head_collision": bool(body_hits[row, 0]),
                    "calf_collision": bool(body_hits[row, 1]),
                    "outcomes": dict(zip(task.OUTCOMES, values, strict=True)),
                }
            )
        return {
            "update": payload["update"],
            "stage": task.rsi["stage"],
            "slope": args.slope,
            "start": start,
            "sample_actions": sampled,
            "seed": args.seed,
            "worlds": task.n,
            "completed": int((~alive).sum()),
            "force_sample_hz": 1 / env.physics_dt,
            "metrics": task.outcome_metrics(result.sum(0).tolist()),
            "per_world": worlds,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--slope", type=int, required=True)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--starts", choices=RESET_NAMES, nargs="+", default=["standing"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [evaluate(args, start, sampled) for start in args.starts for sampled in (False, True)]
    write_json(args.output, results)


if __name__ == "__main__":
    main()
