"""Paired CPU MuJoCo replay for the Go2 routing, spawn and friction changes."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.rewards import contact_slip
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.unilab.model import ASSET, FEET
from supermimic.push_elevator.unilab.train import write_json

LEGACY_FRICTION = 0.65
SLIP_SPEED = 0.02  # Diagnostic threshold, in m/s.


@torch.inference_mode()
def rollout(payload, cfg, slope, start, worlds, *, sample_actions=False, audit=False):
    bodies = ()
    if audit:
        bodies = tuple(
            geom.attrib["name"] for geom in ET.parse(ASSET).findall(".//body/geom")
            if geom.get("type") != "mesh" and geom.get("name") not in FEET
        )
    env = ppo.build_env(
        cfg,
        num_envs=worlds,
        backend="mujoco",
        key=TaskKey(slope, 0.75, 0.0, "FL"),
        reset=start,
        audit_geoms=bodies,
    )
    try:
        task = env.task
        vector = ppo.DualHeadVector(env)
        actor = ppo.load_policy(env, cfg, payload)
        if sample_actions:
            torch.manual_seed(cfg["seed"])
        obs = vector.get_observations()
        state = task.pose_state()
        feet, _ = go2_feet_world(state)
        spawn = task.switch_geometry(state, feet)
        initial_hash = hashlib.sha256(state.numpy().tobytes()).hexdigest()
        initial_head = task.active_head.clone()
        alive = task.mode.clone()
        result = torch.zeros_like(task.episode_outcomes())
        minimum = task.cfg["mani"]["minimum_normal_force"]
        region = task.region.rows(task.key_index)
        tangent = region.frame[:, None, :, 0]
        normal = region.frame[:, None, :, 2]
        local_u = torch.zeros(worlds, 2)
        previous_loaded = torch.zeros_like(local_u, dtype=torch.bool)
        totals = {
            name: torch.zeros(worlds, 2)
            for name in (
                "loaded_steps",
                "slip_steps",
                "down_m",
                "tangent_speed",
                "normal_force",
                "tangent_force",
            )
        }
        first_contact = torch.full((worlds,), -1.0)
        first_brace = first_contact.clone()
        rear_losses = torch.zeros(worlds)
        flight_steps = torch.zeros(worlds)
        peak_force = torch.zeros(worlds, 2)
        target_deltas = []
        step = 0
        record = task._update_step_outcomes

        gates = torch.zeros(10, dtype=torch.long)
        dirty = torch.zeros(2, worlds, dtype=torch.bool)
        physics = task.cfg["mani"]

        sensors = task.cpu_sensors
        first = torch.zeros(4, worlds, dtype=torch.bool)
        first_step = torch.zeros(worlds, dtype=torch.long)

        pairs = [(i, j) for i in range(len(task.total_columns)) for j in range(len(bodies))]
        hits = [[] for _ in range(worlds)]
        if audit:
            columns = [int(env.render_model.sensor(f"audit_{i}_{j}").adr[0]) for i, j in pairs]

        class SensorAudit:
            def read(self):
                raw = sensors.read()
                data = torch.from_numpy(raw)
                counts = data.index_select(1, task.contact_columns).view(worlds, -1, 4, 4)[..., 0]
                causes = torch.stack(
                    (
                        ((data.index_select(1, task.total_columns) - counts.sum(-1)) > 0.5).any(-1),
                        (counts[:, 1, 2:] > 0.5).any(-1),
                        data[:, task.self_contact] > 0.5,
                        (counts[:, 2:] > 0.5).any(dim=(1, 2)),
                    )
                )
                new = alive & (first_step == 0) & causes.any(0)
                for world in new.nonzero().flatten().tolist():
                    for k in (data[world, columns] > 0.5).nonzero().flatten().tolist():
                        i, j = pairs[k]
                        hits[world].append([i, bodies[j]])
                first.logical_or_(causes & new)
                first_step.masked_fill_(new, step)
                return raw

        if audit:
            task.cpu_sensors = SensorAudit()

        def measure(state, feet):
            climbing = task._climbing_reward_mask()
            record(state, feet)
            _, foot_vel = go2_feet_world(state)
            velocity = foot_vel[:, :2]
            force = task.contact_force[:, 1, :2]
            loaded = (task.preferred_support_force >= minimum) & alive[:, None]
            # Same support and speed predicates as ClimbingTask._manipulation.
            # Count overlapping violations only while clean and configured.
            ground = task.contact_force[:, 0, :, 2] > 0.1
            wall = (task.contact_force[:, 1] * normal).sum(-1) > 0.1
            slip = contact_slip(foot_vel, normal[:, 0], ground.float(), wall.float()).amax(-1)
            dual = alive & (task.region_loaded >= minimum).all(-1)
            eligible = (
                dual
                & ground[:, 2:].all(-1)
                & climbing
                & ~task.fall
                & ~task.wrong
                & ~task.collision_latched
            )
            violations = (
                slip >= physics["maximum_slip_speed"],
                state[:, 19:22].norm(dim=-1) >= physics["maximum_base_speed"],
                state[:, 22:25].norm(dim=-1) >= physics["maximum_angular_speed"],
            )
            stable = eligible & ~torch.stack(violations).any(0)
            if not torch.equal(stable, alive & task.last_stats["stable"]):
                raise RuntimeError("Replay gates differ from training predicates")
            dirty[0].logical_or_(alive & task.collision_latched)
            dirty[1].logical_or_(alive & task.wrong)
            gates.add_(
                torch.stack(
                    (
                        alive,
                        dual,
                        eligible,
                        *(eligible & v for v in violations),
                        stable,
                        dual & task.collision_latched,
                        dual & task.wrong,
                        dual & ~ground[:, 2:].all(-1),
                    )
                ).sum(1)
            )
            u = region.local(feet[:, :2])[..., 0]
            tangent_speed = (velocity - (velocity * normal).sum(-1, keepdim=True) * normal).norm(
                dim=-1
            )
            tangent_force = (force - (force * normal).sum(-1, keepdim=True) * normal).norm(dim=-1)
            totals["loaded_steps"].add_(loaded)
            totals["slip_steps"].add_(loaded & ((velocity * tangent).sum(-1) < -SLIP_SPEED))
            totals["down_m"].add_((local_u - u).clamp_min(0) * (loaded & previous_loaded))
            totals["tangent_speed"].add_(tangent_speed * loaded)
            totals["normal_force"].add_(task.preferred_support_force * loaded)
            totals["tangent_force"].add_(tangent_force * loaded)
            local_u.copy_(u)
            previous_loaded.copy_(loaded)
            contact_recorded = loaded.any(-1) & (first_contact < 0)
            first_contact.masked_fill_(contact_recorded, step * task.dt)
            first_brace.masked_fill_(alive & task.braced & (first_brace < 0), step * task.dt)
            rear_losses.add_(loaded.all(-1) & ~task.rear_ground.all(-1))
            foot_contact = (task.contact_count[:, :2] > 0).any(dim=(1, 2))
            flight_steps.add_(alive & ~foot_contact)
            peak_force.copy_(peak_force.maximum(task.preferred_support_force * alive[:, None]))
            target_deltas.append((task.previous_target - task.rate_target).abs()[alive].amax(-1))

        task._update_step_outcomes = measure
        for step in range(1, round(10 / task.dt) + 1):
            obs, _, done, _ = vector.step(actor(obs, stochastic_output=sample_actions))
            result = torch.where(alive[:, None], task.last_stats["climb_outcomes"], result)
            alive &= ~done
            if not alive.any():
                break
        if int(env.overflow):
            raise RuntimeError("Physics contact capacity exhausted")

        if audit and not torch.equal(first.any(0), dirty[0]):
            raise RuntimeError("Contact attribution differs from collision latch")
        counts = totals["loaded_steps"].sum(-1)
        samples = counts.sum()
        steps = counts.clamp_min(1)
        deltas = torch.cat(target_deltas)

        def average(tensor, mask):
            return float(tensor[mask].mean()) if mask.any() else None

        stats = {
            **task.outcome_metrics(result.sum(0).tolist()),
            "loaded_worlds": int((counts > 0).sum()),
            "loaded_foot_samples": int(samples),
            "downslope_slip_foot_seconds": float(totals["slip_steps"].sum() * task.dt),
            "down_m_per_loaded_world": average(totals["down_m"].sum(-1), counts > 0),
            "mean_tangential_speed_m_s": float(totals["tangent_speed"].sum() / samples)
            if samples
            else None,
            "mean_normal_force_n": float(totals["normal_force"].sum() / samples)
            if samples
            else None,
            "mean_tangential_force_n": float(totals["tangent_force"].sum() / samples)
            if samples
            else None,
            "peak_front_force_n_at_50hz": float(peak_force.max()),
            "first_front_load_s": average(first_contact, first_contact >= 0),
            "first_brace_s": average(first_brace, first_brace >= 0),
            "rear_support_loss_s_per_dual_episode": average(
                rear_losses * task.dt, result[:, task.OUTCOMES.index("dual_front_support")] > 0
            ),
            "no_foot_contact_s_per_episode": float(flight_steps.mean() * task.dt),
            "joint_target_delta_p95_rad": float(torch.quantile(deltas, 0.95)),
            "joint_target_delta_max_rad": float(deltas.max()),
        }
        return {
            "initial_state_sha256": initial_hash,
            "initial_mani_head": int(initial_head.sum()),
            "spawn_setback_m": [float(spawn.toe_setback.min()), float(spawn.toe_setback.max())],
            "spawn_lateral_error_m": [
                float(spawn.lateral_error.min()),
                float(spawn.lateral_error.max()),
            ],
            "spawn_yaw_error_deg": [
                float(spawn.yaw_error.min().rad2deg()),
                float(spawn.yaw_error.max().rad2deg()),
            ],
            "effective_friction": ppo.resume_contract(env, cfg, {})[
                "effective_front_foot_ramp_friction"
            ],
            "first_collision": {
                "pairs": hits,
                "control_step": first_step.tolist(),
                "nonfoot": first[0].int().tolist(),
                "rear_ramp": first[1].int().tolist(),
                "self": first[2].int().tolist(),
                "foot_cap": first[3].int().tolist(),
            }
            if audit
            else None,
            "world_flags": {
                "collision": dirty[0].int().tolist(),
                "wrong": dirty[1].int().tolist(),
                "success": result[:, task.OUTCOMES.index("brace_success")].int().tolist(),
            },
            "gate_steps": dict(
                zip(
                    (
                        "alive",
                        "dual_region",
                        "eligible",
                        "slip",
                        "speed",
                        "angular",
                        "stable",
                        "dual_collision_latched",
                        "dual_wrong",
                        "dual_rear_missing",
                    ),
                    gates.tolist(),
                    strict=True,
                )
            ),
            "outcomes": stats,
            "per_world_contact": {
                "loaded_foot_samples": counts.tolist(),
                "down_m": totals["down_m"].sum(-1).tolist(),
                "slip_foot_s": (totals["slip_steps"].sum(-1) * task.dt).tolist(),
                "tangent_m_s_during_contact": (totals["tangent_speed"].sum(-1) / steps).tolist(),
            },
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=32, help="worlds per reset group")
    parser.add_argument(
        "--after-training", action="store_true", help="evaluate the saved full course"
    )
    parser.add_argument("--sample-actions", action="store_true", help="sample the learned Gaussian")
    args = parser.parse_args()
    if not 1 <= args.envs <= 64:
        parser.error("Use 1–64 MuJoCo worlds")
    payload = ppo.read_checkpoint(args.checkpoint)
    if args.after_training:
        cfg = payload["run_config"]
        if cfg.get("head_routing") != "task_fixed" or not cfg.get("mani_spawn"):
            parser.error("--after-training expects a checkpoint trained with Full-Mani")
        course = payload["contract"]["scene"]["curriculum"]["slopes"]
        curriculum = payload["curriculum"]
        covered = int(curriculum["terrain_level"][curriculum["mode"]].max())
        new = cfg["front_foot_ramp_friction"]
        results = {
            "source_update": payload["update"],
            "sample_actions": args.sample_actions,
            "cases": [],
        }
        for level, slope in enumerate(course):
            for start, label in enumerate(("medium", "near")):
                for mu in sorted({LEGACY_FRICTION, new}):
                    entry = rollout(
                        payload,
                        dict(cfg, front_foot_ramp_friction=mu),
                        slope,
                        start,
                        args.envs,
                        sample_actions=args.sample_actions,
                    )
                    results["cases"].append(
                        {
                            "slope": slope,
                            "start": label,
                            "generalization": level > covered,
                            "requested_friction": mu,
                            **entry,
                        }
                    )
                    write_json(args.output, results)
                    print(slope, label, mu, json.dumps(entry["outcomes"]), flush=True)
        return
    if args.sample_actions:
        parser.error("The routing/friction A/B suite uses deterministic actions")
    old = dict(
        payload["run_config"], head_routing="precontact", front_foot_ramp_friction=LEGACY_FRICTION
    )
    old.pop("mani_spawn", None)
    spawn = ppo.settings(full_mani=True)["mani_spawn"]
    results = {"source_update": payload["update"], "worlds_per_group": args.envs, "cases": []}

    for slope in (15, 20, 30, 40):
        for start in (0, 1):
            conditions = [
                (route, starts, LEGACY_FRICTION)
                for route in ("precontact", "task_fixed")
                for starts in ("legacy", "local")
            ]
            if slope != 20:
                conditions.append(("task_fixed", "local", 1.0))
            hashes = {}
            for route, starts, friction in conditions:
                cfg = dict(old, head_routing=route, front_foot_ramp_friction=friction)
                if starts == "local":
                    cfg["mani_spawn"] = spawn
                entry = rollout(payload, cfg, slope, start, args.envs)
                hashes.setdefault(starts, entry["initial_state_sha256"])
                if hashes[starts] != entry["initial_state_sha256"]:
                    raise RuntimeError("Paired experiments have different initial robot states")
                results["cases"].append(
                    {
                        "slope": slope,
                        "reset_kind": start,
                        "routing": route,
                        "starts": starts,
                        "requested_friction": friction,
                        **entry,
                    }
                )
                write_json(args.output, results)
                print(
                    slope, start, route, starts, friction, json.dumps(entry["outcomes"]), flush=True
                )


if __name__ == "__main__":
    main()
