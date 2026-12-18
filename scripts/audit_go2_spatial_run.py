"""Summarize a spatial Contact Tracker run and probe saved policies without training."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import mujoco
import numpy as np
import torch

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES
from supermimic.push_elevator.contact_tracker.pspi import OUTCOMES
from supermimic.push_elevator.contact_tracker.task import ACTOR_GROUPS
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.unilab.model import FEET

EPISODES = (
    "episodes",
    "collision",
    "fall",
    "head",
    "calf",
    "timeout",
    "advance",
    "final_active",
    "first",
    "dual",
    "safe_stable3",
    "safe_stable5",
)
METRICS = (
    "forward_m",
    "foot_error_m",
    "joint_clip",
    "target_jump_rad",
    "sequence/current_progress",
    "sequence/physically_reached_progress",
    "sequence/final_goal_activation_rate",
)
PPO = (
    "probe_kl",
    "learning_rate",
    "action_std_rad",
    "value_loss",
    "actor_grad_clipped_peak",
    "critic_grad_clipped_peak",
)


def describe(values):
    return dict(
        zip(
            ("min", "p10", "median", "p90", "max"),
            np.quantile(values, [0, 0.1, 0.5, 0.9, 1]).tolist(),
            strict=True,
        )
    )


def summarize(run):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    prefixes = sorted(
        {
            key.removesuffix("/episodes")
            for row in rows
            for key in row
            if key.endswith("/episodes") and "deg/" in key
        }
    )
    standing = [prefix for prefix in prefixes if prefix.endswith("/standing")]
    evaluations = [
        {
            key.removeprefix("course/"): value
            for key, value in row.items()
            if key.startswith(("course/evaluation_", "course/evaluated_", "course/promoted_"))
        }
        for row in rows
        if row.get("course/evaluation_update") == row["update"]
    ]

    def group(data, prefix):
        steps = sum(row.get(f"{prefix}/steps", 0) for row in data)
        return {
            "steps": steps,
            "outcomes": {
                key: int(sum(row.get(f"{prefix}/{key}", 0) for row in data)) for key in EPISODES
            },
            "step_means": {
                key: sum(
                    row.get(f"{prefix}/{key}", 0) * row.get(f"{prefix}/steps", 0) for row in data
                )
                / max(steps, 1)
                for key in METRICS
                + tuple(
                    dict.fromkeys(
                        key.removeprefix(f"{prefix}/")
                        for row in data
                        for key in row
                        if key.startswith(f"{prefix}/reward/")
                    )
                )
            },
            "max_pool_size": max(row.get(f"{prefix}/pool_size", 0) for row in data),
            "physical_visits_cumulative": data[-1].get(f"{prefix}/physical_visits", 0),
        }

    windows = (
        (1, 61),
        (62, 62),
        (63, 100),
        (101, 500),
        (501, 1000),
        (1001, 1500),
        (1501, len(rows)),
    )
    kl = [row["ppo/probe_kl"] for row in rows]
    return {
        "status": json.loads((run / "status.json").read_text()),
        "origin": json.loads((run / "resolved.json").read_text())["origin"],
        "ppo": {
            "by_update": {name: describe([row[f"ppo/{name}"] for row in rows]) for name in PPO},
            "probe_kl_above": {str(v): sum(x > v for x in kl) for v in (0.02, 0.1, 1, 10)},
            "minibatches": sum(row["ppo/minibatches"] for row in rows),
            "unique_coverage_min": min(row["ppo/unique_coverage"] for row in rows),
            "overflows": sum(row["performance/contact_overflow"] for row in rows),
            "at_native_minimum_lr_updates": sum(row["ppo/learning_rate"] == 1e-5 for row in rows),
            "largest_probe_kl": [
                {
                    key: row[key]
                    for key in (
                        "update",
                        "elapsed_seconds",
                        "ppo/probe_kl",
                        "ppo/value_loss",
                        "ppo/learning_rate",
                    )
                }
                for row in sorted(rows, key=lambda x: -x["ppo/probe_kl"])[:10]
            ],
        },
        "evaluations": evaluations,
        "updates_58_to_65": [
            {
                key: row[key]
                for key in (
                    "update",
                    "elapsed_seconds",
                    "ppo/probe_kl",
                    "ppo/value_loss",
                    "ppo/learning_rate",
                    "ppo/action_std_rad_min",
                    "20deg/standing/joint_clip",
                    "20deg/standing/collision",
                )
            }
            for row in rows[57:65]
        ],
        "groups": {key: group(rows, key) for key in prefixes},
        "windows": [
            {
                "first": start,
                "last": end,
                "groups": {key: group(rows[start - 1 : end], key) for key in standing},
                "ppo_medians": {
                    key: median(row[f"ppo/{key}"] for row in rows[start - 1 : end]) for key in PPO
                },
            }
            for start, end in windows
            if start <= len(rows)
        ],
    }


def summarize_guarded(run):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    status = json.loads((run / "status.json").read_text())
    resolved = json.loads((run / "resolved.json").read_text())
    rejected = [
        json.loads(path.read_text()) for path in sorted(run.glob("rejected_attempt_*.json"))
    ]
    cfg = resolved["run_config"]
    metrics = (
        "ppo/actual_lr_min",
        "ppo/actual_lr_max",
        "ppo/probe_kl_mean",
        "ppo/probe_kl_p90",
        "ppo/probe_kl_p99",
        "ppo/probe_kl_max",
        "ppo/guard_peak_kl",
        "ppo/guard_peak_max_kl",
        "ppo/native_minibatch_kl_mean",
        "ppo/native_minibatch_kl_max",
        "ppo/kl_mean_component",
        "ppo/kl_std_component",
        "ppo/ratio_p01",
        "ppo/ratio_p50",
        "ppo/ratio_p99",
        "ppo/clip_fraction",
        "ppo/returns_min",
        "ppo/returns_max",
        "ppo/returns_std",
        "ppo/value_prediction_min",
        "ppo/value_prediction_max",
        "ppo/advantage_std",
        "ppo/value_loss",
        "ppo/policy_loss",
        "ppo/entropy",
        "ppo/actor_grad_before_clip",
        "ppo/critic_grad_before_clip",
        "ppo/actor_grad_after_clip",
        "ppo/critic_grad_after_clip",
        "actor/mean_pre_tanh_p99",
        "actor/mean_saturation_fraction",
        "actor/log_std_lower_saturation",
        "actor/log_std_upper_saturation",
        "actor/physical_std_p10",
        "actor/physical_std_p50",
        "actor/physical_std_p90",
        "performance/rollout_seconds",
        "performance/optimize_seconds",
        "performance/transitions_per_second",
        "performance/gpu_peak_allocated_bytes",
        "performance/gpu_reserved_bytes",
        "performance/contact_overflow",
        "ppo/guard_snapshot_host_seconds",
        "ppo/guard_restore_host_seconds",
        "ppo/scheduler_requested_lr_max",
        "ppo/unique_coverage",
        "ppo/accepted_minibatches",
    )
    distribution = {
        key: describe([row[key] for row in rows if key in row])
        for key in metrics
        if any(key in row for row in rows)
    }
    prefixes = sorted(
        {
            key.removesuffix("/episodes")
            for row in rows
            for key in row
            if key.endswith("/episodes") and "deg/" in key
        }
    )
    groups = {}
    total_steps = sum(row.get(f"{prefix}/steps", 0) for row in rows for prefix in prefixes)
    recent_steps = sum(row.get(f"{prefix}/steps", 0) for row in rows[-10:] for prefix in prefixes)
    for prefix in prefixes:
        episodes = sum(row.get(f"{prefix}/episodes", 0) for row in rows)
        steps = sum(row.get(f"{prefix}/steps", 0) for row in rows)
        movement_keys = {
            key
            for row in rows
            for key in row
            if key.startswith((f"{prefix}/ground/", f"{prefix}/reward/"))
        }
        movement_keys.update(f"{prefix}/{key}" for key in METRICS)
        groups[prefix] = {
            "steps": steps,
            "actual_step_share": steps / max(total_steps, 1),
            "last10_step_share": sum(row.get(f"{prefix}/steps", 0) for row in rows[-10:])
            / max(recent_steps, 1),
            "episodes": episodes,
            "outcomes": {
                key: sum(row.get(f"{prefix}/{key}", 0) for row in rows)
                for key in (*EPISODES, "stable2")
            },
            "mean_finished_episode_seconds": sum(
                row.get(f"{prefix}/episode/length_seconds", 0) * row.get(f"{prefix}/episodes", 0)
                for row in rows
            )
            / max(episodes, 1),
            "max_pool_size": max(row.get(f"{prefix}/pool_size", 0) for row in rows),
            "physical_visits": max(row.get(f"{prefix}/physical_visits", 0) for row in rows),
            "first_physical_visit_update": next(
                (row["update"] for row in rows if row.get(f"{prefix}/physical_visits", 0)), None
            ),
            "first_pool_capture_update": next(
                (row["update"] for row in rows if row.get(f"{prefix}/pool_size", 0)), None
            ),
            "latest_metrics": {
                key: next(
                    (row[f"{prefix}/{key}"] for row in reversed(rows) if f"{prefix}/{key}" in row),
                    None,
                )
                for key in (
                    "pool_size",
                    "reset_count",
                    "success_rate",
                    "advance_rate",
                    "recent_failure",
                    "recent_advance",
                    "allocated_worlds",
                )
            },
            "motion_reward_statistics": {
                key.removeprefix(f"{prefix}/"): describe([row[key] for row in rows if key in row])
                for key in sorted(movement_keys)
                if any(key in row for row in rows)
            },
        }
    accepted = status.get("update", 0)
    attempted = status.get("attempted_updates", accepted)
    return {
        "status": status,
        "origin": resolved["origin"],
        "run_config": cfg,
        "logged_updates": len(rows),
        "missing_accepted_update_records": sorted(
            set(range(1, accepted + 1)) - {row["update"] for row in rows}
        ),
        "attempted_control_steps": attempted * cfg["num_envs"] * cfg["ppo"]["rollout_steps"],
        "logged_accepted_minibatches": sum(row.get("ppo/accepted_minibatches", 0) for row in rows),
        "metrics": distribution,
        "groups": groups,
        "rejected_attempts": rejected,
        "course_evaluations": [
            {key: value for key, value in row.items() if key.startswith("course/")}
            for row in rows
            if row.get("course/evaluation_update") == row["update"]
        ],
        "series": [
            {
                key: value
                for key, value in row.items()
                if key in ("update", "elapsed_seconds", *metrics)
                or key.endswith(
                    (
                        "/forward_m",
                        "/physical_visits",
                        "/pool_size",
                        "/ground/actual_motion_rate",
                        "/ground/first_foot_lift_rate",
                        "/episode/length_seconds",
                        "/collision",
                        "/episodes",
                    )
                )
            }
            for row in rows
        ],
    }


def native_pairs(model, state, command, feet, substeps):
    """Reintegrate the last control from its observed pre-action state to inspect geom pairs."""
    data = mujoco.MjData(model)
    data.qpos[:] = state[: model.nq]
    data.qvel[:] = state[model.nq :]
    data.ctrl[:] = command
    terrain = {model.geom(name).id for name in ("terrain", "support_surface")}
    feet = {model.geom(name).id for name in feet}
    for i in range(substeps):
        mujoco.mj_step(model, data)
        invalid = []
        details = []
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if (a in terrain and b in feet) or (b in terrain and a in feet):
                continue
            if contact.efc_address >= 0:
                invalid.append(sorted((model.geom(a).name, model.geom(b).name)))
                details.append(
                    {
                        "geoms": [model.geom(a).name, model.geom(b).name],
                        "contact_position_m": contact.pos.tolist(),
                        "contact_distance_m": float(contact.dist),
                        "geom_centers_m": data.geom_xpos[[a, b]].tolist(),
                    }
                )
        if invalid:
            return (
                i + 1,
                sorted({tuple(pair) for pair in invalid}),
                {
                    "root_pose": data.qpos[:7].tolist(),
                    "root_velocity": data.qvel[:6].tolist(),
                    "contact_details": details,
                },
            )
    return None, [], None


@torch.inference_mode()
def rollout(run, filename, slope, backend, mode, envs, force_std_rad=None):
    from supermimic.push_elevator.contact_tracker.pspi import episode_rates

    torch.manual_seed(2027)
    path = run / filename
    payload = ppo.read_checkpoint(path)
    cfg = {**payload["run_config"], "seed": 2027}
    env = ppo.build_env(
        cfg, num_envs=envs, backend=backend, evaluation=(SLOPES.index(slope), "standing")
    )
    try:
        task = env.task
        vector, actor = ppo.load_actor(env, cfg, payload)
        if force_std_rad is not None:
            if (
                mode != "sampled"
                or not cfg["minimum_std_rad"] <= force_std_rad <= cfg["maximum_std_rad"]
            ):
                raise ValueError(
                    "Fixed diagnostic std requires sampled replay within configured limits"
                )
            actor.log_std_head.weight.zero_()
            actor.log_std_head.bias.copy_((force_std_rad / actor.action_scale).log())
        obs = vector.get_observations()
        critic = ppo.ContactCritic(obs, ppo.OBS_GROUPS, "critic", 1).to(task.device)
        critic.load_state_dict(payload["rsl"]["critic_state_dict"])
        initial_value = critic(obs).flatten().cpu().tolist()
        initial_state = task.pose_state()
        initial_feet = go2_feet_world(initial_state)[0]
        actor(obs, stochastic_output=True)
        mean_action, std = actor.output_distribution_params
        features = actor.mlp(torch.cat([obs[key] for key in ACTOR_GROUPS], -1))
        raw_log_std = actor.log_std_head(features)
        executed_residual = task.targets.decode(mean_action) - task.default
        initial_command = executed_residual.abs().amax(-1)
        first_std = (std * actor.action_scale).flatten().cpu().tolist()
        max_forward = torch.zeros_like(task.slip)
        max_lateral = max_forward.clone()
        max_foot_motion = max_forward.clone()
        max_foot_lift = max_forward.clone()
        previous_feet = initial_feet.clone()
        previous_airborne = torch.zeros_like(initial_feet[..., 0], dtype=torch.bool)
        airborne_steps = torch.zeros_like(initial_feet[..., 0], dtype=torch.long)
        airborne_forward = torch.zeros_like(initial_feet[..., 0])
        discounted = max_forward.clone()
        discounted_terms = task.default.new_zeros((envs, len(task.reward_names)))
        departed_hold = max_forward.clone()
        departed_steps = torch.zeros_like(task.rows)
        peak_z_loss = max_forward.clone()
        steps = torch.zeros_like(task.rows)
        first_limit = None
        collision_pairs = Counter()
        collisions_reintegrated = 0
        collision_examples = []
        first_visits = []
        activation_examples = []
        activated_before = torch.zeros_like(task.rows, dtype=torch.bool)
        visited_before = torch.zeros_like(task.rows, dtype=torch.bool)
        for tick in range(env.max_episode_length):
            live = task.episode_count == 0
            before = task.pose_state()
            before_final = task.final_active().clone()
            goal_y = task.positions[task.goal, :, 1].mean(-1)
            action = actor(obs, stochastic_output=mode == "sampled")
            if mode == "default_pd":
                action = torch.zeros_like(action)
            if tick == 0:
                first_limit = float(
                    (task.targets.decode(action) != task.default + action * actor.action_scale)
                    .float()
                    .mean()
                )
            applied = task.targets.decode(action)
            obs, reward, done, _ = vector.step(action)
            state = task.current_state
            feet = go2_feet_world(state)[0]
            steps += live
            discounted += live * reward * cfg["ppo"]["gamma"] ** tick
            discounted_terms += live[:, None] * task.last_reward_terms * cfg["ppo"]["gamma"] ** tick
            departed = live & before_final & ((state[:, 1] - goal_y).abs() > 0.5)
            departed_steps += departed
            departed_hold += (
                departed
                * task.last_reward_terms[:, task.reward_names.index("hold")]
                * cfg["ppo"]["gamma"] ** tick
            )
            max_forward[live] = torch.maximum(
                max_forward[live], (state[:, 0] - initial_state[:, 0])[live]
            )
            max_lateral[live] = torch.maximum(
                max_lateral[live], (state[:, 1] - initial_state[:, 1]).abs()[live]
            )
            peak_z_loss[live] = torch.maximum(
                peak_z_loss[live], (initial_state[:, 2] - state[:, 2])[live]
            )
            max_foot_motion[live] = torch.maximum(
                max_foot_motion[live], (feet - initial_feet).norm(dim=-1).amax(-1)[live]
            )
            max_foot_lift[live] = torch.maximum(
                max_foot_lift[live], (feet[..., 2] - initial_feet[..., 2]).amax(-1)[live]
            )
            loads, ramp_loads = task.contact_status()
            airborne = (loads < 0.1) & (ramp_loads < 0.1) & (feet[..., 2] > 0.023)
            airborne_steps += live[:, None] * airborne
            airborne_forward += (
                live[:, None]
                * (airborne & previous_airborne)
                * (feet[..., 0] - previous_feet[..., 0]).clamp_min(0)
            )
            previous_feet.copy_(feet)
            previous_airborne.copy_(airborne)
            newly_visited = live & ~done & ~visited_before & (task.reached_index >= 0)
            for row in newly_visited.nonzero().flatten().tolist():
                first_visits.append(
                    {
                        "row": row,
                        "time_s": (tick + 1) * task.dt,
                        "reached_index": int(task.reached_index[row]),
                        "base_forward_m": float(state[row, 0] - initial_state[row, 0]),
                        "foot_displacement_m": (feet[row] - initial_feet[row]).cpu().tolist(),
                        "peak_foot_lift_m": float(max_foot_lift[row]),
                        "ground_load_n": loads[row].cpu().tolist(),
                        "ramp_load_n": ramp_loads[row].cpu().tolist(),
                        "airborne_steps_per_foot": airborne_steps[row].cpu().tolist(),
                        "airborne_forward_m_per_foot": airborne_forward[row].cpu().tolist(),
                    }
                )
            visited_before |= newly_visited
            newly_activated = live & ~done & ~activated_before & task.final_active()
            for row in newly_activated.nonzero().flatten().tolist():
                activation_examples.append(
                    {
                        "row": row,
                        "time_s": (tick + 1) * task.dt,
                        "base_position_m": state[row, :3].cpu().tolist(),
                        "feet_world_m": feet[row].cpu().tolist(),
                        "final_goal_positions_m": task.positions[task.goal[row]].cpu().tolist(),
                    }
                )
            activated_before |= newly_activated
            if backend == "mujoco":
                hit = live & done & task.last_episode[:, OUTCOMES.index("collision")].bool()
                for row in hit.nonzero().flatten().tolist():
                    substep, pairs, detail = native_pairs(
                        env.render_model,
                        before[row].numpy(),
                        applied[row, task.actuator_order].numpy(),
                        FEET,
                        env.cfg.sim_substeps,
                    )
                    collisions_reintegrated += bool(pairs)
                    collision_pairs.update(" + ".join(pair) for pair in pairs)
                    if detail is not None and len(collision_examples) < 8:
                        collision_examples.append(
                            {"row": row, "time_s": tick * task.dt, "substep": substep, **detail}
                        )
            if task.episode_count.all():
                break
        totals = dict(zip(OUTCOMES, task.last_episode.sum(0).tolist(), strict=True))
        return {
            "checkpoint": filename,
            "update": payload["update"],
            "slope": slope,
            "mode": mode,
            "backend": backend,
            "envs": envs,
            "diagnostic_fixed_std_rad": force_std_rad,
            "retained_pspi": int(payload["curriculum"]["pspi"]["count"].sum()),
            "initial_critic_value": describe(initial_value),
            "initial_mean_pd_residual_max_per_world_rad": describe(initial_command.cpu().tolist()),
            "initial_action_std_rad": describe(first_std),
            "initial_mean_abs_at_least_0p999_fraction": float(
                (mean_action.abs() >= 0.999).float().mean()
            ),
            "initial_std_clamped_low_fraction": float(
                (raw_log_std < actor.min_log_std).float().mean()
            ),
            "initial_std_clamped_high_fraction": float(
                (raw_log_std > actor.max_log_std).float().mean()
            ),
            "initial_executed_mean_residual_joint_median_rad": executed_residual.median(dim=0)
            .values.cpu()
            .tolist(),
            "first_joint_limit_fraction": first_limit,
            "episode_seconds": describe((steps * task.dt).cpu().tolist()),
            "peak_forward_m": describe(max_forward.cpu().tolist()),
            "peak_lateral_m": describe(max_lateral.cpu().tolist()),
            "peak_base_height_loss_m": describe(peak_z_loss.cpu().tolist()),
            "peak_foot_motion_m": describe(max_foot_motion.cpu().tolist()),
            "peak_foot_lift_m": describe(max_foot_lift.cpu().tolist()),
            "episodes_with_lift_over_2cm": int((max_foot_lift > 0.02).sum()),
            "airborne_control_steps_per_foot": airborne_steps.sum(0).cpu().tolist(),
            "airborne_forward_m_per_episode": describe(airborne_forward.sum(-1).cpu().tolist()),
            "first_physical_visits": first_visits,
            "final_activation_examples": activation_examples,
            "discounted_return": describe(discounted.cpu().tolist()),
            "discounted_return_without_final_activation": describe(
                (discounted - discounted_terms[:, task.reward_names.index("final_activation")])
                .cpu()
                .tolist()
            ),
            "discounted_reward_components": {
                name: describe(discounted_terms[:, i].cpu().tolist())
                for i, name in enumerate(task.reward_names)
            },
            "discounted_component_sum_error_max": float(
                (discounted - discounted_terms.sum(-1)).abs().max()
            ),
            "episodes_departed_laterally_over_0p5m_after_activation": int(
                (departed_steps > 0).sum()
            ),
            "departure_seconds": describe((departed_steps * task.dt).cpu().tolist()),
            "discounted_hold_after_lateral_departure": describe(departed_hold.cpu().tolist()),
            "outcomes": {key: totals[key] for key in EPISODES},
            "rates": episode_rates(totals, final_course=slope == SLOPES[-1]),
            "reintegrated_collision_worlds_with_pairs": collisions_reintegrated,
            "reintegrated_collision_examples": collision_examples,
            "reintegrated_geom_pairs": dict(collision_pairs.most_common()),
        }
    finally:
        env.close()


@torch.inference_mode()
def compare_reset(path, envs, geometry=None):
    payload = ppo.read_checkpoint(path)
    cfg = {**payload["run_config"], "seed": 2027, "stand_distance_m": [0.725, 0.725]}
    if geometry is not None:
        cfg["reset_contact_geometry"] = geometry
    observations = {}
    result = {"reset_contact_geometry": cfg.get("reset_contact_geometry", False)}
    for backend in ("mujoco", "mjwarp"):
        env = ppo.build_env(cfg, num_envs=envs, backend=backend, evaluation=(0, "standing"))
        try:
            vector, actor = ppo.load_actor(env, cfg, payload)
            obs = vector.get_observations()
            observations[backend] = {key: value.cpu().clone() for key, value in obs.items()}
            task = env.task
            frames = []
            for step in range(6):
                mean, std = actor.distribution_parameters(obs)
                frames.append(
                    {
                        "step": step,
                        "time_s": step * task.dt,
                        "state": task.pose_state()[0].cpu().tolist(),
                        "force": task.contact_force[0].cpu().tolist(),
                        "contact_history": task.history[0, :, 42:].cpu().tolist(),
                        "active_index": int(task.active_index[0]),
                        "observation": {key: value[0].cpu().tolist() for key, value in obs.items()},
                        "actor_mean": mean[0].cpu().tolist(),
                        "actor_std_rad": (std * actor.action_scale)[0].cpu().tolist(),
                        "next_pd_target_rad": task.targets.decode(mean)[0].cpu().tolist(),
                        "previous_pd_target_rad": task.previous_target[0].cpu().tolist(),
                    }
                )
                if step < 5:
                    obs, _, _, _ = vector.step(mean)
            result[backend] = frames
        finally:
            env.close()
    result["same_spawn_observation_absdiff_max"] = {
        key: float((observations["mujoco"][key] - observations["mjwarp"][key]).abs().max())
        for key in observations["mujoco"]
    }
    return result


def inspect_network(path, envs):
    payload = ppo.read_checkpoint(path)
    cfg = {**payload["run_config"], "seed": 2027, "stand_distance_m": [0.725, 0.725]}
    legacy = payload["schema"].endswith("/dense")
    evaluation = (0, 0, "far") if legacy else (0, "standing")
    env = ppo.build_env(cfg, num_envs=envs, backend="mujoco", evaluation=evaluation)
    try:
        vector, actor = ppo.load_actor(env, cfg, payload)
        obs = vector.get_observations()
        inputs = torch.cat([obs[key] for key in ppo.OBS_GROUPS["actor"]], -1)
        stats = {
            "update": payload["update"],
            "schema": payload["schema"],
            "input_blocks": {},
            "layers": {},
            "weights": {},
        }
        for key in ppo.OBS_GROUPS["actor"]:
            value = obs[key]
            stats["input_blocks"][key] = {
                "rms": float(value.square().mean().sqrt()),
                "abs": describe(value.abs().flatten().tolist()),
            }
        features = inputs
        for i, layer in enumerate(actor.mlp):
            features = layer(features)
            stats["layers"][str(i)] = {
                "type": type(layer).__name__,
                "rms": float(features.detach().square().mean().sqrt()),
                "abs": describe(features.detach().abs().flatten().tolist()),
            }
        raw_mean = features if legacy else actor.mean_head(features)
        raw_std = actor.log_std if legacy else actor.log_std_head(features)
        bounded_std = (
            actor.bounded_log_std()
            if legacy
            else raw_std.clamp(actor.min_log_std, actor.max_log_std)
        )
        stats["pre_tanh_abs"] = describe(raw_mean.detach().abs().flatten().tolist())
        stats["raw_log_std"] = describe(raw_std.detach().flatten().tolist())
        for name, parameter in actor.named_parameters():
            stats["weights"][name] = {
                "norm": float(parameter.detach().norm()),
                "rms": float(parameter.detach().square().mean().sqrt()),
            }
        trunk = list(actor.mlp.parameters())
        for name, signal in (("mean", raw_mean.tanh().mean()), ("log_std", bounded_std.mean())):
            grads = torch.autograd.grad(signal, trunk, retain_graph=True, allow_unused=True)
            stats[f"{name}_trunk_sensitivity_norm"] = (
                float(torch.stack([g.norm() for g in grads if g is not None]).norm())
                if any(g is not None for g in grads)
                else 0.0
            )
        return stats
    finally:
        env.close()


@torch.inference_mode()
def legacy_ground_gait(path, envs, sequence_path):
    """Score a historical autonomous approach against the spatial ground visit gates."""
    payload = ppo.read_checkpoint(path)
    cfg = {**payload["run_config"], "seed": 2027, "stand_distance_m": [0.60, 0.85]}
    nodes = json.loads(sequence_path.read_text())["slopes"][0]["nodes"]
    points = torch.tensor([node["position"] for node in nodes]) + torch.tensor([0, 0, 0.022])
    bases = torch.tensor([node["pose"][0] for node in nodes])
    env = ppo.build_env(cfg, num_envs=envs, backend="mujoco", evaluation=(0, 0, "far"))
    try:
        task = env.task
        vector, actor = ppo.load_actor(env, cfg, payload)
        obs = vector.get_observations()
        initial = task.pose_state()
        start_feet = go2_feet_world(initial)[0]
        closest = torch.full((envs, len(nodes)), torch.inf)
        visited = torch.full((envs,), -1, dtype=torch.long)
        counters = torch.zeros(envs, 6, dtype=torch.long)
        peak_forward = torch.zeros(envs)
        for _ in range(env.max_episode_length):
            obs, _, done, _ = vector.step(actor(obs))
            state = task.current_state
            feet = go2_feet_world(state)[0]
            ground, _ = task.contact_status()
            forward = state[:, 0] - initial[:, 0]
            live = (task.episode_count == 0) & ~done & (state[:, 0] <= bases[-1] + 0.025)
            loaded = ground >= 2.5
            distance = (feet[:, None] - points).norm(dim=-1).amax(-1)
            matched = distance <= 0.055
            moved = (forward > 0.04) | ((feet[..., 0] - start_feet[..., 0]).amax(-1) > 0.04)
            lag = state[:, 0, None] >= bases - 0.065
            reached = matched & lag & loaded.all(-1, keepdim=True) & moved[:, None] & live[:, None]
            index = torch.where(reached, torch.arange(len(nodes)), -1).amax(-1)
            visited = torch.maximum(visited, index)
            closest[live] = torch.minimum(closest[live], distance[live])
            peak_forward[live] = torch.maximum(peak_forward[live], forward[live])
            diagonal = ((loaded[:, 0] & loaded[:, 3]) | (loaded[:, 1] & loaded[:, 2])) & (
                loaded.sum(-1) == 2
            )
            counters += live[:, None] * torch.stack(
                (
                    torch.ones_like(live),
                    loaded.all(-1),
                    diagonal,
                    matched.any(-1),
                    (matched & lag).any(-1),
                    reached.any(-1),
                ),
                -1,
            )
            if not live.any():
                break
        names = (
            "ground_steps",
            "all_loaded",
            "diagonal_two_loaded",
            "position_match",
            "position_and_base_match",
            "physical_visit",
        )
        return {
            "update": payload["update"],
            "envs": envs,
            "stand_distance_m": cfg["stand_distance_m"],
            "step_counts": dict(zip(names, counters.sum(0).tolist(), strict=True)),
            "per_episode_reached_index": visited.tolist(),
            "peak_forward_m": peak_forward.tolist(),
            "minimum_max_foot_error_m": closest.masked_fill(closest.isinf(), -1).tolist(),
            "note": "Historical policy uses its own final-goal observations and original physics; spatial gates scored offline before the last ground node. No PSPI snapshots are imported.",
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", nargs=4, metavar=("CHECKPOINT", "SLOPE", "BACKEND", "MODE"))
    parser.add_argument("--compare-reset", metavar="CHECKPOINT")
    parser.add_argument(
        "--reset-contact-geometry", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--network", metavar="CHECKPOINT")
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--legacy-gait", metavar="CHECKPOINT")
    parser.add_argument(
        "--ground-sequences",
        type=Path,
        default=Path("results/go2_mani_contact_tracker/ground_contact_sequences.json"),
    )
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--force-std-rad", type=float)
    args = parser.parse_args()
    if args.legacy_gait:
        data = legacy_ground_gait(args.run / args.legacy_gait, args.envs, args.ground_sequences)
    elif args.network:
        data = inspect_network(args.run / args.network, args.envs)
    elif args.compare_reset:
        data = compare_reset(args.run / args.compare_reset, args.envs, args.reset_contact_geometry)
    elif args.replay:
        checkpoint, slope, backend, mode = args.replay
        data = rollout(
            args.run, checkpoint, int(slope), backend, mode, args.envs, args.force_std_rad
        )
    elif args.guarded:
        data = summarize_guarded(args.run)
    else:
        data = summarize(args.run)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
