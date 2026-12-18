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
from supermimic.push_elevator.contact_tracker.pspi import OUTCOMES, episode_rates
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
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if (a in terrain and b in feet) or (b in terrain and a in feet):
                continue
            if contact.efc_address >= 0:
                invalid.append(sorted((model.geom(a).name, model.geom(b).name)))
        if invalid:
            return i + 1, sorted({tuple(pair) for pair in invalid})
    return None, []


@torch.inference_mode()
def rollout(run, filename, slope, backend, mode, envs):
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
        max_foot_motion = max_forward.clone()
        discounted = max_forward.clone()
        peak_z_loss = max_forward.clone()
        steps = torch.zeros_like(task.rows)
        first_limit = None
        collision_pairs = Counter()
        collisions_reintegrated = 0
        for tick in range(env.max_episode_length):
            live = task.episode_count == 0
            before = task.pose_state()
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
            max_forward[live] = torch.maximum(
                max_forward[live], (state[:, 0] - initial_state[:, 0])[live]
            )
            peak_z_loss[live] = torch.maximum(
                peak_z_loss[live], (initial_state[:, 2] - state[:, 2])[live]
            )
            max_foot_motion[live] = torch.maximum(
                max_foot_motion[live], (feet - initial_feet).norm(dim=-1).amax(-1)[live]
            )
            if backend == "mujoco":
                hit = live & done & task.last_episode[:, OUTCOMES.index("collision")].bool()
                for row in hit.nonzero().flatten().tolist():
                    _, pairs = native_pairs(
                        env.render_model,
                        before[row].numpy(),
                        applied[row, task.actuator_order].numpy(),
                        FEET,
                        env.cfg.sim_substeps,
                    )
                    collisions_reintegrated += bool(pairs)
                    collision_pairs.update(" + ".join(pair) for pair in pairs)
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
            "peak_base_height_loss_m": describe(peak_z_loss.cpu().tolist()),
            "peak_foot_motion_m": describe(max_foot_motion.cpu().tolist()),
            "discounted_return": describe(discounted.cpu().tolist()),
            "outcomes": {key: totals[key] for key in EPISODES},
            "rates": episode_rates(totals, final_course=slope == SLOPES[-1]),
            "reintegrated_collision_worlds_with_pairs": collisions_reintegrated,
            "reintegrated_geom_pairs": dict(collision_pairs.most_common()),
        }
    finally:
        env.close()


@torch.inference_mode()
def compare_reset(path, envs):
    payload = ppo.read_checkpoint(path)
    cfg = {**payload["run_config"], "seed": 2027, "stand_distance_m": [0.725, 0.725]}
    observations = {}
    result = {}
    for backend in ("mujoco", "mjwarp"):
        env = ppo.build_env(cfg, num_envs=envs, backend=backend, evaluation=(0, "standing"))
        try:
            vector, actor = ppo.load_actor(env, cfg, payload)
            obs = vector.get_observations()
            observations[backend] = {key: value.cpu().clone() for key, value in obs.items()}
            task = env.task
            frames = []
            for step in range(6):
                frames.append(
                    {
                        "step": step,
                        "state": task.pose_state()[0].cpu().tolist(),
                        "force": task.contact_force[0].cpu().tolist(),
                        "contact_history": task.history[0, :, 42:].cpu().tolist(),
                        "active_index": int(task.active_index[0]),
                        "actor_mean": actor(obs)[0].cpu().tolist(),
                    }
                )
                if step < 5:
                    obs, _, _, _ = vector.step(torch.zeros(envs, 12, device=task.device))
            result[backend] = frames
        finally:
            env.close()
    result["same_spawn_observation_absdiff_max"] = {
        key: float((observations["mujoco"][key] - observations["mjwarp"][key]).abs().max())
        for key in observations["mujoco"]
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", nargs=4, metavar=("CHECKPOINT", "SLOPE", "BACKEND", "MODE"))
    parser.add_argument("--compare-reset", metavar="CHECKPOINT")
    parser.add_argument("--envs", type=int, default=32)
    args = parser.parse_args()
    if args.compare_reset:
        data = compare_reset(args.run / args.compare_reset, args.envs)
    elif args.replay:
        checkpoint, slope, backend, mode = args.replay
        data = rollout(args.run, checkpoint, int(slope), backend, mode, args.envs)
    else:
        data = summarize(args.run)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
