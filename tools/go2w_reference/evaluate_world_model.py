"""Evaluate structured Go2W dynamics on fixed, moving Actor trajectories."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from reference_source import aligned_source
from training_acceleration import ordered_physics


SCENARIOS = (
    ("flat_forward", "flat", (0.10, 0.0, 0.0)),
    ("flat_lateral", "flat", (0.0, 0.10, 0.0)),
    ("flat_rotation", "flat", (0.0, 0.0, 0.10)),
    ("stairs_up", "up", (0.10, 0.0, 0.0)),
    ("stairs_down", "down", (-0.10, 0.0, 0.0)),
    ("platform_entry_exit", "platform", (0.30, 0.0, 0.0)),
    ("rough", "rubble", (0.20, 0.0, 0.0)),
    ("slope", "slope", (0.20, 0.0, 0.0)),
)
WINDOW_STARTS = (40, 72, 104, 136)


def _checkpoint_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metrics(error, mask):
    selected = error[mask]
    if not selected.numel():
        return {"count": 0, "mae": None, "rmse": None, "bias": None}
    return {
        "count": int(selected.shape[0]),
        "mae": selected.abs().mean(0).cpu().tolist(),
        "rmse": selected.square().mean(0).sqrt().cpu().tolist(),
        "bias": selected.mean(0).cpu().tolist(),
    }


def _binary_metrics(logits, labels, mask):
    import torch
    import torch.nn.functional as F

    result = {}
    for index, name in enumerate(("light", "severe")):
        selected_logits = logits[..., index][mask]
        selected_labels = labels[..., index][mask].bool()
        positive = selected_labels
        negative = ~selected_labels
        predicted = selected_logits.sigmoid() >= 0.5
        tp = int((predicted & positive).sum())
        fp = int((predicted & negative).sum())
        fn = int((~predicted & positive).sum())
        tn = int((~predicted & negative).sum())
        pcount, ncount = int(positive.sum()), int(negative.sum())
        probability = selected_logits.sigmoid()
        positive_probability = probability[positive]
        negative_probability = probability[negative]
        concordance = 0.
        if pcount and ncount:
            for chunk in positive_probability.split(64):
                comparison = chunk[:, None] - negative_probability
                concordance += float((comparison > 0).sum() + .5 * (comparison == 0).sum())
        result[name] = {
            "positive_count": pcount,
            "positive_probability_mean": float(positive_probability.mean()) if pcount else None,
            "positive_probability_max": float(positive_probability.max()) if pcount else None,
            "negative_probability_mean": float(negative_probability.mean()) if ncount else None,
            "roc_auc": concordance / (pcount * ncount) if pcount and ncount else None,
            "negative_count": ncount,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "bce": float(F.binary_cross_entropy_with_logits(
                selected_logits, selected_labels.float()).cpu()) if selected_labels.numel() else None,
            "sufficient_positive_support": pcount >= 30,
        }
    return result


def _contact_metrics(logits, target, mask):
    import torch
    import torch.nn.functional as F

    if logits is None or not mask.any():
        return {"count": int(mask.sum()), "classification": None, "force_mae_n": None}
    probs = logits[..., :4].sigmoid()
    actual = target[..., :4] > 0.5
    predicted = probs >= 0.5
    force = 100.0 * logits[..., 4:].clamp(-10, 10).sinh().reshape(*logits.shape[:-1], 4, 3)
    actual_force = target[..., 4:].reshape(*target.shape[:-1], 4, 3)
    selected_force = (force - actual_force).abs()[mask]
    selected_logits, selected_labels = logits[..., :4][mask], actual[mask].float()
    return {
        "count": int(mask.sum()),
        "classification": {
            "positive_count": int(actual[mask].sum()),
            "negative_count": int((~actual[mask]).sum()),
            "accuracy": float((predicted[mask] == actual[mask]).float().mean().cpu()),
            "bce": float(F.binary_cross_entropy_with_logits(selected_logits, selected_labels).cpu()),
        },
        "force_mae_n": selected_force.mean(0).cpu().tolist(),
        "force_rmse_n": selected_force.square().mean(0).sqrt().cpu().tolist(),
    }


def evaluate(source, args):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.policy import load_actor
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField, advance_pose
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg

    if args.num_envs < len(SCENARIOS) or args.num_envs % len(SCENARIOS):
        raise ValueError(f"--num-envs must be a positive multiple of {len(SCENARIOS)}")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor = load_actor(checkpoint, args.device).eval()
    model = TerrainWorldModel.from_checkpoint(checkpoint["world_model"], args.device).eval()
    precision = load_config(source / "precision_optimization_config.json")
    cfg = go2w_velocity_terrain_env_cfg(
        play=False, history=checkpoint["history"], seed=args.seed,
        revision=checkpoint["config"].get("terrain_revision", 8), actor_wheel_vel=False,
        disable_front_sensor_collision=precision["collision"]["disable_front_sensor_collision"],
    )
    cfg.scene.num_envs = args.num_envs
    cfg.auto_reset = False
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 512)
    cfg.sim.njmax = max(cfg.sim.njmax or 0, 2048)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        terrain = env.scene.terrain
        names = tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
        ids_by_scenario = {}
        group_size = args.num_envs // len(SCENARIOS)
        for index, (scenario, terrain_name, command) in enumerate(SCENARIOS):
            ids = torch.arange(index * group_size, (index + 1) * group_size, device=args.device)
            terrain_type = names.index(terrain_name)
            terrain.terrain_types[ids] = terrain_type
            ids_by_scenario[scenario] = ids
            origins = terrain.terrain_origins
            if terrain_name == "up" or terrain_name == "down":
                levels = torch.linspace(2, 7, group_size, device=args.device).round().long()
            elif terrain_name == "platform":
                levels = torch.linspace(2, 9, group_size, device=args.device).round().long()
            elif terrain_name == "rubble":
                levels = torch.linspace(1, 5, group_size, device=args.device).round().long()
            else:
                levels = torch.zeros(group_size, dtype=torch.long, device=args.device)
            if args.collision_hard_cases and terrain_name in {"up", "down", "platform", "rubble"}:
                levels = torch.linspace(5, origins.shape[0] - 1, group_size,
                                        device=args.device).round().long()
            levels = levels.clamp_max(origins.shape[0] - 1)
            terrain.terrain_levels[ids] = levels
            terrain.env_origins[ids] = origins[levels, terrain_type]

        field = TerrainField.from_env(env)
        bridge = TerrainBridge(env, field)
        env._precision_optimization_config = precision
        env._precision_motion_error = torch.zeros((env.num_envs, 3), device=args.device)
        env._precision_previous_command = torch.zeros((env.num_envs, 3), device=args.device)
        obs, _ = env.reset(seed=args.seed)
        env._precision_previous_pose = bridge.pose().clone()
        command_term = env.command_manager.get_term("twist")
        desired = torch.zeros((env.num_envs, 3), device=args.device)
        scenario_by_env = [""] * env.num_envs
        for scenario, terrain_name, command in SCENARIOS:
            ids = ids_by_scenario[scenario]
            if args.collision_hard_cases and terrain_name in {"up", "down", "platform", "rubble"}:
                command = (.65, command[1], command[2])
            desired[ids] = desired.new_tensor(command)
            for env_id in ids.cpu().tolist():
                scenario_by_env[env_id] = scenario

        def fix_commands():
            command_term.vel_command_b.copy_(desired)
            if hasattr(command_term, "time_left"):
                command_term.time_left.fill_(10000.0)
            if hasattr(command_term, "is_standing_env"):
                command_term.is_standing_env.zero_()
            if hasattr(command_term, "is_heading_env"):
                command_term.is_heading_env.zero_()
            if hasattr(command_term, "is_world_env"):
                command_term.is_world_env.zero_()

        previous = torch.zeros((env.num_envs, 16), device=args.device)
        states, poses, contexts = [], [], []
        actions, previous_actions, contacts = [], [], []
        collisions, collision_valid, dynamic_valid, done_rows = [], [], [], []
        phase_signal = []
        total_steps = max(WINDOW_STARTS) + args.window_horizon + 1
        with torch.no_grad():
            for step in range(total_steps):
                fix_commands()
                state, pose, context = bridge.state(), bridge.pose(), bridge.context()
                action = actor(obs["actor"])
                prior_done = done_rows[-1] if done_rows else torch.zeros_like(previous[:, 0], dtype=torch.bool)
                obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
                terminated, truncated = terminated.bool(), truncated.bool()
                done = terminated | truncated
                next_state, next_pose = bridge.state(), bridge.pose()
                states.append(state)
                poses.append(pose)
                contexts.append(context)
                actions.append(action)
                previous_actions.append(previous)
                contacts.append(bridge.contacts())
                labels = torch.stack((env._nonwheel_light.float(), env._nonwheel_severe.float()), -1)
                labels_valid = env._nonwheel_label_valid.bool() & ~prior_done
                collisions.append(labels)
                collision_valid.append(labels_valid)
                dynamic_valid.append(~(done | prior_done) & torch.isfinite(state).all(-1)
                                     & torch.isfinite(next_state).all(-1))
                done_rows.append(done | prior_done)
                previous = action.masked_fill(done[:, None], 0.0)
                # Coverage signals are intentionally exposed as counts, not claims that a phase occurred.
                scan = field.scan(state, pose)
                clearance, relief, _ = field.wheel_geometry(state, pose)
                contact_now = contacts[-1][:, :4] > 0.5
                front_support = contact_now[:, :2].any(-1)
                rear_support = contact_now[:, 2:].any(-1)
                switch = (contact_now != (contacts[-2][:, :4] > 0.5)).any(-1) if step else torch.zeros_like(done)
                forward_scan = scan.reshape(env.num_envs, 21, 13)[:, 11:19]
                near_obstacle = (forward_scan[:, :, 6].amin(-1) < state[:, 0] - 0.05)
                phase_signal.append(torch.stack((near_obstacle.float(), (relief > 0.03).any(-1).float(),
                                                (~front_support & rear_support).float(), switch.float(),
                                                (relief[:, 2:] > 0.03).any(-1).float()), -1))
                if done.any():
                    # Preserve the just-recorded terminal transition and its collision
                    # label, then reset only those rows before the next auto_reset=False step.
                    obs, _ = env.reset(env_ids=done.nonzero(as_tuple=True)[0])

        # Four fixed windows per trajectory, all after at least 0.8s of real Actor motion.
        starts = torch.arange(env.num_envs, device=args.device).repeat_interleave(len(WINDOW_STARTS))
        offsets = torch.tensor(WINDOW_STARTS, device=args.device).repeat(env.num_envs)
        scenario_windows = [scenario_by_env[i] for i in starts.cpu().tolist()]
        start_state = torch.stack(states)[offsets, starts]
        start_pose = torch.stack(poses)[offsets, starts]
        window_actions = torch.stack(actions)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                               starts[:, None]]
        window_previous = torch.stack(previous_actions)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                        starts[:, None]]
        window_context = torch.stack(contexts)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                starts[:, None]]
        window_truth = torch.stack(states)[offsets[:, None] + torch.arange(1, args.window_horizon + 1, device=args.device),
                                            starts[:, None]]
        window_pose_truth = torch.stack(poses)[offsets[:, None] + torch.arange(1, args.window_horizon + 1, device=args.device),
                                                starts[:, None]]
        window_dynamics_valid = torch.stack(dynamic_valid)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                            starts[:, None]]
        window_contacts = torch.stack(contacts)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                  starts[:, None]]
        window_collisions = torch.stack(collisions)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                     starts[:, None]]
        window_collision_valid = torch.stack(collision_valid)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                               starts[:, None]]
        window_phases = torch.stack(phase_signal)[offsets[:, None] + torch.arange(args.window_horizon, device=args.device),
                                                   starts[:, None]]

        state, pose = start_state.clone(), start_pose.clone()
        predicted_states, predicted_poses, contact_logits, collision_logits = [], [], [], []
        with torch.no_grad():
            for step in range(args.window_horizon):
                ground_base = field.sample(pose[:, :2])
                features = field.features(state, pose, ground_base)
                context = torch.cat((window_context[:, step], features), -1)
                state, delta, contact, collision = model.forward_all(
                    state, window_actions[:, step], window_previous[:, step], context,
                    pose=pose, field=field, dt=env.step_dt, ground_base=ground_base,
                )
                pose = advance_pose(pose, delta)
                predicted_states.append(state)
                predicted_poses.append(pose)
                contact_logits.append(contact)
                collision_logits.append(collision)
        predicted_states = torch.stack(predicted_states, 1)
        predicted_poses = torch.stack(predicted_poses, 1)
        contact_logits = torch.stack(contact_logits, 1)
        collision_logits = torch.stack(collision_logits, 1)
        dynamic_mask = window_dynamics_valid.bool().cumprod(1).bool()
        finite_truth = torch.isfinite(window_truth).all(-1) & torch.isfinite(window_pose_truth).all(-1)
        finite_prediction = torch.isfinite(predicted_states).all(-1) & torch.isfinite(predicted_poses).all(-1)
        dynamic_mask &= finite_truth & finite_prediction

        def horizon_metrics(horizon, select=None):
            ix = horizon - 1
            mask = dynamic_mask[:, :horizon].all(-1)
            if select is not None:
                mask &= select
            pred, truth = predicted_states[:, ix], window_truth[:, ix]
            pose_pred, pose_truth = predicted_poses[:, ix], window_pose_truth[:, ix]
            state_error = pred - truth
            pose_error = pose_pred - pose_truth
            yaw_error = torch.atan2(pose_error[:, 2].sin(), pose_error[:, 2].cos())
            plane = _metrics(pose_error[:, :2], mask)
            z_pred = field.sample(pose_pred[:, :2]) + pred[:, 0]
            z_truth = field.sample(pose_truth[:, :2]) + truth[:, 0]
            wheel_linear_error = 0.086 * state_error[:, 34:38]
            axes = ("x", "y", "z")
            def axis_metrics(error, names):
                values = _metrics(error, mask)
                return {name: {"mae": values["mae"][i], "rmse": values["rmse"][i],
                               "bias": values["bias"][i]} for i, name in enumerate(names)}
            return {
                "valid_windows": int(mask.sum()),
                "finite_open_loop": bool(finite_prediction[mask, :horizon].all()) if mask.any() else False,
                "vx_vy_vz_m_s": axis_metrics(state_error[:, 4:7], axes),
                "wx_wy_wz_rad_s": axis_metrics(state_error[:, 7:10], axes),
                "low_speed_bias_vx_vy_wz": {
                    "vx_m_s": float(state_error[mask, 4].mean().cpu()) if mask.any() else None,
                    "vy_m_s": float(state_error[mask, 5].mean().cpu()) if mask.any() else None,
                    "wz_rad_s": float(state_error[mask, 9].mean().cpu()) if mask.any() else None,
                },
                "base_planar_position": {
                    "x_mae_m": plane["mae"][0] if plane["count"] else None,
                    "y_mae_m": plane["mae"][1] if plane["count"] else None,
                    "euclidean_mae_m": float(pose_error[mask, :2].norm(dim=-1).mean().cpu()) if mask.any() else None,
                    "euclidean_rmse_m": float(pose_error[mask, :2].square().sum(-1).mean().sqrt().cpu()) if mask.any() else None,
                },
                "absolute_world_height_m": _metrics((z_pred - z_truth)[:, None], mask),
                "relative_terrain_height_m": _metrics(state_error[:, 0:1], mask),
                "yaw_wrapped_rad": _metrics(yaw_error[:, None], mask),
                "leg_position_rad": _metrics(state_error[:, 10:22], mask),
                "leg_velocity_rad_s": _metrics(state_error[:, 22:34], mask),
                "wheel_angular_velocity_rad_s": _metrics(state_error[:, 34:38], mask),
                "wheel_rim_linear_velocity_m_s": _metrics(wheel_linear_error, mask),
                "wheel_contact": _contact_metrics(contact_logits[:, ix], window_contacts[:, ix], mask),
            }

        horizons = {}
        for horizon in (1, 8, 32):
            by_scenario = {name: horizon_metrics(horizon, torch.tensor(
                [item == name for item in scenario_windows], device=args.device)) for name, _, _ in SCENARIOS}
            horizons[f"H{horizon}"] = {"overall": horizon_metrics(horizon), "by_scenario": by_scenario}

        # Collision masks are independent from dynamics validity; a first terminal label stays in this set.
        trajectory_states = torch.stack(states)
        trajectory_context = torch.stack(contexts)
        trajectory_actions = torch.stack(actions)
        trajectory_previous = torch.stack(previous_actions)
        trajectory_collisions = torch.stack(collisions)
        trajectory_collision_valid = torch.stack(collision_valid)
        with torch.no_grad():
            flat_state = trajectory_states.flatten(0, 1)
            flat_pose = torch.stack(poses).flatten(0, 1)
            logits = []
            fields = (flat_state, flat_pose, trajectory_context.flatten(0, 1),
                      trajectory_actions.flatten(0, 1), trajectory_previous.flatten(0, 1))
            for state, pose, context, action, previous in zip(*(value.split(2048) for value in fields)):
                features = field.features(state, pose)
                _, _, prediction = model._raw(state, action, previous, torch.cat((context, features), -1))
                logits.append(prediction)
            real_logits = torch.cat(logits).reshape_as(trajectory_collisions)
        collision_report = _binary_metrics(real_logits, trajectory_collisions, trajectory_collision_valid)

        phase_names = ("approach_scan_cue", "wheel_tread_relief", "front_lift_with_rear_support",
                       "wheel_support_switch", "rear_wheel_tread_relief")
        phase_counts = {}
        for name, _, _ in SCENARIOS:
            rows = torch.tensor([item == name for item in scenario_windows], device=args.device)
            signals = window_phases[rows]
            phase_counts[name] = {phase: int(signals[..., index].any(-1).sum())
                                  for index, phase in enumerate(phase_names)}
        readiness = {
            "open_loop_h32_coverage": int(dynamic_mask[:, :32].all(-1).sum()),
            "collision_positive_counts": {name: collision_report[name]["positive_count"]
                                          for name in ("light", "severe")},
            "severe_collision_sufficiently_supported": collision_report["severe"]["sufficient_positive_support"],
            "phase_coverage": phase_counts,
            "undercovered_phase_scenarios": [scenario for scenario, counts in phase_counts.items()
                                             if min(counts.values()) < args.minimum_phase_windows],
        }
        return {
            "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": _checkpoint_sha(args.checkpoint),
            "step": int(checkpoint["step"]), "seed": args.seed, "envs": env.num_envs,
            "scenario_counts": {name: int(len(ids)) for name, ids in ids_by_scenario.items()},
            "real_motion_steps_before_evaluation_windows": min(WINDOW_STARTS),
            "window_starts_after_reset": list(WINDOW_STARTS), "window_horizon_steps": args.window_horizon,
            "prediction_mode": "open-loop; true initial state followed by recorded actions, recorded legal context, predicted state/pose and re-queried terrain features",
            "collision_hard_cases": args.collision_hard_cases,
            "collision_prediction_mode": "one-step collision-head diagnostics from real state/action inputs; independent collision-valid mask includes first terminal transition",
            "horizons": horizons, "collision_classifier": collision_report,
            "coverage": readiness,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--optimization-config", type=Path,
                        default=Path(__file__).with_name("precision_optimization_config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--window-horizon", type=int, choices=(32,), default=32)
    parser.add_argument("--collision-hard-cases", action="store_true",
                        help="Increase terrain difficulty and forward command for collision coverage")
    parser.add_argument("--minimum-phase-windows", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.optimization_config.is_file() or not args.checkpoint.is_file():
        parser.error("Checkpoint and optimization config must exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ordered_physics("queued", args.device):
        with aligned_source(args.reference, accelerated=True,
                            optimization_config=args.optimization_config) as source:
            sys.path[:0] = [str(source), str(source / "scripts")]
            result = evaluate(source, args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
