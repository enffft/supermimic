"""Measure one- and multi-step structured WM error on fresh Go2W transitions."""

import argparse
import json
import sys
from pathlib import Path

from reference_source import aligned_source
from training_acceleration import ordered_physics


def evaluate(source, args):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.policy import load_actor
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor = load_actor(checkpoint, args.device).eval()
    model = TerrainWorldModel.from_checkpoint(checkpoint["world_model"], args.device).eval()
    precision = load_config(source / "precision_optimization_config.json")
    cfg = go2w_velocity_terrain_env_cfg(
        play=False, history=checkpoint["history"], seed=args.seed,
        revision=checkpoint["config"].get("terrain_revision", 8),
        actor_wheel_vel=False,
        disable_front_sensor_collision=precision["collision"]["disable_front_sensor_collision"],
    )
    cfg.scene.num_envs = args.num_envs
    cfg.auto_reset = False
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 512)
    cfg.sim.njmax = max(cfg.sim.njmax or 0, 2048)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        field = TerrainField.from_env(env)
        bridge = TerrainBridge(env, field)
        env._precision_optimization_config = precision
        env._precision_motion_error = torch.zeros((env.num_envs, 3), device=args.device)
        env._precision_previous_command = torch.zeros((env.num_envs, 3), device=args.device)
        obs, _ = env.reset(seed=args.seed)
        env._precision_previous_pose = bridge.pose().clone()
        previous = torch.zeros((env.num_envs, 16), device=args.device)
        states, poses, contexts = [bridge.state()], [bridge.pose()], []
        actions, previous_actions, contacts, collisions, valid = [], [], [], [], []
        with torch.no_grad():
            for _ in range(args.horizon):
                state, pose, context = bridge.state(), bridge.pose(), bridge.context()
                action = actor(obs["actor"])
                obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
                states.append(bridge.state())
                poses.append(bridge.pose())
                contexts.append(context)
                actions.append(action)
                previous_actions.append(previous)
                contacts.append(bridge.contacts())
                collisions.append(torch.stack((env._nonwheel_light.float(),
                                               env._nonwheel_severe.float()), -1))
                valid.append(~(terminated | truncated))
                previous = action

            predicted_state, predicted_pose = states[0].clone(), poses[0].clone()
            predictions = []
            for t in range(args.horizon):
                features = field.features(predicted_state, predicted_pose)
                model_context = torch.cat((contexts[t], features), -1)
                next_state, delta, contact_logits, collision_logits = model.forward_all(
                    predicted_state, actions[t], previous_actions[t], model_context,
                    pose=predicted_pose, field=field, dt=env.step_dt,
                )
                from go2w_supermimic.core.terrain import advance_pose
                predicted_pose = advance_pose(predicted_pose, delta)
                predicted_state = next_state
                predictions.append((next_state.clone(), predicted_pose.clone(),
                                    contact_logits, collision_logits))

        def metrics(steps):
            predicted_state, predicted_pose, contact_logits, collision_logits = predictions[steps - 1]
            target_state, target_pose = states[steps], poses[steps]
            mask = torch.stack(valid[:steps]).all(0)
            mask &= torch.isfinite(target_state).all(-1) & torch.isfinite(predicted_state).all(-1)
            error = (predicted_state - target_state).abs()
            pose_error = (predicted_pose - target_pose).abs()
            result = {
                "valid_envs": int(mask.sum()),
                "finite": bool(torch.isfinite(predicted_state[mask]).all()
                               and torch.isfinite(predicted_pose[mask]).all()),
                "state_mae": {
                    "base_height_m": float(error[mask, 0].mean()),
                    "gravity_xyz": float(error[mask, 1:4].mean()),
                    "linear_velocity_xyz_m_s": float(error[mask, 4:7].mean()),
                    "angular_velocity_xyz_rad_s": float(error[mask, 7:10].mean()),
                    "joint_position_rad": float(error[mask, 10:22].mean()),
                    "joint_velocity_rad_s": float(error[mask, 22:34].mean()),
                    "wheel_velocity_rad_s": float(error[mask, 34:38].mean()),
                },
                "pose_mae": {"xy_m": float(pose_error[mask, :2].mean()),
                             "yaw_rad": float(pose_error[mask, 2].mean())},
            }
            if contact_logits is not None:
                target_contact = contacts[steps - 1]
                result["wheel_contact_accuracy"] = float((
                    (contact_logits[mask, :4].sigmoid() > .5)
                    == (target_contact[mask, :4] > .5)).float().mean())
                predicted_force = 100. * contact_logits[mask, 4:].sinh().reshape(-1, 4, 3)
                actual_force = target_contact[mask, 4:].reshape(-1, 4, 3)
                result["wheel_force_mae_n"] = float((predicted_force - actual_force).abs().mean())
            if collision_logits is not None:
                target_collision = collisions[steps - 1]
                result["collision_light_bce"] = float(torch.nn.functional.binary_cross_entropy_with_logits(
                    collision_logits[mask, :1], target_collision[mask, :1]))
                result["collision_severe_bce"] = float(torch.nn.functional.binary_cross_entropy_with_logits(
                    collision_logits[mask, 1:], target_collision[mask, 1:]))
            return result

        return {
            "checkpoint": str(args.checkpoint.resolve()), "step": int(checkpoint["step"]),
            "seed": args.seed, "envs": env.num_envs, "rollout_steps": args.horizon,
            "prediction_mode": "open-loop dynamics with recorded Actor actions; predicted states, poses and terrain features roll forward",
            "H1": metrics(1), "H8": metrics(args.horizon),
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
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--horizon", type=int, choices=(8,), default=8)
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
