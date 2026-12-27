"""Compare one-step V9 WM and MJLab responses to paired actuator perturbations."""
import argparse
import json
from pathlib import Path
import sys

import torch

from benchmark_tracking import BatchCommands, sha256
from reference_source import aligned_source, TOOL_DIR
from training_acceleration import ordered_physics


def run(args):
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.motion_estimator import horizontal_velocity
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.core.reference_tracking import (
        LEG_Q, ReferenceBank, reference_error_step, tracking_reward,
    )
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField, advance_pose
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["reference_tracking_config"]
    training = load_config(TOOL_DIR / "precision_post_training_config.json")
    cases = [(axis, speed, state) for axis, amplitude in ((1, .20), (2, .40))
             for speed in (-amplitude, amplitude) for state in ("stand", "before_support_change")]
    cfg = go2w_velocity_terrain_env_cfg(
        play=True, history=checkpoint["history"], seed=0, revision=checkpoint["config"]["terrain_revision"],
        actor_wheel_vel=True, disable_front_sensor_collision=training["collision"]["disable_front_sensor_collision"])
    cfg.scene.num_envs = 2 * len(cases)
    cfg.rewards = {}
    cfg.curriculum = {}
    cfg.events = {name: event for name, event in cfg.events.items() if event.mode != "startup"}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.terminations.pop("course_exit", None)
    commands = torch.zeros((cfg.scene.num_envs, 3), device=args.device)
    for i, (axis, speed, _) in enumerate(cases):
        commands[2*i:2*i+2, axis] = speed
    controls = BatchCommands()
    controls.value = commands
    cfg.commands["twist"] = controls.config()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        field = TerrainField(torch.zeros((2, 2), device=args.device), (-100., -100.), 200.)
        bridge = TerrainBridge(env, field)
        model = TerrainWorldModel.from_checkpoint(checkpoint["world_model"], device=args.device).eval()
        bank = ReferenceBank.load(args.motion_bank, bridge.robot.data.default_joint_pos[0, bridge.legs], args.device)
        bank.configure_episodes(config, "A", 32, env.step_dt)
        ids = torch.tensor([bank.lookup(row) for row in commands.cpu()], device=args.device)
        frame = torch.zeros_like(ids)
        reset_ids = ids.clone()
        standing = bank.lookup(torch.zeros(3))
        directions = torch.zeros((len(ids), 16), device=args.device)
        for i, (axis, _, state_name) in enumerate(cases):
            group = slice(2*i, 2*i+2)
            clip = ids[2*i]
            if state_name == "stand":
                reset_ids[group] = standing
            else:
                safe = bank.support_frames[clip]
                weights = bank.rsi_weights[clip]
                picked = safe[(weights == weights.max()) & (weights > 0)][0]
                frame[group] = picked
            if axis == 1:
                current = bank.frame(ids[group], frame[group])[:, LEG_Q]
                future = bank.frame(ids[group], frame[group] + 12)[:, LEG_Q]
                direction = future - current
                directions[group, :12] = direction / direction.abs().amax(-1, keepdim=True).clamp_min(1e-4)
            else:
                directions[group, 12:] = commands.new_tensor([-1., 1., -1., 1.])
        # Identical qpos/qvel and physics randomization across each pair.
        env.reset(seed=2026)
        all_envs = torch.arange(len(ids), device=args.device)
        bank.reset_state(bridge.robot, all_envs, reset_ids, frame, env.scene.env_origins[:, :2],
                         bridge.legs, bridge.wheels)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.sim.sense()
        state, pose, context = bridge.state(), bridge.pose(), bridge.context()
        torch.testing.assert_close(state[::2], state[1::2], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(context[::2], context[1::2], atol=1e-6, rtol=1e-6)
        current_ref, target = bank.frame(ids, frame), bank.frame(ids, frame + 1)
        zeros = torch.zeros_like(pose)
        action = directions * args.amplitude
        action[::2] *= -1
        with torch.no_grad():
            features = torch.cat((context, field.features(state, pose)), -1)
            expected, delta, logits, _ = model.forward_all(
                state, action, torch.zeros_like(action), features, pose=pose, field=field, dt=env.step_dt)
            predicted_pose = advance_pose(pose, delta)
            predicted_height = field.wheel_geometry(expected, predicted_pose)[0]
            expected_error = reference_error_step(zeros, delta, current_ref, target, env.step_dt,
                                                  config["reference_error_tau"])
            expected_reward = tracking_reward(
                expected, predicted_pose, pose, target, bridge.robot.data.default_joint_pos[0, bridge.legs],
                contact_probability=logits[:, :4].sigmoid(), config=config, reference_error=expected_error)[0]
            _, _, term, trunc, _ = env.step(bridge.env_action(action))
            measured, measured_pose = bridge.state(), bridge.pose()
            measured_contact = bridge.contacts()[:, :4]
            wheel_z = env.sim.data.geom_xpos[:, bridge.geoms, 2]
            axle_z = env.sim.data.geom_xmat[:, bridge.geoms].reshape(-1, 4, 3, 3)[..., 2, 2]
            measured_height = wheel_z - .026*axle_z.abs() - .086*(1-axle_z.square()).clamp_min(0.).sqrt()
            measured_error = reference_error_step(zeros, pose_delta(pose, measured_pose), current_ref, target,
                                                  env.step_dt, config["reference_error_tau"])
            measured_reward = tracking_reward(
                measured, measured_pose, pose, target, bridge.robot.data.default_joint_pos[0, bridge.legs],
                wheel_centers=bridge.wheel_centers(), contact_probability=measured_contact,
                config=config, reference_error=measured_error)[0]
            def fields(state, heights, contact, reward):
                return torch.cat((horizontal_velocity(state)[:, 1:2], state[:, 9:10],
                                  heights, contact, reward[:, None]), -1)
            actual = fields(measured, measured_height, measured_contact, measured_reward)
            predicted = fields(expected, predicted_height, logits[:, :4].sigmoid(), expected_reward)
            results = []
            names = ("vy", "wz", *(f"lift_{leg}" for leg in ("FL", "FR", "RL", "RR")),
                     *(f"contact_{leg}" for leg in ("FL", "FR", "RL", "RR")), "tracking_reward")
            for i, (axis, speed, name) in enumerate(cases):
                left, right = 2*i, 2*i+1
                measured_change = actual[right] - actual[left]
                predicted_change = predicted[right] - predicted[left]
                results.append(dict(axis=axis, command=speed, start=name, reference_frame=int(frame[left]),
                                    valid=not bool((term | trunc)[left:right+1].any()),
                                    mjlab_delta=dict(zip(names, measured_change.tolist())),
                                    wm_delta=dict(zip(names, predicted_change.tolist()))))
    finally:
        env.close()
    args.output.write_text(json.dumps({
        "checkpoint_sha256": sha256(args.checkpoint), "step": checkpoint["step"],
        "amplitude": args.amplitude, "delta_definition": "plus_action minus minus_action after one 20 ms tick",
        "pairs": results}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--motion-bank", type=Path, default=Path("data/go2w_motion_bank"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amplitude", type=float, default=.15)
    args = parser.parse_args()
    if not 0. < args.amplitude <= 1.:
        parser.error("Amplitude must be in (0, 1]")
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        with ordered_physics("queued", args.device):
            run(args)
