"""Check the opt-in Go2W wheel observation using real Replay starts and H32."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from evaluate import FixedCommand, configure
from reference_source import aligned_source
from training_acceleration import ordered_physics


def validate(args):
    from go2w_supermimic.core.imagine import make_imagined_step
    from go2w_supermimic.core.policy import (
        WHEEL_OBSERVATION_SCALE,
        actor_feature_indices,
        frame,
        load_actor,
        push_history,
    )
    from go2w_supermimic.core.precision_optimization import load_config, mirror_observation
    from go2w_supermimic.core.replay import Replay
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
    from go2w_supermimic.core.train import constants_from_bridge
    from go2w_supermimic.core.world_model import WHEEL_VEL
    from mjlab.envs import ManagerBasedRlEnv

    old = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    new = torch.load(args.expanded, map_location="cpu", weights_only=True)
    actor_old, actor = load_actor(old, args.device), load_actor(new, args.device)
    device = args.device
    old_indices, wheel_indices = actor_feature_indices(actor.history)
    assert len(old_indices) == 245 and len(wheel_indices) == 20
    torch.testing.assert_close(actor.net[0].weight[:, old_indices], actor_old.net[0].weight, rtol=0, atol=0)
    assert not torch.count_nonzero(actor.net[0].weight[:, wheel_indices])
    torch.testing.assert_close(actor.norm.mean[old_indices], actor_old.norm.mean, rtol=0, atol=0)
    torch.testing.assert_close(actor.norm.var[old_indices], actor_old.norm.var, rtol=0, atol=0)
    torch.testing.assert_close(actor.norm.count, actor_old.norm.count, rtol=0, atol=0)
    torch.testing.assert_close(actor.norm.mean[wheel_indices], torch.zeros_like(actor.norm.mean[wheel_indices]))
    torch.testing.assert_close(actor.norm.var[wheel_indices], torch.ones_like(actor.norm.var[wheel_indices]))
    for name, value in actor_old.net.state_dict().items():
        if name != "0.weight":
            torch.testing.assert_close(value, actor.net.state_dict()[name], rtol=0, atol=0)
    for changed in ({"actor_wheel_vel": False},
                    {"observation_schema": {**new["observation_schema"], "frame_dim": 49}}):
        try:
            load_actor({**new, **changed}, args.device)
        except ValueError:
            pass
        else:
            raise AssertionError("Inconsistent wheel checkpoint metadata loaded successfully")
    control = FixedCommand()
    control.value = (.3, 0., 0.)
    cfg = configure(new, "flat", 0, control)
    cfg.seed = 2026
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        field = TerrainField.from_env(env)
        bridge = TerrainBridge(env, field)
        d = bridge.robot.data
        constants = constants_from_bridge(bridge)
        precision = load_config(args.optimization_config)
        constants["precision_optimization"] = precision
        model = TerrainWorldModel.from_checkpoint(old["world_model"], device=device).eval().requires_grad_(False)
        replay = Replay(16, 2, device, 265, terrain=True)
        obs, _ = env.reset(seed=2026)
        diffs, physical_frames = [], []
        previous = d.joint_pos.new_zeros(2, 16)
        policy_dt = env.step_dt
        with torch.no_grad():
            # Move distinct wheel joints and verify the physical observation manager's
            # named qvel lookups before letting the wheels settle.
            dq = d.joint_vel.clone()
            distinct = dq.new_tensor(((1., -2., 4., -8.), (3., -6., 9., -12.)))
            dq[:, bridge.wheels] = distinct
            bridge.robot.write_joint_state_to_sim(d.joint_pos.clone(), dq)
            env.sim.forward()
            obs = env.observation_manager.compute(update_history=True)
            torch.testing.assert_close(obs["actor"][:, wheel_indices].reshape(2, 5, 4)[:, -1],
                                       distinct * WHEEL_OBSERVATION_SCALE, rtol=0, atol=1.e-7)
            obs, _ = env.reset(seed=2026)
            for _ in range(12):
                state, pose, context = bridge.state(), bridge.pose(), bridge.context()
                history = obs["actor"].clone()
                command = env.command_manager.get_command("twist").clone()
                bias = d.encoder_bias[:, bridge.legs].clone()
                measured = frame(state, bridge.env_action(previous), command, bias, actor_wheel_vel=True)
                physical_frames.append(measured)
                latest = physical_frames[-5:]
                latest = [latest[0]] * (5 - len(latest)) + latest
                expected = torch.cat([torch.stack([v[:, i:j] for v in latest], 1).flatten(1)
                                      for i, j in ((0, 3), (3, 6), (6, 18), (18, 30), (30, 34),
                                                   (34, 50), (50, 53))], 1)
                torch.testing.assert_close(history, expected, rtol=1.e-5, atol=5.e-7)
                perturbed = history.clone()
                perturbed[:, wheel_indices] += torch.linspace(-2., 3., 20, device=device)
                action = actor(history)
                reference = actor_old(history[:, old_indices])
                diffs.extend(((action - reference).abs(), (actor(perturbed) - reference).abs()))
                obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
                assert not (terminated | truncated).any()
                replay.add(state=state, action=action, previous=previous, context=context, next=bridge.state(),
                           pose=pose, valid=state.new_ones(2, 1), history=history, command=command, bias=bias,
                           world_pose=pose)
                previous = action
            obs, _ = env.reset(env_ids=torch.tensor([0], device=device))
            reset_wheels = obs["actor"][:, wheel_indices].reshape(2, 5, 4)
            torch.testing.assert_close(reset_wheels[0], reset_wheels[0, -1].expand(5, 4), rtol=0, atol=0)
            # Only the newly reset world gets first-frame fill.
            torch.testing.assert_close(reset_wheels[1, -1], bridge.state()[1, WHEEL_VEL] * WHEEL_OBSERVATION_SCALE)
            assert not torch.equal(reset_wheels[1], reset_wheels[1, -1].expand(5, 4))
        batch = {k: v[:, 0] for k, v in replay.sample(4, 1).items()}
        history = batch["history"]
        torch.testing.assert_close(history[:, wheel_indices].reshape(-1, 5, 4)[:, -1],
                                   batch["state"][:, WHEEL_VEL] * WHEEL_OBSERVATION_SCALE)
        mirror = mirror_observation(history, 5)
        order = [1, 0, 3, 2]
        torch.testing.assert_close(mirror[:, wheel_indices].reshape(-1, 5, 4),
                                   history[:, wheel_indices].reshape(-1, 5, 4)[..., order], rtol=0, atol=0)
        torch.testing.assert_close(mirror_observation(mirror, 5), history, rtol=0, atol=0)
        torch.testing.assert_close(mirror[:, old_indices], mirror_observation(history[:, old_indices], 5), rtol=0, atol=0)
        step = make_imagined_step(model, actor, constants, defaultdict(float, track_linear_velocity=1.),
                                  bridge.to_env, policy_dt, False, field)
        state, previous, pose = (batch[k] for k in ("state", "previous", "world_pose"))
        scan, ground = field.scan_with_base(state, pose)
        command, context, bias = (batch[k] for k in ("command", "context", "bias"))
        motion_error = state.new_zeros(len(state), 3)
        course = state.new_zeros(len(state), 5)
        gradient = {}
        for i in range(32):
            before = history
            state, previous, history, pose, scan, ground, _, _, motion_error = step(
                state, previous, history, pose, scan, ground, command, context, bias, motion_error, course)
            predicted = state[:, WHEEL_VEL] * WHEEL_OBSERVATION_SCALE
            frames = history[:, wheel_indices].reshape(-1, 5, 4)
            torch.testing.assert_close(frames[:, -1], predicted)
            torch.testing.assert_close(frames[:, :-1], before[:, wheel_indices].reshape(-1, 5, 4)[:, 1:])
            check = frame(state, bridge.env_action(previous), command, bias, actor_wheel_vel=True)
            torch.testing.assert_close(history, push_history(before, check, actor.history, actor_wheel_vel=True))
            assert torch.isfinite(history).all()
            if i in (0, 31):
                sensitivity, = torch.autograd.grad(frames[:, -1].square().sum(), actor.net[0].weight, retain_graph=True)
                gradient[str(i + 1)] = float(sensitivity.norm())
                assert torch.isfinite(sensitivity).all() and gradient[str(i + 1)] > 0.
        # Deliberately add sensitivity to the newest wheel frame in a test
        # Actor to check the next inference's gradient into the WM state.
        next_actor = load_actor(new, device)
        with torch.no_grad():
            next_actor.net[0].weight[:, wheel_indices[-4:]] = .003
        into_state, = torch.autograd.grad(next_actor(history).sum(), state)
        through_wheels = float(into_state[:, WHEEL_VEL].norm())
        assert through_wheels > 0.
        diffs = torch.cat(diffs)
        assert float(diffs.max()) < 2.e-5
        return {"device": device, "frames": len(physical_frames), "history_dimensions": [245, 265],
                "max_abs_action_difference": float(diffs.max()), "mean_abs_action_difference": float(diffs.mean()),
                "leg_max_abs_difference": float(diffs[:, :12].max()), "wheel_max_abs_difference": float(diffs[:, 12:].max()),
                "real_history_and_reset": True, "mirror": True, "schema_mismatch_rejected": True, "imagined_steps": 32,
                "wheel_history_gradient_to_actor": gradient, "next_actor_gradient_into_wm_wheels": through_wheels}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expanded", required=True, type=Path)
    parser.add_argument("--optimization-config", type=Path, default=Path(__file__).with_name("precision_optimization_config.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    torch.set_num_threads(1)
    with aligned_source(args.reference, accelerated=True, optimization_config=args.optimization_config) as source:
        sys.path[:0] = [str(source), str(source / "scripts")]
        with ordered_physics("queued", args.device):
            result = validate(args)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(result)


if __name__ == "__main__":
    main()
