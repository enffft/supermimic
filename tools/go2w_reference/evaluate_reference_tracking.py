"""Evaluate a V9 checkpoint from ordinary stands using fixed and Motion Bank commands."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from benchmark_tracking import BatchCommands, sha256
from reference_source import aligned_source, TOOL_DIR
from training_acceleration import ordered_physics

AXES = ("vx", "vy", "wz")
CASES = [(0, 0.)]
for axis, speeds in enumerate(((.30,), (.05, .10, .20), (.10, .20, .40))):
    CASES.extend((axis, sign * speed) for speed in speeds for sign in (-1, 1))


def contact_summary(contacts):
    code = contacts.astype(int) @ np.array([1, 2, 4, 8])
    cuts = np.r_[0, 1 + np.flatnonzero(code[1:] != code[:-1]), len(code)]
    pairs = [int(code[i]) for i, j in zip(cuts[:-1], cuts[1:]) if j-i >= 2 and code[i] in (6, 9)]
    return float(np.mean(np.isin(code, [6, 9]))), sum(a != b for a, b in zip(pairs, pairs[1:]))


def evaluate(args):
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.bridge import Go2WBridge, pose_delta
    from go2w_supermimic.core.motion_estimator import horizontal_velocity
    from go2w_supermimic.core.policy import StatefulActor
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.core.reference_tracking import BASE_ANG, BASE_LIN, COMMAND, CONTACT, ReferenceBank
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    physics = load_config(TOOL_DIR / "precision_post_training_config.json")
    cfg = go2w_velocity_terrain_env_cfg(
        play=True, history=checkpoint["history"], seed=0, revision=checkpoint["config"]["terrain_revision"],
        actor_wheel_vel=True, disable_front_sensor_collision=physics["collision"]["disable_front_sensor_collision"])
    cfg.scene.num_envs = len(CASES) * 2 * args.repeats
    cfg.episode_length_s = args.seconds + 5.
    cfg.rewards = {}
    cfg.curriculum = {}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.terminations.pop("course_exit", None)
    command_table = torch.zeros((len(CASES), 3), device=args.device)
    for i, (axis, speed) in enumerate(CASES):
        command_table[i, axis] = speed
    nominal = command_table.repeat_interleave(2 * args.repeats, 0)
    envelope = torch.arange(len(nominal), device=args.device) % (2 * args.repeats) >= args.repeats
    controls = BatchCommands()
    controls.value = nominal
    cfg.commands["twist"] = controls.config()
    actor = StatefulActor(checkpoint, args.device)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        bridge = Go2WBridge(env)
        if bridge.to_env != checkpoint["env_action_order"] or env.step_dt != checkpoint["dt"]:
            raise ValueError("Checkpoint and evaluation environment disagree on the control interface")
        dt = env.step_dt
        bank = ReferenceBank.load(args.motion_bank, bridge.robot.data.default_joint_pos[0, bridge.legs], args.device)
        ids = torch.tensor([bank.lookup(row) for row in nominal.cpu()], device=args.device)
        command_steps = round(args.seconds / dt)
        steps = command_steps + round(2. / dt)
        references = bank.sequence(ids, torch.zeros_like(ids), steps + 1).transpose(0, 1)
        scheduled = nominal.expand(steps + 1, -1, -1).clone()
        scheduled[command_steps:] = 0.
        scheduled = torch.where(envelope[None, :, None], references[..., COMMAND], scheduled)
        controls.value = scheduled[0]
        obs, _ = env.reset(seed=args.seed)
        origin = bridge.pose().clone()
        first_done = torch.full((len(nominal),), steps, dtype=torch.long, device=args.device)
        flags = torch.zeros((len(nominal), 2), dtype=torch.bool, device=args.device)
        traces, physical = [], []
        robot = bridge.robot.data
        joints = list(bridge.legs) + list(bridge.wheels)
        with torch.no_grad():
            for step in range(steps):
                torch.testing.assert_close(obs["actor"][:, -3:], scheduled[step])
                previous_state = bridge.state()
                action = actor(obs["actor"])
                estimate = actor.recurrent[:, 64:66]
                controls.value = scheduled[step + 1]
                obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
                done = terminated | truncated
                fresh = (first_done == steps) & done
                first_done[fresh] = step
                flags[fresh] = torch.stack((env.termination_manager.get_term("fell_over"),
                                            env._nonwheel_severe), -1)[fresh]
                actor.reset(done)
                state, pose = bridge.state(), bridge.pose()
                velocity = torch.cat((horizontal_velocity(state), state[:, 9:10]), -1)
                motion = pose_delta(origin, pose)
                contacts = bridge.contacts()[:, :4]
                wheel_z = env.sim.data.geom_xpos[:, bridge.geoms, 2]
                axle_z = env.sim.data.geom_xmat[:, bridge.geoms].reshape(-1, 4, 3, 3)[..., 2, 2]
                clearance = wheel_z - .026*axle_z.abs() - .086*(1 - axle_z.square()).clamp_min(0.).sqrt()
                traces.append(torch.cat((velocity, motion, contacts, clearance, scheduled[step],
                                         estimate - horizontal_velocity(previous_state)), -1))
                position = torch.cat((motion[:, :2], robot.root_link_pos_w[:, 2:3]), -1)
                physical.append(torch.cat((position, robot.root_link_quat_w, robot.joint_pos[:, joints], action), -1))
        data = torch.stack(traces).cpu().numpy()
        physical_data = torch.stack(physical).cpu().numpy()
        ends = first_done.cpu().numpy()
        flags = flags.cpu().numpy()
        nom = nominal.cpu().numpy()
        modes = envelope.cpu().numpy()
        ref_velocity = torch.cat((references[..., BASE_LIN][..., :2],
                                  references[..., BASE_ANG][..., 2:3]), -1).cpu().numpy()
        ref_contacts = references[..., CONTACT].cpu().numpy()
        if not (np.isfinite(data).all() and np.isfinite(physical_data).all()):
            raise RuntimeError("Non-finite evaluation state")
    finally:
        env.close()
    rows = []
    for i, (axis, speed) in enumerate(CASES):
        for j in range(2 * args.repeats):
            col = i * 2 * args.repeats + j
            end = min(command_steps, ends[col])
            start = min(round(2./dt) if not modes[col] else round(.8/dt), end)
            if modes[col] and speed:
                # Run the held final state in the episode, but score the phase
                # with the requested velocity separately from the stop interval.
                plateau = np.flatnonzero(np.isclose(data[:end, col, 14+axis], speed))
                if len(plateau):
                    start, end = int(plateau[0]), int(plateau[-1]+1)
            moving = data[start:end, col]
            active = bool(len(moving))
            diag, changes = contact_summary(moving[:, 6:10] > .5) if active else (0., 0)
            desired = ref_velocity[start+1:end+1, col] if modes[col] else nom[col]
            ref_diag, expected_changes = contact_summary(ref_contacts[start+1:end+1, col] > .5) if active else (0., 0)
            rows.append({
                "axis": AXES[axis] if speed else "stand", "target": speed, "trial": j % args.repeats,
                "mode": "envelope" if modes[col] else "fixed", "sample": col,
                "measurement_s": (end-start)*dt,
                "velocity": moving[:, :3].mean(0).tolist() if active else None,
                "velocity_rmse": np.sqrt(np.mean((moving[:, :3]-desired)**2, 0)).tolist() if active else None,
                "integrated_motion": (data[:min(command_steps, ends[col]), col, :3].sum(0)*dt).tolist(),
                "diagonal_fraction": diag, "diagonal_alternations": changes,
                "reference_diagonal_fraction": ref_diag, "reference_alternations": expected_changes,
                "lift_peak_mm": float(np.maximum(moving[:, 10:14].max(), 0.)*1000) if active else None,
                "hip_saturation": (np.abs(physical_data[start:end, col, 23:35:3]) >= .99).mean(0).tolist()
                                  if active else None,
                "fall": bool(flags[col, 0]), "severe_collision": bool(flags[col, 1]),
                "first_done_s": float(ends[col]*dt) if ends[col] < steps else None,
            })
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "telemetry.npz", values=data, physical=physical_data, commands=nom,
                        envelope=modes, first_done=ends, dt=dt)
    result = {"iteration": checkpoint["step"], "checkpoint_sha256": sha256(args.checkpoint),
              "seconds": args.seconds, "seed": args.seed, "ordinary_stand": True, "trials": rows}
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Completed {len(rows)} ordinary-stand evaluations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion-bank", type=Path, default=Path("data/go2w_motion_bank"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.seconds <= 2. or args.repeats < 1:
        parser.error("Use a command duration greater than two seconds and at least one repeat")
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        with ordered_physics("queued", args.device):
            evaluate(args)
