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

EXPERT_QUICK = [(0, 0.), (0, -.10), (0, .30), (1, -.10), (1, .10), (2, -.20), (2, .20)]
EXPERT_FULL = [(0, 0.)] + [(axis, speed) for axis, speeds in enumerate((
    (-.30, -.10, -.05, .05, .10, .30, .50, 1.),
    (-.40, -.20, -.10, -.05, -.02, .02, .05, .10, .20, .40),
    (-1., -.40, -.20, -.10, -.04, .04, .10, .20, .40, 1.),
)) for speed in speeds]


def contact_summary(contacts):
    code = contacts.astype(int) @ np.array([1, 2, 4, 8])
    cuts = np.r_[0, 1 + np.flatnonzero(code[1:] != code[:-1]), len(code)]
    pairs = [int(code[i]) for i, j in zip(cuts[:-1], cuts[1:]) if j-i >= 2 and code[i] in (6, 9)]
    return float(np.mean(np.isin(code, [6, 9]))), sum(a != b for a, b in zip(pairs, pairs[1:]))


def startup_delay(velocity, target, dt):
    """Time until four consecutive frames at 20% or more of signed target speed."""
    if not target or len(velocity) < 4:
        return None
    crossed = np.lib.stride_tricks.sliding_window_view(velocity/target >= .20, 4).all(-1)
    hits = np.flatnonzero(crossed)
    return float(hits[0]*dt) if len(hits) else None


def expert_motion_errors(matcher, states, ids, start, end, fixed, command_mask):
    from go2w_supermimic.core.phase_invariant_tracking import motion_features

    strides = torch.arange(start, max(start, end-matcher.horizon+1), matcher.horizon)
    windows = strides[:, None] + matcher.frames
    offsets = strides + 1
    if fixed:
        legal_starts = command_mask.nonzero().flatten()
        if len(legal_starts) < matcher.horizon:
            return {}
        offsets = legal_starts[0] + strides - start
        keep = offsets+matcher.horizon-1 <= legal_starts[-1]
        windows, offsets = windows[keep], offsets[keep]
    if not len(offsets):
        return {}
    observed = motion_features(states[windows])
    frame_weights = observed.new_ones((1, matcher.horizon))
    hint = None
    targets = []
    for prediction, offset in zip(observed, offsets):
        _, phase = matcher.loss(prediction[None], ids, offset.reshape(1), frame_weights, hint)
        targets.append(matcher.targets(ids, phase)[0])
        cycle_start, period = matcher.cycle_start[ids], matcher.cycle_period[ids]
        in_cycle = (phase >= cycle_start) & (phase < cycle_start+period)
        hint = torch.where(in_cycle, matcher.project(ids, phase, matcher.horizon), -1)
    matched = torch.stack(targets)
    joint_error = observed[..., :12] - matched[..., :12]
    wheel_mask = matched[..., 16:20].bool()
    wheel_error = observed[..., 12:16] - matched[..., 12:16]
    return dict(phase_matched_joint_rmse_rad=float(joint_error.square().mean().sqrt()),
                phase_matched_joint_rate_rmse_rad_s=float(joint_error.diff(dim=1).square().mean().sqrt()/matcher.dt),
                phase_matched_support_wheel_rmse_rad_s=float(wheel_error[wheel_mask].square().mean().sqrt())
                    if wheel_mask.any() else None)


def evaluate(args):
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.bridge import Go2WBridge, pose_delta
    from go2w_supermimic.core.motion_estimator import horizontal_velocity
    from go2w_supermimic.core.policy import StatefulActor, checkpoint_wheel_vel, load_actor
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.core.reference_tracking import BASE_ANG, BASE_LIN, COMMAND, CONTACT, ReferenceBank
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    has_estimator = "motion_estimator_state_dict" in checkpoint
    case_sets = {"legacy": CASES, "expert-quick": EXPERT_QUICK, "expert-full": EXPERT_FULL}
    cases = args.case or case_sets[args.case_set]
    expert_metrics = args.tracking_config is not None
    physics = load_config(TOOL_DIR / "precision_post_training_config.json")
    cfg = go2w_velocity_terrain_env_cfg(
        play=True, history=checkpoint["history"], seed=0, revision=checkpoint["config"]["terrain_revision"],
        actor_wheel_vel=checkpoint_wheel_vel(checkpoint),
        disable_front_sensor_collision=physics["collision"]["disable_front_sensor_collision"])
    cfg.scene.num_envs = len(cases) * 2 * args.repeats
    cfg.episode_length_s = args.seconds + 5.
    cfg.rewards = {}
    cfg.curriculum = {}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.terminations.pop("course_exit", None)
    command_table = torch.zeros((len(cases), 3), device=args.device)
    for i, (axis, speed) in enumerate(cases):
        command_table[i, axis] = speed
    nominal = command_table.repeat_interleave(2 * args.repeats, 0)
    envelope = torch.arange(len(nominal), device=args.device) % (2 * args.repeats) >= args.repeats
    controls = BatchCommands()
    controls.value = nominal
    cfg.commands["twist"] = controls.config()
    actor = StatefulActor(checkpoint, args.device) if has_estimator else load_actor(checkpoint, args.device).eval()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        bridge = Go2WBridge(env)
        if bridge.to_env != checkpoint["env_action_order"] or env.step_dt != checkpoint["dt"]:
            raise ValueError("Checkpoint and evaluation environment disagree on the control interface")
        dt = env.step_dt
        default_q = bridge.robot.data.default_joint_pos[0, bridge.legs]
        bank = ReferenceBank.load(args.motion_bank, default_q, args.device)
        ids = torch.tensor([bank.lookup(row) for row in nominal.cpu()], device=args.device)
        command_steps = round(args.seconds / dt)
        rest_steps = round(2. / dt)
        restart_step = command_steps + rest_steps
        steps = restart_step + (rest_steps if expert_metrics else 0)
        references = bank.sequence(ids, torch.zeros_like(ids), steps + 1).transpose(0, 1)
        scheduled = nominal.expand(steps + 1, -1, -1).clone()
        scheduled[command_steps:restart_step] = 0.
        if not expert_metrics:
            scheduled[restart_step:] = 0.
        scheduled = torch.where(envelope[None, :, None], references[..., COMMAND], scheduled)
        controls.value = scheduled[0]
        obs, _ = env.reset(seed=args.seed)
        origin = bridge.pose().clone()
        first_done = torch.full((len(nominal),), steps, dtype=torch.long, device=args.device)
        flags = torch.zeros((len(nominal), 2), dtype=torch.bool, device=args.device)
        traces, physical = [], []
        expert_states, axial = [], []
        if expert_metrics:
            from go2w_supermimic.core.wheel_axial_slip import axial_velocity
        robot = bridge.robot.data
        joints = list(bridge.legs) + list(bridge.wheels)
        with torch.no_grad():
            for step in range(steps):
                torch.testing.assert_close(obs["actor"][:, -3:], scheduled[step])
                previous_state = bridge.state()
                action = actor(obs["actor"])
                estimate_error = (actor.recurrent[:, 64:66] - horizontal_velocity(previous_state)) \
                    if has_estimator else torch.zeros_like(previous_state[:, 4:6])
                controls.value = scheduled[step + 1]
                obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
                done = terminated | truncated
                fresh = (first_done == steps) & done
                first_done[fresh] = step
                flags[fresh] = torch.stack((env.termination_manager.get_term("fell_over"),
                                            env._nonwheel_severe), -1)[fresh]
                if has_estimator:
                    actor.reset(done)
                state, pose = bridge.state(), bridge.pose()
                velocity = torch.cat((horizontal_velocity(state), state[:, 9:10]), -1)
                motion = pose_delta(origin, pose)
                contacts = bridge.contacts()[:, :4]
                if expert_metrics:
                    expert_states.append(state)
                    axial.append(axial_velocity(state, default_q))
                wheel_z = env.sim.data.geom_xpos[:, bridge.geoms, 2]
                axle_z = env.sim.data.geom_xmat[:, bridge.geoms].reshape(-1, 4, 3, 3)[..., 2, 2]
                clearance = wheel_z - .026*axle_z.abs() - .086*(1 - axle_z.square()).clamp_min(0.).sqrt()
                traces.append(torch.cat((velocity, motion, contacts, clearance, scheduled[step],
                                         estimate_error), -1))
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
        if expert_metrics:
            extra_states = torch.stack(expert_states).cpu()
            slips = torch.stack(axial).cpu().numpy()
            commands_applied = scheduled[:-1].cpu().numpy()
        if not (np.isfinite(data).all() and np.isfinite(physical_data).all()):
            raise RuntimeError("Non-finite evaluation state")
    finally:
        env.close()
    rows = []
    if expert_metrics:
        from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows

        cpu_bank = ReferenceBank.load(args.motion_bank, default_q.cpu(), "cpu")
        tracking = json.loads(args.tracking_config.read_text())
        matcher = PhaseWindows(cpu_bank, tracking, dt)
        cpu_ids = ids.cpu()
    for i, (axis, speed) in enumerate(cases):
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
            if expert_metrics:
                desired = commands_applied[start:end, col]
            ref_diag, expected_changes = contact_summary(ref_contacts[start+1:end+1, col] > .5) if active else (0., 0)
            row = {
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
            }
            if expert_metrics:
                err = moving[:, :3]-desired
                motion_end = min(int(ends[col]), command_steps)
                command_integral = commands_applied[:motion_end, col].sum(0)*dt
                integral_error = data[:motion_end, col, :3].sum(0)*dt-command_integral
                contact = moving[:, 6:10] > .5
                wheel_slip = slips[start:end, col][contact]
                command_mask = (cpu_bank.data[cpu_ids[col], :, COMMAND] == torch.from_numpy(nom[col])).all(-1)
                command_mask &= torch.arange(len(command_mask)) < cpu_bank.lengths[cpu_ids[col]]
                if len(err) >= 32:
                    window_err = np.lib.stride_tricks.sliding_window_view(err, 32, axis=0).mean(-1)
                    row["h32_velocity_rmse"] = np.sqrt((window_err**2).mean(0)).tolist()
                row.update(
                    velocity_bias=err.mean(0).tolist() if active else None,
                    velocity_error_std=err.std(0).tolist() if active else None,
                    completion_ratio=float(moving[:, axis].sum()/desired[:, axis].sum()) if speed and active
                        and abs(desired[:, axis].sum()) > 1e-8 else None,
                    integrated_command_error=integral_error.tolist(),
                    axial_support_slip_mean_m_s=float(np.abs(wheel_slip).mean()) if len(wheel_slip) else None,
                    action_saturation_fraction=float((np.abs(physical_data[start:end, col, 23:39]) >= .99).mean())
                        if active else None,
                    **expert_motion_errors(matcher, extra_states[:, col], cpu_ids[col:col+1],
                                           start, end, not modes[col], command_mask),
                )
                if not modes[col] and speed:
                    rest_end = min(int(ends[col]), restart_step)
                    row["startup_delay_s"] = startup_delay(data[:motion_end, col, axis], speed, dt)
                    row["restart_delay_s"] = startup_delay(data[restart_step:ends[col], col, axis], speed, dt)
                    row["stop_drift_se2"] = None
                    if rest_end > command_steps:
                        stopped, restarted = torch.from_numpy(data[[command_steps-1, rest_end-1], col, 3:6]).split(1)
                        row["stop_drift_se2"] = pose_delta(stopped, restarted)[0].tolist()
            rows.append(row)
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.metrics_only:
        np.savez_compressed(args.output / "telemetry.npz", values=data, physical=physical_data, commands=nom,
                            envelope=modes, first_done=ends, dt=dt,
                            **({"axial_slip": slips, "state": extra_states.numpy()} if expert_metrics else {}))
    result = {"iteration": checkpoint["step"], "checkpoint_sha256": sha256(args.checkpoint),
              "seconds": args.seconds, "seed": args.seed, "ordinary_stand": True,
              "estimator_present": has_estimator, "trials": rows}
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
    parser.add_argument("--case-set", choices=("legacy", "expert-quick", "expert-full"), default="legacy")
    parser.add_argument("--case", action="append", nargs=2, metavar=("AXIS", "SPEED"), help="Override the case set")
    parser.add_argument("--tracking-config", type=Path, help="Enable ideal-command and phase-matched expert metrics")
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 2. or args.repeats < 1:
        parser.error("Use a command duration greater than two seconds and at least one repeat")
    if args.case:
        try:
            args.case = [(AXES.index(axis), float(speed)) for axis, speed in args.case]
        except ValueError:
            parser.error("Each case needs vx, vy or wz and a numeric speed")
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        with ordered_physics("queued", args.device):
            evaluate(args)
