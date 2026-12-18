"""Capture exact paired physics and complete MuJoCo states for group-meeting playback."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate_structured_joint import CONFIG, SEED, Trial, load_entries, roll_batch, sha, trial_sets
from external_actor import WEIGHT_SHA, external_entry
from reference_source import aligned_source
from training_acceleration import ordered_physics

OURS_SHA = "5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5"
DT = .02
CASES = ("low_speed_lateral", "low_speed_stairs", "figure8", "mixed")


def smooth_phase(t, duration, ramp=3.):
    """Raised-cosine phase speed. Its integral advances exactly one revolution."""
    u = np.clip(t, 0., duration)
    edge = np.minimum(u, duration - u)
    speed = np.where(edge < ramp, .5 * (1 - np.cos(np.pi * edge / ramp)), 1.)
    # Analytic integral of the phase speed, symmetric at the two endpoints.
    rising = .5 * (edge - ramp / np.pi * np.sin(np.pi * edge / ramp))
    integral = np.where(u < ramp, rising, np.where(u > duration-ramp, duration-ramp-rising, u-ramp/2))
    factor = 2 * np.pi / (duration - ramp)
    return integral * factor, speed * factor


def schedule(name, yaw):
    duration = 40. if name == "figure8" else 32.
    t = np.arange(round(duration / DT) + 1, dtype=np.float64) * DT
    phase, rate = smooth_phase(t, duration)
    if name == "figure8":
        xdot = 1.5 * np.cos(phase) * rate
        ydot = 1.2 * np.cos(2*phase) * rate
        c, s = np.cos(yaw), np.sin(yaw)
        command = np.column_stack((c*xdot + s*ydot, -s*xdot + c*ydot, np.zeros_like(t)))
    else:
        command = np.column_stack((.30*np.sin(phase), .20*np.sin(2*phase), .35*np.sin(phase)))
    command[[0, -1]] = 0.
    return duration, command.astype(np.float32)


def integrate_commands(initial, command):
    """Exact SE(2) exponential for each constant body-frame control interval."""
    command = np.asarray(command, dtype=np.float64)
    theta = command[:, 2] * DT
    heading = initial[2] + np.r_[0., np.cumsum(theta)]
    # sinc and its half-angle form avoid cancellation at zero yaw rate.
    s = np.sinc(theta / np.pi)
    c = .5 * theta * np.sinc(theta / (2*np.pi))**2
    x = DT * (s*command[:, 0] - c*command[:, 1])
    y = DT * (c*command[:, 0] + s*command[:, 1])
    dx = np.cos(heading[:-1])*x - np.sin(heading[:-1])*y
    dy = np.sin(heading[:-1])*x + np.cos(heading[:-1])*y
    return np.column_stack((initial[0] + np.r_[0., np.cumsum(dx)],
                            initial[1] + np.r_[0., np.cumsum(dy)], heading))


class StateRecorder:
    def __init__(self, path):
        self.path = path
        self.qpos, self.qvel, self.pose, self.velocity, self.command = [], [], [], [], []

    def __call__(self, env, bridge, tick, command):
        d = bridge.robot.data
        if tick == 0:
            self.origins = env.scene.env_origins.cpu().numpy().copy()
            model = env.sim.mj_model
            mujoco.mj_saveModel(model, str(self.path), None)
        self.qpos.append(env.sim.data.qpos.clone())
        self.qvel.append(env.sim.data.qvel.clone())
        self.pose.append(torch.cat((d.root_link_pos_w[:, :2], d.heading_w[:, None]), -1).clone())
        self.velocity.append(torch.cat((d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3]), -1).clone())
        if command is not None:
            self.command.append(command.clone())

    def arrays(self):
        return {name: torch.stack(getattr(self, name)).cpu().numpy()
                for name in ("qpos", "qvel", "pose", "velocity", "command")}


def angle_difference(a, b):
    return np.arctan2(np.sin(a-b), np.cos(a-b))


def metrics(pose, velocity, reference, command):
    xy = np.linalg.norm(pose[:, :2] - reference[:, :2], axis=1)
    yaw = angle_difference(pose[:, 2], reference[:, 2])
    error = np.sqrt(np.mean((velocity[1:] - command)**2, axis=0))
    return dict(vx_rmse_m_s=float(error[0]), vy_rmse_m_s=float(error[1]), wz_rmse_rad_s=float(error[2]),
                xy_rmse_m=float(np.sqrt(np.mean(xy**2))), final_position_error_m=float(xy[-1]),
                max_position_error_m=float(xy.max()), yaw_rmse_rad=float(np.sqrt(np.mean(yaw**2))),
                final_yaw_error_rad=float(yaw[-1]))


def capture(name, entries, args, manifest, *, methods=("ours", "external"), continuous_sequence=None, trial_override=None):
    sequence = continuous_sequence
    yaw = float(manifest["common"]["low_speed"]["protocols"][0]["reset_pose_offset"][-1])
    if trial_override is not None:
        suite, case = "complex_terrain", trial_override.name
    elif name == "low_speed_lateral":
        suite, case = "low_speed", "low_1_+1_0.05"
    elif name == "low_speed_stairs":
        suite, case = "obstacle_final", "final_stair_up_20cm_vx010"
    else:
        if sequence is None:
            duration, sequence = schedule(name, yaw)
        else:
            duration = (len(sequence)-1)*DT
        suite, case = "continuous", name
    trial = trial_override if trial_override is not None else (Trial(case, seconds=duration) if sequence is not None else next(t for t in trial_sets()[suite] if t.name == case))
    target = args.output / "data"
    recorder = StateRecorder(target / f"{name}_scene.mjb")
    results, traces, protocol = roll_batch([(entry, trial) for entry in entries], args.device, suite, trial_override is not None,
                                      extended_telemetry=True, command_sequence=sequence, record_state=recorder)
    recorded = recorder.arrays()
    initial = recorded["pose"][0]
    np.testing.assert_allclose(initial, np.broadcast_to(initial[0], initial.shape), atol=1e-7, rtol=0)
    for field in ("qpos", "qvel"):
        state = recorded[field][0]
        np.testing.assert_allclose(state, np.broadcast_to(state[0], state.shape), atol=1e-7, rtol=0)
    if name in ("figure8", "irregular_loop"):
        np.testing.assert_allclose(initial[:, 2], yaw, atol=1e-6, rtol=0)
    historical = sequence is None
    if historical:
        sequence = np.asarray([trial.command_at(i, DT) for i in range(round(trial.seconds/DT)+1)], dtype=np.float32)
    reference = integrate_commands(initial[0], sequence[:-1])
    with (target / f"{name}_commands.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("time_s", "command_vx", "command_vy", "command_wz", "reference_x", "reference_y", "reference_yaw"))
        writer.writerows(np.column_stack((np.arange(len(sequence))*DT, sequence, reference)))
    stats = []
    for i, (method, row) in enumerate(zip(methods, results)):
        steps = round(row["duration_s"] / DT)
        pose = recorded["pose"][:steps+1, i].astype(np.float64)
        velocity = recorded["velocity"][:steps+1, i]
        commands = recorded["command"][:steps, i]
        if len(commands) <= len(sequence):
            np.testing.assert_allclose(commands, sequence[:steps], atol=1e-7, rtol=0)
        ref = integrate_commands(initial[0], commands)
        end = row.get("outcome", "completed" if row.get("completed") else
                      "severe_collision" if row["nonwheel_collision"] else "fall" if row["fall"] else "terminated")
        states = np.full(steps+1, "active", dtype="U32")
        states[-1] = end
        np.savez_compressed(target / f"{name}_{method}.npz",
                            time=np.arange(steps+1)*DT, command=commands, reference_pose=ref,
                            actual_pose=pose, actual_velocity=velocity,
                            robot_qpos=recorded["qpos"][:steps+1, i],
                            robot_qvel=recorded["qvel"][:steps+1, i], origin=recorder.origins[i],
                            termination_status=states)
        stat = dict(case=name, method=method, duration_s=row["duration_s"], status=end,
                    crossing_s=row.get("crossing_s"), max_forward_progress_m=row["max_forward_progress_m"])
        stat.update(metrics(pose, velocity, ref, commands))
        if name == "low_speed_lateral":
            xy = pose[-1, :2] - pose[0, :2]
            c, s = math.cos(pose[0, 2]), math.sin(pose[0, 2])
            stat.update(expected_lateral_m=1.5, net_lateral_m=float(xy @ [-s, c]),
                        net_longitudinal_m=float(xy @ [c, s]),
                        yaw_drift_rad=float(angle_difference(pose[-1, 2], pose[0, 2])),
                        last_5s_vy_m_s=float(velocity[-250:, 1].mean()))
        stats.append(stat)
        print(stat, flush=True)
    metadata = {"case": name, "historical_case": case if historical else None, "protocol": protocol,
                "initial_world_pose": initial[0].tolist(), "command_source": "precomputed body-frame sequence",
                "results": stats}
    if methods != ("ours", "external"):
        metadata["common_results"] = results
    if trial_override is not None:
        np.savez_compressed(target / f"{name}_traces.npz", **traces)
        metadata["entry_prefix_s"] = trial.entry_prefix_s
        support = {}
        for method, entry in zip(methods, entries):
            trace = traces[f"{entry['iteration']}_{trial.name}"]
            before = trace[trace[:, 0] <= trial.entry_prefix_s][-1]
            phase = trace[trace[:, 0] > trial.entry_prefix_s]
            supported = phase[:, 24:28] > .5
            heights = phase[:, 28:32]
            noncoplanar = ((supported.sum(1) >= 2) &
                          (np.max(np.where(supported, heights, -np.inf), axis=1) -
                           np.min(np.where(supported, heights, np.inf), axis=1) > .02))
            support[method] = dict(entry_base_xyz_m=before[1:4].tolist(),
                                   entry_wheel_heights_m=before[28:32].tolist(),
                                   entry_wheel_contact=before[24:28].tolist(),
                                   noncoplanar_support_fraction=float(noncoplanar.mean()) if len(phase) else None,
                                   phase_mean_velocity=phase[:, 4:7].mean(0).tolist() if len(phase) else None,
                                   phase_rmse=np.sqrt(np.mean((phase[:, 4:7]-phase[:, 41:44])**2, axis=0)).tolist() if len(phase) else None)
        metadata["stair_support"] = support
    (target / f"{name}_evaluation.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--ours", required=True, type=Path)
    parser.add_argument("--external", required=True, type=Path)
    parser.add_argument("--benchmark-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if sha(args.ours) != OURS_SHA or sha(args.external) != WEIGHT_SHA:
        parser.error("Benchmark policy SHA256 mismatch")
    for case in args.cases:
        if any((args.output / "data").glob(case + "_*")):
            parser.error(f"Use a new destination for {case}")
    manifest = json.loads(args.benchmark_manifest.read_text())
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with aligned_source(args.reference, accelerated=True, optimization_config=CONFIG) as source:
        sys.path[:0] = [str(source), str(source / "scripts")]
        with ordered_physics("queued", args.device), torch.no_grad():
            entries = load_entries([args.ours], args.device) + [external_entry(args.external)]
            for case in args.cases:
                capture(case, entries, args, manifest)


if __name__ == "__main__":
    main()
