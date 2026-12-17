"""Package common and native Go2W benchmark data and plots."""

import argparse
import hashlib
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evaluate_structured_joint import CONFIG, trial_sets
from report_structured_joint import read, write_csv, write_json

SUITES = ("precision_flat", "low_speed", "selection", "obstacle_final",
          "complex_terrain", "start_stop", "external_supplement", "stair_diagnostic", "mixed")
POLICIES = ("External-Go2W", 130000, 145000, 150000)
LABELS = ("External-Go2W", "Ours-130k", "Ours-145k", "Ours-150k")
COLORS = ("#222222", "#1765ac", "#14836c", "#b25f20")
TRACE_COLUMNS = ("time_s", "position_xyz_m:3", "body_velocity_vx_vy_wz:3", "heading_rad",
                 "leg_qvel_rad_s:12", "wheel_qvel_rad_s:4", "wheel_contact:4",
                 "wheel_height_m:4", "platform_top_contact:4", "body_angular_velocity_xy:2",
                 "roll_pitch_rad:2", "peak_nonwheel_force_n", "command_vx_vy_wz:3",
                 "leg_target_rad:12", "wheel_target_rad_s:4", "active", "severe_collision", "light_collision",
                 "terminated", "truncated")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def phase_response(series):
    # Commands in the trace are the ones consumed by each policy, including
    # the observation-manager delay in the support-triggered historical cases.
    command, velocity = series[:, 41:44], series[:, 4:7]
    dt = .02
    cuts = np.r_[0, np.flatnonzero(np.any(np.diff(command, axis=0), axis=1)) + 1, len(command)]
    rows = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        target = command[a]
        segment = velocity[a:b]
        goal = np.linalg.norm(target)
        sustained = round(.30 / dt)
        if goal:
            projected = segment @ (target / goal)
            qualifying = projected >= .8 * goal
            overshoot = float(max(0., projected.max() - goal))
        else:
            qualifying = (np.linalg.norm(segment[:, :2], axis=1) < .02) & (np.abs(segment[:, 2]) < .05)
            overshoot = None
        hits = np.flatnonzero(np.convolve(qualifying, np.ones(sustained, dtype=int), "valid") == sustained) if len(segment) >= sustained else []
        origin = max(0, a - 1)
        target_rate = np.diff(series[a:b, 44:60], axis=0) / dt
        rows.append({
            "command": target.tolist(), "start_s": float(series[a, 0] - dt), "duration_s": (b-a)*dt,
            "status": "reached" if len(hits) else ("timeout" if qualifying.any() else "no_response"),
            "response_s": float(hits[0] * dt) if len(hits) else None, "overshoot": overshoot,
            "last_second_mean": segment[-50:].mean(0).tolist(),
            "xy_displacement_m": float(np.linalg.norm(series[b-1, 1:3]-series[origin, 1:3])),
            "yaw_displacement_rad": float(np.unwrap(series[origin:b, 7])[-1] - series[origin, 7]),
            "leg_target_rate_rms_rad_s": float(np.sqrt(np.mean(target_rate[:, :12]**2))) if len(target_rate) else None,
            "wheel_target_rate_rms_rad_s2": float(np.sqrt(np.mean(target_rate[:, 12:]**2))) if len(target_rate) else None,
        })
    return rows


def wheel_stats(values):
    return {"samples": len(values), "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
            "min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "p95": np.percentile(values, 95, axis=0).tolist(), "p99": np.percentile(values, 99, axis=0).tolist(),
            "abs_p95": np.percentile(abs(values), 95, axis=0).tolist(),
            "abs_p99": np.percentile(abs(values), 99, axis=0).tolist()}


def replay_wheel_stats(directory):
    import torch

    files = sorted(directory.glob("batch_*.pt"))
    wheel, terrain = [], []
    for path in files:
        batch = torch.load(path, map_location="cpu", weights_only=True)["batch"]
        valid = batch["valid"][..., 0].bool()
        wheel.append(batch["state"][..., 34:38][valid].numpy())
        terrain.append(batch["course"][..., 0][valid].numpy())
    wheel, terrain = np.concatenate(wheel), np.concatenate(terrain)
    return {
        "source": str(directory), "files": {path.name: digest(path) for path in files},
        "order": ["FL", "FR", "RL", "RR"], "all": wheel_stats(wheel),
        "terrain_types": {str(int(kind)): wheel_stats(wheel[terrain == kind]) for kind in np.unique(terrain)},
    }


def make_plots(out, traces, rows):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=155)
        plt.close(fig)

    def plot_velocity(cases, names, file):
        fig, axes = plt.subplots(3, len(cases), figsize=(4.2 * len(cases), 7), squeeze=False)
        for col, (case, name) in enumerate(zip(cases, names)):
            for row, axis in enumerate(axes[:, col]):
                for policy, label, color in zip(POLICIES, LABELS, COLORS):
                    trace = traces[policy, case]
                    axis.plot(trace[:, 0], trace[:, 4 + row], color=color, label=label, lw=1)
                axis.plot(trace[:, 0], trace[:, 41 + row], "--", color="#999999", label="Command", lw=1)
                axis.set_ylabel(("vx (m/s)", "vy (m/s)", "wz (rad/s)")[row])
                axis.grid(alpha=.22)
            axes[0, col].set_title(name)
            axes[-1, col].set_xlabel("Time (s)")
        axes[0, 0].legend(ncol=2, fontsize=7)
        save(fig, file)

    plot_velocity(("vx=+0.30", "vy=+0.20", "wz=+0.20"), ("Forward", "Lateral", "Yaw"), "velocity")
    plot_velocity(("stop_restart_vx", "stop_restart_vy", "stop_restart_wz"),
                  ("Forward start/stop", "Lateral start/stop", "Yaw start/stop"), "start_stop")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, case, ylabel in zip(axes, ("low_1_+1_0.02", "low_2_+1_0.05"),
                                 ("Lateral displacement (m)", "Yaw displacement (rad)")):
        for policy, color, label in zip(POLICIES, COLORS, LABELS):
            trace = traces[policy, case]
            time = trace[:, 0] - trace[0, 0]
            if case.startswith("low_1"):
                yaw = trace[0, 7]
                displacement = (trace[:, 1:3] - trace[0, 1:3]) @ np.array([-np.sin(yaw), np.cos(yaw)])
            else:
                displacement = np.unwrap(trace[:, 7]) - trace[0, 7]
            axis.plot(time, displacement, label=label, color=color)
        axis.plot(time, time * (.02 if case.startswith("low_1") else .05), "--", color="#999999", label="Command")
        axis.set(xlabel="Time since first sample (s)", ylabel=ylabel)
        axis.grid(alpha=.22)
    axes[0].legend(fontsize=8)
    save(fig, "low_speed_pose")

    obstacle = [r for r in rows if r["suite"] in ("obstacle_final", "stair_diagnostic") or
                (r["suite"] == "external_supplement" and r["case"].startswith("stair_"))]
    cases = list(dict.fromkeys(r["case"] for r in obstacle))
    by_case = {(r["iteration"], r["case"]): r for r in rows}
    fig, axis = plt.subplots(figsize=(10, max(4, len(cases) * .35)))
    for y, case in enumerate(cases):
        for x, policy in enumerate(POLICIES):
            r = by_case[policy, case]
            success = r.get("passed", False)
            axis.add_patch(plt.Rectangle((x-.48, y-.46), .96, .92, color="#bee4ce" if success else "#f1dfd1"))
            value = r.get("crossing_s")
            axis.text(x, y, f"{value:.1f} s" if success and value is not None else r.get("outcome", "passed" if success else "failed"),
                      ha="center", va="center", fontsize=8)
    axis.set(xlim=(-.5, 3.5), ylim=(len(cases)-.5, -.5), xticks=range(4), xticklabels=LABELS,
             yticks=range(len(cases)), yticklabels=[c.replace("final_", "").replace("_", " ") for c in cases])
    axis.tick_params(length=0)
    save(fig, "terrain_passage")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for policy, label, color in zip(POLICIES, LABELS, COLORS):
        trace = traces[policy, "final_platform_30cm_vx030"]
        axes[0, 0].plot(trace[:, 0], trace[:, 1], color=color, label=label)
        axes[0, 1].plot(trace[:, 0], np.degrees(trace[:, 39]), color=color)
        axes[1, 0].plot(trace[:, 0], trace[:, 40], color=color)
        axes[1, 1].plot(trace[:, 0], trace[:, 24:26].sum(1), color=color)
        axes[1, 1].plot(trace[:, 0], trace[:, 26:28].sum(1), ":", color=color)
    for axis, label in zip(axes.flat, ("Root X (m)", "Body pitch (deg)", "Non-wheel force (N)", "Loaded wheels, front / rear")):
        axis.set_ylabel(label)
        axis.grid(alpha=.22)
    for axis in axes[-1]:
        axis.set_xlabel("Time (s)")
    axes[0, 0].legend(fontsize=8)
    save(fig, "platform_30cm")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for axis, policy, label in zip(axes, POLICIES, LABELS):
        trace = traces[policy, "final_platform_30cm_vx030"]
        for i, name in enumerate(("FL", "FR", "RL", "RR")):
            axis.plot(trace[:, 1], trace[:, 28+i], label=name, lw=1)
        axis.set(xlabel="Root X (m)", title=label)
        axis.grid(alpha=.22)
    axes[0].set_ylabel("Wheel-center height (m)")
    axes[0].legend(fontsize=7)
    save(fig, "platform_wheel_heights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--replay-dir", type=Path, help="Historical real WM replay batches")
    parser.add_argument("--start-stop-correction", type=Path, help="Paired rerun whose cases replace the earlier start/stop rows")
    args = parser.parse_args()
    artifact = args.artifact_dir.resolve()
    output = args.output_dir
    data_dir, figures = output / "data", output / "figures"
    data_dir.mkdir(parents=True)
    figures.mkdir()
    manifest = {"frozen_baseline": read(artifact / "frozen_baseline.json"),
                "robot_contract_config_sha256": digest(CONFIG), "trace_columns": TRACE_COLUMNS,
                "common": {}, "native": {},
                "versions": {k: version(k) for k in ("mjlab", "mujoco", "mujoco-warp", "torch", "onnxruntime")}}
    rows, traces, phase_rows = [], {}, []
    common = artifact / "common"
    cases = trial_sets()
    manifest["protocol"] = {
        "pairing": "Identical reset qpos/qvel inside each batch, seed 2026 and terrain seed 0",
        "start_stop_pairing": "Identical support criterion; time and pose of trigger can differ by policy",
        "source_checkpoint_schema": {"ours": {"history": 5, "input": 245, "output": 16, "format": "PyTorch"},
                                     "external": {"history": 5, "input": 275, "output": 16, "format": "ONNX"}},
    }
    for suite in SUITES:
        path = common / (suite + ".json")
        result = read(path)
        trace_path = path.with_suffix(".traces.npz")
        manifest["common"][suite] = {k: v for k, v in result.items() if k != "results"}
        manifest["common"][suite].setdefault("trials", [asdict(trial) for trial in cases[suite]])
        trial_definition = {t["name"]: t for t in manifest["common"][suite]["trials"]}
        manifest["common"][suite].update(raw_trace=str(trace_path), raw_trace_sha256=digest(trace_path))
        with ExitStack() as opened:
            archive = opened.enter_context(np.load(trace_path))
            corrected = {}
            if suite == "start_stop" and args.start_stop_correction:
                rerun = read(args.start_stop_correction)
                keys = ("iteration", "path", "sha256", "dt", "order")
                original = [tuple(e.get(k) for k in keys) for e in result["checkpoints"]]
                repeated = [tuple(e.get(k) for k in keys) for e in rerun["checkpoints"]]
                if rerun["suite"] != suite or repeated != original:
                    raise ValueError("Start/stop correction must use the same suite and policies")
                corrected = {(r["iteration"], r["case"]): r for r in rerun["results"]}
                if not corrected or corrected.keys() - {(r["iteration"], r["case"]) for r in result["results"]}:
                    raise ValueError("Start/stop correction contains cases absent from the original suite")
                corrected_path = args.start_stop_correction.with_suffix(".traces.npz").resolve()
                corrected_archive = opened.enter_context(np.load(corrected_path))
                manifest["common"][suite]["paired_rerun"] = {
                    "case_names": sorted({r["case"] for r in corrected.values()}),
                    "protocols": rerun["protocols"], "raw_trace": str(corrected_path),
                    "raw_trace_sha256": digest(corrected_path),
                }
            for row in result["results"]:
                key = row["iteration"], row["case"]
                row = corrected.get(key, row)
                source = corrected_archive if key in corrected else archive
                trace = source[f"{row['iteration']}_{row['case']}"]
                traces[row["iteration"], row["case"]] = trace
                actual_commands = trace[:, 41:44]
                start_box = np.array([[-.3, .8], [-.2, .2], [-.8, .8]])
                end_box = np.array([[-.8, 1.5], [-.6, .6], [-1., 1.]])
                row["outside_external_initial_cfg_box"] = bool(((actual_commands < start_box[:, 0] - 1.e-6) |
                                                               (actual_commands > start_box[:, 1] + 1.e-6)).any())
                row["outside_external_final_cfg_box"] = bool(((actual_commands < end_box[:, 0] - 1.e-6) |
                                                             (actual_commands > end_box[:, 1] + 1.e-6)).any())
                prefix = trial_definition[row["case"]]["entry_prefix_s"]
                analysis = trace[trace[:, 0] > prefix]
                row["post_entry_command_rmse"] = (np.sqrt(np.mean((analysis[:, 4:7] - analysis[:, 41:44])**2, 0)).tolist()
                                                   if len(analysis) else None)
                if suite == "start_stop":
                    bounds = row["command_phase_times_s"]
                    row["stop_protocol_completed"] = (bounds[-2] is not None and
                                                       row["duration_s"] + .02 >= bounds[-1] and
                                                       not any(row[k] for k in ("fall", "nonwheel_collision", "nonfinite")) and
                                                       row["outcome"] != "off_route")
                rows.append({"suite": suite, **row})
                if np.any(np.diff(actual_commands, axis=0)):
                    for index, phase in enumerate(phase_response(trace)):
                        phase_rows.append({"suite": suite, "iteration": row["iteration"], "case": row["case"],
                                           "phase": index, **phase})
    native = artifact / "native_verified"
    manifest["native"] = {k: v for k, v in read(native / "summary.json").items() if k != "results"}
    manifest["native"].update(raw_trace=str(native / "traces.npz"), raw_trace_sha256=digest(native / "traces.npz"))
    write_csv(data_dir / "common_trials.csv", rows)
    write_csv(data_dir / "phase_response.csv", phase_rows)
    write_csv(data_dir / "native_trials.csv", read(native / "summary.json")["results"])
    replay_path = args.replay_dir or (
        artifact.parent / "training/structured_wm_pretraining_20261215T0953Z/checkpoints/wm_batches")
    replay = replay_wheel_stats(replay_path.resolve())
    replay["physical_145k_flat"] = {}
    for label, column in zip(("longitudinal", "lateral", "yaw"), range(41, 44)):
        samples = [trace[:, 20:24] for (policy, case), trace in traces.items()
                   if policy == 145000 and case.startswith(("vx=", "vy=", "wz="))
                   and abs(trace[0, column]) > 1.e-6]
        replay["physical_145k_flat"][label] = wheel_stats(np.concatenate(samples))
    replay["physical_145k_flat"]["zero"] = wheel_stats(traces[145000, "stop"][:, 20:24])
    write_json(data_dir / "wheel_statistics.json", replay)
    write_json(data_dir / "evaluation_manifest.json", manifest)
    make_plots(figures, traces, rows)


if __name__ == "__main__":
    main()
