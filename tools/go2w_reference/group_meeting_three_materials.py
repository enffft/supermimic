"""Generate V2 paper tables, figures, data summaries, and verify video delivery."""

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from external_actor import EXTERNAL_SHA, WEIGHT_SHA
from group_meeting_materials import AXES, TERRAIN_ROWS, digest, save_csv, write_table
from group_meeting_rollouts import OURS_SHA
from group_meeting_three_policies import BINS, BOX, CASES, METHODS, PPO_START, outside
from group_meeting_video import THREE_LABELS

COLORS = dict(zip(METHODS, ("#D07832", "#3268BC", "#008C87")))
DISPLAY = {m: m.replace("_", r"\_") for m in METHODS}
TITLES = dict(irregular_loop="Irregular Loop", figure8="Figure Eight")


def write(args, name, title, header, lines, columns):
    tabular = "\n".join(
        [r"\begin{tabular}{" + columns + "}", r"\toprule", header + r" \\", r"\midrule"]
        + lines
        + [r"\bottomrule", r"\end{tabular}"]
    )
    write_table(args.output, name, title, tabular, args.texdeps)


def cells(values, digits=3):
    valid = [v for v in values if v is not None]
    best = min(valid) if valid else None
    return [
        "--"
        if v is None
        else (r"\textbf{" + f"{v:.{digits}f}" + "}" if v == best else f"{v:.{digits}f}")
        for v in values
    ]


def tables(args):
    data = args.output / "data"
    rows = list(csv.DictReader((data / "common_trials.csv").open()))
    flat = [r for r in rows if r["suite"] == "precision_flat"]
    values, counts, cases = {}, {}, {}
    for m in METHODS:
        trials = [r for r in flat if r["iteration"] == m]
        assert len(trials) == 23
        values[m] = []
        counts[m] = []
        for axis in AXES:
            selected = [r for r in trials if float(r["target_" + axis]) != 0]
            cases[axis] = [r["case"] for r in selected]
            full = [
                r for r in selected if r["completed"] == "True" and r["steady_samples"] == "250"
            ]
            counts[m].append([len(full), len(selected)])
            values[m].append(
                float(np.mean([float(r["steady_rmse_" + axis]) for r in full]))
                if len(full) == len(selected)
                else None
            )
    by_axis = [cells([values[m][i] for m in METHODS], 4) for i in range(3)]
    lines = [
        " & ".join([DISPLAY[m]] + [col[i] for col in by_axis]) + r" \\"
        for i, m in enumerate(METHODS)
    ]
    write(
        args,
        "flat_velocity_tracking",
        "Velocity Tracking on Flat Terrain",
        r"Method & $v_x$ RMSE (m/s) $\downarrow$ & $v_y$ RMSE (m/s) $\downarrow$ & $\omega_z$ RMSE (rad/s) $\downarrow$",
        lines,
        "lrrr",
    )
    selected = {(r["case"], r["iteration"]): r for r in rows if r["suite"] == "complex_terrain"}
    lines = []
    terrain_values = []
    previous = None
    for terrain, case, axis, command in TERRAIN_ROWS:
        records = [selected[case, m] for m in METHODS]
        status = [r["outcome"] for r in records]
        raw = [
            json.loads(r["post_entry_command_rmse"]) if r["post_entry_command_rmse"] else None
            for r in records
        ]
        full = [
            r["outcome"]
            not in (
                "fall",
                "severe_collision",
                "off_route",
                "nonfinite",
                "post_crossing_instability",
            )
            and float(r["duration_s"]) + 1e-5 >= float(r["timeout_s"])
            for r in records
        ]
        target = [v[axis] if v is not None and ok else None for v, ok in zip(raw, full)]
        result = cells(target)
        for i, ok in enumerate(full):
            if not ok:
                result[i] = (
                    "Failed"
                    if status[i] in ("fall", "severe_collision", "nonfinite", "off_route")
                    else "Incomplete"
                )
        if previous is not None and previous != terrain:
            lines.append(r"\addlinespace[2pt]")
        symbol, unit = ("v_y", "m/s") if axis == 1 else (r"\omega_z", "rad/s")
        lines.append(
            " & ".join(
                [terrain if previous != terrain else "", f"${symbol}={command:.2f}$ {unit}"]
                + result
            )
            + r" \\"
        )
        terrain_values.append(
            dict(
                case=case,
                axis=AXES[axis],
                unit=unit,
                target_axis_rmse=dict(zip(METHODS, target)),
                all_axis_rmse=dict(zip(METHODS, raw)),
                status=dict(zip(METHODS, status)),
                full=dict(zip(METHODS, full)),
            )
        )
        previous = terrain
    write(
        args,
        "terrain_velocity_tracking",
        "Omnidirectional Tracking on Challenging Terrains",
        "Terrain & Command & " + " & ".join(DISPLAY[m] for m in METHODS),
        lines,
        "llrrr",
    )
    stat = dict(
        flat_suite="precision_flat",
        steady_window="5.00–9.98 s, 250 samples",
        aggregation="equal mean of single-axis trial RMSE, all required trials complete",
        flat_rmse=values,
        flat_coverage=counts,
        case_names_by_axis=cases,
        terrain_target_axis_rmse=terrain_values,
    )
    (data / "table_statistics.json").write_text(json.dumps(stat, indent=2) + "\n")
    print(values, flush=True)
    if not (data / "trajectory_metrics.csv").exists():
        return
    trajectory = list(csv.DictReader((data / "trajectory_metrics.csv").open()))
    lines = []
    fields = ["xy_rmse_m", "final_position_error_m", "yaw_rmse_rad", "final_yaw_error_rad"]
    for case in CASES[:2]:
        records = [
            next(r for r in trajectory if r["case"] == case and r["method"] == m) for m in METHODS
        ]
        columns = [
            cells([abs(float(r[f])) if r["status"] == "completed" else None for r in records])
            for f in fields
        ]
        if lines:
            lines.append(r"\midrule")
        for i, m in enumerate(METHODS):
            lines.append(
                " & ".join(
                    [TITLES[case] if i == 0 else "", DISPLAY[m]] + [col[i] for col in columns]
                )
                + r" \\"
            )
    write(
        args,
        "trajectory_tracking",
        "Continuous Trajectory Tracking",
        r"Trajectory & Method & XY RMSE (m) $\downarrow$ & Final Position Error (m) $\downarrow$ & Yaw RMSE (rad) $\downarrow$ & Final Yaw Error (rad) $\downarrow$",
        lines,
        "llrrrr",
    )
    ranges = list(csv.DictReader((data / "velocity_range_metrics.csv").open()))
    lines = []
    for case in CASES[:2]:
        for i, (label, lo, hi) in enumerate(
            b for b in BINS if b[0] in ("very low", "low", "normal", "medium-high")
        ):
            records = [
                next(
                    r
                    for r in ranges
                    if r["case"] == case and r["method"] == m and r["range"] == label
                )
                for m in METHODS
            ]
            vals = cells(
                [
                    float(r["planar_velocity_rmse_m_s"]) if r["complete_group"] == "True" else None
                    for r in records
                ]
            )
            lines.append(
                " & ".join([TITLES[case] if i == 0 else "", f"{lo:.3f}--{hi:.3f}", *vals]) + r" \\"
            )
        if case == CASES[0]:
            lines.append(r"\midrule")
    write(
        args,
        "velocity_range_tracking",
        "Planar Velocity RMSE by Command Speed (m/s)",
        "Trajectory & Speed (m/s) & " + " & ".join(DISPLAY[m] for m in METHODS),
        lines,
        "llrrr",
    )


def data_summaries(args):
    data = args.output / "data"
    rows, ranges, low = [], [], []
    for case in CASES:
        meta = json.loads((data / f"{case}_evaluation.json").read_text())
        schedule = np.genfromtxt(data / f"{case}_commands.csv", delimiter=",", names=True)
        command = np.column_stack([schedule["command_" + a] for a in AXES])[:-1]
        ref = np.column_stack([schedule["reference_" + a] for a in ("x", "y", "yaw")])
        states = {m: dict(np.load(data / f"{case}_{m}.npz")) for m in METHODS}
        first = states[METHODS[0]]
        for m, state in states.items():
            for field in ("robot_qpos", "robot_qvel", "actual_pose"):
                np.testing.assert_allclose(state[field][0], first[field][0], atol=1e-7, rtol=0)
            assert all(
                np.isfinite(state[field]).all()
                for field in ("robot_qpos", "robot_qvel", "actual_pose", "actual_velocity")
            )
            n = len(state["command"])
            np.testing.assert_allclose(state["command"], command[:n], atol=1e-7, rtol=0)
            np.testing.assert_allclose(state["reference_pose"], ref[: n + 1], atol=1e-9, rtol=0)
            stat = next(r for r in meta["results"] if r["method"] == m)
            if case in CASES[:2]:
                rows.append(
                    {
                        **stat,
                        "planned_duration_s": len(command) * 0.02,
                        "complete_trajectory": stat["status"] == "completed" and n == len(command),
                    }
                )
                speed = np.linalg.norm(command[:, :2], axis=1)
                err = state["actual_velocity"][1:] - state["command"]
                for label, lo, hi in BINS:
                    mask = (speed >= lo) & (speed < hi)
                    valid = mask[:n]
                    mask_count = int(mask.sum())
                    count = int(valid.sum())
                    rmse = (
                        np.sqrt(np.mean(err[valid] ** 2, axis=0)).tolist() if count else [None] * 3
                    )
                    ranges.append(
                        dict(
                            case=case,
                            method=m,
                            range=label,
                            speed_min=lo,
                            speed_max=hi,
                            planned_duration_s=mask_count * 0.02,
                            actual_duration_s=count * 0.02,
                            complete_group=count == mask_count
                            and count > 0
                            and stat["status"] == "completed",
                            vx_rmse_m_s=rmse[0],
                            vy_rmse_m_s=rmse[1],
                            wz_rmse_rad_s=rmse[2],
                            planar_velocity_rmse_m_s=float(
                                np.sqrt(np.mean(np.sum(err[valid, :2] ** 2, axis=1)))
                            )
                            if count
                            else None,
                        )
                    )
            else:
                low.append(stat)
    save_csv(data / "trajectory_metrics.csv", rows)
    save_csv(data / "velocity_range_metrics.csv", ranges)
    save_csv(data / "low_speed_summary.csv", low)
    from report_external_policy import phase_response

    phases = []
    with np.load(data / "raw_rollouts" / "common_traces.npz") as archive:
        for key in archive.files:
            if key.startswith("fixed_stop_"):
                remainder = key.removeprefix("fixed_stop_")
                method = next(m for m in METHODS if remainder.startswith(m + "_"))
                condition = remainder.removeprefix(method + "_")
                for i, row in enumerate(phase_response(archive[key])):
                    phases.append(dict(method=method, case=condition, phase=i, **row))
    save_csv(data / "phase_response.csv", phases)
    # Append the exact staircase video trial to the common numeric results.
    path = data / "common_trials.csv"
    common = list(csv.DictReader(path.open()))
    if not any(r["suite"] == "obstacle_final" for r in common):
        stair = json.loads((data / "low_speed_stairs_evaluation.json").read_text())
        appended = [
            {
                **r,
                "suite": "obstacle_final",
                "outside_common_box": False,
                "outside_ppo_initial_box": False,
            }
            for r in stair["common_results"]
        ]
        save_csv(
            path,
            common
            + [
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()}
                for r in appended
            ],
        )


def figures(args):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    root = args.output

    def save(fig, name):
        for ext in ("pdf", "svg", "png"):
            p = root / "figures" / f"{name}.{ext}"
            fig.savefig(p, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.10)
            if ext == "svg":
                p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n")
        plt.close(fig)

    def legend(fig, ax):
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper center",
            ncol=4,
            frameon=False,
            fontsize=10,
            bbox_to_anchor=(0.5, 0.99),
            columnspacing=1.0,
        )

    for case in CASES[:2]:
        data = {m: dict(np.load(root / "data" / f"{case}_{m}.npz")) for m in METHODS}
        schedule = np.genfromtxt(root / "data" / f"{case}_commands.csv", delimiter=",", names=True)
        ref = np.column_stack((schedule["reference_x"], schedule["reference_y"]))
        fig, ax = plt.subplots(figsize=(7, 4.7 if case == "irregular_loop" else 3.65))
        ax.plot(*ref.T, "--", color="#333333", lw=1.5, label="Reference", zorder=5)
        for m, d in data.items():
            ax.plot(*d["actual_pose"][:, :2].T, color=COLORS[m], lw=1.5, label=m)
            ax.scatter(*d["actual_pose"][-1, :2], color=COLORS[m], s=16, zorder=6)
        ax.scatter(*ref[0], edgecolor="#333333", facecolor="white", s=20, zorder=7)
        ax.set(xlabel="$x$ (m)", ylabel="$y$ (m)", aspect="equal")
        ax.grid(color="#dddddd", lw=0.55)
        legend(fig, ax)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, f"{case}_trajectory")
        fig, axs = plt.subplots(3, 1, figsize=(7.6, 5.4), sharex=True)
        for i, (ax, ylabel) in enumerate(
            zip(axs, ("$v_x$ (m/s)", "$v_y$ (m/s)", r"$\omega_z$ (rad/s)"))
        ):
            ax.plot(
                schedule["time_s"][:-1],
                schedule["command_" + AXES[i]][:-1],
                "--",
                color="#333333",
                lw=1.3,
                label="Reference",
            )
            for m, d in data.items():
                ax.plot(d["time"], d["actual_velocity"][:, i], color=COLORS[m], lw=0.8, label=m)
            ax.set_ylabel(ylabel)
            ax.grid(color="#e6e6e6", lw=0.55)
        axs[-1].set_xlabel("Time (s)")
        legend(fig, axs[0])
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(fig, f"{case}_velocity")
        fig, ax = plt.subplots(figsize=(7.0, 2.6))
        speed = np.hypot(schedule["command_vx"], schedule["command_vy"])
        ax.plot(schedule["time_s"], speed, color="#333333", lw=1.6)
        ax.set(xlabel="Time (s)", ylabel="Target speed (m/s)", ylim=(0, 0.62))
        ax.grid(color="#e6e6e6", lw=0.55)
        fig.tight_layout()
        save(fig, f"{case}_speed_profile")
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for m in METHODS:
        for case, ax in zip(CASES[2:], axs):
            d = dict(np.load(root / "data" / f"{case}_{m}.npz"))
            p = d["actual_pose"]
            delta = p[:, :2] - p[0, :2]
            if case == "low_speed_lateral":
                yaw = p[0, 2]
                dist = delta @ [-np.sin(yaw), np.cos(yaw)]
            else:
                dist = delta[:, 0]
            ax.plot(d["time"], dist, lw=1.5, label=m, color=COLORS[m])
    axs[0].plot([0, 30], [0, 1.5], "--", color="#333333", label="Reference")
    axs[0].set_ylabel("Lateral displacement (m)")
    axs[1].set_ylabel("Forward progress (m)")
    for ax in axs:
        ax.set_xlabel("Time (s)")
        ax.grid(color="#e6e6e6", lw=0.55)
    legend(fig, axs[0])
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "low_speed_comparison")


def verify(args):
    root = args.output.resolve()
    data = root / "data"
    videos = {}
    for case in CASES:
        duration = max(
            r["duration_s"]
            for r in json.loads((data / f"{case}_evaluation.json").read_text())["results"]
        )
        for speed in [1, 2] if case.startswith("low_speed") else [1]:
            p = root / "videos" / f"{THREE_LABELS[case][0]}{'_2x' if speed == 2 else ''}.mp4"
            (stream,) = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(p)]
                )
            )["streams"]
            frames = math.ceil(duration * 25 / speed - 1e-7)
            assert (
                stream["codec_name"],
                stream["pix_fmt"],
                stream["width"],
                stream["height"],
                stream["r_frame_rate"],
                int(stream["nb_frames"]),
            ) == ("h264", "yuv420p", 2880, 1080, "25/1", frames), p
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "4",
                    "-i",
                    str(p),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
            videos[p.name] = dict(
                path=str(p),
                sha256=digest(p),
                duration_s=float(stream["duration"]),
                simulation_duration_s=duration,
                playback_speed=speed,
                frames=frames,
                width=2880,
                height=1080,
                fps=25,
                decoded_without_errors=True,
            )
    sources = {
        METHODS[0]: dict(
            path=str(args.external.resolve()), sha256=digest(args.external), commit=EXTERNAL_SHA
        ),
        METHODS[2]: dict(path=str(args.ours.resolve()), sha256=digest(args.ours)),
    }
    assert sources[METHODS[0]]["sha256"] == WEIGHT_SHA and sources[METHODS[2]]["sha256"] == OURS_SHA
    selection = json.loads((data / "policy_selection.json").read_text())
    selected = next(c for c in selection["candidates"] if c["step"] == selection["selected_step"])
    sources[METHODS[1]] = dict(
        commit=selection["source_commit"],
        step=selected["step"],
        paths=selected["paths"],
        sha256=selected["sha256"],
    )
    for ext, p in selected["paths"].items():
        assert digest(Path(p)) == selected["sha256"][ext]
    files = {
        str(p.relative_to(root)): dict(path=str(p), sha256=digest(p), bytes=p.stat().st_size)
        for folder in ("tables", "figures", "data", "videos")
        for p in (root / folder).rglob("*")
        if p.is_file() and "tex" not in p.relative_to(root).parts
    }
    manifest = dict(
        root=str(root),
        base_commit="a41891e381f1751592999657b5d78fb323caea18",
        sources=sources,
        seed=2026,
        terrain_seed=0,
        control_dt_s=0.02,
        physics_dt_s=0.005,
        backend="MJLab/MuJoCo Warp CUDA",
        common_box=BOX.tolist(),
        ppo_initial_box=PPO_START.tolist(),
        videos=videos,
        files=files,
        cases={c: json.loads((data / f"{c}_evaluation.json").read_text()) for c in CASES},
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("tables", "materials", "verify"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--texdeps", type=Path)
    p.add_argument("--ours", type=Path)
    p.add_argument("--external", type=Path)
    args = p.parse_args()
    if args.operation == "tables":
        tables(args)
    elif args.operation == "materials":
        data_summaries(args)
        tables(args)
        figures(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
