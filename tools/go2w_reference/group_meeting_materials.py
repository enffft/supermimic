"""Paper-style tables and trajectory figures for the fixed Go2W benchmark."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AXES = ("vx", "vy", "wz")
METHODS = ("External-Go2W", "130000", "145000", "150000")
LABELS = ("External PPO", "Ours (130k)", "Ours (145k)", "Ours (150k)")
COLORS = {"external": "#D07832", "ours": "#008C87"}
TERRAIN_ROWS = (
    ("7.8$^\\circ$ Slope", "slope_7p8_vy_pos015", 1, .15),
    ("8 cm Rough Terrain", "rubble_8cm_vy015", 1, .15),
    ("8 cm Rough Terrain", "rubble_8cm_wz030", 2, .30),
    ("12 cm Stairs Up", "stair12_up_vy015", 1, .15),
    ("12 cm Stairs Up", "stair12_up_wz030", 2, .30),
    ("16 cm Stairs Up", "stair16_up_vy015", 1, .15),
    ("16 cm Stairs Up", "stair16_up_wz030", 2, .30),
    ("16 cm Stairs Down", "stair16_down_vy015", 1, .15),
    ("16 cm Stairs Down", "stair16_down_wz030", 2, .30),
)


def write_table(output, name, title, tabular, texdeps):
    path = output / "tables"
    fragment = "\\begin{table}[t]\n\\centering\n\\caption{" + title + "}\n" + tabular + "\n\\end{table}\n"
    (path / (name + ".tex")).write_text(fragment)
    # Use a tightly sized PDF page and a genuine booktabs table.
    wrapper = r"""\documentclass[10pt]{article}
\usepackage{booktabs,lmodern,amsmath}
\begin{document}
\setbox2=\hbox{TABULAR}
\setbox0=\vbox{\hbox to \wd2{\hfil\large\bfseries TITLE\hfil}\kern 10pt\box2}
\pdfpagewidth=\dimexpr\wd0+32pt\relax
\pdfpageheight=\dimexpr\ht0+\dp0+24pt\relax
\pdfhorigin=0pt\pdfvorigin=0pt
\shipout\vbox{\kern12pt\hbox{\kern16pt\box0}\kern12pt}
\end{document}
""".replace("TABULAR", tabular).replace("TITLE", title)
    work = output / "data" / "tex"
    work.mkdir(exist_ok=True)
    source = work / (name + ".tex")
    source.write_text(wrapper)
    env = os.environ.copy()
    if texdeps:
        env["TEXINPUTS"] = str(texdeps.resolve()) + ":" + env.get("TEXINPUTS", "")
    with (work / (name + ".build.log")).open("w") as stream:
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name],
                       cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    pdf = path / (name + ".pdf")
    pdf.write_bytes((work / pdf.name).read_bytes())
    subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf), str(pdf.with_suffix(""))],
                   check=True)


def tables(args):
    rows = list(csv.DictReader(args.csv.open()))
    flat = [r for r in rows if r["suite"] == "precision_flat"]
    values, case_names = [], {}
    for method in METHODS:
        subset = [r for r in flat if r["iteration"] == method]
        assert len(subset) == 23
        numbers = []
        for axis in AXES:
            cases = [r for r in subset if float(r["target_" + axis]) != 0.]
            assert all(r["completed"] == "True" and r["steady_samples"] == "250" for r in cases)
            numbers.append(np.mean([float(r["steady_rmse_" + axis]) for r in cases]))
            case_names[axis] = [r["case"] for r in cases]
        values.append(numbers)
    values = np.asarray(values)
    reduction = 100 * (1 - values[2] / values[0])

    def cells(numbers, best, precision):
        return " & ".join(r"\textbf{" + f"{x:.{precision}f}" + "}" if x == b else f"{x:.{precision}f}"
                          for x, b in zip(numbers, best))

    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Method & $v_x$ RMSE (m/s) $\downarrow$ & $v_y$ RMSE (m/s) $\downarrow$ & $\omega_z$ RMSE (rad/s) $\downarrow$ \\",
             r"\midrule"]
    for label, row in zip(LABELS, values):
        lines.append(label + " & " + cells(row, values.min(0), 4) + r" \\")
    lines += [r"\midrule", "Error Reduction (\\%) & " + " & ".join(f"{x:.1f}" for x in reduction) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    write_table(args.output, "flat_velocity_tracking", "Velocity Tracking Performance on Flat Terrain",
                "\n".join(lines), args.texdeps)
    selected = {(r["case"], r["iteration"]): r for r in rows if r["suite"] == "complex_terrain"}
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Terrain & Command & External PPO RMSE $\downarrow$ & Ours RMSE $\downarrow$ \\",
             r"\midrule"]
    terrain_values = []
    previous = None
    for terrain, case, axis, command in TERRAIN_ROWS:
        pair = [json.loads(selected[case, method]["post_entry_command_rmse"])[axis]
                for method in (METHODS[0], METHODS[2])]
        symbol, unit = ("v_y", "m/s") if axis == 1 else ("\\omega_z", "rad/s")
        cmd = f"$ {symbol} = {command:.2f} $ {unit}"
        if previous is not None and terrain != previous:
            lines.append(r"\addlinespace[2pt]")
        lines.append((terrain if terrain != previous else "") + " & " + cmd + " & " +
                     cells(pair, [min(pair)] * 2, 3) + r" \\")
        previous = terrain
        terrain_values.append({"case": case, "axis": AXES[axis], "unit": unit,
                               "external": pair[0], "ours": pair[1]})
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(args.output, "terrain_velocity_tracking", "Omnidirectional Tracking on Challenging Terrains",
                "\n".join(lines), args.texdeps)
    result = {"flat_suite": "precision_flat", "case_names_by_axis": case_names,
              "steady_window": "5.00 through 9.98 s, 250 samples at 50 Hz per 10 s trial",
              "aggregation": "equal arithmetic mean of each nonzero single-axis trial's steady RMSE",
              "flat_rmse": dict(zip(LABELS, values.tolist())), "error_reduction_percent": reduction.tolist(),
              "terrain_target_axis_rmse": terrain_values}
    (args.output / "data" / "table_statistics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["flat_rmse"], result["error_reduction_percent"])


def figures(args):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    for case in ("figure8", "mixed"):
        data = {method: np.load(args.output / "data" / f"{case}_{method}.npz") for method in COLORS}
        reference = data["ours"]["reference_pose"]
        fig, ax = plt.subplots(figsize=(6.0, 3.0) if case == "figure8" else (3.55, 4.8))
        reference_xy = reference[:, :2]
        midpoint = len(reference_xy) // 2
        # The mixed command retraces its reference path. Draw coincident
        # segments once so the return leg does not fill in the dash gaps.
        if (len(reference_xy) % 2 == 1 and
                np.allclose(reference_xy[1:midpoint+1], reference_xy[:midpoint:-1], atol=1e-9, rtol=0)):
            reference_xy = reference_xy[:midpoint+1]
        ax.plot(*reference_xy.T, "--", color="#333333", lw=1.6, label="Reference", zorder=5)
        for method, label in (("ours", "Ours"), ("external", "External PPO")):
            pose = data[method]["actual_pose"]
            ax.plot(*pose[:, :2].T, color=COLORS[method], lw=1.7, label=label)
            ax.scatter(*pose[-1, :2], s=16, color=COLORS[method], zorder=6)
        ax.scatter(*reference[0, :2], s=23, edgecolor="#333333", facecolor="white", zorder=7)
        ax.set(xlabel="$x$ (m)", ylabel="$y$ (m)", aspect="equal")
        ax.grid(color="#dddddd", lw=.55)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3,
                   fontsize=10, bbox_to_anchor=(.5, .99), columnspacing=1.1, handlelength=2.)
        ax.margins(.09)
        fig.tight_layout(rect=(0, 0, 1, .88 if case == "figure8" else .92))
        for ext in ("pdf", "svg", "png"):
            path = args.output / "figures" / f"{case}_trajectory.{ext}"
            fig.savefig(path, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=.10)
            if ext == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        plt.close(fig)

        fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.1), sharex=True)
        for i, (ax, ylabel) in enumerate(zip(axs, ("$v_x$ (m/s)", "$v_y$ (m/s)", "$\\omega_z$ (rad/s)"))):
            ours = data["ours"]
            ax.plot(ours["time"][:-1], ours["command"][:, i], "--", color="#333333", lw=1.4, label="Reference")
            for method, label in (("ours", "Ours"), ("external", "External PPO")):
                d = data[method]
                ax.plot(d["time"], d["actual_velocity"][:, i], color=COLORS[method], lw=.85, label=label)
            ax.set_ylabel(ylabel)
            ax.grid(color="#e6e6e6", lw=.55)
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="upper center",
                   ncol=3, fontsize=10, bbox_to_anchor=(.5, .99))
        axs[-1].set_xlabel("Time (s)")
        fig.tight_layout(rect=(0, 0, 1, .94))
        for ext in ("pdf", "png"):
            fig.savefig(args.output / "figures" / f"{case}_velocity.{ext}", dpi=600, facecolor="white")
        plt.close(fig)
        for d in data.values():
            d.close()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summaries(args):
    """Validate data, preserve historical comparison, and inventory the final files."""
    from external_actor import EXTERNAL_SHA, WEIGHT_SHA
    from group_meeting_rollouts import CASES, OURS_SHA
    from group_meeting_video import LABELS

    output = args.output.resolve()
    old = json.loads(args.benchmark_manifest.read_text())
    historical = list(csv.DictReader(args.csv.open()))
    sources = {"ours": {"path": str(args.ours.resolve()), "sha256": digest(args.ours)},
               "external": {"path": str(args.external.resolve()), "sha256": digest(args.external),
                            "source_commit": EXTERNAL_SHA}}
    if (sources["ours"]["sha256"], sources["external"]["sha256"]) != (OURS_SHA, WEIGHT_SHA):
        raise ValueError("Policy weights differ from the benchmark")
    trajectory, low_speed, evaluations, videos = [], [], {}, {}
    for name in CASES:
        meta = json.loads((output / "data" / f"{name}_evaluation.json").read_text())
        states = {}
        for method in ("ours", "external"):
            with np.load(output / "data" / f"{name}_{method}.npz") as archive:
                states[method] = dict(archive)
        for field in ("robot_qpos", "robot_qvel", "actual_pose"):
            np.testing.assert_allclose(states["ours"][field][0], states["external"][field][0], atol=1e-7, rtol=0)
        length = min(len(d["command"]) for d in states.values())
        np.testing.assert_array_equal(states["ours"]["command"][:length], states["external"]["command"][:length])
        np.testing.assert_allclose(states["ours"]["reference_pose"][:length+1],
                                   states["external"]["reference_pose"][:length+1], atol=1e-10, rtol=0)
        for method, d in states.items():
            assert len(d["time"]) == len(d["command"]) + 1
            assert len(d["robot_qpos"]) == len(d["robot_qvel"]) == len(d["time"])
            assert all(np.isfinite(d[field]).all()
                       for field in ("actual_pose", "actual_velocity", "robot_qpos", "robot_qvel"))
            np.testing.assert_allclose(np.diff(d["time"]), .02, atol=1e-10, rtol=0)
        if name.startswith("low_speed"):
            suite = "low_speed" if name == "low_speed_lateral" else "obstacle_final"
            for row in meta["results"]:
                previous = next(r for r in historical if r["suite"] == suite and
                                r["case"] == meta["historical_case"] and
                                r["iteration"] == ("145000" if row["method"] == "ours" else "External-Go2W"))
                low_speed.append({**row, "historical_case": previous["case"],
                                  "historical_vy_m_s": previous["steady_mean_vy"],
                                  "historical_crossing_s": previous["crossing_s"],
                                  "historical_forward_progress_m": previous["max_forward_progress_m"]})
            meta["historical_raw_trace"] = old["common"][suite]["raw_trace"]
            meta["historical_raw_trace_sha256"] = old["common"][suite]["raw_trace_sha256"]
        else:
            trajectory.extend(meta["results"])
        evaluations[name] = meta
        sim_duration = max(d["time"][-1] for d in states.values())
        stem = LABELS[name][0]
        variants = [("", 1)]
        if name.startswith("low_speed"):
            variants.append(("_2x", 2))
        for suffix, speed in variants:
            video = output / "videos" / f"{stem}{suffix}.mp4"
            probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                                       str(video)], text=True))
            stream, = probe["streams"]
            fps = int(stream["r_frame_rate"].split("/")[0])
            expected_frames = math.ceil(sim_duration * fps / speed - 1e-7)
            if (stream["codec_name"], stream["pix_fmt"], stream["width"], stream["height"],
                    stream["r_frame_rate"], int(stream["nb_frames"])) != (
                    "h264", "yuv420p", 1920, 1080, f"{fps}/1", expected_frames):
                raise ValueError(f"Unexpected video stream: {video}")
            subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "4", "-i", str(video),
                            "-f", "null", "-"], check=True)
            videos[video.name] = {"path": str(video), "sha256": digest(video),
                                 "width": 1920, "height": 1080, "fps": fps, "frames": expected_frames,
                                 "duration_s": float(stream["duration"]), "simulation_duration_s": float(sim_duration),
                                 "playback_speed": speed, "codec": "H.264", "pixel_format": "yuv420p",
                                 "decoded_without_errors": True}
            print(f"Verified {video.name} ({stream['duration']} s)", flush=True)
    save_csv(output / "data" / "trajectory_metrics.csv", trajectory)
    save_csv(output / "data" / "low_speed_summary.csv", low_speed)
    files = {}
    for folder in ("tables", "figures", "data", "videos"):
        for path in sorted((output / folder).iterdir()):
            if path.is_file():
                files[str(path.relative_to(output))] = {"path": str(path), "sha256": digest(path),
                                                       "bytes": path.stat().st_size}
    manifest = {
        "root": str(output), "benchmark_commit": "52eb337e22ab1fb0472e064e852a278c226566c7",
        "policy_sources": sources, "benchmark_csv": str(args.csv.resolve()),
        "benchmark_csv_sha256": digest(args.csv), "benchmark_manifest": str(args.benchmark_manifest.resolve()),
        "benchmark_manifest_sha256": digest(args.benchmark_manifest),
        "backend": "MJLab/MuJoCo Warp (CUDA, same pinned scene and seed as the benchmark)",
        "physics_dt_s": .005, "control_dt_s": .02, "seed": 2026, "terrain_seed": 0,
        "reference_integration": "SE(2) exponential of the observed body-frame commands; shared initial world pose",
        "evaluations": evaluations, "videos": videos, "files": files,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("tables", "figures", "summaries"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--texdeps", type=Path)
    parser.add_argument("--benchmark-manifest", type=Path)
    parser.add_argument("--ours", type=Path)
    parser.add_argument("--external", type=Path)
    args = parser.parse_args()
    if args.operation == "tables":
        if args.csv is None:
            parser.error("--csv is required for tables")
        tables(args)
    elif args.operation == "figures":
        figures(args)
    else:
        if not all((args.csv, args.benchmark_manifest, args.ours, args.external)):
            parser.error("Summaries require --csv, --benchmark-manifest, --ours and --external")
        summaries(args)


if __name__ == "__main__":
    main()
