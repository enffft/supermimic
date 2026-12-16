"""Select checkpoints and package the targeted Go2W evaluation evidence."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import subprocess

AXES = ("vx", "vy", "wz")
BASELINE = 105000


def read(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        output = csv.DictWriter(stream, fields, lineterminator="\n")
        output.writeheader()
        for row in rows:
            output.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def select(flat, core):
    scores = []
    for entry in flat["checkpoints"]:
        step = entry["iteration"]
        trials = [row for row in flat["results"] if row["iteration"] == step]
        row = {k: entry[k] for k in ("iteration", "global_iteration", "path")}
        row.update(flat_completed=sum(r["completed"] for r in trials), flat_trials=len(trials))
        for axis in AXES:
            values = [r for r in trials if r[f"target_{axis}"]]
            row[f"{axis}_score"] = (
                statistics.mean(r[f"steady_rmse_{axis}"] / max(abs(r[f"target_{axis}"]), .05) for r in values)
                if values and all(r["completed"] for r in values) else None)
        row["eligible"] = row["flat_completed"] == row["flat_trials"] == 20
        row["overall_score"] = (statistics.mean(row[f"{axis}_score"] for axis in AXES) if row["eligible"] else None)
        terrain = [r for r in core["results"] if r["iteration"] == step]
        row["core_passes"] = sum(r["passed"] for r in terrain) if terrain else None
        row["core_trials"] = len(terrain)
        scores.append(row)
    eligible = [row for row in scores if row["iteration"] > BASELINE and row["eligible"] and row["core_trials"] == 4]
    if not eligible:
        raise ValueError("No new checkpoint completed the required evaluation")
    precision = min(eligible, key=lambda row: row["overall_score"])
    balanced = min(eligible, key=lambda row: (-row["core_passes"], row["overall_score"]))
    newest = max((row for row in scores if row["iteration"] > BASELINE), key=lambda row: row["iteration"])
    other = balanced if balanced is not precision else newest
    selected = [precision] if other is precision else [precision, other]
    for row in scores:
        row["selection"] = ", ".join(label for label, selected_row in (
            ("flat_best", precision), ("balanced_best", balanced), ("latest", newest)) if row is selected_row)
        row["advanced_evaluation"] = row["iteration"] == BASELINE or any(row is choice for choice in selected)
    return {"flat_best": precision["iteration"], "balanced_best": balanced["iteration"],
            "latest": newest["iteration"], "advanced": [row["iteration"] for row in selected],
            "advanced_checkpoint_paths": [next(row["path"] for row in scores if row["iteration"] == BASELINE)]
                                         + [row["path"] for row in selected],
            "ranking": "Reject incomplete flat suites. Rank overall by equal-weight mean of per-axis "
                       "normalized RMSE. Balanced ranking prioritizes core terrain passes, then flat precision. "
                       "If the winners coincide, add the latest checkpoint as a reference.",
            "scores": sorted(scores, key=lambda row: row["iteration"])}


def summarize_training(training):
    rows = [json.loads(line) for line in (training / "metrics.jsonl").read_text().splitlines()]
    last, check = rows[-1], read(training / "checkpoint_manifest.json")
    profile = read(training / "profile.json")
    startup = read(training / "startup_status.json")
    config = read(training / "resolved_config.json")
    control = training.parent / f".{training.name}_launch"
    stopped = read(control / "stop_after_checkpoint_0930_status.json")
    results = {}
    warm = next(r for r in rows if r["effective_joint_iteration"] == 0 and r["global_iteration"] == 6600)
    for kind, row in last["terrain_details"].items():
        counts = row["level_counts"]
        initial = warm["terrain_details"][kind]["episodes_by_level"]
        delta = [[int(v - w) for v, w in zip(after, before)]
                 for after, before in zip(row["episodes_by_level"], initial)]
        results[kind] = {
            "level_counts": counts, "level_mean": sum(i * c for i, c in enumerate(counts)) / sum(counts),
            "max_level": max(i for i, c in enumerate(counts) if c),
            "new_trials_pass_fall_stuck_by_level": delta,
        }
    return {
        "startup": startup, "stop": stopped, "scheduled_start": "2026-12-16T05:30:00+08:00",
        "planned_actor_updates": 30000, "missing_logical_checkpoints": [135000],
        "checkpoints": check["checkpoints"], "final_effective_actor_updates": last["actor_optimizer_steps"],
        "final_logical_actor_iteration": last["logical_actor_iteration"], "final_global_iteration": last["global_iteration"],
        "skipped_updates": last["skipped_updates"], "rejected_actor_updates": last["rejected_actor_updates"],
        "nonfinite_update_messages": sum((training / name).read_text().count("RECOVERY skipped non-finite")
                                         for name in ("training.stdout.log", "training.stderr.log")),
        "invalid_env_resets": last["invalid_env_resets"],
        "nonwheel_terminations": last["nonwheel_terminations"], "stable_profile": {
            key: profile[key] for key in ("steady_samples", "steady_real_transitions_s_mean", "steady_iteration_ms",
                                          "steady_imagined_transitions_s_mean", "torch_peak_reserved_mib")
        },
        "training_code_sha": config["project_base_sha"], "command_stage": last["command_stage"],
        "command_ranges": last["command_ranges"], "terrain_level_mean": last["terrain_level_mean"], "terrain": results,
    }


def tidy_flat(rows, selections):
    return [{**{k: v for k, v in row.items() if k not in ("phases", "position_error_m",
            "yaw_error_rad", "off_axis_drift_m")}, "suite": name,
             "normalized_error": next((row[f"steady_rmse_{axis}"] / max(abs(row[f"target_{axis}"]), .05)
                                      for axis in AXES if row[f"target_{axis}"] and row["completed"]), None),
             "checkpoint": selections[row["iteration"]]}
            for name, data in rows for row in data]


def tidy_motion(flat, extra, selected):
    motions = []
    for row in flat:
        if row["iteration"] in selected and row["case"] in (
                "vx=-0.05", "vx=+0.05", "vy=-0.05", "vy=+0.05", "vy=-0.10", "vy=+0.10", "wz=-0.10", "wz=+0.10"):
            motions.append({k: row.get(k) for k in ("iteration", "case", "duration_s", "completed",
                             "position_error_m", "yaw_error_rad", "off_axis_drift_m", "net_xy_m", "net_yaw_rad")})
    for row in extra:
        if row["case"] == "stop_30s":
            motions.append({k: row.get(k) for k in ("iteration", "case", "duration_s", "completed", "net_xy_m", "net_yaw_rad")})
        for phase, results in enumerate(row.get("phases", [])):
            motions.append({"iteration": row["iteration"], "case": row["case"], "phase": phase + 1,
                            "completed": row["completed"], **results})
    return motions


def plot_all(figures, selection, flat, extra, motion, terrain, probes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 155, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    blue, orange, green, purple = "#205a8f", "#b84e29", "#177c64", "#7654a4"

    def save(fig, name):
        fig.savefig(figures / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    rows = [r for r in selection["scores"] if r["iteration"] >= BASELINE]
    steps = [r["iteration"] / 1000 for r in rows]
    fig, ax = plt.subplots(figsize=(8.8, 4.45), layout="constrained")
    for axis, color in zip((*AXES, "overall"), (blue, green, orange, purple)):
        ax.plot(steps, [r[f"{axis}_score"] for r in rows], marker="o", label=axis, color=color, lw=2)
    historical = {r["iteration"]: r for r in selection["scores"]}
    ax.axhline(historical[90000]["overall_score"], color=purple, ls="--", lw=1, label="90k overall reference")
    ax.axhline(historical[65000]["vx_score"], color=blue, ls=":", lw=1.3, label="65k vx reference")
    ax.axvline(135, color="#b0b8be", lw=1)
    ax.set(xticks=[*steps, 135], xticklabels=[f"{s:g}k" for s in steps] + ["135k\nunavailable"],
           xlabel="Logical Actor iteration", ylabel="Mean normalized RMSE", title="Flat tracking across checkpoints")
    ax.grid(axis="y", alpha=.18)
    ax.legend(ncols=2, frameon=False)
    save(fig, "checkpoint_precision.png")

    best = selection["flat_best"]
    pair = (BASELINE, best)
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.65), layout="constrained")
    for i, (ax, axis, lim) in enumerate(zip(axes, AXES, (.06, .115, .22))):
        ax.plot([-lim, lim], [-lim, lim], ls="--", color="#a6adb4", lw=1)
        for step, color in zip(pair, (blue, orange)):
            data = sorted([r for r in flat + extra if r["iteration"] == step and 0 < abs(r[f"target_{axis}"]) <= lim],
                          key=lambda row: row[f"target_{axis}"])
            ax.plot([r[f"target_{axis}"] for r in data], [r[f"steady_mean_{axis}"] for r in data],
                    "o-", color=color, label=f"{step // 1000}k", lw=1.5, ms=4)
        unit = "rad/s" if i == 2 else "m/s"
        ax.set(xlabel=f"Target ({unit})", ylabel=f"Measured ({unit})", title=axis, xlim=(-lim, lim), ylim=(-lim, lim))
        ax.axvline(0, color="#dddddd", lw=.8)
        ax.axhline(0, color="#dddddd", lw=.8)
    axes[0].legend(frameon=False)
    fig.suptitle("Low-speed tracking and dead zones", fontweight="bold")
    save(fig, "low_speed_tracking.png")

    fig, axes = plt.subplots(2, 1, figsize=(9., 5.4), layout="constrained", sharex=True)
    cases = [r["case"] for r in motion if r["iteration"] == BASELINE and "position_error_m" in r]
    xs = np.arange(len(cases))
    for ax, key, factor, label in zip(axes, ("position_error_m", "yaw_error_rad"),
                                    (100., 180. / math.pi), ("Position error (cm)", "|Yaw error| (deg)")):
        for idx, (step, color) in enumerate(zip(pair, (blue, orange))):
            by_case = {r["case"]: r.get(key) for r in motion if r["iteration"] == step}
            ax.bar(xs + (idx - .5) * .33, [abs(by_case[c]) * factor if by_case[c] is not None else np.nan
                    for c in cases], width=.33, color=color, label=f"{step // 1000}k")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.18)
    axes[0].legend(frameon=False)
    axes[1].set_xticks(xs, [c.replace("=", " ") for c in cases], rotation=20)
    fig.suptitle("Geometric SE(2) errors after 10 seconds", fontweight="bold")
    save(fig, "accumulated_motion_error.png")

    fig, ax = plt.subplots(figsize=(9.65, 6.85), layout="constrained")
    models = [r["iteration"] for r in rows]
    cases = list(dict.fromkeys(r["case"] for r in terrain))
    by_pair = {(r["case"], r["iteration"]): r for r in terrain}
    changed = set()
    for probe in probes.values():
        for r in probe["observations"]:
            key = r["case"], r["iteration"]
            if key in by_pair and r["outcome"] != by_pair[key]["outcome"]:
                changed.add(key)
    values = np.zeros((len(cases), len(models)))
    failure = {"fall": "Fall", "severe_collision": "Collision", "off_route": "Off route",
               "timeout_insufficient_progress": "Timeout", "stuck": "Stuck",
               "post_crossing_instability": "Recovery", "nonfinite": "Nonfinite"}
    for i, case in enumerate(cases):
        for j, step in enumerate(models):
            r = by_pair.get((case, step))
            if r is None:
                label = "—"
            elif r["passed"]:
                values[i, j] = 2
                label = f"{r['crossing_s']:.1f}s" if r["crossing_s"] is not None else f"{r['duration_s']:g}s stable"
            else:
                values[i, j] = 1
                label = failure[r["outcome"]]
            if (case, step) in changed:
                label += "*"
            ax.text(j, i, label, ha="center", va="center", fontsize=8)
    colors = ["#f1f2f3", "#f7cbc2", "#b6dfcf"]
    ax.imshow(values, cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(models)), [f"{i // 1000}k" for i in models])
    labels = []
    for case in cases:
        row = next(r for r in terrain if r["case"] == case)
        surface = {"up": "Upstairs", "down": "Downstairs", "platform": "Twin platforms",
                   "slope": "Uphill 7.8°", "slope_down": "Downhill 7.8°", "rubble": "Rubble"}[row["terrain"]]
        height = f" {100 * row['height_m']:.0f} cm" if row["height_m"] is not None else ""
        axis = "vy" if row["target_vy"] else "vx"
        labels.append(f"{surface}{height} · {axis} {row[f'target_{axis}']:.2f} m/s")
    ax.set_yticks(range(len(cases)), labels)
    title = "Terrain capability on paired fixed cases"
    if changed:
        title += "\n* Outcome changed in a diagnostic replay"
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.legend(handles=[Patch(color=color, label=label) for color, label in zip(colors, ("Untested", "Failed", "Passed"))],
              ncols=3, loc="upper center", bbox_to_anchor=(.5, -.035), frameon=False)
    save(fig, "terrain_capability_matrix.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--training", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    flat, core = (read(args.raw / f"{name}.json") for name in ("flat", "core"))
    selection = select(flat, core)
    write_json(args.raw / "selection.json", selection)
    print(json.dumps({k: v for k, v in selection.items() if k != "scores"}, indent=2))
    if args.report is None:
        return
    data, figs = args.report / "data", args.report / "figures"
    for path in (data, figs):
        path.mkdir(parents=True, exist_ok=True)
    extra, hard = (read(args.raw / f"{name}.json") for name in ("extra_flat", "harder"))
    flat_paths = {r["iteration"]: r["path"] for r in selection["scores"]}
    all_flat = tidy_flat((("flat", flat["results"]), ("extra_flat", extra["results"])), flat_paths)
    motion = tidy_motion(flat["results"], extra["results"], [BASELINE, *selection["advanced"]])
    terrain = [{**r, "suite": batch["suite"]} for batch in (core, hard) for r in batch["results"]]
    write_csv(data / "checkpoint_selection.csv", selection["scores"])
    write_csv(data / "flat_tracking.csv", all_flat)
    write_csv(data / "motion_tracking.csv", motion)
    write_csv(data / "terrain_tracking.csv", terrain)
    write_json(data / "training_summary.json", summarize_training(args.training))
    tools = Path(__file__).parent
    probes = {}
    for name in ("platform_30cm_probes", "platform_30cm_six_worlds_probes", "stair_down_25cm_probes"):
        source = args.raw / f"{name}.json"
        if source.is_file():
            replay = read(source)
            probes[name] = {"trajectory_artifact": str(source.with_suffix(".traces.npz").resolve()),
                            "batch_world_count": len(replay["results"]),
                            "observations": [
                                {key: row.get(key) for key in ("iteration", "case", "outcome", "crossing_s",
                                 "duration_s", "max_forward_progress_m")} for row in replay["results"]
                            ]}
    files = ("evaluate_structured_joint.py", "report_structured_joint.py", "precision_optimization_config.json")
    write_json(data / "evaluation_manifest.json", {
        "reference_sha": flat["reference_sha"],
        "project_base_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": {name: hashlib.sha256((tools / name).read_bytes()).hexdigest() for name in files},
        "evaluation_seed": flat["seed"], "deterministic_actor": True, "exploration_noise": False,
        "dependencies": {name: version(name) for name in ("torch", "mujoco", "mujoco-warp", "mjlab")},
        "training_used_for_model_selection": False, "world_model_used_for_evaluation": False,
        "representative_probes": probes,
        "selection": {k: v for k, v in selection.items() if k != "scores"},
        "checkpoints": flat["checkpoints"], "raw_artifact_directory": str(args.raw.resolve()),
        "suites": {batch["suite"]: {"rows": len(batch["results"]), "backend": batch["backend"],
                                   "effective_protocols": batch["protocols"]}
                   for batch in (flat, core, extra, hard)},
    })
    plot_all(figs, selection, flat["results"], extra["results"], motion, terrain, probes)


if __name__ == "__main__":
    main()
