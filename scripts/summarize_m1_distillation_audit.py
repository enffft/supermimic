#!/usr/bin/env python3
"""Summarize auditable evidence and render M1 distillation diagnostic figures."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def draw_heatmap(root, result):
    gradient = read(root / "gradients.json")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    matrices = {}
    for axis, name in zip(axes.flat[:4], ("30499", "51162", "32728", "33662"), strict=True):
        data = gradient[name]["source"]
        mean = np.mean([r["cosine"] for r in data], axis=0)
        matrices[name] = mean.tolist()
        axis.set_title(f"{name} • three fixed batches")
        ticks = data[0]["names"]
        im = axis.imshow(mean, vmin=-1, vmax=1, cmap="RdBu")
        axis.set_xticks(range(len(ticks)), ticks, rotation=45, ha="right")
        axis.set_yticks(range(len(ticks)), ticks)
        for i in range(len(ticks)):
            for j in range(len(ticks)):
                v = mean[i,j]
                axis.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v)>.55 else "black", fontsize=8)
    for axis, name in zip(axes.flat[4:], ("30499", "33662"), strict=True):
        data = gradient[name]["case"]
        ticks = data["names"]
        axis.imshow(data["cosine"], vmin=-1, vmax=1, cmap="RdBu")
        axis.set_title(f"{name} • recovery cases")
        axis.set_xticks(range(len(ticks)), ticks, rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(len(ticks)), ticks, fontsize=8)
    fig.colorbar(im, ax=axes, label="Gradient cosine", shrink=.85)
    fig.savefig(result / "gradients.png", dpi=145)
    return matrices


def panel_scores(rows):
    output = {}
    for name, cases in rows.items():
        output[name] = {}
        for key in ("shared", "new", "local_only", "normal_turn", "hard8"):
            matched = [m for m in cases.values() if (m["cohort"] == key or
                       (key == "hard8" and m["cohort"] in ("shared", "new")))]
            output[name][key] = {"passed": sum(m["completed"] and m["first_swing_success"] for m in matched),
                                 "full_window": sum(m["reached_end"] for m in matched),
                                 "first_swing": sum(m["first_swing_success"] for m in matched),
                                 "total": len(matched)}
    return output


def draw_skills(root, result, groups, scores):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for index, name in enumerate(("A", "B", "C", "D", "decoder", "direct")):
        if name not in groups:
            continue
        rows = groups[name]
        steps = [p["cycle"] for p in rows]
        axes[0,0].plot(steps, [p["hard"]["leg_rmse"] for p in rows], ".-", label=name)
        axes[0,1].plot(steps, [p["source_probe"]["normal"]["leg_rmse"] for p in rows], ".-", label=name)
        points = [(step, scores["30499"] if not step else scores[f"{name}{step}"])
                  for step in steps if f"{name}{step}" in scores or step == 0 and name not in ("direct", "decoder")]
        if points:
            style = ".-" if name in ("A", "B", "C") else "o"
            for axis, key in zip(axes[1], ("hard8", "normal_turn"), strict=True):
                axis.plot([a for a, _ in points], [b[key]["passed"] for _, b in points],
                          style, label=name, color=f"C{index}", alpha=.82)
    for ax, label in zip(axes.flat, ("Hard-set leg RMSE (rad)", "Normal expert probe leg RMSE (rad)",
                                    "Fixed hard rotations passed / 8", "Normal rotations passed / 2"), strict=True):
        ax.set(xlabel="Offline cycles", ylabel=label)
        ax.grid(alpha=.25)
    axes[0,0].set_yscale("log")
    axes[0,1].set_yscale("log")
    axes[0,0].legend(ncol=2)
    axes[1,0].set(ylim=(-.2, 8.2), yticks=range(9))
    axes[1,1].set(ylim=(-.05, 2.05), yticks=(0, 1, 2))
    fig.savefig(result / "learning_retention.png", dpi=145)


def draw_frame(root, result):
    trace = np.load(root / "physics_archives/frame_trace.npz")
    wield = trace["planned_contact"].sum(-1)==2
    step = np.arange(len(wield)) / 50
    with np.errstate(invalid="ignore"):
        z = []
        for name in ("teacher_target_clearance", "student_target_clearance", "wheel_clearance"):
            heights = np.where(~trace["planned_contact"], trace[name], 0.).sum(-1)/2
            z.append(np.where(wield, heights*1000, np.nan))
    fig, axes = plt.subplots(3,1,figsize=(9,7),sharex=True,layout="constrained")
    for y, label in zip(z, ("Teacher target", "33662 target", "Actual clearance"), strict=True):
        axes[0].plot(step,y,label=label)
    axes[0].axhline(0, color="k",linewidth=.5)
    axes[0].set_ylabel("Planned swing clearance (mm)")
    axes[0].legend()
    axes[1].step(step,trace["wheel_contact"].sum(-1),label="Actual")
    axes[1].step(step,trace["planned_contact"].sum(-1),label="Reference", alpha=.55)
    axes[1].set_ylabel("Wheels in contact")
    axes[1].legend()
    axes[2].plot(step,np.rad2deg(trace["tracking"][:,1]))
    axes[2].set(xlabel="Seconds since physical reset",ylabel="Yaw tracking error (deg)")
    fig.savefig(result/"failure_trace.png",dpi=145)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--formal-log", type=Path)
    args = p.parse_args()
    root, result = args.run, args.output
    result.mkdir(parents=True, exist_ok=True)
    fit = {path.parent.name: read(path) for path in root.glob("*/fit.json")}
    panels = {path.parent.name: read(path) for path in root.glob("physics_*/panel.json")}
    combined = {k: v for part in panels.values() for k, v in part.items()}
    scores = panel_scores(combined)
    matrices = draw_heatmap(root, result)
    draw_skills(root, result, fit, scores)
    draw_frame(root, result)
    recoverability = {}
    for path in (root/"physics_archives").glob("recoverability*.json"):
        values = read(path)
        long = [row for row in values["branches"] if row["teacher_remainder"]["window_frames"] >= 100]
        counts = {tag: {"n": len(matches), "recovered": sum(r["teacher_motion_recovered"] for r in matches),
                        "clock_reached": sum(r["teacher_remainder"]["reached_end"] for r in matches)}
                  for tag in sorted({r["class"] for r in long})
                  if (matches := [r for r in long if r["class"] == tag])}
        recoverability[path.stem] = values | {"at_least_100_frames": counts}
    raw = {"assets": read(root/"assets.json"), "gradients": read(root/"gradients.json"),
           "mean_source_cosines": matrices, "optimizer": read(root/"optimizer.json"),
           "archived_fit": read(root/"archived_fit.json"), "controlled_fit": fit, "panel": panels,
           "panel_scores": scores, "recoverability": recoverability,
           "neighbors": read(root/"physics_archives/neighbors.json"),
           "execution": read(root/"physics_archives/execution_contract.json")}
    for prefix, file in (("phases", "phases.json"), ("target_heights", "target_height.json")):
        raw[prefix] = {path.parent.name: read(path) for path in root.glob(f"physics_*/{file}")}
    for name, loc in (("handoffs", "handoffs/handoffs.json"), ("birth20", "physics_tasks/birth20.json"),
                      ("posterior_swap", "physics_posterior/posterior_swap.json"), ("additional", "additional.json")):
        if (root/loc).exists():
            raw[name] = read(root/loc)
    if args.formal_log:
        grad, counts = [], Counter()
        with args.formal_log.open() as stream:
            for line in stream:
                for loss in json.loads(line)["losses"]:
                    grad.append(loss["grad"])
                    counts.update(total=1, clipped=int(loss["grad"] > 1))
        raw["formal_gradient_clip"] = dict(counts) | {"p50_p95_p99_max": np.quantile(grad,[.5,.95,.99,1.]).tolist()}
    with gzip.open(result/"raw.json.gz","wt", encoding="utf-8") as stream:
        json.dump(raw, stream, allow_nan=False)
    (result/"panel_scores.json").write_text(json.dumps(scores, indent=2)+"\n")


if __name__ == "__main__":
    main()
