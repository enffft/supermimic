"""Summarize the paired tracking-only experiments without loading large Replay."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from supermimic.sugarv2.learned_dynamics_data import write_json

TRACKING = ("leg_rad", "arm_rad", "base_xy_m", "base_height_m", "tcp_m")


def table(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def development(group, run):
    timeline = []
    scenes = []
    for path in sorted(run.glob("development_*/results.json")):
        data = json.loads(path.read_text())
        real = int(path.parent.name.split("_")[-1])
        items = data["scenes"]
        common = {
            "group": group,
            "cycle": data["iteration"],
            "real": real,
            "local_minutes": data["local_elapsed_s"] / 60,
        }
        row = common | {k: float(np.mean([x["tracking"][k] for x in items])) for k in TRACKING}
        for k in (
            "orientation_rmse_rad",
            "reference_progress",
            "reference_coverage",
            "coverage_tracking_score",
            "wait_seconds",
            "wheel_contact_agreement",
        ):
            row[k] = float(np.mean([x[k] for x in items]))
        row.update(
            {
                "saturation": float(
                    np.mean([np.mean(x["action_saturation_fraction"]) for x in items])
                ),
                "falls": sum(x["falls"] for x in items),
                "success": sum(x["success"] for x in items),
                "capture": sum(x["first_assisted_capture"] for x in items),
                "lift": sum(x["first_lift"] for x in items),
                "placements": sum(x["placements"] for x in items),
                "mean_steps": float(np.mean([x["frames"] for x in items])),
                "wait_timeouts": sum("timeout" in x["end_reason"] for x in items),
            }
        )
        timeline.append(row)
        for item in items:
            scenes.append(common | item)
    return timeline, scenes


def training(group, run):
    if not (run / "training.jsonl").is_file():
        return [], {}
    rows = []
    for line in (run / "training.jsonl").open():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    completed = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else None
    start_clock = completed["elapsed_s"] - completed["local_elapsed_s"] if completed else rows[0]["elapsed_s"]

    def summarize(batch):
        actor = [v for r in batch for v in r["actor"]]
        critic = [v for r in batch for v in r["critic"]]
        wm = [v for r in batch for v in r["world_model"]]
        health = [v for r in batch for v in r["physical_validity"]]
        speed = [r["cycle_s"] for r in batch if r["dev_score"] is None]
        med = lambda a: float(np.median(a)) if a else None
        return {
            "group": group,
            "cycle": batch[-1]["iteration"],
            "real": batch[-1]["counts"]["real"],
            "local_minutes": (batch[-1]["elapsed_s"] - start_clock) / 60,
            "real_reward": med([r["reward"] for r in batch]),
            "process": med([r["process_return"] for r in actor]),
            "bootstrap": med([r["terminal_bootstrap"] for r in actor]),
            "actor_gradient": med([r["gradient_norm"] for r in actor]),
            "wm_gradient": med([r["gradient_norm"] for r in wm]),
            "critic_gradient": med([r["gradient_norm"] for r in critic]),
            "critic_value": med([r["value"] for r in critic]),
            "td_target": med([r["td_lambda_target"] for r in critic]),
            "process_gradient": med(
                [r["reward_gradient_norm"] for r in actor if "reward_gradient_norm" in r]
            ),
            "bootstrap_gradient": med(
                [r["bootstrap_gradient_norm"] for r in actor if "bootstrap_gradient_norm" in r]
            ),
            "core_cosine": med([r["full_core_cosine"] for r in actor if "full_core_cosine" in r]),
            "cycle_s": med(speed),
            "real_per_s": 2048 / med(speed) if speed else None,
            "peak_cuda_mib": max(r["peak_cuda_mib"] for r in batch),
            "physical_valid_fraction": sum(v["valid"] for v in health)
            / sum(v["collected"] for v in health),
            "native_warnings": sum(v["native_warning"] for v in health),
            "automatic_resets": sum(v["automatic_reset"] for v in health),
        }

    blocks = [summarize(rows[i : i + 100]) for i in range(0, len(rows), 100)]
    return blocks, summarize(rows)


def plot(dev, train, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    labels = {"A": "A · baseline", "B": "B · tracking + bootstrap", "C": "C · process only"}
    colors = {"A": "#59677c", "B": "#b47932", "C": "#1b806b"}
    keys = [
        ("leg_rad", "Leg RMSE (rad)"),
        ("arm_rad", "Arm RMSE (rad)"),
        ("base_height_m", "Base height RMSE (m)"),
        ("coverage_tracking_score", "Coverage-weighted tracking"),
        ("action_saturation_fraction", "Saturated action fraction"),
        ("reference_coverage", "Reference coverage"),
    ]
    for g, group_label in labels.items():
        rows = [r for r in dev if r["group"] == g]
        for ax, (key, label) in zip(axes.flat, keys, strict=True):
            key = "saturation" if key == "action_saturation_fraction" else key
            ax.plot(
                [r["local_minutes"] for r in rows],
                [r[key] for r in rows],
                "o-",
                label=group_label,
                color=colors[g],
            )
            ax.set_ylabel(label)
            ax.set_xlabel("Local elapsed minutes")
    axes[0, 0].legend(frameon=False)
    fig.savefig(output / "development_tracking.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    keys = [
        ("real_reward", "Real reward"),
        ("process", "H32 process"),
        ("bootstrap", "Terminal bootstrap"),
        ("actor_gradient", "Actor preclip gradient"),
        ("critic_value", "Critic value"),
        ("core_cosine", "Full / core gradient cosine"),
    ]
    for g, group_label in labels.items():
        rows = [r for r in train if r["group"] == g]
        for ax, (key, label) in zip(axes.flat, keys, strict=True):
            ax.plot(
                [r["local_minutes"] for r in rows],
                [r[key] if r[key] is not None else np.nan for r in rows],
                label=group_label,
                color=colors[g],
                lw=1.3,
            )
            ax.set_ylabel(label)
            ax.set_xlabel("Local elapsed minutes")
            if key == "actor_gradient":
                ax.set_yscale("log")
    axes[0, 0].legend(frameon=False)
    fig.savefig(output / "training_curves.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_dev, all_scenes, all_train, summaries = [], [], [], {}
    for group in ("A", "B", "C"):
        run = args.experiment / group
        dev, scenes = development(group, run)
        train, aggregate = training(group, run)
        all_dev.extend(dev)
        all_scenes.extend(scenes)
        all_train.extend(train)
        summaries[group] = {
            "training": aggregate,
            "development": dev,
            "summary": json.loads((run / "summary.json").read_text())
            if (run / "summary.json").exists()
            else None,
        }
        if dev:
            summaries[group]["best_tracking"] = max(dev, key=lambda r: r["coverage_tracking_score"])
    table(args.output / "development.csv", all_dev)
    table(args.output / "training_100_cycle.csv", all_train)
    write_json(args.output / "development_scenes.json", all_scenes)
    write_json(args.output / "summary.json", summaries)
    plot(all_dev, all_train, args.output)


if __name__ == "__main__":
    main()
