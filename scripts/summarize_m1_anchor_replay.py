#!/usr/bin/env python3
"""Compare Anchor continuation by physical evaluation and fixed-input regression."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from summarize_m1_distillation_mechanism import funnel, load_student

from supermimic.sugarv2.dynamic_reference import EVENT_NAMES
from supermimic.sugarv2.student_dagger import imitation_loss

LOGS = Path("logs/m1_multiball")
SOURCE = LOGS / "student_dagger_formal_20261221_144416/train/checkpoint_00005220/state.pt"
FIXED = LOGS / "student_distillation_audit_20261222_134705/physical/fixed.pt"


def read(path):
    return json.loads(path.read_text())


def evaluation(path):
    saved = read(path)
    result = funnel(saved["scenes"])
    result.update(
        iteration=saved["iteration"],
        elapsed_s=saved["elapsed_s"],
        reasons=dict(Counter(r["end_reason"] for r in saved["scenes"])),
    )
    return result


def training(folder):
    rows = [json.loads(line) for line in (folder / "training.jsonl").open()]
    losses = [loss for row in rows for loss in row["losses"]]
    return {
        "blocks": len(rows),
        "updates": len(losses),
        **{
            key: sum(row[key] for row in rows)
            for key in (
                "collected_transitions",
                "valid_transitions",
                "invalid_transitions",
                "numerical_failures",
            )
        },
        "mean_sampling": {
            key: float(np.mean([l["sampling"][key] for l in losses]))
            for key in (
                "anchor_sample_count",
                "anchor_fraction_actual",
                "anchor_unique_samples",
                "online_sample_count",
                "ordinary_count",
                "grasp_quota",
                "grasp_sample_count",
                "lift_release_quota",
                "lift_release_sample_count",
            )
        },
        "phase_counts": {str(i): sum(l[f"phase_{i}_count"] for l in losses) for i in range(-1, 8)},
        "loss": {
            key: float(np.mean([l[key] for l in losses]))
            for key in (
                "action",
                "latent",
                "jaw",
                "anchor_loss",
                "online_loss",
                "grad",
                "sampling_seconds",
            )
        },
        "gradient_max": max(l["grad"] for l in losses),
        "gradient_clips": sum(l["grad"] > 1 for l in losses),
        "lr": rows[-1]["lr"],
        "bytes": {k: rows[-1][k] for k in ("replay_bytes", "anchor_bytes")},
        "performance": {
            k: float(np.mean([r[k] for r in rows]))
            for k in (
                "rss_mib",
                "peak_rss_mib",
                "peak_cuda_mib",
                "end_to_end_steps_s",
                "valid_samples_s",
                "physics_steps_s",
                "updates_per_s",
            )
        },
        "grasp": {
            key: sum(c[key] for r in rows for c in r["collection"])
            for key in ("grasp_window_count", "grasp_radius_count", "grasp_joint_eligibility_count")
        },
    }


def events(record):
    table = record["events"]
    if "grasp_start" in table:
        return [[table[key] for key in EVENT_NAMES]]
    return [
        [table[str(ball)][key] for key in EVENT_NAMES] for ball in record["scene"]["task_order"]
    ]


def windows(frame, marks):
    grasp = (frame >= marks[..., 0] - 50) & (frame <= marks[..., 1])
    lift = (frame - marks[..., 2]).abs() <= 25
    transport = (frame > marks[..., 2] + 25) & (frame < marks[..., 3] - 25)
    release = (frame - marks[..., 3]).abs() <= 25
    return dict(grasp=grasp, lift=lift, transport_align=transport, release=release)


def fixed_inputs(source, fixed_path):
    state = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    data = state["replay"]["data"]
    marks = []
    for path, _, _ in state["contract"]["references"]:
        rows = events(read(Path(path) / "record.json"))
        marks.append(rows + [[-100000] * 6] * (4 - len(rows)))
    reference_masks = windows(data["frame"][:, None], torch.tensor(marks)[data["clip"]])
    masks = {key: value.any(-1) for key, value in reference_masks.items()}
    fixed = torch.load(fixed_path, weights_only=True, map_location="cpu")
    # The previously archived real validation rollouts, excluding training RSI.
    # Use the frozen original C labels already queried on those physical states.
    valid = fixed["origin"] < 5
    independent = {k: fixed[k][valid] for k in ("history", "task", "command")}
    independent.update(
        teacher_latent=fixed["old_z"][valid], teacher_motion=fixed["old_motion"][valid]
    )
    phase = fixed["phase"][valid]
    validation_masks = {
        "grasp": phase == 2,
        "lift": phase == 3,
        "transport_align": (phase == 4) | (phase == 5),
        "release": phase == 6,
    }
    return {"historical_ring": (data, masks), "validation_real": (independent, validation_masks)}


@torch.no_grad()
def probes(paths, source, fixed_path):
    inputs = fixed_inputs(source, fixed_path)
    models = {name: load_student(path) for name, path in paths.items()}
    start = models["start"]
    results = {}
    for label, model in models.items():
        result = {}
        for name, (data, masks) in inputs.items():
            result[name] = {}
            for window, mask in masks.items():
                indices = mask.nonzero().flatten()
                totals = Counter()
                for idx in indices.split(2048):
                    batch = {
                        k: data[k][idx]
                        for k in ("history", "task", "command", "teacher_motion", "teacher_latent")
                    }
                    _, terms = imitation_loss(model, batch)
                    z, motion, _ = model(batch["history"], batch["task"], batch["command"])
                    z0, motion0, _ = start(batch["history"], batch["task"], batch["command"])
                    terms["encoder_drift_mse"] = (z - z0).square().mean()
                    terms["jaw_drift_mse_m2"] = (motion[:, -1] - motion0[:, -1]).square().mean()
                    for key, value in terms.items():
                        totals[key] += float(value) * len(idx)
                result[name][window] = {
                    "count": len(indices),
                    **{key: value / max(1, len(indices)) for key, value in totals.items()},
                }
        result["parameter_relative_l2"] = {}
        for module in ("encoder", "gripper", "decoder"):
            a = getattr(model, module).state_dict()
            b = getattr(start, module).state_dict()
            result["parameter_relative_l2"][module] = float(
                sum((a[k] - b[k]).square().sum() for k in a).sqrt()
                / sum(b[k].square().sum() for k in b).sqrt().clamp_min(1e-12)
            )
        results[label] = result
    return results


def main(args):
    torch.set_num_threads(1)
    paths = {"start": args.source.parent / "student.pt"}
    result = {}
    for name in args.groups:
        folder = args.run / name
        paths[name] = folder / "final.pt"
        result[name] = {
            "evaluations": [
                evaluation(p) for p in sorted(folder.glob("development_*/results.json"))
            ],
            "training": training(folder),
        }
        if args.include_best and (folder / "best.pt").exists():
            paths[name + "_best"] = folder / "best.pt"
    result["fixed_probe"] = probes(paths, args.source, args.fixed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for group in args.groups:
        rows = result[group]["evaluations"]
        times = [
            (
                r["elapsed_s"]
                - read(args.run / "group_A/development_00005220/results.json")["elapsed_s"]
            )
            / 60
            for r in rows
        ]
        for ax, key, label in zip(
            axes.flat,
            ("success", "placements", "lift", "drops"),
            ("Complete success /16", "Placements", "First lift /16", "Drops"),
            strict=True,
        ):
            ax.plot(times, [r[key] for r in rows], marker="o", label=group)
            ax.set_ylabel(label)
            ax.set_xlabel("Continuation minutes")
            ax.grid(alpha=0.2)
            ax.legend()
    fig.savefig(args.output / "evaluation_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--fixed", type=Path, default=FIXED)
    p.add_argument("--groups", nargs="+", default=["group_A", "group_B"])
    p.add_argument("--include-best", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
