#!/usr/bin/env python3
"""Summarize fixed training, fresh physical rollouts and paired snapshot videos."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from audit_m1_teacher_student_latent import write
from render_m1_teacher_student_latent import render_video
from summarize_m1_cvae_student_latent import branch_summary, errors, metrics, pooled, runs
from supermimic.sugarv2.dynamic_reference import DT


def dataset_coverage(path):
    manifest = json.loads((path / "manifest.json").read_text())
    edges = torch.tensor([.03, .06, .15])
    groups = {}
    for name, split, source in (("birth", "train", "birth"), ("rsi", "train", "rsi"),
                                ("validation", "validation", "birth")):
        counts = torch.zeros((4, 4), dtype=torch.long)
        layouts = set()
        for row in manifest[split][source]["shards"]:
            data = torch.load(path / row["file"], weights_only=True, map_location="cpu", mmap=True)
            error = torch.maximum(data["tracking"][:, 0], data["tracking"][:, 2])
            bins = torch.bucketize(error, edges)
            counts += (4 * data["target"] + bins).bincount(minlength=16).reshape_as(counts)
            layouts.update(data["clip"].unique().tolist())
        groups[name] = {"layouts_with_rows": len(layouts), "by_target_and_displacement_bin": counts.tolist()}
    return groups | {"displacement_bin_edges_m": [.03, .06, .15]}


def training_curves(train, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    evaluated = {}
    for col, mode in enumerate(("small", "mixed")):
        log = [json.loads(line) for line in (train / mode / "training.jsonl").read_text().splitlines()]
        rows = [r for r in log if "evaluation" in r]
        evaluated[mode] = rows
        for label, domain, subset in (
            ("Fixed normal", "normal", "all"), ("Fixed correction", "correction", "all"),
            ("Second approach", "correction", "second_approach"), ("First 5 s after switch", "correction", "after_first_switch"),
            ("Fit subset", "fit_subset", "all"),
        ):
            observed = [r for r in rows if subset in r["evaluation"].get(domain, {})]
            if observed:
                for i, key in enumerate(("latent_mse", "action_loss")):
                    axes[i, col].plot([r["step"] for r in observed],
                                      [r["evaluation"][domain][subset][key] for r in observed], "o-", label=label)
        for i, field in enumerate(("latent", "action")):
            for source in ("normal", "correction"):
                sampled = [r for r in log if source in r]
                if sampled:
                    values = np.asarray([r[source][field] for r in sampled])
                    width = min(len(values), 50)
                    axes[i, col].plot([r["step"] for r in sampled][width-1:],
                                      np.convolve(values, np.ones(width)/width, mode="valid"), ":",
                                      label=f"{source} batch")
        axes[0, col].set_title("Fixed small subset" if mode == "small" else "50/50 fixed training")
    for i, label in enumerate(("Latent MSE", "Normalized motion loss")):
        for axis in axes[i]:
            axis.set_ylabel(label)
            axis.set_xlabel("Optimization step")
            axis.set_yscale("log")
            axis.grid(alpha=.2)
    for axis in axes[0]:
        axis.legend(fontsize=8)
    fig.savefig(out / "prior_training.png", dpi=150)
    plt.close(fig)
    write(out / "validation_curve.json", evaluated)


def closed_loop(dataset):
    rows = [branch_summary(row, trace) for row, trace in dataset]
    score = {
        "episodes": len(rows),
        "success": sum(row["success"] for row in rows),
        "new_placements": sum(row["new_placements"] for row in rows),
        "drops": sum(row["drops"] for row in rows),
        "reasons": dict(Counter(row["reason"] for row in rows)),
    }
    for i in range(1, 5):
        target = [row["targets"][str(i)] for row in rows]
        score[str(i)] = {"reached": sum(row["reached"] for row in target)} | {
            f"{key}_count": sum(row[key+"_s"] is not None for row in target)
            for key in ("inside_45mm", "capture", "lift", "place")
        }
    for stage in ("all", "second_approach"):
        data = pooled(dataset, stage)
        if data is not None:
            score[stage] = metrics(data)
    return score, rows


def paired_prefix(source, fitted, windows):
    """Compare equal physical-time prefixes up to the shorter actual rollout."""
    comparisons = []
    joins = [(old, new) for (old_row, old), (new_row, new) in zip(source, fitted, strict=True)
             if old_row["episode"] == new_row["episode"]]
    assert len(joins) == len(source)
    for start, stop in windows:
        grouped = ([], [])
        for old, new in joins:
            end = min(round(stop/DT), len(old["valid"]), len(new["valid"]))
            selected = slice(round(start/DT), end)
            valid = old["valid"][selected] & new["valid"][selected]
            for groups, trace in zip(grouped, (old, new), strict=True):
                values = errors(trace)
                groups.append({key: value[selected][valid] for key, value in values.items()})
        comparisons.append({"window_s": [start, stop]} | {
            mode: metrics({key: np.concatenate([g[key] for g in groups]) for key in groups[0]})
            for mode, groups in zip(("source", "fitted"), grouped, strict=True)
        })
    return comparisons


def movies(out, paired, snapshots, source_folder, fitted_folder):
    folder = out / "takeovers"
    folder.mkdir()
    (folder / "scene.xml").symlink_to((fitted_folder / "scene.xml").resolve())
    # Rank examples by physical second-ball outcomes, then the 1 s TCP response.
    def rank(i):
        old, new = paired[i]
        gains = (new["targets"]["2"]["place_s"] is not None) - (old["targets"]["2"]["place_s"] is not None)
        gain = (new["targets"]["2"]["capture_s"] is not None) - (old["targets"]["2"]["capture_s"] is not None)
        difference = (old["short_response"]["1"] or {"tcp_mm": 0})["tcp_mm"] - (
            new["short_response"]["1"] or {"tcp_mm": 0})["tcp_mm"]
        return gains, gain, difference

    ordered = sorted(paired, key=rank, reverse=True)
    choices = (ordered[0], next(i for i in reversed(ordered) if snapshots[i]["episode"] != snapshots[ordered[0]]["episode"]))
    for index in choices:
        meta = snapshots[index]
        rows = []
        for label, src, summary in zip(("Best8467", "Fitted Prior"), (source_folder, fitted_folder),
                                       paired[index], strict=True):
            dest = f"{index}_{label.replace(' ', '_')}.npz"
            (folder / dest).symlink_to((src / summary["trace"]).resolve())
            rows.append(meta | {"policy": label, "trace": dest})
        render_video(out, out, rows)


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    write(args.output / "coverage_by_deviation.json", dataset_coverage(args.data))
    training_curves(args.training, args.output)
    source = runs(args.audit / "student")
    fitted = runs(args.evaluation / "birth")
    snapshots = {r["snapshot_id"]: r for r in json.loads((args.audit / "snapshots.json").read_text())}
    source_takeover = [(r, t) for r, t in runs(args.audit / "takeovers") if r["policy"] == "student"]
    new_takeover = runs(args.evaluation / "takeover")
    collections = {"source_birth": source, "new_birth": fitted,
                   "source_takeover": source_takeover, "new_takeover": new_takeover}
    summaries = {}
    for name, dataset in collections.items():
        summaries[name], cases = closed_loop(dataset)
        write(args.output / f"{name}.json", cases)
    write(args.output / "closed_loop.json", summaries)
    write(args.output / "paired_prefix.json", {
        "birth": paired_prefix(source, fitted, ((0, DT), (0, 1), (1, 3), (3, 6))),
        "takeovers": paired_prefix(source_takeover, new_takeover, ((0, DT), (0, 1), (1, 2))),
    })
    pairs = {}
    for entries in zip(source_takeover, new_takeover, strict=True):
        old, new = [branch_summary(r, t) for r, t in entries]
        index = old["snapshot_id"]
        assert index == new["snapshot_id"]
        pairs[index] = old, new
    if args.videos:
        movies(args.output, pairs, snapshots, args.audit / "takeovers", args.evaluation / "takeover")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "audit", "evaluation", "output", "data"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--videos", action="store_true")
    main(parser.parse_args())
