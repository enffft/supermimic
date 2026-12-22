#!/usr/bin/env python3
"""Aggregate archived evaluations, diagnostics and fixed-input ablation results."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from audit_m1_distillation_mechanism import NEW_RUN, OLD_RUN, write

from supermimic.sugarv2.command_latent import ACTION_GROUPS, ActionDecoder, normalize_inputs
from supermimic.sugarv2.student_dagger import LatentStudent, imitation_loss
from supermimic.sugarv2.tracking_rsi import PHASES


def read(path):
    return json.loads(path.read_text())


def funnel(rows):
    first = [next(t for t in r["per_target"] if t["task"] == 0) for r in rows]
    counts = {
        k: sum(t[k] for t in first)
        for k in ("assisted_capture", "lift", "held", "release", "placed", "switched")
    }
    counts.update(
        scenes=len(rows),
        success=sum(r["success"] for r in rows),
        placements=sum(r["placements"] for r in rows),
        first_drop=sum(r["drops"] for r in rows if not r["placements"]),
        lift_and_placed=sum(t["lift"] and t["placed"] for t in first),
        multi_first_placed=sum(r["ball_count"] > 1 and t["placed"] for r, t in zip(rows, first)),
        multi_complete_after_first=sum(
            r["ball_count"] > 1 and t["placed"] and r["success"] for r, t in zip(rows, first)
        ),
        coverage=float(np.mean([r["reference_coverage"] for r in rows])),
        falls=sum(r["falls"] for r in rows),
        drops=sum(r["drops"] for r in rows),
        tracking={k: float(np.mean([r["tracking"][k] for r in rows])) for k in rows[0]["tracking"]},
    )
    counts["targets"] = [
        {
            "task": i,
            "visited": sum(any(t["task"] == i for t in r["per_target"]) for r in rows),
            **{
                k: sum(t[k] for r in rows for t in r["per_target"] if t["task"] == i)
                for k in ("assisted_capture", "lift", "held", "release", "placed")
            },
        }
        for i in range(4)
    ]
    return counts


def load_student(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)["student"]

    def buffer(k):
        return weights["decoder." + k]

    spec = SimpleNamespace(
        kp=torch.zeros(22),
        motor_center=buffer("action_center")[:22],
        motor_scale=buffer("motor_scale")[:22],
        motor_low=buffer("action_lower")[:22],
        motor_high=buffer("action_upper")[:22],
    )
    decoder = ActionDecoder(
        spec,
        buffer("obs_center")[:51],
        buffer("obs_scale")[:51],
        policy_bounds=(buffer("action_center"), buffer("action_lower"), buffer("action_upper")),
    )
    net = LatentStudent(SimpleNamespace(decoder=decoder))
    net.load_state_dict(weights)
    return net.eval()


def fixed_probe(run):
    data = torch.load(run / "physical/fixed.pt", map_location="cpu", weights_only=True)
    outputs = {}
    paths = {
        "start": NEW_RUN / "train/best.pt",
        "A": run / "ablation_A/final.pt",
        "B": run / "ablation_B/final.pt",
    }
    with torch.no_grad():
        for label, path in paths.items():
            net = load_student(path)
            outputs[label] = {}
            for i, phase in enumerate(PHASES):
                mask = data["phase"] == i
                b = {k: data[k][mask] for k in ("history", "task", "command")}
                b["teacher_latent"] = data["new_z"][mask]
                b["teacher_motion"] = data["new_motion"][mask]
                _, terms = imitation_loss(net, b)
                _, motion, _ = net(b["history"], b["task"], b["command"])
                outputs[label][phase] = {
                    "count": int(mask.sum()),
                    **{k: float(v) for k, v in terms.items()},
                    "si_rmse": {
                        g: float(
                            (motion[:, list(ch)] - b["teacher_motion"][:, list(ch)])
                            .square()
                            .mean()
                            .sqrt()
                        )
                        for g, ch in ACTION_GROUPS.items()
                    },
                }
        # Search close normalized deployable histories from distinct scenarios.
        decoder = net.decoder
        features = torch.cat(
            (
                normalize_inputs(data["history"], decoder.obs_center, decoder.obs_scale).flatten(1),
                normalize_inputs(data["task"], 0.0, decoder.task_scale),
                normalize_inputs(data["command"], 0.0, decoder.command_scale),
            ),
            1,
        )
        examples = []
        for phase in (1, 4, 5, 6):
            indices = (data["phase"] == phase).nonzero(as_tuple=True)[0]
            query = indices[:512]
            distance = torch.cdist(features[query], features[indices]) / features.shape[1] ** 0.5
            distance[data["episode"][query, None] == data["episode"][indices][None, :]] = float(
                "inf"
            )
            nearest = distance.argmin(1)
            j = indices[nearest]
            d = distance.min(1).values
            valid = d.isfinite()
            a, b = query[valid], j[valid]
            d = d[valid]
            if not len(a):
                continue
            delta = data["new_motion"][a] - data["new_motion"][b]
            ranking = torch.argsort(d)[: min(30, len(d))]
            selected = ranking[delta[ranking, 16:22].square().mean(-1).argmax()]
            k = selected.item()
            i1, i2 = int(a[k]), int(b[k])
            examples.append(
                {
                    "phase": PHASES[phase],
                    "distance_rms": float(d[k]),
                    "nearest_distance_p50": float(d.median()),
                    "latent_rmse": float(
                        (data["new_z"][i1] - data["new_z"][i2]).square().mean().sqrt()
                    ),
                    "motion_rmse": {
                        g: float(delta[k, list(ch)].square().mean().sqrt())
                        for g, ch in ACTION_GROUPS.items()
                    },
                    "pair": [
                        {
                            key: data[key][i].tolist()
                            for key in (
                                "episode",
                                "frame",
                                "target",
                                "phase",
                                "origin",
                                "task",
                                "command",
                                "state",
                                "new_motion",
                            )
                        }
                        for i in (i1, i2)
                    ],
                }
            )
        outputs["near_neighbors"] = examples
    return outputs


def history_logs(run, end):
    windows = {}
    for line in (run / "train/training.jsonl").open():
        r = json.loads(line)
        if r["iteration"] > end:
            break
        minute = int(r["elapsed_s"] // 600) * 10
        v = windows.setdefault(
            minute,
            {
                "phases": np.zeros(8, dtype=np.int64),
                "failures": np.zeros(8, dtype=np.int64),
                "loss": [],
                "birth": [],
                "sources": np.zeros(3, dtype=np.int64),
                "sampled": np.zeros(9, dtype=np.int64),
            },
        )
        for c in r["collection"]:
            v["phases"] += c["phase_visits"]
            v["failures"] += c["phase_failures"]
            for length, source in zip(c["episode_lengths"], c["episode_sources"], strict=True):
                v["sources"][source] += 1
                if source == 0:
                    v["birth"].append(length / 50)
        for l in r["losses"]:
            v["loss"].append([l[x] for x in ("action", "latent", "jaw", "grad")])
            if "phase_0_count" in l:
                v["sampled"] += np.array(
                    [l[f"phase_{i}_count"] for i in range(-1, 8)], dtype=np.int64
                )
    return [
        {
            "minute": minute,
            "collected_phases": v["phases"].tolist(),
            "failures": v["failures"].tolist(),
            "mean_losses": np.mean(v["loss"], axis=0).tolist(),
            "max_grad": float(np.max(np.array(v["loss"])[:, 3])),
            "clipped": int((np.array(v["loss"])[:, 3] > 1).sum()),
            "birth_mean_seconds": float(np.mean(v["birth"])) if v["birth"] else None,
            "terminal_sources": v["sources"].tolist(),
            "sampled": v["sampled"].tolist(),
        }
        for minute, v in sorted(windows.items())
    ]


def summarize(run, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    report["test"] = {
        name: funnel(read(path / "eval_best_test/results.json")["scenes"])
        for name, path in (("old", OLD_RUN), ("new", NEW_RUN))
    }
    report["historical"] = []
    for folder in sorted(run.glob("history_*/results.json")):
        block = int(folder.parent.name.split("_")[-1])
        hist = read(OLD_RUN / f"train/development_{block:08d}/results.json")
        report["historical"].append(
            {
                "iteration": block,
                "minutes": hist["elapsed_s"] / 60,
                **funnel(read(folder)["scenes"]),
            }
        )
    report["latest"] = [
        {"iteration": j["iteration"], "minutes": j["elapsed_s"] / 60, **funnel(j["scenes"])}
        for f in sorted(NEW_RUN.glob("train/development_*/results.json"))
        for j in [read(f)]
    ]
    report["logs"] = {"old": history_logs(OLD_RUN, 5351), "new": history_logs(NEW_RUN, 12088)}
    report["ablation"] = {}
    for tag in ("A", "B"):
        folder = run / f"ablation_{tag}"
        report["ablation"][tag] = {
            name: funnel(read(folder / f"development_{block:08d}/results.json")["scenes"])
            for name, block in (("start", 12088), ("final", 12219))
        }
        report["ablation"][tag]["updates"] = sum(
            len(r["losses"]) for r in map(json.loads, (folder / "training.jsonl").open())
        )
    report["fixed_probe"] = fixed_probe(run)
    write(output / "summary.json", report)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for label, rows in (("Old", report["historical"]), ("New", report["latest"])):
        x = [r["minutes"] for r in rows]
        for ax, y, ylabel in zip(
            axes.flat,
            (
                [r["lift"] / 16 for r in rows],
                [r["lift_and_placed"] / max(1, r["lift"]) for r in rows],
                [r["success"] / 16 for r in rows],
                [r["coverage"] for r in rows],
            ),
            (
                "First lift rate",
                "First placement | lifted",
                "Complete success",
                "Reference coverage",
            ),
        ):
            ax.plot(x, y, "o-", label=label)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Training minutes")
            ax.grid(alpha=0.2)
            ax.legend()
    fig.savefig(output / "learning_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    summarize(args.run, args.output)
