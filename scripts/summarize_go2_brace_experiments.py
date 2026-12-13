"""Summarize saved reward comparisons, PPO metrics, or first-episode evaluations."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def reward_rows(inputs):
    trace_rows = []
    for path in inputs:
        with path.open() as handle:
            trace_rows.extend(
                {key: float(val) for key, val in row.items()} for row in csv.DictReader(handle)
            )
    baseline = {(r["slope"], r["start"], r["world"]): r for r in trace_rows if not r["seed"]}
    groups = {}
    for row in trace_rows:
        if not row["seed"]:
            continue
        base = baseline[row["slope"], row["start"], row["world"]]
        if not row["steps"] == base["steps"] == 50 or row["wall/invalid"] or base["wall/invalid"]:
            label = "ended_or_invalid"
        elif row["gain"] - base["gain"] > 0.01:
            label = "closer"
        elif base["gain"] - row["gain"] > 0.01:
            label = "farther"
        else:
            label = "other"
        groups.setdefault((int(row["slope"]), label), []).append((base, row))
    rows = []
    for (slope, label), pairs in sorted(groups.items()):
        summary = {"slope": slope, "group": label, "pairs": len(pairs)}
        for arm in "ABCDE":
            summary[f"{arm}_wins"] = sum(
                row[f"arm_{arm}"] > base[f"arm_{arm}"] for base, row in pairs
            )
            summary[f"{arm}_mean_return_delta_from_A"] = mean(
                row[f"arm_{arm}"] - row["arm_A"] for _, row in pairs
            )
            summary[f"{arm}_mean_gae_delta_from_A"] = mean(
                row[f"gae_delta_{arm}"] for _, row in pairs
            )
        rows.append(summary)
    return rows


def eval_rows(inputs):
    results = []
    for path in inputs:
        for group in json.loads(path.read_text()):
            worlds = group["per_world"]
            loads = [
                min((step for step in row["first_region_load_substep"] if step >= 0), default=-1)
                for row in worlds
            ]
            single = [
                a >= 0
                and (
                    row["first_bilateral_load_substep"] < 0
                    or a < row["first_bilateral_load_substep"]
                )
                for a, row in zip(loads, worlds, strict=True)
            ]
            lifts = [
                [
                    r["first_lift_m_over_initial_at_2cm_crossing"][i]
                    for r in worlds
                    if r["first_lift_m_over_initial_at_2cm_crossing"][i] >= 0
                ]
                for i in range(2)
            ]
            results.append(
                {
                    "run": path.stem,
                    "update": group["update"],
                    "slope": group["slope"],
                    "start": group["start"],
                    "sampled": group["sample_actions"],
                    "n": len(worlds),
                    "approach_success": round(
                        group["metrics"]["approach_success_rate"] * len(worlds)
                    ),
                    "brace_at_least_1s_clean": round(
                        group["metrics"]["brace_success_rate"] * len(worlds)
                    ),
                    "max_hold_s": max(r["outcomes"]["hold_duration"] for r in worlds),
                    "FL_lift_count": sum(
                        r["first_lift_m_over_initial_at_2cm_crossing"][0] >= 0 for r in worlds
                    ),
                    "FR_lift_count": sum(
                        r["first_lift_m_over_initial_at_2cm_crossing"][1] >= 0 for r in worlds
                    ),
                    **{
                        f"{leg}_mean_first_lift_m": mean(lifts[i]) if lifts[i] else ""
                        for i, leg in enumerate(("FL", "FR"))
                    },
                    "FL_mean_max_u_gain_m": mean(r["max_u_gain_m"][0] for r in worlds),
                    "FR_mean_max_u_gain_m": mean(r["max_u_gain_m"][1] for r in worlds),
                    "first_region_touch": sum(
                        any(t >= 0 for t in r["first_region_touch_substep"]) for r in worlds
                    ),
                    "first_region_load": sum(t >= 0 for t in loads),
                    "single_before_bilateral": sum(single),
                    "single_to_bilateral": sum(
                        s and r["first_bilateral_load_substep"] >= 0
                        for s, r in zip(single, worlds, strict=True)
                    ),
                    "bilateral": sum(r["first_bilateral_load_substep"] >= 0 for r in worlds),
                    "stable_end": round(group["metrics"]["finish_stable"] * len(worlds)),
                    "head_collision": sum(r["head_collision"] for r in worlds),
                    "calf_collision": sum(r["calf_collision"] for r in worlds),
                }
            )
    return results


def training_rows(inputs):
    rows = []
    required = (
        "head/actor_backbone_parameter_change",
        "head/loco_actor_parameter_change",
        "head/loco_log_std_parameter_change",
        "head/loco_samples",
        "performance/contact_overflow",
    )
    keep = (
        "elapsed_seconds",
        "ppo/mani_kl",
        "ppo/mani_clip_fraction",
        "ppo/attempted_minibatch_kl",
        "ppo/rollback",
        "head/mani_advantage_mean",
        "head/mani_advantage_std",
        "head/mani_action_std_rad",
        "head/mani_samples",
        "rsi/tier",
        "mani/standing/episodes",
        "mani/standing/first_front_contact",
        "mani/standing/dual_region_support_rate",
        "mani/standing/finish_stable",
        "mani/standing/collision",
    )
    for path in inputs:
        values = [json.loads(line) for line in path.read_text().splitlines()]
        for row in values:
            assert all(row[k] == 0 for k in required), row["update"]
            rows.append(
                {
                    "arm": path.parent.name,
                    "update": row["update"],
                    **{k: row[k] for k in keep},
                    **{
                        k: v
                        for k, v in row.items()
                        if k.startswith("reward_signed/")
                        and not k.startswith("reward_signed/loco/")
                    },
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("reward", "eval", "training"))
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    reader = {"reward": reward_rows, "eval": eval_rows, "training": training_rows}
    data = reader[args.kind](args.inputs)
    with args.output.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
