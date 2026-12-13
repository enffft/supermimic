"""Collect the lightweight evidence for the Go2W reference reproduction reports."""

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

FLAT_MODELS = {
    "v7": "public_40000_common_flat/results.json",
    "tgi_v1": "Dec11_named_actuators_4h_common_flat.json",
    "tgi_v2": "Dec11_1500_90m_resume_common_flat.json",
}
TGI_DIAGNOSTICS = {
    "tgi_v1": "Dec11_named_actuators_4h_action_response",
    "tgi_v2_60": "Dec11_1500_1h_action_response",
    "tgi_v2": "tgi_v2_action_response",
}


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def scores(trials, key):
    groups = defaultdict(list)
    for row in trials:
        groups[row[key]].append(row)
    return {name: {"passed": sum(x["pass"] for x in group), "trials": len(group),
                   "falls": sum(x["fall"] for x in group)} for name, group in groups.items()}


def bench_summary(bench):
    runs = {}
    for path in sorted(bench.glob("e*/profile.json")):
        d = read(path)
        metrics = [json.loads(line) for line in (path.parent / "metrics.jsonl").read_text().splitlines()]
        if d["complete"]:
            a, b = metrics[-3], metrics[-1]
            throughput = (b["total_transitions"] - a["total_transitions"]) / (b["elapsed_s"] - a["elapsed_s"])
        else:
            throughput = None
        runs[path.parent.name] = {
            "complete": d["complete"], "local_iterations": d["iteration"],
            "config": d["train_config"], "physical_transitions_s_post_compile": throughput,
            "first_improve_s_including_compilation": d["first_policy_s"],
            "torch_peak_allocated_mib": d["torch_peak_allocated_mib"],
            "torch_peak_reserved_mib": d["torch_peak_reserved_mib"],
            "last_device_sample": d["last_device_sample"], "medians": d["medians"],
            "last_successful_log": {key: metrics[-1][key] for key in
                                    ("step", "policy_updates", "skipped_updates", "invalid_env_resets")},
        }
    return runs


def continuation_summary(training):
    runs = {}
    for path in sorted(training.glob("*/profile.json")):
        d = read(path)
        rows = [json.loads(line) for line in (path.parent / "metrics.jsonl").read_text().splitlines()]
        keys = ("step", "env_steps", "policy_updates", "skipped_updates", "invalid_env_resets",
                "wm_loss", "actor_loss", "critic_loss", "reward", "velocity_mae", "falls",
                "interval_steps", "archive_windows", "command_stage", "elapsed_s")
        samples = [abs(n) for n in d.get("flat_pure_lateral_samples_m_s", [])]
        latest = sorted(path.parent.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        runs[path.parent.name] = {
            "complete": d["complete"], "last_checkpoint": str(latest[-1]) if latest else None,
            "config": d["train_config"], "pure_flat_lateral_cap_m_s": d.get("pure_flat_lateral_cap_m_s"),
            "elapsed_s_at_exit": d["elapsed_s_since_first_physics_step"],
            "torch_peak_reserved_mib": d["torch_peak_reserved_mib"],
            "last_device_sample": d["last_device_sample"],
            "pure_flat_lateral_sampled": {"count": len(samples), "mean_abs": mean(samples) if samples else None,
                                          "max_abs": max(samples) if samples else None},
            "metrics": [{key: r.get(key) for key in keys} for r in rows],
        }
    return runs


def diagnostic_summary(data):
    results = {}
    skills = {"left", "right", "yaw_left", "yaw_right"}
    for label in ("v7", *TGI_DIAGNOSTICS):
        with (data / f"{label}_paired.csv").open() as file:
            cases = list(csv.DictReader(file))
        out = {}
        for h in (1, 8, 16, 32):
            selected = [r for r in cases if r["mode"] == "actor" and int(r["horizon"]) == h
                        and r["valid"] == "True" and r["skill"] in skills
                        and r.get("perturbation_steps", "1") == "1"]
            cosines = [float(r["cosine"]) for r in selected if r["cosine"]]
            ratios = []
            for r in selected:
                reward = r.get("wm_reward_ad") or r.get("autograd_reward")
                bootstrap = r.get("target_critic_ad") or r.get("autograd_bootstrap")
                if reward and bootstrap and abs(float(reward)) > 1e-6:
                    ratios.append(abs(float(bootstrap) / float(reward)))
            out[str(h)] = {"valid": len(selected), "nonzero_cosine": len(cosines),
                           "median_cosine": median(cosines) if cosines else None,
                           "median_abs_bootstrap_to_reward": median(ratios) if ratios else None}
        results[label] = out
    return results


def plots(data, output, diagnostic):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    marks = {"v7": "Reference V7", "tgi_v1": "TGI V1 4h", "tgi_v2_60": "TGI V2 60m", "tgi_v2": "TGI V2 90m"}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for key, results in diagnostic.items():
        horizons = list(results)
        ax[0].plot(horizons, [r["median_cosine"] for r in results.values()], "-o", label=marks[key])
        ax[1].plot(horizons, [r["median_abs_bootstrap_to_reward"] for r in results.values()], "-o")
    ax[0].axhline(0, color=".6", linestyle=":")
    ax[0].set_ylabel("Median endpoint response cosine")
    ax[1].axhline(1, color=".6", linestyle=":")
    ax[1].set_ylabel("Median |bootstrap gradient| / |reward gradient|")
    ax[1].set_yscale("log")
    for item in ax:
        item.set_xlabel("Horizon (control steps)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "paired_diagnostics.png", dpi=150)
    plt.close(fig)

    names = ("forward_+0.30", "backward_-0.30", "lateral_+0.20", "lateral_-0.20", "yaw_+0.40", "yaw_-0.40")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.5), squeeze=False)
    for k, name in enumerate(names):
        ax = axes.flat[k]
        axis_index = 0 if k < 2 else 1 if k < 4 else 2
        ax.set_title(name.replace("_", " "))
        for model, label in (("v7", "Reference V7"), ("tgi_v1", "TGI V1"), ("tgi_v2", "TGI V2 90m")):
            rows = [r["phases"][0] for r in read(data / f"{model}_common_flat.json")["trials"] if r["case"] == name]
            offsets = {"v7": 0, "tgi_v1": 1, "tgi_v2": 2}
            observed = [r["steady_mean_velocity"][axis_index] for r in rows]
            post_rmse = [r["steady_rmse"][axis_index] for r in rows]
            ax.scatter([offsets[model]] * len(observed), observed, label=label)
            ax.errorbar([offsets[model]], [mean(observed)], yerr=[mean(post_rmse)], alpha=.5)
        ax.axhline(float(name.rsplit("_", 1)[1]), linestyle="--", color=".4", label="Command")
        ax.set_xticks((0, 1, 2), ("V7", "TGI V1", "TGI V2"))
        ax.set_ylabel("m/s" if k < 4 else "rad/s")
    fig.tight_layout()
    fig.savefig(output / "common_flat_tracking.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.output / "data"
    images = args.output / "figures"
    data.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    eval_root = args.artifacts / "eval"

    files = {
        **{f"{label}_common_flat.json": rel for label, rel in FLAT_MODELS.items()},
        **{f"{label}_paired.csv": f"{rel}/action_response_cases.csv" for label, rel in TGI_DIAGNOSTICS.items()},
        "v7_paired.csv": "public_40000_action_response/paired.csv",
        "v7_paired_summary.json": "public_40000_action_response/summary.json",
        "v7_exact_reward_fd.json": "public_40000_warp_reward_fd.json",
        "v7_public_20000_native.json": "public_20000_native/results.json",
        "v7_public_40000_native.json": "public_40000_native/results.json",
        "v7_public_40000_author_cases.json": "public_40000_author_confirm/results.json",
        "v7_common_steps.json": "v7_common_steps.json",
        "tgi_v2_common_steps.json": "tgi_v2_common_steps.json",
        "tgi_v2_collision_holdout.json": "tgi_v2_collision/collision_validation.json",
        "tgi_v2_wheel_gain_probe.json": "tgi_v2_control_probe.json",
        "contracts.json": "contracts.json",
        "scratch_300.json": "scratch_model_300/results.json",
        "scratch_600.json": "scratch_model_600/results.json",
        "ab_control_native.json": "ab_control_native/results.json",
        "ab_lateral_cap_native.json": "ab_lateral_cap_native/results.json",
    }
    for dst, src in files.items():
        if dst.endswith(".csv"):
            (data / dst).write_text((eval_root / src).read_text())
        else:
            shutil.copyfile(eval_root / src, data / dst)
    author_trials = {}
    for arm in ("control", "lateral_cap"):
        run = eval_root / f"ab_{arm}_mjlab_side"
        completed = run / "results.json"
        if completed.is_file():
            author_trials[arm] = read(completed)
        else:
            rows = re.findall(r"^(\S+) seed=(\d+) pass=(True|False) seconds=([\d.]+)$",
                              run.with_suffix(".log").read_text(), re.MULTILINE)
            author_trials[arm] = {
                "complete": False,
                "completed": [{"case": case, "seed": int(seed), "pass": passed == "True",
                               "duration_s": float(seconds)} for case, seed, passed, seconds in rows],
            }
    save(data / "ab_mjlab_side.json", author_trials)
    shutil.copyfile(args.artifacts / "training/v7_40000_env2048.json", data / "v7_40000_env2048.json")
    shutil.copyfile(eval_root / "public_40000_native/tracking.png", images / "v7_tracking_trajectories.png")
    shutil.copyfile(eval_root / "public_40000_author_confirm/tracking.png", images / "v7_author_tracking.png")
    save(data / "scale_benchmarks.json", bench_summary(args.artifacts / "bench"))
    save(data / "local_training.json", continuation_summary(args.artifacts / "training"))
    diagnostic = diagnostic_summary(data)
    save(data / "paired_summary.json", diagnostic)
    save(data / "evaluations_by_skill.json",
         {path.stem: scores(read(path)["trials"], "kind" if "steps" in path.stem else "skill")
          for path in data.glob("*.json") if isinstance(read(path), dict) and "trials" in read(path)})
    plots(data, images, diagnostic)


if __name__ == "__main__":
    main()
