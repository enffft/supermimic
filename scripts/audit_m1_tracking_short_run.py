#!/usr/bin/env python3
"""Summarize a bounded M1 training run, preserving per-cycle evidence."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from supermimic.sugarv2.command_latent import INPUT_CLIP, physical_observation
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate
from supermimic.sugarv2.learned_dynamics import OBSERVATION_NAMES
from supermimic.sugarv2.tracking_model_train import evaluation_actor


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def csv_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timeline(rows):
    result = []
    term_names = list(next(r for r in rows if r["physical_validity"][0]["reward_terms"])["physical_validity"][0]["reward_terms"])
    for r in rows:
        p = r["physical_validity"]
        actor = r["actor"][0] if r["actor"] else {}
        critic = r["critic"][0] if r["critic"] else {}
        wm = r["world_model"]
        row = {
            "cycle": r["iteration"], "real": r["counts"]["real"], "real_valid": r["counts"]["real_valid"],
            "actor_candidate_count": r["actor_candidate_count"], "reward": r["reward"],
            "gradient_actor": actor.get("gradient_norm"), "gradient_wm": max((m["gradient_norm"] for m in wm), default=None),
            "gradient_critic": critic.get("gradient_norm"), "process_return": actor.get("process_return"),
            "bootstrap": actor.get("terminal_bootstrap"), "survival": actor.get("mean_survival"),
            "wm_valid": r["counts"]["wm_valid"], "wm_updates": r["counts"]["wm_updates"],
            "actor_updates": r["counts"]["actor_updates"], "critic_updates": r["counts"]["critic_updates"],
            "norm_state_count": r["normalization"]["state"]["count"],
            "norm_delta_count": r["normalization"]["delta"]["count"],
            "cycle_s": r["cycle_s"], "elapsed_s": r["elapsed_s"],
            "cuda_mib": r["peak_cuda_mib"], "rss_mib": r["rss_mib"],
            "gpu_utilization_pct": r["gpu_utilization"][0]["utilization_pct"] if r["gpu_utilization"] else None,
        }
        for key in ("valid", "invalid", "normal_termination", "timeout", "recovered", "native_warning",
                    "automatic_reset", "invalid_input", "invalid_actor", "invalid_action", "invalid_output", "invalid_reward"):
            row[key] = sum(x[key] for x in p)
        for group in ("base_linear", "base_angular", "leg", "wheel", "arm"):
            speeds = [x["speed_abs_max_p99_p999"][group] for x in p if x["speed_abs_max_p99_p999"][group] is not None]
            for index, suffix in enumerate(("max","p99","p999")):
                row[f"speed_{group}_{suffix}"] = max((v[index] for v in speeds), default=None)
        for group in ("base_position", "base_linear", "base_angular", "leg", "arm", "wheel", "jaw", "ball",
                      "leg_position", "arm_position", "ball_position"):
            row[f"wm_{group}_rmse"] = float(np.mean([m["si_rmse"][group] for m in wm])) if wm else None
        for term in term_names:
            terms = [x["reward_terms"][term] for x in p if x["reward_terms"]]
            row[f"reward_{term}_min"] = min((v[1] for v in terms), default=None)
            row[f"reward_{term}_mean"] = float(np.mean([v[0] for v in terms])) if terms else None
        assert row["norm_state_count"] == row["real_valid"] == row["norm_delta_count"]
        result.append(row)
    return result


def summarize(run, output):
    train = run / "train"
    rows = [json.loads(s) for s in (train / "training.jsonl").open()]
    series = timeline(rows)
    csv_table(output / "training_timeline.csv", series)
    steady = [r for r in rows if r["actor"] and r["counts"]["actor_updates"] > 5 and r["dev_score"] is None]
    cycle = median([r["cycle_s"] for r in steady]) if steady else None
    summary = {
        "run": str(run), "training_commit": (run / "commit").read_text().strip(),
        "start_local": (run / "start_time").read_text().strip(),
        "end_local": (run / "end_time").read_text().strip() if (run / "end_time").exists() else None,
        "exit_code": int((run / "exit_code").read_text()) if (run / "exit_code").exists() else None,
        "last_logged_counts": rows[-1]["counts"], "elapsed_training_s": rows[-1]["elapsed_s"],
        "final_normalization": rows[-1]["normalization"],
        "checkpoint_cycles": [], "statistics_count_matches_valid_every_cycle": True,
        "invalid_reasons": {key: sum(r[key] for r in series) for key in (
            "invalid", "normal_termination", "timeout", "recovered", "native_warning", "automatic_reset",
            "invalid_input", "invalid_actor", "invalid_action", "invalid_output", "invalid_reward"
        )},
        "max_grad_norm": {key: max((r[key] for r in series if r[key] is not None), default=None)
                          for key in ("gradient_actor", "gradient_critic", "gradient_wm")},
        "minimum_real_reward": min(r["reward"] for r in series),
        "minimum_imagined_process_return": min((r["process_return"] for r in series if r["process_return"] is not None), default=None),
        "minimum_physical_term": {
            key: min(row[key] for row in series if row[key] is not None)
            for key in series[0] if key.startswith("reward_") and key.endswith("_min")
        },
        "throughput": {"cycle_s_median": cycle, "real_steps_per_s": 2048/cycle if cycle else None,
                       "imagined_per_s": 131072/cycle if cycle else None,
                       "cycle_p95": float(np.quantile([r["cycle_s"] for r in steady], .95)) if steady else None,
                       "cuda_peak_mib": max(r["peak_cuda_mib"] for r in rows),
                       "rss_peak_mib": max(r["peak_rss_mib"] for r in rows)},
        "nonfinite_artifacts": sorted(x.name for x in train.glob("nonfinite*.pt")),
        "first_invalid_physics_exists": (train / "first_invalid_physics.pt").exists(),
    }
    if steady:
        utilization = [r["gpu_utilization"][0]["utilization_pct"] for r in steady if r["gpu_utilization"]]
        summary["throughput"]["gpu_utilization_median_pct"] = median(utilization) if utilization else None
        for name in ("collect_s","physics_s"):
            summary["throughput"][name] = median(r[name] for r in steady)
        for group, keys in (
            ("actor", ("forward_s","backward_s","replay_s","transfer_s")),
            ("world_model", ("update_s","replay_s","transfer_s")), ("critic", ("update_s",)),
        ):
            summary["throughput"][group] = {
                key: median(m[key] for r in steady for m in r[group]) for key in keys
            }
    obs_names = list(OBSERVATION_NAMES) + [f"previous_motor_{i}" for i in range(23)] + ["base_height","tcp_body_x","tcp_body_y","tcp_body_z"]
    observation = []
    dev_rows = []
    for block in sorted((train / "checkpoints").glob("block_*")):
        saved = torch.load(block / "state.pt", map_location="cpu", weights_only=True, mmap=True)
        counts = saved["counts"]
        cycle = saved["blocks"]
        summary["checkpoint_cycles"].append({"block": cycle, "counts": counts, "directory": str(block)})
        path = train / f"development_{counts['real']:012d}" / "results.json"
        if path.is_file():
            for scene in json.loads(path.read_text())["scenes"]:
                dev_rows.append({
                    "cycle":cycle, "real_steps":counts["real"], "episode_id":scene["episode_id"],
                    "ball_count":scene["ball_count"], "frames":scene["frames"], "end_reason":scene["end_reason"],
                    "falls":scene["falls"], "capture":int(scene["first_assisted_capture"]), "lift":int(scene["first_lift"]),
                    "captures":scene["assisted_captures"], "drops":scene["drops"],
                    "placements":scene["placements"], "success":int(scene["success"]),
                    **scene["tracking"],
                    **{f"knee_{name}_rmse_rad":v for name,v in zip(("FAR","FBL","RAR","RBL"),scene["knee_rmse_rad"],strict=True)},
                    **{f"knee_{name}_target_wrong":v for name,v in zip(("FAR","FBL","RAR","RBL"),scene["knee_opposite_target_fraction"],strict=True)},
                    **{f"knee_{name}_actual_wrong":v for name,v in zip(("FAR","FBL","RAR","RBL"),scene["knee_opposite_actual_fraction"],strict=True)},
                    "tcp_min_first_ball_m":scene["min_tcp_to_first_ball_m"],
                })
        data = saved["replay"]["data"]
        if not data:
            continue
        # Deterministic sparse sample of each retained ring, with invalid rows excluded.
        valid = data["physics_valid"][::4,::16].flatten()
        if not valid.any():
            continue
        state = data["state"][::4,::16].reshape(-1, data["state"].shape[-1])[valid]
        motor = data["previous"][::4,::16].reshape(-1,23)[valid]
        model = saved["models"]["world_model"]
        motor = ((motor-model["motor_center"])/model["motor_scale"]).clamp(-1,1)
        observation_values = physical_observation(state,motor,0.)
        actor = saved["models"]["actor"]
        center, scale = actor["decoder.obs_center"], actor["decoder.obs_scale"]
        clipped = ((observation_values-center).abs()/scale>INPUT_CLIP).float().mean(0)
        for i, name in enumerate(obs_names):
            observation.append({"cycle":cycle,"name":name,"samples":len(state),"mean":float(observation_values[:,i].mean()),
                                "std":float(observation_values[:,i].std()),"clip_threshold":INPUT_CLIP,"clip_fraction":float(clipped[i])})
    csv_table(output / "development.csv", dev_rows)
    if observation:
        csv_table(output / "observation_distribution.csv", observation)
    exact_clipping = []
    boundaries = [0, 300, 500, 1000, 1500, 2000]
    summary["stage_metrics"] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        stage = [r for r in rows if start < r["iteration"] <= end]
        batches = [
            b for r in stage
            for b in r["physical_validity"] if b["valid"]
        ]
        if not batches:
            continue
        timed = [r for r in stage if r["dev_score"] is None]
        summary["stage_metrics"].append({
            "start_exclusive": start, "end_inclusive": stage[-1]["iteration"],
            "median_cycle_s": median(r["cycle_s"] for r in timed) if timed else None,
            "valid_fraction": sum(b["valid"] for b in batches) /
                              sum(b["collected"] for r in stage for b in r["physical_validity"]),
        })
        # Old log entries counted exceedances of 10, while the Actor clips
        # at INPUT_CLIP. Keep different measurement thresholds separate.
        for threshold in sorted({b.get("observation_clip_threshold", 10.) for b in batches}):
            matching = [b for b in batches if b.get("observation_clip_threshold", 10.) == threshold]
            count = sum(b["valid"] for b in matching)
            fractions = sum(np.asarray(b["observation_clip_fraction"]) * b["valid"] for b in matching) / count
            exact_clipping.extend({"cycle_start_exclusive": start, "cycle_end_inclusive": min(end, rows[-1]["iteration"]),
                                   "channel": name, "valid_observations": count, "clip_threshold": threshold,
                                   "clip_fraction": float(value)}
                                  for name, value in zip(obs_names, fractions, strict=True))
    if exact_clipping:
        csv_table(output / "observation_clipping_by_stage.csv", exact_clipping)
    if summary["first_invalid_physics_exists"]:
        fault = torch.load(train/"first_invalid_physics.pt", map_location="cpu", weights_only=True)
        summary["first_invalid_physics"] = {
            "clock":fault["clock"], "rows":fault["rows"].tolist(),
            "auto_reset":fault["auto_reset"].tolist() if "auto_reset" in fault else None,
            "warning_before":fault["warning_before"].tolist() if "warning_before" in fault else None,
            "warning_after":fault["warning_after"].tolist() if "warning_after" in fault else None,
            "terms":{k:v.tolist() for k,v in fault.get("terms",{}).items() if torch.isfinite(v).all()},
        }
    write_json(output / "short_training_summary.json", summary)
    plot(series, dev_rows, output / "short_training.png")
    return summary


def plot(rows, dev, path):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(4,1,figsize=(10,9),sharex=True,layout="constrained")
    x = [r["cycle"] for r in rows]
    for key, color, label in (("reward","#287c63","Physical reward"),("process_return","#bc403d","H32 process"),("bootstrap","#255c9f","Bootstrap")):
        axes[0].plot(x,np.asarray([r[key] for r in rows],dtype=float),lw=1,label=label,color=color)
    axes[0].set_yscale("symlog",linthresh=2)
    axes[0].legend(frameon=False,ncol=3)
    axes[0].set_ylabel("Reward / return")
    for key,label in (("gradient_actor","Actor"),("gradient_wm","WM"),("gradient_critic","Critic")):
        axes[1].plot(x,np.asarray([r[key] for r in rows],dtype=float),lw=1,label=label)
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False,ncol=3)
    axes[1].set_ylabel("Preclip L2 norm")
    axes[2].plot(x,[r["invalid"] for r in rows],label="Invalid physical rows",color="#b2182b")
    axes[2].set_ylabel("Invalid / cycle")
    axes[2].legend(frameon=False)
    cycles = sorted({r["cycle"] for r in dev})
    for key,label in (("leg_rad","Leg (rad)"),("arm_rad","Arm (rad)"),("tcp_m","TCP (m)")):
        axes[3].plot(cycles,[np.mean([r[key] for r in dev if r["cycle"]==c]) for c in cycles],
                     marker="o",label=label)
    axes[3].legend(frameon=False,ncol=3)
    axes[3].set_ylabel("Development RMSE")
    axes[3].set_xlabel("Learning cycle")
    for ax in axes:
        ax.grid(axis="y",alpha=.25)
        for c in cycles:
            ax.axvline(c,color="#aaaaaa",linestyle=":",lw=.7)
    fig.savefig(path,dpi=160)


def scene16(run, output):
    train = run / "train"
    init = torch.load(train/"checkpoints/block_00000000/state.pt",map_location="cpu",weights_only=True,mmap=True)
    cfg = init["configuration"]
    controller, clean = Path(cfg["controller"]), Path(cfg["clean"])
    original = assets(controller)
    case = next(row for row in balanced_layouts(clean,"test",None,cfg["seed"]) if row["episode_id"]==16)
    rows = []
    for block in sorted((train/"checkpoints").glob("block_*")):
        args = SimpleNamespace(controller=controller, checkpoint=block, device="cpu", cpus=[10,12])
        folder = run / f"scene16_{block.name}"
        folder.mkdir(exist_ok=True)
        actor = evaluation_actor(args, original, case, folder)
        scene = physical_evaluate(original, actor, None,[case],args.cpus,folder,11100,
                                  reference_gripper=True,traces=True)[0]
        rows.append({"cycle":int(block.name.split("_")[-1]), "scene":scene})
    write_json(output/"scene16_regression.json",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--scene16",action="store_true",help="Run held-out scene 16 after optimization is complete")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    summary = summarize(args.run,args.output)
    if args.scene16:
        if not (args.run/"exit_code").exists():
            raise ValueError("Held-out scene 16 audit requires a completed or stopped optimizer run")
        scene16(args.run,args.output)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
