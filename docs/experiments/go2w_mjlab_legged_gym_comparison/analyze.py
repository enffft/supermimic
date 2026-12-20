"""Recompute the cross-backend summary and figures from saved physical evaluations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
AXES = ("vx", "vy", "wz")
METHODS = ("MJLab 145k", "PhysX 145k (direct)", "PhysX +4h")
COLORS = ("#16867c", "#d07b30", "#396caa")
INIT_SHA = "5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5"
FINAL_SHA = "e03f509f6be5943963c82dea0ff83bc6e10b8b96d76dbdf0958271698fba3094"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_flat(rows, rmse, mean, axis):
    errors = np.array([r[rmse][axis] for r in rows])
    biases = np.array([r[mean][axis] - r["command"][axis] for r in rows])
    mse = np.mean(errors**2)
    squared_bias = np.mean(biases**2)
    return {
        "count": len(rows),
        "mean_case_rmse": float(errors.mean()),
        "rms_case_bias": float(np.sqrt(squared_bias)),
        "rms_within_case_std": float(np.sqrt(max(0.0, mse - squared_bias))),
        "bias_share_of_pooled_mse": float(squared_bias / mse),
    }


def body_path(positions, initial, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, s], [-s, c]])
    return (positions - initial) @ rotation.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, required=True, help="Existing backend_comparison directory")
    parser.add_argument("--adapted", type=Path, required=True, help="Existing evaluation_58cases directory")
    parser.add_argument("--mujoco-traces", type=Path, required=True, help="Existing common rollout directory")
    args = parser.parse_args()

    base = read_json(args.direct / "comparison.json")
    final_dir = args.adapted / "model_6533"
    final = read_json(final_dir / "comparison.json")
    base_manifest = read_json(args.direct / "manifest.json")
    final_manifest = read_json(final_dir / "manifest.json")
    historical = HERE.parent / "go2w_external_policy_benchmark" / "data"
    for manifest in (base_manifest, final_manifest):
        assert digest(historical / "common_trials.csv") == manifest["source_csv_sha256"]
        assert digest(historical / "evaluation_manifest.json") == manifest["source_manifest_sha256"]
    assert base_manifest["checkpoint_sha256"] == INIT_SHA
    assert final_manifest["checkpoint_sha256"] == FINAL_SHA
    assert base_manifest["protocols"] == final_manifest["protocols"]
    before, after = base["cases"], final["cases"]
    assert len(before) == len(after) == 58
    for left, right in zip(before, after):
        for key in ("case", "suite", "command", "mujoco_rmse", "mujoco_passed"):
            assert left[key] == right[key]
    datasets = (
        (before, "mujoco_rmse", "mujoco_steady_mean", "mujoco_passed"),
        (before, "physx_rmse", "physx_mean_velocity", "physx_passed"),
        (after, "physx_rmse", "physx_mean_velocity", "physx_passed"),
    )

    out = HERE / "data"
    stats = {}
    flat_csv = []
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(9.8, 3.2), layout="constrained")
    for i, (method, (rows, rmse, mean, passed)) in enumerate(zip(METHODS, datasets)):
        stats[method] = {"flat": {}, "in_domain_flat": {}, "complex": {},
                         "completed_cases": sum(r[passed] for r in rows)}
        for j, axis in enumerate(AXES):
            subset = sorted(
                (r for r in rows if r["suite"] == "precision_flat" and r["command"][j]),
                key=lambda r: r["command"][j],
            )
            assert len(subset) == (6, 8, 8)[j] and all(r[passed] for r in subset)
            stats[method]["flat"][axis] = summarize_flat(subset, rmse, mean, j)
            in_domain = [r for r in subset if j == 2 or abs(r["command"][j]) >= .05]
            stats[method]["in_domain_flat"][axis] = summarize_flat(in_domain, rmse, mean, j)
            for r in subset:
                flat_csv.append(dict(method=method, case=r["case"], axis=axis,
                                     target=r["command"][j], actual_mean=r[mean][j],
                                     rmse=r[rmse][j], bias=r[mean][j]-r["command"][j]))
            command = [r["command"][j] for r in subset]
            actual = [r[mean][j] for r in subset]
            axs[j].plot(command, actual, "o-", color=COLORS[i], ms=3, label=method)
            # The cross-backend terrain aggregate only includes trials completed by all three.
            matched = [k for k, r in enumerate(before) if r["suite"] == "complex_terrain"
                       and r["target_axis"] == axis and r["mujoco_passed"]
                       and r["physx_passed"] and after[k]["physx_passed"]]
            stats[method]["complex"][axis] = {
                "count": len(matched),
                "mean_case_rmse": float(np.mean([rows[k][rmse][j] for k in matched])),
                "cases": [rows[k]["case"] for k in matched],
            }
        stats[method]["strict_stairs_passed"] = sum(
            r[passed] for r in rows if r["suite"] == "obstacle_final"
        )
    for j, axis in enumerate(AXES):
        a = axs[j]
        limits = (.30, .20, .40)[j]
        a.plot([-limits, limits], [-limits, limits], "--", color="#555555", lw=1, zorder=0)
        a.set(aspect="equal", xlabel=f"Command ({'rad/s' if j == 2 else 'm/s'})",
              ylabel=f"Actual ({'rad/s' if j == 2 else 'm/s'})", title=axis)
        a.grid(alpha=.18)
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figures" / f"flat_command_response.{ext}", dpi=300)
    plt.close(fig)
    write_csv(out / "flat_case_metrics.csv", flat_csv)

    case = "low_1_+1_0.05"
    mj = args.mujoco_traces / "low_speed.traces.npz"
    with np.load(mj) as source:
        trace = source[f"145000_{case}"]
        offset = base_manifest["protocols"][case]["reset_pose_offset"]
        # Positions in the historical trace are relative to the tile origin.
        paths = [body_path(trace[:, 1:3], np.asarray(offset[:2]), offset[5])]
        times = [trace[:, 0]]
        velocity = [trace[:, 4:7]]
        yaw = [np.unwrap(np.r_[offset[5], trace[:, 7]])[1:] - offset[5]]
    for directory in (args.direct, final_dir):
        with np.load(directory / "physx_traces.npz") as source:
            i = list(source["cases"]).index(case)
            count = int(source["length"][i])
            trace = source["trace"][:count, i]
            paths.append(body_path(trace[:, :2], source["initial_position"][i, :2],
                                   source["initial_yaw"][i]))
            times.append(np.arange(1, count+1)*.02)
            velocity.append(trace[:, 4:7])
            yaw.append(np.unwrap(np.r_[source["initial_yaw"][i], trace[:, 3]])[1:]
                       - source["initial_yaw"][i])
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.7), layout="constrained")
    axs[0].plot([0, 0], [0, 1.5], "--", color="#555555", label="Reference")
    axs[1].axhline(.05, color="#555555", linestyle="--", lw=1)
    axs[2].axhline(0., color="#555555", linestyle="--", lw=1)
    for i, method in enumerate(METHODS):
        path = np.vstack((np.zeros((1, 2)), paths[i]))
        axs[0].plot(*path.T, color=COLORS[i], label=method)
        axs[0].scatter(*path[-1], color=COLORS[i], s=10)
        axs[1].plot(times[i], velocity[i][:, 1], color=COLORS[i], lw=.8)
        axs[2].plot(times[i], yaw[i], color=COLORS[i], lw=.8)
        stats[method]["lateral_30s"] = {
            "initial_body_xy_m": paths[i][-1].tolist(),
            "yaw_drift_rad": float(yaw[i][-1]),
            "final_position_error_m": float(np.linalg.norm(paths[i][-1] - [0., 1.5])),
            "last5s_mean_vy": float(velocity[i][-250:, 1].mean()),
        }
    axs[0].set(aspect="equal", xlabel="Initial body x (m)", ylabel="Initial body y (m)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="outside upper center", ncol=4)
    axs[1].set(xlabel="Time (s)", ylabel="Lateral velocity (m/s)")
    axs[2].set(xlabel="Time (s)", ylabel="Yaw drift (rad)")
    for a in axs:
        a.grid(alpha=.18)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figures" / f"low_speed_lateral.{ext}", dpi=300)
    plt.close(fig)
    (out / "analysis_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")

    sources = {
        "initial_checkpoint_sha256": INIT_SHA,
        "adapted_checkpoint_sha256": FINAL_SHA,
        "mujoco_csv_sha256": base_manifest["source_csv_sha256"],
        "mujoco_manifest_sha256": base_manifest["source_manifest_sha256"],
        "direct_manifest_sha256": digest(args.direct / "manifest.json"),
        "adapted_manifest_sha256": digest(final_dir / "manifest.json"),
        "source_files": {
            str(p): digest(p) for p in (args.direct / "comparison.json",
                                      args.direct / "physx_traces.npz", mj,
                                      final_dir / "comparison.json", final_dir / "physx_traces.npz",
                                      args.adapted / "all_cases.csv",
                                      args.adapted / "checkpoint_summary.csv")
        },
        "protocol": {k: v for k, v in base_manifest.items() if k != "protocols"},
    }
    (out / "provenance.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
