"""Extend the V2 flat precision matrix with the requested signed velocities."""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from evaluate_structured_joint import CONFIG, Trial, roll_batch
from external_actor import WEIGHT_SHA
from group_meeting_materials import AXES, digest, save_csv
from group_meeting_rollouts import OURS_SHA
from group_meeting_three_materials import DISPLAY, cells, write
from group_meeting_three_policies import BOX, METHODS, PPO_START, entries_for, outside
from reference_source import aligned_source
from training_acceleration import ordered_physics

ADDITIONS = ((0.1, 0.2, 0.4, 0.5, 0.6, 0.7), (0.3, 0.4), (0.3,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--base-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--texdeps", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    previous = args.base_output / "data"
    output = args.output / "data"
    if (output / "expanded_trials.csv").exists():
        parser.error("Choose a new output directory")
    if digest(args.ours) != OURS_SHA or digest(args.external) != WEIGHT_SHA:
        parser.error("Expected the fixed V2 policy weights")
    selected = json.loads((previous / "policy_selection.json").read_text())["selected_step"]
    original = [
        r
        for r in csv.DictReader((previous / "common_trials.csv").open())
        if r["suite"] == "precision_flat"
    ]
    assert len(original) == 69
    additional = []
    for axis, magnitudes in enumerate(ADDITIONS):
        for magnitude in magnitudes:
            for sign in (-1, 1):
                command = [0.0] * 3
                command[axis] = magnitude * sign
                if not BOX[axis, 0] <= command[axis] <= BOX[axis, 1]:
                    continue
                offset = -1.5 if axis == 0 and command[axis] == 0.7 else 0.0
                additional.append(
                    Trial(
                        f"{AXES[axis]}={command[axis]:+.2f}",
                        tuple(command),
                        flat_start_x_offset=offset,
                    )
                )
    assert len(additional) == 16
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with aligned_source(args.reference, accelerated=True, optimization_config=CONFIG) as source:
        sys.path[:0] = [str(source), str(source / "scripts")]
        with ordered_physics("queued", args.device), torch.no_grad():
            entries = entries_for(args, selected)
            rows, traces, protocols = [], {}, []
            # The +0.70 m/s case starts 1.5 m behind the usual start to avoid
            # the fixed 6.5 m course-exit cutoff during the 10-second window.
            for offset in (0.0, -1.5):
                batch = [
                    (e, t) for e in entries for t in additional if t.flat_start_x_offset == offset
                ]
                result, trace, protocol = roll_batch(
                    batch, args.device, "precision_flat", True, extended_telemetry=True
                )
                rows.extend(result)
                traces.update(trace)
                protocols.append(protocol)
    assert len(rows) == 48
    for row in rows:
        trace = traces[f"{row['iteration']}_{row['case']}"]
        actual = trace[:, 41:44]
        row.update(
            suite="precision_flat_expanded",
            outside_common_box=outside(actual, BOX),
            outside_ppo_initial_box=outside(actual, PPO_START),
        )
    # The V2 historical rows and new rows share the same 10-second window,
    # steady RMSE implementation, pinned policies, reset, and physics settings.
    new = [
        {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
        for row in rows
    ]
    save_csv(output / "added_trials.csv", new)
    combined = original + new
    save_csv(output / "expanded_trials.csv", combined)
    np.savez_compressed(output / "added_traces.npz", **traces)
    values, conditions, coverage, in_range = {}, {}, {}, {}
    for method in METHODS:
        values[method], coverage[method], in_range[method] = [], [], []
        for axis, name in enumerate(AXES):
            subset = [
                r for r in combined if r["iteration"] == method and float(r["target_" + name]) != 0
            ]
            assert len(subset) == (16, 12, 10)[axis]
            conditions[name] = sorted(float(r["target_" + name]) for r in subset)
            full = [
                r
                for r in subset
                if str(r["completed"]) == "True" and int(r["steady_samples"]) == 250
            ]
            key = "steady_rmse_" + name
            values[method].append(
                float(np.mean([float(r[key]) for r in full])) if len(full) == len(subset) else None
            )
            coverage[method].append([len(full), len(subset)])
            common = [
                r for r in subset if BOX[axis, 0] <= float(r["target_" + name]) <= BOX[axis, 1]
            ]
            in_range[method].append(
                float(np.mean([float(r[key]) for r in common]))
                if all(r in full for r in common)
                else None
            )
    by_axis = [cells([values[m][i] for m in METHODS], 4) for i in range(3)]
    lines = [
        " & ".join([DISPLAY[m], *[col[i] for col in by_axis]]) + r" \\"
        for i, m in enumerate(METHODS)
    ]
    write(
        args,
        "flat_velocity_tracking_expanded",
        "Velocity Tracking on Flat Terrain (Expanded)",
        r"Method & $v_x$ RMSE (m/s) $\downarrow$ & $v_y$ RMSE (m/s) $\downarrow$ & $\omega_z$ RMSE (rad/s) $\downarrow$",
        lines,
        "lrrr",
    )
    metadata = dict(
        conditions=conditions,
        total_conditions=39,
        added_conditions=[asdict(t) for t in additional],
        steady_window_s=[5.0, 9.98],
        samples_per_trial=250,
        aggregation="equal mean of all nonzero single-axis trial RMSEs",
        includes_outside_common_box=False,
        excluded_outside_common_box_vx_m_s=[-0.7, -0.6],
        rmse=values,
        coverage=coverage,
        rmse_in_common_box=in_range,
        selected_original_step=selected,
        original_csv=str((previous / "common_trials.csv").resolve()),
        original_csv_sha256=digest(previous / "common_trials.csv"),
        protocols=protocols,
        weights={e["iteration"]: {k: e[k] for k in ("path", "sha256")} for e in entries},
    )
    (output / "table_statistics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(values, indent=2), flush=True)


if __name__ == "__main__":
    main()
