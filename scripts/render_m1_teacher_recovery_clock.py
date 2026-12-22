#!/usr/bin/env python3
"""Summarize recovery branches and render paired physical traces at matched time."""

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw


def read(path):
    return json.loads(path.read_text())


def aggregate(rows):
    result = {}
    for group in ("all", "lift", "25", "50", "75", "align", "pre_release"):
        selected = [r for r in rows if group == "all" or r["group"] == group]
        result[group] = {}
        for policy in sorted({r["policy"] for r in selected}):
            values = [r for r in selected if r["policy"] == policy]
            result[group][policy] = {
                "count": len(values),
                **{
                    key: sum(r[key] for r in values)
                    for key in (
                        "legal",
                        "release",
                        "placed",
                        "drop",
                        "fall",
                        "numerical_failure",
                        "resumed",
                    )
                },
                "waited": sum(r["wait_steps"] > 0 for r in values),
                "wait_timeout": sum(r["reason"] == "wait_timeout" for r in values),
                "mean_wait_s": float(np.mean([r["wait_steps"] / 50 for r in values])),
                "mean_initial_tcp_mm": 1000 * float(np.mean([r["initial_tcp_m"] for r in values])),
                "mean_held_tcp_mm": 1000 * float(np.mean([r["mean_held_tcp_m"] for r in values])),
                "mean_delta_tcp_1s_mm": 1000
                * float(
                    np.mean(
                        [
                            r["tcp_at_1s_m"] - r["initial_tcp_m"]
                            for r in values
                            if r["tcp_at_1s_m"] is not None
                        ]
                    )
                )
                if any(r["tcp_at_1s_m"] is not None for r in values)
                else None,
                "mean_delta_xy_1s_mm": 1000
                * float(
                    np.mean(
                        [
                            r["xy_at_1s_m"] - r["initial_xy_m"]
                            for r in values
                            if r["xy_at_1s_m"] is not None
                        ]
                    )
                )
                if any(r["xy_at_1s_m"] is not None for r in values)
                else None,
                "one_second_count": sum(r["tcp_at_1s_m"] is not None for r in values),
            }
    return result


def pair(rows, episode):
    candidates = [
        r
        for r in rows
        if r["episode"] == episode and r["task"] == 0 and r["policy"] == "new_original"
    ]
    by_key = {(r["index"], r["policy"]): r for r in rows}
    pairs = [(r, by_key[(r["index"], "new_wait")]) for r in candidates]
    # Prefer a changed terminal outcome with real waiting; then prefer the 75mm snapshot.
    # If neither branch improves completion, retain a waiting case with comparable initial states.
    return max(
        pairs,
        key=lambda p: (
            p[1]["placed"] and not p[0]["placed"],
            p[1]["wait_steps"] > 0,
            p[0]["group"] == "75",
            p[0]["group"] == "pre_release",
        ),
    )


def render_pair(run, output, episode, rows):
    pair_rows = pair(rows, episode)
    traces = []
    for r in pair_rows:
        path = run / "takeovers" / f"{r['index']:03d}_{r['policy']}.npz"
        with np.load(path) as data:
            traces.append({k: data[k] for k in data.files})
    fig, axes = plt.subplots(6, 1, figsize=(10, 12), layout="constrained", sharex=True)
    for r, data, color in zip(pair_rows, traces, ("#a34a29", "#137b8e"), strict=True):
        time = np.arange(len(data["frame"])) / 50
        label = f"{r['policy']} ({r['reason']})"
        axes[0].plot(time, data["xy_error"] * 1000, label=label, color=color)
        axes[1].plot(time, data["tcp_error"] * 1000, color=color)
        axes[2].plot(time, np.degrees(data["yaw_error"]), color=color)
        axes[3].plot(time, data["basket_margin"].min(-1) * 1000, color=color)
        axes[3].plot(time, data["rim_margin"] * 1000, color=color, ls=":", alpha=0.7)
        axes[4].plot(time, data["frame"], color=color)
        axes[4].plot(time, data["command_frame"], color=color, ls=":", alpha=0.7)
        axes[5].plot(time, data["reference_jaw"] * 1000, color=color)
        axes[5].plot(time, data["actual_jaw"] * 1000, color=color, ls="--")
        wait = np.flatnonzero(data["waiting"])
        if len(wait):
            for ax in axes:
                ax.axvspan(wait[0] / 50, (wait[-1] + 1) / 50, color=color, alpha=0.13)
    axes[3].axhline(0, color="black", lw=0.8)
    axes[5].axhline(30, color="black", lw=0.8, ls=":")
    axes[0].legend()
    for ax, ylabel in zip(
        axes,
        (
            "Base XY (mm)",
            "TCP (mm)",
            "Yaw error (deg)",
            "Basket XY / rim margin (mm)",
            "Reference / command frame",
            "Jaw target / actual (mm)",
        ),
        strict=True,
    ):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Seconds after shared takeover snapshot")
    fig.suptitle(f"Episode {episode}, {pair_rows[0]['group']} snapshot, new Teacher")
    fig.savefig(output / f"recovery_{episode}.png", dpi=150)
    plt.close(fig)

    # Side-by-side pose replay of the actual physical rollouts.
    model = mujoco.MjModel.from_xml_path(str(run / "takeovers/scene.xml"))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.7
    camera.elevation = -28
    camera.azimuth = 135
    end = max(len(trace["frame"]) for trace in traces)
    wait_start = np.flatnonzero(traces[1]["waiting"])
    # Show the wait/release window, keeping the exact matched elapsed time.
    start = max(0, (int(wait_start[0]) if len(wait_start) else end) - 150)
    end = min(end, start + 500)
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1280x400",
            "-framerate",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            str(output / f"recovery_{episode}.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(model, height=400, width=640) as renderer:
            for step in range(start, end, 2):
                image = Image.new("RGB", (1280, 400))
                for col, (r, trace) in enumerate(zip(pair_rows, traces, strict=True)):
                    i = min(step, len(trace["frame"]) - 1)
                    data.qpos[:] = trace["qpos"][i]
                    data.qvel[:] = trace["qvel"][i]
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = (trace["state"][i, :3] + trace["state"][i, 64:67]) / 2
                    camera.lookat[2] = 0.30
                    renderer.update_scene(data, camera=camera)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    image.paste(Image.fromarray(renderer.render()), (col * 640, 0))
                    draw = ImageDraw.Draw(image)
                    mode = "original clock" if col == 0 else "adaptive wait"
                    status = (
                        r["reason"]
                        if step >= len(trace["frame"])
                        else ("WAITING" if trace["waiting"][i] else "RUNNING")
                    )
                    draw.rectangle((col * 640, 0, col * 640 + 640, 49), fill="#151515")
                    draw.text(
                        (col * 640 + 10, 6), f"{mode} | {status} | t={step / 50:.2f}s", fill="white"
                    )
                    draw.text(
                        (col * 640 + 10, 25),
                        f"ref={trace['frame'][i]}   TCP={trace['tcp_error'][i] * 1000:.1f}mm   XY margin={trace['basket_margin'][i].min() * 1000:.1f}mm",
                        fill="white",
                    )
                encoder.stdin.write(np.asarray(image).tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")
    return {
        "episode": episode,
        "index": pair_rows[0]["index"],
        "group": pair_rows[0]["group"],
        "video_start_s": start / 50,
        "video_end_s": end / 50,
        "pair": pair_rows,
    }


def verify_restore(run, output, normal):
    """Check starting observations across all paired branches and birth regressions."""
    import torch

    saved = torch.load(run / "snapshots.pt", weights_only=True, map_location="cpu")
    fields = {
        "root": slice(0, 13),
        "joints_and_vel": slice(13, 61),
        "tcp": slice(61, 64),
        "ball_and_vel": slice(64, 70),
        "contacts": slice(70, 72),
        "tool_and_vel": slice(72, 79),
    }
    maxima = dict.fromkeys(fields, 0.0)
    across = dict.fromkeys(fields, 0.0)
    contact_diff = 0
    for index, snapshot in enumerate(saved["snapshots"]):
        first = []
        for group in ("student", "old_original", "new_original", "old_wait", "new_wait"):
            with np.load(run / "takeovers" / f"{index:03d}_{group}.npz") as trace:
                first.append(trace["state"][0])
        first = np.asarray(first)
        recorded = snapshot["packed_state"][0].numpy()
        for key, field in fields.items():
            maxima[key] = max(maxima[key], float(np.abs(first[:, field] - recorded[field]).max()))
            across[key] = max(across[key], float(np.abs(first[:, field] - first[:1, field]).max()))
        contact_diff += bool(np.any(first[:, 70:72] != recorded[70:72]))
    regression = []
    for row in normal:
        if not row["policy"].endswith("_wait"):
            continue
        index, policy = row["index"], row["policy"]
        baseline = policy.replace("_wait", "_original")
        with (
            np.load(run / "normal" / f"{index:03d}_{policy}.npz") as trial,
            np.load(run / "normal" / f"{index:03d}_{baseline}.npz") as original,
        ):
            same_length = len(trial["frame"]) == len(original["frame"])
            regression.append(
                dict(
                    episode=row["episode"],
                    policy=policy,
                    frame_equal=bool(np.array_equal(trial["frame"], original["frame"])),
                    motion_max_abs=float(np.abs(trial["motion"] - original["motion"]).max())
                    if same_length
                    else None,
                    qpos_max_abs=float(np.abs(trial["qpos"] - original["qpos"]).max())
                    if same_length
                    else None,
                    capped_steps=int(trial["capped"].sum()),
                    wait_steps=int(trial["waiting"].sum()),
                )
            )
    result = dict(
        snapshot_to_restored_max_abs=maxima,
        across_branches_max_abs=across,
        snapshots_with_contact_difference=contact_diff,
        normal_regression=regression,
    )
    (output / "restore_detail.json").write_text(json.dumps(result, indent=2))


def main(run, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = read(run / "takeovers/results.json")
    normal = read(run / "normal/results.json")
    summary = aggregate(rows)
    verify_restore(run, output, normal)
    comparisons = {}
    for teacher in ("old", "new"):
        pairs = {}
        for r in rows:
            if r["policy"].startswith(teacher):
                pairs.setdefault(r["index"], {})[r["policy"]] = r
        comparisons[teacher] = {
            "recovered": [
                i
                for i, p in pairs.items()
                if not p[teacher + "_original"]["placed"] and p[teacher + "_wait"]["placed"]
            ],
            "regressed": [
                i
                for i, p in pairs.items()
                if p[teacher + "_original"]["placed"] and not p[teacher + "_wait"]["placed"]
            ],
        }
    examples = [render_pair(run, output, ep, rows) for ep in (741, 82)]
    (output / "summary.json").write_text(
        json.dumps(
            {
                "groups": summary,
                "paired_changes": comparisons,
                "normal": normal,
                "examples": examples,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main(args.run, args.output)
