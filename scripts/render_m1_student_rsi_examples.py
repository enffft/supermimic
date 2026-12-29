#!/usr/bin/env python3
"""Render two authoritative validation cases with their original environment batch."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from render_m1_tracking_comparison import render

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger_adaptive import evaluate_motion
from supermimic.sugarv2.student_dagger_train import load_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for kind in ("success", "failure"):
        parser.add_argument(
            "--" + kind, nargs=3, required=True, metavar=("STUDENT", "RESULTS", "EPISODE")
        )
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    parser.add_argument("--eval-steps", type=int, default=11100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    catalogue = balanced_layouts(args.clean, "validation", 5, args.seed)
    original = assets(args.controller)
    summary = {}
    for kind in ("success", "failure"):
        path, results, seed = getattr(args, kind)
        seed = int(seed)
        expected = next(
            row
            for row in json.loads(Path(results).read_text())["scenes"]
            if row["episode_id"] == seed
        )
        assert expected["success"] == (kind == "success")
        index = next(i for i, row in enumerate(catalogue) if row["episode_id"] == seed)
        batch = index // 10 * 10
        folder = args.output / kind
        folder.mkdir()
        student = load_student(
            SimpleNamespace(**vars(args), checkpoint=Path(path)), original, catalogue[0], folder
        )
        recorded = folder / "recorded_batch"
        rows = evaluate_motion(
            args,
            original,
            student,
            catalogue[batch : batch + 10],
            recorded,
            video=True,
            recovery_options=student.recovery_options,
        )
        actual = rows[index - batch]
        for key in ("episode_id", "success", "placements", "end_reason"):
            assert actual[key] == expected[key], (kind, key, actual[key], expected[key])
        metrics = render(recorded, seed, fps=20, filename=f"{kind}_{seed}.mp4")
        shutil.copy2(metrics["video"], args.output)
        summary[kind] = {
            key: actual[key]
            for key in ("episode_id", "ball_count", "success", "placements", "end_reason")
        }
        summary[kind] |= {"checkpoint": path, "video": f"{kind}_{seed}.mp4"}
    write_json(args.output / "video_results.json", summary)


if __name__ == "__main__":
    main()
