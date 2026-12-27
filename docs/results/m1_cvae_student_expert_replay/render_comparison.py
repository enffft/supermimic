"""Render two same-layout source and mixed-Best comparisons from evaluation traces."""

import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, "scripts")
from render_m1_tracking_comparison import render


def second_placed(row):
    return any(t["task"] == 1 and t["placed"] for t in row["per_target"])


def select_videos(source, best):
    pairs = [(r, best[e]) for e, r in source.items() if r["ball_count"] > 1]
    gains = sorted(pairs, key=lambda pair: (
        second_placed(pair[1]),
        pair[1]["placements"] - pair[0]["placements"],
        pair[1]["placements"],
        pair[1]["frames"],
    ), reverse=True)
    first = gains[0]
    other = max((pair for pair in pairs if pair != first), key=lambda pair: (
        pair[0]["placements"] - pair[1]["placements"],
        not pair[1]["success"],
        pair[0]["frames"] + pair[1]["frames"],
    ))
    return [pair[0]["episode_id"] for pair in (first, other)]


def main(root):
    folder = root / "videos"
    folder.mkdir()
    modes = ("source", "best")
    rows = []
    for mode in modes:
        directory = root / f"validation_{mode}"
        scenes = json.loads((directory / "results.json").read_text())["scenes"]
        rows.append({r["episode_id"]: r for r in scenes})
    manifest = []
    for episode in select_videos(*rows):
        for mode in modes:
            render(root / f"validation_{mode}", episode, fps=12, filename=f"{episode}_{mode}.mp4")
        result = folder / f"episode_{episode}.mp4"
        filters = (
            "[0:v]crop=800:500:800:40,scale=640:400,"
            "drawtext=text='Best5349':x=16:y=12:fontsize=21:fontcolor=white:"
            "box=1:boxcolor=black@0.65[a];"
            "[1:v]crop=800:500:800:40,scale=640:400,"
            "drawtext=text='Mixed DAgger Best':x=16:y=12:fontsize=21:fontcolor=white:"
            "box=1:boxcolor=black@0.65[b];"
            "[a][b]hstack=inputs=2"
        )
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-n",
            "-i", str(root / "validation_source" / f"{episode}_source.mp4"),
            "-i", str(root / "validation_best" / f"{episode}_best.mp4"),
            "-filter_complex_threads", "1", "-filter_complex", filters,
            "-c:v", "libx264", "-preset", "fast", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(result),
        ], check=True)
        manifest.append({
            "episode": episode, "file": str(result), "ball_count": rows[0][episode]["ball_count"],
            **{mode: {key: record[episode][key] for key in ("success", "placements", "end_reason")}
               for mode, record in zip(modes, rows, strict=True)},
        })
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
