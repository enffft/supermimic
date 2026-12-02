"""Benchmark a small CPU-only Go2W motion and torque batch."""

import argparse
import cProfile
import json
import resource
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .annotate import BACKENDS, write_json
from .bulk_generate import BULK_CONFIG, generate_bulk
from .torque_annotator import TORQUE_CONFIG


def benchmark(directory, backend, frames, clips, seed, workers, profile=None):
    quotient, remainder = divmod(frames, clips)
    if not (41 <= quotient and quotient + bool(remainder) <= 101):
        raise ValueError("Specify 41 to 101 frames per clip (0.8 to 2.0 seconds at 50 Hz)")
    lens = [quotient + (i < remainder) for i in range(clips)]
    profiler = cProfile.Profile() if profile else None
    args = (directory, BULK_CONFIG, TORQUE_CONFIG, backend, clips, seed, workers)
    if profiler is None:
        manifest, latency = generate_bulk(*args, fixed_frames=lens, benchmark=True)
    else:
        manifest, latency = profiler.runcall(
            generate_bulk, *args, fixed_frames=lens, benchmark=True
        )
        profiler.dump_stats(str(profile))
    timings = manifest["timings"]
    totals = {
        key: sum(row["dynamics"]["solver_counts"][key] for row in manifest["motions"])
        for key in manifest["solver_status"].values()
    }
    qp_frames = totals["qp"] + totals["effort_relaxed"] + totals["qp_failed"]
    byte_count = sum(path.stat().st_size for path in (directory / "shards").glob("*.npz"))
    return dict(
        backend=manifest["backend"],
        backend_version=manifest["backend_version"],
        workers=workers,
        frames=frames,
        clips=clips,
        seed=seed,
        **timings,
        annotation_frames_per_second=frames / timings["annotation_seconds"],
        end_to_end_frames_per_second=frames / timings["total_seconds"],
        fast_path_ratio=totals["least_squares"] / frames,
        qp_ratio=qp_frames / frames,
        qp_failure_ratio=totals["qp_failed"] / max(qp_frames, 1),
        qp_effort_relaxed_ratio=totals["effort_relaxed"] / max(qp_frames, 1),
        median_annotation_ms=float(np.median(latency)),
        p95_annotation_ms=float(np.quantile(latency, 0.95)),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        shard_bytes=byte_count,
        shard_bytes_per_frame=byte_count / frames,
        motions=[
            {
                key: row[key]
                for key in (
                    "motion_category",
                    "nominal_command",
                    "gait",
                    "quality_status",
                    "failure_reasons",
                    "dynamics",
                )
            }
            for row in manifest["motions"]
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--frames", type=int, default=800)
    parser.add_argument("--clips", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Keep annotated test shards")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--profile", type=Path, help="Collect Python cProfile data with workers=1")
    args = parser.parse_args()
    clips = args.clips if args.clips is not None else max(1, round(args.frames / 80))
    if not 0 < clips <= 32 or not 0 < args.frames <= 10_000 or not 0 < args.workers:
        parser.error("Benchmark is limited to 32 clips and 10000 frames")
    if args.profile and (args.workers != 1 or args.profile.exists()):
        parser.error("Profiling requires one worker and a new path")
    settings = (args.backend, args.frames, clips, args.seed, args.workers, args.profile)
    if args.output_dir:
        result = benchmark(args.output_dir, *settings)
    else:
        with TemporaryDirectory(prefix="go2w-benchmark-") as temp:
            result = benchmark(Path(temp) / "data", *settings)
    if args.report:
        write_json(args.report, result)
    print(json.dumps({k: v for k, v in result.items() if k != "motions"}, indent=2))


if __name__ == "__main__":
    main()
