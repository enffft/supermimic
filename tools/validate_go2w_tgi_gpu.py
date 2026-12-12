"""Run one isolated V1 GPU validation stage and collect physical/resource evidence."""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

GPU_COLUMNS = ("memory_total_mib", "memory_used_mib", "utilization_percent", "temperature_c")


def gpu_sample():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.total,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    values = [int(value.strip()) for value in result.split(",")]
    return dict(zip(GPU_COLUMNS, values, strict=True))


def compute_pids():
    result = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(line) for line in result.splitlines() if line.strip()}


def other_compute_pids(own_pid=None):
    """Ignore the host's remote-desktop encoder while detecting GPU workloads."""
    pids = compute_pids() - {own_pid}
    return {pid for pid in pids if not _todesk_session(pid)}


def _todesk_session(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return args[0] == b"/opt/todesk/bin/ToDesk_Session" and b"--isVideoSession=true" in args
    except OSError:
        return False


def confirm_idle(path):
    sample = gpu_sample()
    free = sample["memory_total_mib"] - sample["memory_used_mib"]
    if other_compute_pids() or free < 9500:
        raise RuntimeError("GPU has an existing compute task or insufficient free memory")
    if psutil.virtual_memory().available < 4 * 2**30 or psutil.disk_usage(path).free < 8 * 2**30:
        raise RuntimeError("Insufficient host memory or disk space for validation")


def monitor_run(command, output):
    confirm_idle(output.parent)
    log_path = output.parent / (output.name + ".stdout.log")
    monitor_path = output.parent / (output.name + ".resources.jsonl")
    samples = []
    peak_rss = 0
    started = time.monotonic()
    interrupted = None
    with log_path.open("x") as log, monitor_path.open("x") as stream:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        process = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                sample = gpu_sample()
                sample["elapsed_seconds"] = time.monotonic() - started
                sample["host_available_mib"] = psutil.virtual_memory().available // 2**20
                sample["disk_free_gib"] = psutil.disk_usage(output.parent).free // 2**30
                try:
                    sample["process_rss_mib"] = process.memory_info().rss // 2**20
                except psutil.NoSuchProcess:
                    sample["process_rss_mib"] = 0
                peak_rss = max(peak_rss, sample["process_rss_mib"])
                samples.append(sample)
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                if interrupted is None:
                    if other_compute_pids(proc.pid):
                        interrupted = "another GPU compute process appeared"
                    elif sample["host_available_mib"] < 1500:
                        interrupted = "host available memory dropped below 1500 MiB"
                    if interrupted and proc.poll() is None:
                        proc.send_signal(signal.SIGTERM)
                time.sleep(1.0)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
            code = proc.wait()
    with log_path.open() as stream:
        overflow = any(
            "height field collision overflow" in line.lower()
            or "contact match overflow" in line.lower()
            or "illegal memory access" in line.lower()
            for line in stream
        )
    if code or interrupted or overflow:
        raise RuntimeError(
            f"Validation process exited {code}, guard {interrupted}, physics overflow {overflow}, log {log_path}"
        )
    return {
        "gpu_peak_total_used_mib": max(s["memory_used_mib"] for s in samples),
        "gpu_total_mib": samples[0]["memory_total_mib"],
        "gpu_peak_temperature_c": max(s["temperature_c"] for s in samples),
        "gpu_mean_utilization_percent": sum(s["utilization_percent"] for s in samples)
        / len(samples),
        "peak_process_rss_mib": peak_rss,
        "wall_seconds": time.monotonic() - started,
        "samples": len(samples),
    }


def check_checkpoint(output, evaluate):
    import torch

    summary = json.loads((output / "summary.json").read_text())
    if min(summary["updates"].values()) <= 0:
        raise RuntimeError(f"Missing an update stage in {output}")
    saved = torch.load(output / "last.pt", mmap=True, weights_only=True, map_location="cpu")
    replay = saved["replay"]
    fields = replay["data"]
    # Windows contain real samples only. Check filled rows, excluding uninitialized storage.
    size = replay["size"]
    sample = slice(0, size)
    finite = ("s", "s1", "a", "wheel_force", "r")
    if not all(bool(fields[key][sample].isfinite().all()) for key in finite):
        raise FloatingPointError("Non-finite archived physical state, action, or reward")
    if (fields["a"][sample].abs() > 1.0).any():
        raise RuntimeError("Replay contains out-of-range executed actions")
    domains = torch.bincount(fields["command_domain"][sample].flatten(), minlength=8)
    if not (domains > 0).all():
        raise RuntimeError("Mixed terrain domains missing from Replay")
    with (output / "train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    actor_rows = [r for r in rows if r["pi_gradnorm"] not in ("", "None")]
    if (
        not actor_rows
        or not all(
            math.isfinite(float(r[key]))
            for r in actor_rows
            for key in ("pi_loss", "v_loss", "pi_gradnorm", "wm_loss", "wm_err8")
        )
        or not any(float(row["pi_gradnorm"]) > 0 for row in actor_rows)
    ):
        raise RuntimeError("Actor/Critic metrics are missing, non-finite, or inactive")
    collisions = fields["nonwheel_collision"][sample]
    done = fields["done"][sample]
    episode_step = fields["ep_step"][sample]
    early_severe = (collisions[..., 1] & (episode_step < 5)).sum()
    result = dict(
        summary=summary,
        domains=domains.tolist(),
        replay_rows=size,
        replay_done=int(fields["done"][sample].sum()),
        replay_reset_rows=int((fields["ep_step"][sample] == 0).sum()),
        contact_fraction=float(fields["wheel_contact"][sample].float().mean()),
        valid_contact_count=int(fields["contact_valid"][sample].sum()),
        collision_count=collisions.sum((0, 1)).tolist(),
        first_five_steps_severe=int(early_severe),
        first_five_steps_severe_per_terminal=float(early_severe / done.sum().clamp_min(1)),
        terminal_episode_steps_median=(
            episode_step[done].float().median().item() if done.any() else None
        ),
        final_actor_row=actor_rows[-1],
    )
    if "severe_history" in replay:
        result["severe_history_windows"] = replay["severe_history"]["size"]
        severe = collisions[..., 1] & fields["term"][sample] & fields["contact_valid"][sample]
        result["valid_severe_terminal_transitions"] = int(severe.sum())
        if result["valid_severe_terminal_transitions"] and not result["severe_history_windows"]:
            raise RuntimeError("Valid severe terminals did not populate the collision archive")
    if not 0 < result["contact_fraction"] < 1 or not result["valid_contact_count"]:
        raise RuntimeError("No varying measured wheel contact labels")
    if evaluate:
        reviews = sorted(output.glob("fixed_*.json"))
        if not reviews or not (output / "best.pt").is_file():
            raise RuntimeError("Actor-only review did not complete")
        results = json.loads(reviews[-1].read_text())
        result["review"] = {"cases": len(results["cases"]), "score": results["score"]}
    return result


def train_stage(args):
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    if args.stage == "smoke":
        options = [
            "--eval-every",
            "99999",
            "algo.iterations=14",
            "algo.wm_only_iters=1",
            "algo.warmup_steps=24",
            "algo.wm_batches=2",
            "algo.wm_batch=32",
            "algo.pi_batch=32",
            "algo.log_every=1",
            "algo.actor_ramp_iters=4",
            "env.commands.velocity.grounding.flat_seconds=0.6",
        ]
    elif args.stage == "bench":
        options = [
            "algo.iterations=60",
            "algo.wm_only_iters=12",
            "algo.log_every=10",
            "algo.profile=true",
        ]
    else:
        options = ["--seconds", str(args.seconds), "--eval-every", "99999", "algo.log_every=10"]
    command = [
        sys.executable,
        "-u",
        "-m",
        "tools.train_go2w_tgi_blind_v1",
        "--profile",
        args.profile,
        "--output",
        str(output),
        *options,
        f"algo.num_envs={args.envs}",
        f"algo.horizon={args.horizon}",
    ]
    # Argparse positional Hydra overrides come after all flag arguments.
    resources = monitor_run(command, output)
    evidence = check_checkpoint(output, args.stage in ("smoke", "short"))
    if args.stage == "bench" and not evidence["summary"]["completed"]:
        raise RuntimeError("Resource run ended before its configured iteration count")
    if args.stage == "short":
        if not evidence["summary"]["budget_reached"]:
            raise RuntimeError("Short training ended before the active-time budget")
        if evidence["first_five_steps_severe_per_terminal"] > 0.20:
            raise RuntimeError(
                "More than 20% of terminals are severe collisions in the first five steps"
            )
    if args.stage == "smoke" and not evidence["replay_done"]:
        raise RuntimeError("Smoke run did not reach a real autoreset")
    record = {"command": command, "resources": resources, **evidence}
    (output / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "bench", "short"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profile", default="go2w_tgi_blind_v1",
        choices=("go2w_tgi_blind_v1", "go2w_tgi_blind_v2_actions", "go2w_tgi_blind_v2"),
    )
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--horizon", type=int, choices=(8, 16, 32), default=8)
    parser.add_argument("--seconds", type=float, default=180)
    args = parser.parse_args()
    if args.stage == "smoke" and args.envs != 128:
        parser.error("Stage A requires 128 environments")
    train_stage(args)


if __name__ == "__main__":
    main()
