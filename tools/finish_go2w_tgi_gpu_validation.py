"""Complete deferred GPU validation while idle, then publish the launch approval."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from tools.validate_go2w_tgi_gpu import confirm_idle, gpu_sample

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "src/unisupermimic/conf/supermimic/task/go2w_velocity/go2w_tgi_blind_v1.yaml"
RUNS = ROOT / "logs/tgi_gpu_validation/dec11"
SCHEDULE = ROOT / "logs/tgi_blind_v1/Dec11_0400_5h_schedule"
STATE = SCHEDULE / "validation_status.json"
START_EPOCH = 1796932800
DEADLINE = START_EPOCH - 180


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(pending, path)


class Validation:
    def __init__(self, expected_commit):
        self.commit = expected_commit
        self.approval_path = SCHEDULE / "validated.json"
        self.profile_sha = sha(PROFILE)
        self.evidence = {}
        self.benchmarks = {}
        self.stopped = False
        self.phase = None
        self.deferred = False

    def status(self, phase, reason, **extra):
        record = {
            "time": datetime.now().astimezone().isoformat(),
            "pid": os.getpid(),
            "phase": phase,
            "reason": reason,
            "commit": self.commit,
            "completed": sorted(self.evidence),
            **extra,
        }
        atomic_json(STATE, record)
        print(json.dumps(record), flush=True)

    def verify_source(self):
        if (
            git("rev-parse", "HEAD") != self.commit
            or git("branch", "--show-current") != "experiment/go2w-tgi-blind-v1"
            or git("status", "--porcelain", "--", "src", "tools")
            or sha(PROFILE) != self.profile_sha
        ):
            raise RuntimeError("Validated checkout or profile changed")

    def wait_idle(self, reserve_seconds):
        while not self.stopped and time.time() < DEADLINE - reserve_seconds:
            self.verify_source()
            try:
                confirm_idle(RUNS)
            except RuntimeError as exc:
                if not self.deferred:
                    self.status("waiting_for_gpu", str(exc))
                    self.deferred = True
                time.sleep(30)
            else:
                self.deferred = False
                return
        raise RuntimeError("Validation was cancelled or the pre-launch deadline was reached")

    def run_process(self, cmd, output, reserve_seconds):
        self.wait_idle(reserve_seconds)
        with output.open("x") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", *cmd],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while child.poll() is None:
                    if self.stopped or time.time() >= DEADLINE:
                        raise RuntimeError("Stopping this validation subprocess at the deadline")
                    time.sleep(2)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait()
        return child.returncode

    def stage(self, label, command, evidence, reserve_seconds):
        self.phase = label
        for attempt in (1, 2):
            evidence_file = evidence(attempt)
            log = RUNS / f"{label}-{attempt}.log"
            self.wait_idle(reserve_seconds)
            self.status("running", label, attempt=attempt, log=str(log))
            code = self.run_process(command(attempt), log, reserve_seconds)
            if code == 0 and evidence_file.is_file():
                self.evidence[label] = dict(
                    path=str(evidence_file), sha256=sha(evidence_file), passed=True
                )
                self.status("passed", label, evidence=str(evidence_file))
                return json.loads(evidence_file.read_text())
            output = log.read_text(errors="replace")
            if attempt == 1 and (
                "existing compute task" in output
                or "another GPU compute process appeared" in output
            ):
                self.status("deferred", f"GPU contention during {label}", log=str(log))
                continue
            raise RuntimeError(f"{label} failed with exit {code}, see {log}")
        raise RuntimeError(f"{label} could not be completed")

    def learn(self, label, stage, n, horizon, *, seconds=180):
        def run_dir(attempt):
            return RUNS / f"{label}-run-{attempt}"

        return self.stage(
            label,
            lambda attempt: [
                "-m",
                "tools.validate_go2w_tgi_gpu",
                stage,
                "--envs",
                str(n),
                "--horizon",
                str(horizon),
                "--seconds",
                str(seconds),
                "--output",
                str(run_dir(attempt)),
            ],
            lambda attempt: run_dir(attempt) / "validation.json",
            420 if stage == "short" else 210,
        )

    def execute(self):
        self.verify_source()
        for horizon in (8, 16, 32):
            self.learn(f"a_h{horizon}", "smoke", 128, horizon)

        def physics_file(attempt):
            return RUNS / f"b-physics-{attempt}.json"

        self.stage(
            "b_physics",
            lambda attempt: [
                "-m",
                "tools.validate_go2w_tgi_physics",
                "--output",
                str(physics_file(attempt)),
            ],
            physics_file,
            210,
        )
        for n in (1024, 2048):
            try:
                self.benchmarks[n] = self.learn(f"c_{n}", "bench", n, 8)
            except RuntimeError as exc:
                self.benchmarks[n] = {"error": str(exc)}
                if n == 1024 or self.stopped or time.time() >= DEADLINE - 420:
                    raise
        first, second = self.benchmarks[1024], self.benchmarks[2048]
        if "resources" in second:
            base = first["resources"]["gpu_peak_total_used_mib"]
            double = second["resources"]["gpu_peak_total_used_mib"]
            predicted_peak = double + 2 * max(0, double - base)
            total = second["resources"]["gpu_total_mib"]
            if predicted_peak <= total - 1024:
                try:
                    self.benchmarks[4096] = self.learn("c_4096", "bench", 4096, 8)
                except RuntimeError as exc:
                    self.benchmarks[4096] = {"error": str(exc)}
            else:
                self.benchmarks[4096] = {
                    "skipped": "Extrapolated peak would leave under 1024 MiB GPU headroom",
                    "predicted_peak_mib": predicted_peak,
                    "gpu_total_mib": total,
                }
        else:
            self.benchmarks[4096] = {
                "skipped": "2048 resource run did not establish a safe scaling bound"
            }
        atomic_json(RUNS / "benchmarks.json", self.benchmarks)
        eligible = {
            n: row
            for n, row in self.benchmarks.items()
            if "resources" in row
            and row["resources"]["gpu_total_mib"] - row["resources"]["gpu_peak_total_used_mib"]
            >= 1024
        }
        if not eligible:
            raise RuntimeError(
                "No measured resource configuration meets the GPU headroom requirement"
            )
        chosen = max(
            eligible, key=lambda n: eligible[n]["summary"]["transitions_per_active_second"]
        )
        self.evidence["c_selected"] = self.evidence[f"c_{chosen}"].copy()
        self.wait_idle(420)
        baseline = gpu_sample()["memory_used_mib"]
        short = self.learn("d_short", "short", chosen, 8)
        resources = short["resources"]
        if resources["gpu_total_mib"] - resources["gpu_peak_total_used_mib"] < 1024:
            raise RuntimeError(
                "Selected configuration lost the required GPU headroom in short training"
            )
        self.verify_source()
        completed_epoch = time.time()
        if self.stopped or completed_epoch >= DEADLINE:
            raise RuntimeError("The approval window closed before validation completed")
        measured_peak = max(
            eligible[chosen]["resources"]["gpu_peak_total_used_mib"],
            resources["gpu_peak_total_used_mib"],
        )
        baseline = min(baseline, 512)
        data = {
            "approved": True,
            "commit": self.commit,
            "profile_sha256": self.profile_sha,
            "completed_epoch": int(completed_epoch),
            "evidence": self.evidence,
            "training": {
                "num_envs": chosen,
                "horizon": 8,
                "wm_batch": 512,
                "pi_batch": 256,
                "min_gpu_free_mib": max(1024, measured_peak - baseline + 1024),
                "min_ram_available_mib": max(4096, resources["peak_process_rss_mib"] + 1024),
                "min_disk_free_gib": 12,
            },
        }
        atomic_json(self.approval_path, data)
        self.status("approved", "All critical GPU checks passed", training=data["training"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    SCHEDULE.mkdir(parents=True, exist_ok=True)
    with (SCHEDULE / "validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validator = Validation(args.commit)

        def stop(*_):
            validator.stopped = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            validator.execute()
        except (RuntimeError, OSError, ValueError) as exc:
            validator.status("blocked", str(exc), failed_stage=validator.phase)
            raise


if __name__ == "__main__":
    main()
