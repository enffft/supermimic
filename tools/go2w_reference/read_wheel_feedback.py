"""Passively log Go2W rt/lowstate wheel feedback using Unitree SDK2 Python."""

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path
from queue import Empty, SimpleQueue

# Official SDK2 Python example/go2w/low_level/unitree_legged_const.py.
SDK_WHEELS = {"FL": 13, "FR": 12, "RL": 15, "RR": 14}
FIELDS = ("q", "dq", "q_raw", "dq_raw", "mode", "lost", "temperature")


def receive(message):
    wheels = []
    for index in SDK_WHEELS.values():
        motor = message.motor_state[index] if index < len(message.motor_state) else None
        wheels.extend(getattr(motor, field, None) for field in FIELDS)
    return time.monotonic_ns(), message.tick, wheels


def summarize(records, start, end, stale_ms, tick_step):
    stamps = [row[0] for row in records]
    gaps_ms = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
    deltas = [(b[1] - a[1]) % (2**32) for a, b in zip(records, records[1:])]
    duration = (end - start) / 1e9
    summary = {
        "topic": "rt/lowstate", "sdk_index": SDK_WHEELS, "samples": len(records),
        "capture_seconds": duration,
        "arrival_hz": (len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0])
        if len(stamps) >= 2 and stamps[-1] > stamps[0] else None,
        "max_interarrival_ms": max(gaps_ms, default=None),
        "stale_gap_count": sum(gap >= stale_ms for gap in gaps_ms),
        "stale_threshold_ms": stale_ms,
        "silence_at_end_ms": (end - (stamps[-1] if stamps else start)) / 1e6,
        "duplicate_ticks": deltas.count(0),
        "uint32_tick_delta_counts": dict(Counter(deltas)),
        "estimated_missing_frames": sum(delta // tick_step - 1 for delta in deltas
                                        if tick_step <= delta < 2**31 and delta % tick_step == 0)
        if tick_step is not None else None,
        "expected_tick_step": tick_step,
        "wheels": {},
    }
    for i, name in enumerate(SDK_WHEELS):
        def values(field):
            return [row[2][i * len(FIELDS) + FIELDS.index(field)] for row in records]

        wheel = {}
        for field in ("q", "dq", "q_raw", "dq_raw"):
            entries = values(field)
            finite = [v for v in entries if v is not None and math.isfinite(v)]
            wheel[field] = {"min": min(finite, default=None), "max": max(finite, default=None),
                            "span": max(finite) - min(finite) if finite else None,
                            "missing": entries.count(None), "nonfinite": len(entries) - len(finite) - entries.count(None)}
        wheel["mode_counts"] = dict(Counter(str(v) for v in values("mode")))
        wheel["lost_counts"] = dict(Counter(str(v) for v in values("lost")))
        summary["wheels"][name] = wheel
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True, help="Interface connected to the robot")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--stale-ms", type=float, default=40.)
    parser.add_argument("--expected-tick-step", type=int, help="Supply a tick stride only after checking firmware semantics")
    parser.add_argument("--output", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary_path.exists():
        parser.error("Use new output paths")
    if not all(math.isfinite(v) and v > 0 for v in (args.seconds, args.stale_ms)):
        parser.error("Capture duration and stale threshold must be finite and positive")
    if args.expected_tick_step is not None and not 0 < args.expected_tick_step < 2**31:
        parser.error("Expected tick step must be positive and below 2**31")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    samples = SimpleQueue()
    ChannelFactoryInitialize(args.domain, args.interface)
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    start = time.monotonic_ns()
    subscriber.Init(lambda msg: samples.put(receive(msg)))
    deadline = start + round(args.seconds * 1e9)
    rows = []
    try:
        while (remaining := (deadline - time.monotonic_ns()) / 1e9) > 0:
            rows.append(samples.get(timeout=remaining))
    except (Empty, KeyboardInterrupt):
        pass
    finally:
        end = time.monotonic_ns()
        subscriber.Close()
    while not samples.empty():
        rows.append(samples.get_nowait())
    rows = [row for row in rows if row[0] <= end]
    columns = ["arrival_monotonic_ns", "tick"] + [f"{wheel}_{field}" for wheel in SDK_WHEELS for field in FIELDS]
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows((stamp, tick, *wheels) for stamp, tick, wheels in rows)
    result = summarize(rows, start, end, args.stale_ms, args.expected_tick_step)
    with summary_path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Received {len(rows)} samples. CSV {args.output}. Summary {summary_path}.")
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
