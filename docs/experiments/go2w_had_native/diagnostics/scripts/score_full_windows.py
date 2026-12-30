"""Rescore recorded MJLab trials and expert plateaus with the original objective."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tools.go2w_had.reference_tracking import MOTION_KEYS, VELOCITY_KEYS, ReferenceTracking

COSTS = MOTION_KEYS + VELOCITY_KEYS
SCORES = (*COSTS, "weighted_motion_cost", "tracking_reward")


@torch.no_grad()
def score(bank, key, motion, velocity, start, stride):
    results = {name: None for name in SCORES}
    if start >= len(motion):
        return dict(samples=0, **results)
    indices = torch.arange(start, len(motion), stride, device=bank.device)
    reference_id = bank.id_from_tick[key]
    features = bank.tensor(motion, dtype=torch.float32)
    speeds = bank.tensor(velocity, dtype=torch.float32)
    samples = []
    for ends in indices.split(64):
        history = features[(ends[:, None] - bank.lag).clamp_min(0)]
        ids = torch.full_like(ends, reference_id)
        motion_cost, _, _ = bank.match(history, ids, ends + 1)
        command = bank.commands[ids]
        velocity_cost = bank.body_cost(None, command, speeds[ends] - command)
        cost = torch.cat((motion_cost, velocity_cost), -1)
        weighted = cost * bank.weights
        samples.append(
            torch.cat(
                (
                    cost,
                    weighted[:, :3].sum(-1, keepdim=True),
                    (1 + weighted.sum(-1, keepdim=True)).reciprocal(),
                ),
                -1,
            )
        )
    return dict(samples=len(indices), **dict(zip(SCORES, torch.cat(samples).mean(0).tolist())))


def trial_scores(bank, root, report, args):
    rows = []
    with np.load(root / "telemetry.npz", allow_pickle=False) as data:
        motion, velocity, ends, names = (
            data[name] for name in ("motion", "velocity", "ends", "case_names")
        )
    for case, schedule in report["cases"].items():
        for trial, lane in enumerate(np.flatnonzero(names == case)):
            onset = 0
            for segment, (ticks, span) in enumerate(schedule):
                key = tuple(ticks)
                warmup = round(args.warmup / bank.dt)
                if len(schedule) > 2 or segment:
                    warmup = min(warmup, span // 2)
                end = min(onset + span, ends[lane])
                costs = score(
                    bank, key, motion[onset:end, lane], velocity[onset:end, lane], warmup, args.stride
                )
                rows.append(
                    dict(
                        policy=report["policy"],
                        case=case,
                        segment=segment,
                        trial=trial,
                        vx=ticks[0] / 100,
                        vy=ticks[1] / 100,
                        wz=ticks[2] / 100,
                        **costs,
                    )
                )
                onset += span
    return rows


def expert_scores(bank, schedule, default_q, stride):
    results = {}
    for segments in schedule.values():
        for ticks, _ in segments:
            key = tuple(ticks)
            if key in results:
                continue
            _, path = bank.entries[key]
            with np.load(path, allow_pickle=False) as clip:
                plateau = np.isclose(
                    clip["command"], np.asarray(key) / 100, atol=1e-6, rtol=0
                ).all(-1)
                cuts = np.flatnonzero(np.diff(np.r_[False, plateau, False]))
                left, right = max(zip(cuts[::2], cuts[1::2]), key=lambda run: run[1] - run[0])
                interval = slice(left, right)
                motion = np.concatenate(
                    (clip["leg_q"][interval] - default_q, clip["wheel_qd"][interval]), axis=-1
                )
                quat = Rotation.from_quat(clip["base_quat"][interval], scalar_first=True)
                yaw = quat.as_euler("xyz")[:, 2]
                lin = clip["base_lin_vel"][interval]
                ang = quat.inv().apply(clip["base_ang_vel"][interval])
            c, s = np.cos(yaw), np.sin(yaw)
            velocity = np.stack(
                (c * lin[:, 0] + s * lin[:, 1], -s * lin[:, 0] + c * lin[:, 1], ang[:, 2]), -1
            )
            results[key] = score(bank, key, motion, velocity, bank.periods[key] - 1, stride)
    return [
        dict(
            policy="expert",
            case=case,
            segment=i,
            trial=0,
            vx=ticks[0] / 100,
            vy=ticks[1] / 100,
            wz=ticks[2] / 100,
            **results[tuple(ticks)],
        )
        for case, segments in schedule.items()
        for i, (ticks, _) in enumerate(segments)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", nargs="+", type=Path)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    if args.stride < 1 or args.warmup < 0:
        parser.error("stride must be positive and warmup must be nonnegative")
    reports = [json.loads((root / "results.json").read_text()) for root in args.evaluations]
    first = reports[0]
    common = ("cases", "seed", "repeats", "motion_bank_sha256", "default_q")
    for report in reports[1:]:
        if any(report[key] != first[key] for key in common):
            raise ValueError("Evaluation schedules, seeds, reference banks and joint offsets must match")
    with np.load(args.evaluations[0] / "telemetry.npz", allow_pickle=False) as data:
        dt = float(data["dt"])
    bank = ReferenceTracking(args.motion_bank, torch.tensor(first["default_q"]), dt, args.device)
    if bank.manifest_sha256 != first["motion_bank_sha256"]:
        raise ValueError("Evaluation telemetry uses a different motion bank")
    data = expert_scores(bank, first["cases"], np.array(first["default_q"]), args.stride)
    for root, report in zip(args.evaluations, reports, strict=True):
        data.extend(trial_scores(bank, root, report, args))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "full_window_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    protocol = dict(
        objective="Old full-cycle phase and motion costs plus velocity costs, no regularization or terminal penalty",
        expert="Longest continuous nominal-speed plateau, starts with a full motion history",
        policy="Valid pre-termination MJLab samples after warm-up, history starts at each command segment",
        dt=dt,
        stride=args.stride,
        warmup_seconds=args.warmup,
        rows=data,
    )
    (args.output / "full_window_trials.json").write_text(
        json.dumps(protocol, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
