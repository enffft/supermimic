#!/usr/bin/env python3
"""Trace independent validation births, then compare Teacher/Student at identical handoffs."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from audit_m1_distillation import LABELS, load, load_models, policy_paths
from audit_m1_distillation_physics import condition, load_arm, parse, trained_path
from m1_student_local_fit import render_comparison
from audit_m1_student_rotation import Trial, reference_turns, simulate
from summarize_m1_student_rotation import summarize, support

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, IMPACT, LIFT, PLACE, RECOVER, RELEASE, TASK
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import open_lane


def first_run(mask, width=5):
    hits = np.flatnonzero(np.convolve(mask.astype(int), np.ones(width, int), mode="valid") == width)
    return int(hits[0]) if len(hits) else None


def trace_summary(trace, column, capture_points, features):
    task = trace["gate"][:, TASK]
    diff = trace["leg_target"][:, column] - trace["leg_target"][:, 0]
    leg = np.sqrt(np.square(diff).mean(-1))
    yaw = np.rad2deg(trace["yaw_error"])
    pose_delta = trace["qpos"][:, :2] - trace["reference_qpos"][:, :2]
    xy = np.linalg.norm(pose_delta, axis=-1)
    first_leg = first_run(leg >= .08)
    first_pose = first_run((xy >= .10) | (abs(yaw) >= 10))
    mismatch_mask = (support(trace["plan"]) >= 0) & (support(trace["contact"]) != support(trace["plan"]))
    first_mismatch = first_run(mismatch_mask & (abs(trace["command"][:, 2]) >= .18))
    found = {}
    for stage, (target, frame) in capture_points.items():
        candidates = np.flatnonzero((trace["frame"] == frame) & (task == target))
        if not len(candidates):
            continue
        i = candidates[0]
        start = max(0, i - 24)
        end = min(len(task), i + 25)
        q = torch.from_numpy(trace["condition"][i:i+1]).to(features.device)
        nearest = float(torch.cdist(q, features).min() / (features.shape[-1]**.5))
        found[stage] = {"tick": int(i), "frame": int(frame), "target": int(target),
                        "xy_m": float(xy[i]), "yaw_deg": float(yaw[i]), "task": trace["task"][i].tolist(),
                        "command": trace["command"][i].tolist(),
                        "leg_rmse": float(leg[i]), "window_leg_rmse": float(np.sqrt(np.square(leg[start:end]).mean())),
                        "nearest_recovery_condition_rms": nearest, "held": bool(trace["gate"][i, ASSIST_ACTIVE]),
                        "contacts": trace["contact"][i].tolist(), "qpos": trace["qpos"][i].tolist()}
    def timed(i):
        return {"tick": i, "frame": int(trace["frame"][i]), "target": int(task[i]),
                "xy_m": float(xy[i]), "yaw_deg": float(yaw[i]), "leg_rmse": float(leg[i])} if i is not None else None
    return {"stages": found, "first_leg_error_5_ticks": timed(first_leg),
            "first_pose_error_5_ticks": timed(first_pose), "first_support_mismatch_5_ticks": timed(first_mismatch),
            "placements": int(trace["events"][:, 3].sum()), "reached_second_ball": bool((task == 1).any())}


def render_validation_handoff(root, out, records, candidate):
    """Render one archived validation entry, holding the starting state fixed."""
    episode = 730481
    physical = {}
    for name in ("30499", candidate):
        record = next(x for x in records if x["episode"] == episode and x["condition"] == "pre"
                      and x["source"] == name and x["policy"] == "student120")
        with np.load(root / record["file"]) as trace:
            poses = {k: torch.from_numpy(trace[k]) for k in ("qpos", "reference_qpos")}
        physical[name] = (record | record["rotation"], poses)
    folder = out / "video_730481"
    folder.mkdir()
    render_comparison(folder, {"id": "730481_pre", "episode": episode}, physical,
                      out / f"archived_{candidate}" / "scene.xml", names=("30499", candidate),
                      filename="validation_turn.mp4")


def main():
    args = parse()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.output / "handoffs"
    out.mkdir()
    available = {r["episode_id"]:r for r in balanced_layouts(args.clean, "validation", 5, args.seed)}
    catalogue = [available[i] for i in (730481, 730578, 730744)]
    original = assets(args.controller)
    recovery = load(args.historical.with_name("student.pt"))["recovery"]
    metadata, plans, archived, movements = {}, [], {}, {}
    with closing(open_lane(args, original, catalogue, out / "assets.xml", 1)) as lane:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        for i, row in enumerate(catalogue):
            episode = row["episode_id"]
            periods, plan = reference_turns(Path(row["path"]))
            e = lane.bank.events[i]
            impact, lift, release, recover = (int(e[0, j]) for j in (IMPACT, LIFT, RELEASE, RECOVER))
            second = int(e[1, IMPACT])
            empty = next(t for t in periods[False] if t.first < impact)
            carry = next(t for t in periods[True] if impact < t.first < release)
            post = next(t for t in periods[False] if t.first > recover)
            movements[episode] = (empty, carry, post)
            metadata[episode] = {
                "first_turn": (0, empty.first),
                "approach": (0, max(empty.last + 1, impact - 90)),
                "grasp": (0, impact - 5), "lift": (0, lift), "loaded_turn": (0, carry.first),
                "release": (0, release - 5), "retreat": (0, min(recover, release+25)),
                "next_turn": (1, max(recover+2, post.first-10)), "next_grasp": (1, second-10),
            }
            plans.append(plan)
            states = load(args.verification / str(episode) / "physical_snapshots.pt")
            for name, data in states.items():
                s, t, c = data
                archived[episode, name] = (s | {"reference": torch.full_like(s["reference"], i)}, t, c)
    initial = load_arm(args, teacher, identity, "30499", policy_paths(args)["30499"])
    fixed = load(args.output / "fixed.pt")["train"]["recovery"]
    with torch.inference_mode():
        features = condition(initial, {k: fixed[k].to(args.device) for k in LABELS[:3]})
    plan = torch.nn.utils.rnn.pad_sequence(plans, batch_first=True)
    all_results, takeovers, archive_results = {}, [], []
    for name in ("teacher", "30499", "33662", args.candidate):
        model = initial if name == "teacher" else load_arm(args, teacher, identity, name, trained_path(args, name))
        model.recovery_options = recovery
        models = {"teacher": teacher, "student90": model, "student120": model}
        policy = "teacher" if name == "teacher" else "student120"
        args.max_steps = 4700
        live = [Trial(r["episode_id"], policy, "birth", name,
                      replace(movements[r["episode_id"]][2], last=metadata[r["episode_id"]]["next_grasp"][1]+160), i)
                for i, r in enumerate(catalogue)]
        results, extracted = simulate(args, original, catalogue, {}, models, live, plan,
                                      out / f"birth_{name}", capture_frames=metadata)
        all_results[name] = []
        for item in results:
            with np.load(args.output / item["file"]) as trace:
                all_results[name].append(item | trace_summary(trace, 0 if name == "teacher" else 2,
                                                               metadata[item["episode"]], features))
        if name == "teacher":
            continue
        branch, states = [], []
        overlays, archive_states = [], []
        for i, row in enumerate(catalogue):
            ep = row["episode_id"]
            turns = dict(zip(("first_turn", "loaded_turn", "next_turn"), movements[ep], strict=True))
            for phase, turn in turns.items():
                if (ep, phase) in extracted:
                    for role in ("teacher", "student120"):
                        branch.append(Trial(ep, role, phase, name, turn, i))
                        states.append(extracted[ep,phase])
            for key in ("pre", "early"):
                if (ep, key) in archived:
                    for role in ("teacher", "student120"):
                        overlays.append(Trial(ep, role, key, name, turns["next_turn"], i))
                        archive_states.append(archived[ep,key])
        args.max_steps = 500
        for kind, jobs, snapshots, sink in (("live", branch, states, takeovers),
                                             ("archived", overlays, archive_states, archive_results)):
            if not jobs:
                continue
            tested, _ = simulate(args, original, catalogue, {}, models, jobs, plan, out / f"{kind}_{name}",
                                 snapshots=snapshots)
            for item in tested:
                with np.load(args.output / item["file"]) as trace:
                    turn = item["turn"]
                    ids = np.flatnonzero((trace["frame"] >= turn["first"]) & (trace["frame"] <= turn["last"])
                                         & trace["valid"])
                    metrics = summarize(trace, item["policy"], ids)
                    coverage = len(np.unique(trace["frame"][ids])) / (turn["last"]-max(item["initial_frame"],turn["first"])+1)
                sink.append(item | {"rotation": metrics, "frame_coverage": coverage})
    write_json(out / "handoffs.json", {"birth": all_results, "live_takeover": takeovers,
                                     "archived_validation": archive_results})
    render_validation_handoff(args.output, out, archive_results, args.candidate)


if __name__ == "__main__":
    main()
