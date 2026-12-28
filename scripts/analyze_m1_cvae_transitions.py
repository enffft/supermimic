#!/usr/bin/env python3
"""Inspect the first-to-second reference handoff and deployable input neighbors."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from audit_m1_teacher_student_latent import DIAGONALS, write
from supermimic.sugarv2.ball_teacher import QD
from supermimic.sugarv2.command_latent import ACTION_GROUPS, REFERENCE_OFFSETS, explicit_command, unified_task
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_reference import DT, GRASP_END, IMPACT, RECOVER, RELEASE, Reference
from supermimic.sugarv2.learned_dynamics import ARMS

CASES = (352, 588, 77)


def trace_for(audit, policy, episode):
    folder = audit / policy
    row = next(r for r in json.loads((folder / "runs.json").read_text()) if r["episode"] == episode)
    with np.load(folder / row["trace"]) as source:
        return row, {key: source[key] for key in source.files}


def events(trace):
    task = trace["task"]
    n = np.flatnonzero(task == 1)
    if not len(n):
        raise ValueError("Physical trace never switched to the second ball")
    first = int(n[0])
    second = task == 1
    hit = np.flatnonzero(second & trace["assist"][:, 0])
    placed = np.flatnonzero((task == 0) & trace["events"][:, 3])
    release = np.flatnonzero((task == 0) & trace["assist"][:, 2])
    return first, int(hit[0]) if len(hit) else None, int(placed[0]), int(release[0])


def summarize_command(command, start, end, phase):
    window = command[start:end]
    speed = np.linalg.norm(window[:, :2], axis=-1)
    turn = np.abs(window[:, 2]) >= .20
    move = speed >= .10
    turns, moves = np.flatnonzero(turn), np.flatnonzero(move)
    steps = np.abs(np.diff(command[start-25:min(end, start+51)], axis=0))
    tcp = np.linalg.norm(np.diff(command[start-25:min(end, start+51), 3:], axis=0), axis=-1)
    return {
        "first_turn_s": float(turns[0] * DT) if len(turns) else None,
        "last_turn_s": float(turns[-1] * DT) if len(turns) else None,
        "first_move_s": float(moves[0] * DT) if len(moves) else None,
        "turn_move_overlap_frames": int((turn & move).sum()),
        "turn_forward_overlap_frames": int((turn & (window[:, 0] >= .10)).sum()),
        "turn_frames": int(turn.sum()), "move_frames": int(move.sum()),
        "max_tick_delta_near_switch": steps.max(0)[:3].tolist(),
        "max_tcp_tick_delta_mm_near_switch": float(tcp.max() * 1000),
        "switch_command_delta": (command[start] - command[start-1]).tolist(),
        "raw_phase_at_switch": str(phase),
    }


def trajectory(args, bank, cases):
    summaries = {}
    for episode in CASES:
        case = next(r for r in cases if r["episode_id"] == episode)
        ref = Reference.load(Path(case["path"]))
        command = explicit_command(torch.from_numpy(ref.frames)).numpy()
        release, handoff, impact = (int(ref.events[0, RELEASE]), int(ref.events[0, RECOVER]) + 1,
                                    int(ref.events[1, IMPACT]))
        with np.load(ref.path / "episode.npz") as file:
            arm_speed = np.linalg.norm(file["arm_qd"], axis=-1)
            contact = file["contact_mask"].astype(bool)
            phase = file["task_phase"]
        plan = summarize_command(command, handoff, impact, phase[handoff])
        stages = ref.record["events"][str(ref.order[1])]
        heading = np.arctan2(2*(ref.frames[:, 3]*ref.frames[:, 6] + ref.frames[:, 4]*ref.frames[:, 5]),
                             1-2*(ref.frames[:, 5]**2 + ref.frames[:, 6]**2))
        ball = np.asarray(ref.record["scene"]["balls"][ref.order[1]]["position"][:2]) if (
            "position" in ref.record["scene"]["balls"][ref.order[1]]) else ref.frames[handoff, 68:70]
        first_move_s = plan["first_move_s"]
        move_tick = handoff + round(first_move_s/DT) if first_move_s is not None else handoff
        ray = ball - ref.frames[move_tick, :2]
        facing = np.arctan2(ray[1], ray[0]) - heading[move_tick]
        plan.update({
            "reference_frames": {"release_1": release, "switch": handoff, "impact_2": impact},
            "second_ball_stages_from_switch_s": {
                key: (int(stages[key]) - handoff) * DT
                for key in ("arm_deploy_start", "navigation_approach", "prepare", "descend_start", "grasp_start")
            },
            "heading_to_target_at_first_move_deg": float(np.degrees(np.arctan2(np.sin(facing), np.cos(facing)))),
            "raw_height_at_switch_m": float(ref.frames[handoff, 2]),
            "raw_min_base_height_before_impact_m": float(ref.frames[handoff:impact, 2].min()),
            "raw_phase_changes": [
                [float((i - handoff) * DT), str(phase[i])]
                for i in np.flatnonzero(phase[1:] != phase[:-1]) + 1 if release <= i <= impact
            ],
            "planned_contact_mask_at_switch": [contact[handoff-1].tolist(), contact[handoff].tolist()],
            "planned_contact_mask_changes_within_0_5s": int(
                (contact[handoff-25:handoff+25] != contact[handoff-24:handoff+26]).any(-1).sum()),
        })
        summaries[str(episode)] = {"reference": plan}
        fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True, layout="constrained")
        ticks = slice(release, impact + 1)
        t = (np.arange(release, impact+1) - handoff) * DT
        axes[0].plot(t, np.linalg.norm(command[ticks, :2], axis=-1), "--", color="black", label="kinematic reference")
        axes[1].plot(t, command[ticks, 2], "--", color="black")
        axes[2].plot(t, ref.frames[ticks, 2], "--", color="black", label="reference base z")
        axes[3].plot(t, arm_speed[ticks], "--", color="black", label="reference arm rate norm")
        axes[4].step(t, contact[ticks].sum(-1), "--", color="black", label="planned stance count")
        axes[2].set_ylabel("Base z (m)")
        axes[3].set_ylabel("Arm speed norm (rad/s)")
        axes[4].set_ylabel("Wheel contacts")
        for policy, color in (("student", "#b45f2a"), ("teacher", "#167c8c")):
            row, trace = trace_for(args.audit, policy, episode)
            switch, hit, placed, physical_release = events(trace)
            frame = trace["frame"]
            select = (np.arange(len(frame)) >= physical_release) & (frame <= impact)
            pt = (np.flatnonzero(select) - switch) * DT
            tv = torch.from_numpy
            task = unified_task(bank, tv(trace["state"][[switch-1, switch]]), torch.full((2,), row["clip"]),
                                tv(trace["gate"][[switch-1, switch]])).numpy()
            analyzed = summarize_command(trace["command"], switch,
                                         max(switch+1, int(np.searchsorted(frame, impact, side="right"))), phase[frame[switch]])
            analyzed.update({
                "terminal_reason": row["reason"], "switch_tick": switch, "switch_reference_frame": int(frame[switch]),
                "capture_s": (hit-switch)*DT if hit is not None else None,
                "placement_to_switch_s": (switch-placed)*DT,
                "release_to_switch_s": (switch-physical_release)*DT,
                "task_before_after": task.tolist(),
                "task_xyz_jump_m": float(np.linalg.norm(task[1, :3] - task[0, :3])),
                "frame_at_end_or_capture": int(frame[hit if hit is not None else -1]),
                "frozen_reference_steps_post_switch_to_impact_or_end": int(
                    np.sum((frame[1:] == frame[:-1]) & (np.arange(len(frame)-1) >= switch) & (frame[1:] <= impact))),
                "frozen_second_grasp_end_steps": int(np.sum(
                    (frame[1:] == frame[:-1]) & (trace["task"][1:] == 1)
                    & (frame[1:] == ref.events[1, GRASP_END]))),
                "policy_vs_raw_command_max_near_handoff": np.abs(
                    trace["command"][switch-25:switch+51] - command[frame[switch-25:switch+51]]).max(0).tolist(),
                "tracking_after_switch": {
                    str(t): [
                        float(trace["xy_error"][switch + round(t/DT)] * 1000),
                        float(np.degrees(abs(trace["yaw_error"][switch + round(t/DT)]))),
                        float(trace["tcp_reference_error"][switch + round(t/DT)] * 1000),
                    ] for t in (0, 2, 4, 6, 10) if switch + round(t/DT) < len(frame)
                },
            })
            summaries[str(episode)][policy] = analyzed
            axes[0].plot(pt, np.linalg.norm(trace["command"][select, :2], axis=-1), color=color, label=policy)
            axes[1].plot(pt, trace["command"][select, 2], color=color)
            axes[2].plot(pt, trace["state"][select, 2], color=color)
            axes[3].plot(pt, np.linalg.norm(trace["state"][select, QD][:, list(ARMS)], axis=-1), color=color, lw=.8)
            axes[4].plot(pt, trace["wheel_contact"][select].sum(-1), lw=.6, color=color, alpha=.8)
        axes[0].set_ylabel("Command speed (m/s)")
        axes[1].set_ylabel("Command yaw rate (rad/s)")
        for axis in axes:
            axis.axvline(0, color="#666666", lw=.8)
            axis.grid(alpha=.2)
        for axis in (axes[0], axes[2], axes[3], axes[4]):
            axis.legend(loc="best")
        axes[-1].set_xlabel("Physical or reference time from first-to-second handoff (s)")
        fig.suptitle(f"Layout {episode} · raw reference and gated physical execution")
        fig.savefig(args.output / f"handoff_{episode}.png", dpi=145)
        plt.close(fig)
    write(args.output / "handoff.json", summaries)


def unique_frames(data):
    frame_pair = torch.stack((data["clip"], data["frame"]), -1)
    _, inverse = torch.unique(frame_pair, dim=0, return_inverse=True)
    first = torch.full((int(inverse.max())+1,), len(inverse), dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(inverse)), "amin")
    return {key: value[first] for key, value in data.items()}


def decorate(data, cases):
    planned, transition = torch.empty((len(data["phase"]), 4), dtype=torch.bool), torch.empty_like(data["frame"])
    for i, row in enumerate(cases):
        case = Path(row["path"])
        r = Reference.load(case)
        keep = data["clip"] == i
        with np.load(case / "episode.npz") as file:
            planned[keep] = torch.from_numpy(file["contact_mask"][data["frame"][keep]].astype(bool))
        transition[keep] = data["frame"][keep] - r.events[0, RECOVER]
    data["diagonal"] = torch.where(
        (planned[:, None] == torch.from_numpy(DIAGONALS)).all(-1).any(-1),
        (planned[:, None] == torch.from_numpy(DIAGONALS)).all(-1).long().argmax(-1),
        -1,
    )
    data["switch_offset"] = transition
    return unique_frames(data)


def nearest(args, cases):
    samples = torch.load(args.features, weights_only=True, map_location="cpu", mmap=True)
    s, n = (decorate(samples[key], cases) for key in ("correction", "normal"))
    first = s["target"] == 0
    second = (s["target"] == 1) & (s["phase"] <= 1)
    swing = (s["command"][:, 2].abs() >= .20) & (s["diagonal"] >= 0)
    off = torch.maximum(s["tracking"][:, 0], s["tracking"][:, 2]) > .06
    comparisons = (
        ("second_vs_first_same_phase", s, s, second, first & (s["phase"] <= 1), "phase", False),
        ("after_handoff_same_phase", s, s, second & (s["switch_offset"] <= 150), second, "phase", False),
        ("after_vs_before_handoff", s, s, second & (s["switch_offset"] <= 150),
         first & (s["switch_offset"] >= -150) & (s["switch_offset"] <= 0), None, False),
        ("deviation_vs_nominal_same_phase", s, n, off, torch.ones_like(n["phase"], dtype=torch.bool), "phase", False),
        ("turn_opposite_diagonal", s, s, swing, swing, "diagonal", True),
        ("turn_same_diagonal", s, s, swing, swing, "diagonal", False),
    )
    rng = torch.Generator().manual_seed(731)
    summaries = {}
    for name, q, c, qmask, cmask, match, opposite in comparisons:
        qids, cids = qmask.nonzero().flatten(), cmask.nonzero().flatten()
        qids = qids[torch.randperm(len(qids), generator=rng)[:1200]]
        X, Y = q["input"][qids].to(args.device), c["input"][cids].to(args.device)
        indexes, distances = [], []
        for start in range(0, len(X), 128):
            a = X[start:start+128]
            b = qids[start:start+128]
            distance = a.square().sum(-1)[:, None] + Y.square().sum(-1)[None] - 2 * (a @ Y.T)
            allowed = q["clip"][b, None] != c["clip"][None, cids]
            if match is not None:
                matches = q[match][b, None] == c[match][None, cids]
                allowed &= ~matches if opposite else matches
            best, index = distance.masked_fill(~allowed.to(args.device), float("inf")).min(-1)
            indexes.append(index.cpu())
            distances.append(best.cpu())
        raw = torch.cat(distances)
        keep = raw.isfinite()
        p, j = qids[keep], cids[torch.cat(indexes)[keep]]
        if not len(p):
            continue
        latent = (q["teacher_latent"][p] - c["teacher_latent"][j]).square().mean(-1).sqrt()
        delta = q["teacher_motion"][p] - c["teacher_motion"][j]
        distance = (raw[keep].clamp_min(0)/X.shape[1]).sqrt()
        statistics = {"input_rmse": distance, "latent_rmse": latent} | {
            key: delta[:, list(indices)].square().mean(-1).sqrt() for key, indices in ACTION_GROUPS.items()
        }
        close = (distance <= torch.quantile(distance, .25)).nonzero().flatten()
        examples = close[latent[close].argsort(descending=True)[:5]]

        def describe(src, i):
            return {"layout": cases[int(src["clip"][i])]["episode_id"], "frame": int(src["frame"][i]),
                    "phase": int(src["phase"][i]), "target": int(src["target"][i])+1,
                    "tracking_xy_yaw_tcp": src["tracking"][i].tolist(),
                    "reference_relative_xy_sin_cos": src["reference_error"][i].tolist(),
                    "command": src["command"][i].tolist(), "diagonal": int(src["diagonal"][i]),
                    "switch_offset": int(src["switch_offset"][i])}

        summaries[name] = {
            "pairs": len(p),
            "quantiles_10_50_90": {key: torch.quantile(value, torch.tensor([.1, .5, .9])).tolist()
                                   for key, value in statistics.items()},
            "close_input_high_label_examples": [
                {"query": describe(q, p[i]), "neighbor": describe(c, j[i]),
                 **{key: float(value[i]) for key, value in statistics.items()}}
                for i in examples
            ],
        }
    write(args.output / "neighbors.json", summaries)
    example = summaries["after_handoff_same_phase"]["close_input_high_label_examples"][0]
    show_support_example(args, cases, example)


def show_support_example(args, cases, example):
    fig, axes = plt.subplots(2, 2, figsize=(10, 4), layout="constrained")
    states = {}
    for index, key in enumerate(("query", "neighbor")):
        row = example[key]
        episode, frame = row["layout"], row["frame"]
        case = next(r for r in cases if r["episode_id"] == episode)
        _, actual = trace_for(args.audit, "student", episode)
        i = int(np.flatnonzero(actual["frame"] == frame)[0])
        past = actual["wheel_contact"][max(0, i-9):i+1]
        with np.load(Path(case["path"]) / "episode.npz") as ref:
            contact = ref["contact_mask"]
            planned = contact[np.minimum(len(contact)-1, frame + np.asarray(REFERENCE_OFFSETS))]
        states[key] = {"layout": episode, "frame": frame, "actual_previous_contact": past.tolist(),
                       "raw_future_contact": planned.tolist()}
        for column, (states_for_plot, times, title) in enumerate((
            (past, range(1-len(past), 1), "Actual recent contact"),
            (planned, REFERENCE_OFFSETS, "Raw reference contact"),
        )):
            panel = axes[index, column]
            panel.imshow(states_for_plot.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
            panel.set_xticks(range(len(times)), [f"{step * DT:.2f}" for step in times], fontsize=7)
            panel.set_yticks(range(4), ["Wheel 1", "Wheel 2", "Wheel 3", "Wheel 4"])
            panel.set_title(f"Layout {episode} · {title}")
    fig.supxlabel("Time from the matched frame (s)")
    fig.savefig(args.output / "neighbor_support.png", dpi=150)
    plt.close(fig)
    write(args.output / "neighbor_support.json", {"example": example, "contact": states})


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = balanced_layouts(args.clean, "validation", 5, 731)
    if args.features:
        nearest(args, cases)
    else:
        bank = assets(args.controller).bank([Path(r["path"]) for r in cases], with_tables=False)
        bank.reference_gripper = True
        trajectory(args, bank, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "clean", "audit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
