#!/usr/bin/env python3
"""Summarize paired reference audits and normalized reference-observation neighbors."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.sugarv2.ball_task import reference_joints
from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS, HISTORY_FRAMES, REFERENCE_OFFSETS, physical_observation,
)
from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from tools.ball_collection.contact_planner import DIAGONALS

GROUPS = "ABC"
FOCUS = (352, 588, 77, 387)
DT = .02
COLORS = dict(zip(GROUPS, ("#6e7785", "#355da3", "#009785"), strict=True))


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_clip(folder, episode):
    with np.load(folder / str(episode) / "episode.npz") as archive:
        return dict(archive)


def read_cases(folder):
    return {int(path.stem): json.loads(path.read_text()) for path in folder.glob("*.json")}


def rms(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def average(values):
    return float(np.mean(values)) if len(values) else None


def angle_error(a, b):
    delta = a - b
    return np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))


def switches(row, clip, basket):
    order = row["task_order"]
    segments = []
    for previous, current in zip(order[:-1], order[1:], strict=True):
        first, second = row["events"][str(previous)], row["events"][str(current)]
        start, grab = first["retract_end"], second["grasp_start"]
        approach = slice(start, second["prepare"] + 1)
        commands = clip["base_command_body"][approach]
        turn = np.abs(commands[:, 2]) >= .20
        moving = np.linalg.norm(commands[:, :2], axis=-1) >= .10
        forward = commands[:, 0] >= .10
        meaningful_turn = np.flatnonzero(turn)
        move_start = np.flatnonzero(forward)
        final_yaw = clip["base_rpy"][grab, 2]
        aligned = second.get("grasp_heading_aligned", start)
        final_steps = np.arange(start, second["prepare"] + 1) >= aligned
        final_move = np.flatnonzero(final_steps & forward)
        positions = clip["base_pos"]
        crouching = np.flatnonzero(positions[start:grab+1, 2] <= positions[start, 2] - .010)
        pivot_distances = np.linalg.norm(positions[approach, :2][turn] - basket, axis=-1)
        segments.append({
            "previous_ball": previous, "next_ball": current, "handoff_frame": start,
            "release_frame": first["release"], "grasp_frame": grab,
            "release_to_grasp_s": (grab - first["release"]) * DT,
            "retreat_distance_m": float(np.linalg.norm(positions[start, :2] - positions[first["release"], :2])),
            "basket_distance_at_handoff_m": float(np.linalg.norm(positions[start, :2] - basket)),
            "min_basket_distance_during_turn_m": float(pivot_distances.min()) if len(pivot_distances) else None,
            "turn_start_s": int(meaningful_turn[0]) * DT if len(meaningful_turn) else None,
            "turn_end_s": int(meaningful_turn[-1]) * DT if len(meaningful_turn) else None,
            "turn_translation_overlap_s": int((turn & moving).sum()) * DT,
            "turn_forward_overlap_s": int((turn & forward).sum()) * DT,
            "first_forward_s": int(move_start[0])*DT if len(move_start) else None,
            "first_forward_grasp_heading_error_deg": float(angle_error(
                clip["base_rpy"][start+move_start[0], 2], final_yaw)) if len(move_start) else None,
            "aligned_runway_start_s": (aligned-start)*DT if "grasp_heading_aligned" in second else None,
            "final_runway_forward_heading_error_deg": float(angle_error(
                clip["base_rpy"][start+final_move[0], 2], final_yaw))
            if len(final_move) and "grasp_heading_aligned" in second else None,
            "arm_deploy_s": (second["arm_deploy_start"] - start)*DT,
            "base_descent_s": int(crouching[0])*DT if len(crouching) else None,
            "rotation_bouts": int(np.count_nonzero(turn & ~np.r_[False, turn[:-1]])),
        })
    return segments


def swing_bouts(clip):
    mask = clip["contact_mask"].astype(bool)
    command = clip["base_command_body"]
    moving_turn = np.abs(command[:, 2]) >= .12
    bounds = np.flatnonzero(np.diff(np.r_[False, moving_turn, False])).reshape(-1, 2)
    lifted = (mask.sum(-1) == 2)
    starts = np.flatnonzero(lifted & ~np.r_[False, lifted[:-1]])
    ends = np.flatnonzero(~lifted & np.r_[False, lifted[:-1]])
    items = []
    for start, stop in bounds:
        if stop - start < 10:
            continue
        # Allow a swing shortly before the comparison threshold.
        subset = np.flatnonzero((starts >= max(0, start-20)) & (starts < stop))
        if not len(subset):
            continue
        local = starts[subset]
        pairs = [DIAGONALS.index(tuple(np.flatnonzero(~mask[i]))) if tuple(
            np.flatnonzero(~mask[i])) in DIAGONALS else -1 for i in local]
        first = max(0, int(local[0])-7)
        expected = int(command[start, 2] < 0)
        items.append({
            "start": int(start), "stop": int(stop), "pair": pairs[0], "sign_pair": expected,
            "first_from_four_support": bool(mask[first:local[0]].all()),
            "first_swing_delay_s": int(local[0]-start)*DT,
            "last_touchdown_vs_turn_end_s": int(ends[subset[-1]]-stop)*DT if subset[-1] < len(ends) else None,
            "pair_changes": int(np.count_nonzero(np.diff(pairs))),
            "pairs_between": max(len(pairs)-1, 0),
        })
    return items


def summarize_group(folder, records):
    output = {}
    for episode, row in records.items():
        r = {"accepted": row["accepted"], "generated": row["generated"], "ball_count": row["ball_count"],
             "elapsed_s": row["elapsed_s"], "cpu_s": row["cpu_s"], "reason": row.get("reason")}
        if row["generated"]:
            clip = load_clip(folder, episode)
            quality = row["quality"]
            side = quality["independent_lateral_slip_rms_m_s"]
            with (folder / str(episode) / "scene.json").open() as file:
                basket = np.asarray(json.load(file)["basket_pose"][:2])
            r.update(
                collision_pass=not quality["collision_pairs"], collision_pairs=quality["collision_pairs"],
                collision_frames=quality.get("first_collision_frames"),
                ik_joint_pass=(quality["min_joint_margin_rad"] >= 0 and quality["piper_position_error_m"] < 2e-5
                               and quality["max_joint_speed_limit_ratio"] <= 1),
                dynamics_pass=quality["analytical_dynamics_screen_passed"],
                dynamics_frame_rate=float(clip["dynamics_frame_passed"].mean()),
                lateral_slip_rms_m_s=side, lateral_slip_peak_m_s=quality["independent_lateral_slip_peak_m_s"],
                wheel_max_horizontal_frame_step_m=quality["wheel_max_horizontal_frame_step_m"],
                dynamic_grasps=quality["dynamic_grasp_reference_count"],
                joint_margin=quality["min_joint_margin_rad"],
                joint_speed_ratio=quality["max_joint_speed_limit_ratio"],
                task_time_s=float(clip["time"][-1]), events=quality["task_event_errors"],
                task_order=row["task_order"], handoffs=switches(row, clip, basket), bouts=swing_bouts(clip),
            )
        output[str(episode)] = r
    return output


def metrics(episodes, subset):
    rows = [episodes[str(i)] for i in subset]
    if not rows:
        return None
    valid = [r for r in rows if r["accepted"]]
    stage = [r for r in rows if r["generated"]]
    bouts = [b for r in valid for b in r["bouts"] if b["first_from_four_support"]]
    stops = [b["last_touchdown_vs_turn_end_s"] for b in bouts if b["last_touchdown_vs_turn_end_s"] is not None]
    handoffs = [h for r in valid for h in r["handoffs"]]
    return {
        "attempted": len(rows), "generated": len(stage), "accepted": len(valid),
        "collision_pass": sum(r["collision_pass"] for r in stage),
        "ik_joint_pass": sum(r["ik_joint_pass"] for r in stage),
        "dynamics_pass": sum(r["dynamics_pass"] for r in stage),
        "mean_dynamics_frame_rate": average([r["dynamics_frame_rate"] for r in stage]),
        "mean_elapsed_s": average([r["elapsed_s"] for r in rows]),
        "mean_cpu_s": average([r["cpu_s"] for r in rows]),
        "mean_duration_s": average([r["task_time_s"] for r in valid]),
        "duration_by_ball_count_s": {str(c): average([r["task_time_s"] for r in valid if r["ball_count"] == c])
                                     for c in range(1, 5)},
        "mean_lateral_slip_m_s": average([r["lateral_slip_rms_m_s"] for r in valid]),
        "mean_max_lateral_slip_m_s": average([r["lateral_slip_peak_m_s"] for r in valid]),
        "mean_max_wheel_frame_step_m": average([r["wheel_max_horizontal_frame_step_m"] for r in valid]),
        "approved_handoffs": len(handoffs),
        "handoff_means": {key: average([h[key] for h in handoffs if h[key] is not None]) for key in (
            "retreat_distance_m", "basket_distance_at_handoff_m", "turn_start_s", "turn_end_s",
            "turn_translation_overlap_s", "turn_forward_overlap_s", "first_forward_s",
            "first_forward_grasp_heading_error_deg", "final_runway_forward_heading_error_deg",
            "arm_deploy_s", "base_descent_s", "release_to_grasp_s", "rotation_bouts",
        )},
        "gait_bouts": len(bouts),
        "first_pair_sign_matches": sum(b["pair"] == b["sign_pair"] for b in bouts),
        "pair_changes": sum(b["pair_changes"] for b in bouts),
        "pair_transitions": sum(b["pairs_between"] for b in bouts),
        "first_swing_delay_std_s": float(np.std([b["first_swing_delay_s"] for b in bouts])) if bouts else None,
        "last_touchdown_timing_std_s": float(np.std(stops)) if stops else None,
        "failure_reasons": dict(Counter(r["reason"] or "geometric audit" for r in rows if not r["accepted"])),
    }


def reference_inputs(folder, row, context, *, select_window=False):
    episode = row["episode"]
    clip = load_clip(folder, episode)
    scene = json.loads((folder / str(episode) / "scene.json").read_text())
    n = len(clip["time"])
    q, dq = reference_joints(clip, slice(None), n)
    q, dq = torch.tensor(q, dtype=torch.float32), torch.tensor(dq, dtype=torch.float32)
    motion = q[:, :23].clone()
    wheels = list(ACTION_GROUPS["wheel"])
    motion[:, wheels] = dq[:, wheels]
    motion[:, -1] = q[:, -2:].mean(-1)
    motors = motion_to_motor23(motion, context.spec)
    last = torch.cat((torch.zeros_like(motors[:1]), motors[:-1]))
    tx = torch.as_tensor
    tcp = tx(clip["grasp_center_pose_actual_world"][:, :3], dtype=torch.float32)
    root = tx(np.column_stack((clip["base_pos"], clip["base_quat"], clip["base_lin_vel"],
                               clip["base_ang_vel"])), dtype=torch.float32)
    state = torch.cat((root, q, dq, tcp), dim=-1)
    obs = physical_observation(state, last, scene["floor_height"])
    order = row["task_order"]
    marks = [row["events"][str(ball)] for ball in order]
    frames = np.arange(n)
    task_seq = np.searchsorted([mark["retract_end"] for mark in marks[:-1]], frames, side="left")
    active = np.asarray(order)[task_seq]
    mode = tx(clip["task_mode_reference"].astype(bool))
    release = clip["ball_reference_positions"][[m["release"] for m in marks], order]
    ball = np.where(mode.numpy()[:, None], release[task_seq], clip["ball_reference_positions"][frames, active])
    task = torch.cat((quat_apply_inverse(root[:, 3:7], tx(ball, dtype=torch.float32) - root[:, :3]),
                      mode[:, None].float()), dim=-1)
    cmd = torch.cat((tx(clip["base_command_body"], dtype=torch.float32),
                     quat_apply_inverse(root[:, 3:7], tcp - root[:, :3])), dim=-1)
    if select_window:
        handoff = marks[0]["retract_end"]
        pick = frames[(frames >= handoff+1) & (frames <= handoff+200)]
    else:
        pick = frames[(np.abs(clip["base_command_body"][:, 2]) >= .12) & (frames % 4 == 0)]
    previous = (tx(pick)[:, None] + torch.arange(1-HISTORY_FRAMES, 1)).clamp_min(0)
    shared = shared_condition_features(context.decoder, obs[previous], task[pick], cmd[pick])
    future = (pick[:, None] + np.asarray(REFERENCE_OFFSETS)).clip(max=n-1)
    mask, stance = clip["contact_mask"].astype(bool), clip["contact_mask"][pick].astype(bool)
    codes = stance @ np.array([1, 2, 4, 8])
    support_history = mask[previous.numpy()].all((1, 2))
    bouts = swing_bouts(clip)
    t_start, t_stop = np.full(n, np.nan), np.full(n, np.nan)
    for bout in bouts:
        window = slice(bout["start"], bout["stop"])
        t_start[window] = bout["first_swing_delay_s"]
        if bout["last_touchdown_vs_turn_end_s"] is not None:
            t_stop[window] = bout["last_touchdown_vs_turn_end_s"]
    return {
        "inputs": shared, "episode": torch.full((len(pick),), episode),
        "frame": tx(pick), "target": tx(task_seq[pick]), "place": mode[pick],
        "yaw_sign": cmd[pick, 2].sign(), "stance": tx(codes), "stance_future": tx(mask[future]),
        "four_support_history": tx(support_history),
        "leg": tx(clip["leg_q"][future], dtype=torch.float32),
        "wheel": tx(clip["wheel_qd"][future], dtype=torch.float32),
        "arm": tx(clip["arm_q"][future], dtype=torch.float32),
        "base_twist": tx(clip["base_command_body"][future], dtype=torch.float32),
        "command": cmd[pick], "start_delay": tx(t_start[pick]), "stop_delay": tx(t_stop[pick]),
    }


def compare_pairs(data, a, b, dist):
    stance_a, stance_b = data["stance"][a], data["stance"][b]
    both_diagonal = ((stance_a == 9) | (stance_a == 6)) & ((stance_b == 9) | (stance_b == 6))
    onset, ending = [(data[key][a] - data[key][b]).abs() for key in ("start_delay", "stop_delay")]
    return {
        "pairs": len(a), "input_rms_median": float(dist.median()),
        "stance_disagreement": float((stance_a != stance_b).float().mean()),
        "both_diagonal_pairs": int(both_diagonal.sum()),
        "opposite_fraction_when_both_diagonal": (
            float((stance_a[both_diagonal] != stance_b[both_diagonal]).float().mean()) if both_diagonal.any() else None),
        "future_0_7s_leg_rms_rad": float((data["leg"][a]-data["leg"][b]).square().mean().sqrt()),
        "future_0_7s_wheel_rms_rad_s": float((data["wheel"][a]-data["wheel"][b]).square().mean().sqrt()),
        "future_0_7s_arm_rms_rad": float((data["arm"][a]-data["arm"][b]).square().mean().sqrt()),
        "future_0_7s_base_xy_rms_m_s": float(
            (data["base_twist"][a, :, :2]-data["base_twist"][b, :, :2]).square().mean().sqrt()),
        "future_0_7s_base_yaw_rms_rad_s": float(
            (data["base_twist"][a, :, 2]-data["base_twist"][b, :, 2]).square().mean().sqrt()),
        "future_0_7s_stance_disagreement": float(
            (data["stance_future"][a] != data["stance_future"][b]).any(-1).float().mean()),
        "start_delay_abs_difference_s": average(onset[onset.isfinite()].tolist()),
        "stop_delay_abs_difference_s": average(ending[ending.isfinite()].tolist()),
    }


def nearest(data, device, *, grounded_history=False):
    if grounded_history:
        data = {key: value[data["four_support_history"]] for key, value in data.items()}
    x = data["inputs"].to(device)
    norms = x.square().sum(-1)
    indices, distances = [], []
    for lo in range(0, len(x), 160):
        hi = lo + 160
        dist = norms[lo:hi, None] + norms[None] - 2*(x[lo:hi] @ x.T)
        keep = data["episode"][lo:hi, None] != data["episode"][None]
        for key in ("target", "place", "yaw_sign"):
            keep &= data[key][lo:hi, None] == data[key][None]
        best, which = dist.masked_fill(~keep.to(device), float("inf")).min(-1)
        indices.append(which.cpu())
        distances.append((best.cpu().clamp_min(0) / x.shape[1]).sqrt())
    d, j = torch.cat(distances), torch.cat(indices)
    a = torch.arange(len(d))
    bins = (0., .12, .24, .40, float("inf"))
    results = {}
    for low, high in zip(bins[:-1], bins[1:], strict=True):
        selected = (d >= low) & (d < high)
        if selected.any():
            results[f"{low:g}-{high:g}"] = compare_pairs(data, a[selected], j[selected], d[selected])
    selected = d.isfinite()
    return {"valid": compare_pairs(data, a[selected], j[selected], d[selected]), "bins": results}


def focus_pair(folder, episodes, context, *, archived_anchor=False):
    a, b = [reference_inputs(folder, episodes[e], context, select_window=True) for e in (588, 387)]
    raw = torch.cdist(a["inputs"], b["inputs"]) / np.sqrt(a["inputs"].shape[-1])
    # Rematch only close handoff times and the same local command direction.
    offset_a, offset_b = a["frame"] - a["frame"][0], b["frame"] - b["frame"][0]
    valid = ((offset_a[:, None] - offset_b).abs() <= 10)
    valid &= (a["command"][:, None, :3] - b["command"][None, :, :3]).abs().amax(-1) < .06
    # Anchored to the previous audit's roughly 1.4 s after switching,
    # with freedom to rematch the actual frames.
    valid &= (offset_a[:, None] >= 40) & (offset_a[:, None] <= 100)
    if archived_anchor:
        indices = [(a["frame"] == 1965).nonzero().item(), (b["frame"] == 1958).nonzero().item()]
    elif not valid.any():
        return None
    else:
        distances = raw.masked_fill(~valid, float("inf"))
        choice = int(distances.argmin())
        indices = divmod(choice, len(b["frame"]))
    i, j = indices
    pair_data = {key: torch.stack((a[key][i], b[key][j])) for key in a}
    stats = compare_pairs(pair_data, [0], [1], raw[i, j].reshape(1))
    return stats | {
        "frames_588_387": [int(a["frame"][i]), int(b["frame"][j])],
        "offset_s_588_387": [int(offset_a[i]+1)*DT, int(offset_b[j]+1)*DT],
        "command_588_387": [a["command"][i].tolist(), b["command"][j].tolist()],
        "stance_code_588_387": [int(a["stance"][i]), int(b["stance"][j])],
        "current_leg_difference_rad": float((a["leg"][i, 0]-b["leg"][j, 0]).square().mean().sqrt()),
    }


def figures(out, folders, data):
    for episode in FOCUS:
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, layout="constrained")
        for group in GROUPS:
            row = data[group][str(episode)]
            if not row["generated"]:
                continue
            tr = load_clip(folders[group], episode)
            marks = row["handoffs"][0]
            frame = marks["handoff_frame"]
            times = np.arange(len(tr["time"])) * DT - frame * DT
            use = (times >= -2.) & (np.arange(len(times)) <= marks["grasp_frame"])
            command = tr["base_command_body"]
            bound = np.asarray(tr["contact_mask"]).sum(-1)
            vals = [np.linalg.norm(command[:, :2], axis=-1), command[:, 2], tr["base_pos"][:, 2], bound]
            for ax, val in zip(axes, vals, strict=True):
                tag = group if row["accepted"] else group + " (rejected)"
                ax.plot(times[use], val[use], color=COLORS[group], label=tag, alpha=.83)
        for ax, label in zip(axes, ("Speed (m/s)", "Yaw rate (rad/s)", "Base height (m)", "Grounded wheels"), strict=True):
            ax.axvline(0, color=".45", lw=.7)
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0].legend()
        axes[-1].set_xlabel("Reference time after first-ball withdrawal (s)")
        fig.suptitle(f"Layout {episode} · first-to-second handoff")
        fig.savefig(out / f"handoff_{episode}.png", dpi=145)
        plt.close(fig)


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    folders = {"A": args.run / "baseline/A", "B": args.run / "paired/B", "C": args.run / "paired/C"}
    rows = {g: read_cases(folder) for g, folder in folders.items()}
    ids = set(rows["A"])
    assert len(ids) == 40 and all(set(group) == ids for group in rows.values())
    for case in ids:
        assert len({group[case]["layout"] for group in rows.values()}) == 1
    args.output.mkdir()
    common = [i for i in sorted(ids) if all(rows[g][i]["accepted"] for g in GROUPS)]
    data = {g: summarize_group(folders[g], rows[g]) for g in GROUPS}
    dump(args.output / "cases.json", data)
    dump(args.output / "summary.json", {
        "common_layouts": common, "all": {g: metrics(data[g], sorted(ids)) for g in GROUPS},
        "common": {g: metrics(data[g], common) for g in GROUPS},
    })
    figures(args.output, folders, data)

    scene = assets(args.controller)
    ref = rows["A"][588]["archived_reference"]
    lane = scene.open([Path(ref)], args.output / "normalization_scene.xml", [0, 2], with_tables=False)
    try:
        spec = lane.bank.execution_spec
    finally:
        lane.close()
    weights = torch.load(args.teacher, map_location="cpu", weights_only=True, mmap=True)["actor"]
    buffers = SimpleNamespace(**{key: weights["decoder." + key]
                                 for key in ("obs_center", "obs_scale", "task_scale", "command_scale")})
    context = SimpleNamespace(spec=spec, decoder=buffers)
    comparisons = {}
    for group in GROUPS:
        chunks = [reference_inputs(folders[group], rows[group][key], context) for key in common]
        joined = {key: torch.cat([r[key] for r in chunks]) for key in chunks[0]}
        comparisons[group] = nearest(joined, args.device)
        comparisons[group]["four_grounded_history"] = nearest(joined, args.device, grounded_history=True)
        comparisons[group]["focus_588_387"] = focus_pair(folders[group], rows[group], context)
    comparisons["A"]["focus_original_frame_offsets"] = focus_pair(
        folders["A"], rows["A"], context, archived_anchor=True,
    )
    dump(args.output / "neighbors.json", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "output", "controller", "teacher"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
