#!/usr/bin/env python3
"""Evaluate the M1 audit policies on archived physical states and live continuations."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from audit_m1_distillation import LABELS, load, load_models, policy_paths
from audit_m1_student_rotation import reference_turns
from m1_distillation_diagnostic_actors import DirectStudent
from m1_student_local_fit import render_comparison
from m1_student_local_physics import rollout, target_clearance
from summarize_m1_student_rotation import support

from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory, physical_observation
from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import (
    balanced_layouts, physical_evaluate, restore, restore_reward,
)
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import LatentStudent, load_teacher, warm_start_student
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking, healthy, motor_coordinates, open_lane, packed_inputs, physical_snapshot, query_teacher,
    tracking_offsets,
)
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_validity import PhysicsMonitor


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("archives", "fit", "extra", "tasks", "panel", "video", "posterior"))
    for name in ("controller", "clean", "teacher", "historical", "dynamic", "best", "final", "diagnosis", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--verification", type=Path, default=Path(
        "docs/results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--cpus", nargs="+", type=int, default=[0, 2, 4, 6])
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--steps", type=int, nargs="+", default=(500, 1500, 3000))
    p.add_argument("--candidate", default="C3000")
    p.add_argument("--candidate-checkpoint", type=Path)
    p.add_argument("--evaluation-output", type=Path)
    p.add_argument("--normal", type=Path)
    p.add_argument("--disturbed", type=Path)
    args = p.parse_args()
    args.states = dict(zip(("30499", "51162", "32728", "33662"),
                           (args.historical, args.dynamic, args.best, args.final), strict=True))
    return args


def panel(args, catalogue):
    persistent = load(args.best)["persistent_recovery"]
    by_id = {persistent["cases"][i]["case"]["id"]: persistent["cases"][i]["case"]
             for i in persistent["panel"]}
    previous = load(args.diagnosis / "cases.pt")
    indices = {case["id"] for case in previous["difficult"]}
    active = [case | {"cohort": "shared" if i in indices else "new"} for i, case in by_id.items()]
    controls = [case | {"cohort": "local_only"} for case in previous["difficult"] if case["id"] not in by_id]
    controls += [case | {"cohort": "normal_turn"} for case in previous["controls"]]
    all_cases = active + controls
    clips = {case["clip"] for case in all_cases}
    assert all(catalogue[c["clip"]]["split"] == "train" for c in all_cases)
    return all_cases, previous["reference_plan"], clips


def load_arm(args, teacher, identity, name, path):
    initial = LatentStudent(teacher).to(args.device)
    payload = load(path)
    if name.startswith("direct"):
        model = DirectStudent(initial).to(args.device)
        model.load_state_dict(payload["student"])
    elif name.startswith("decoder"):
        model = initial
        model.load_state_dict(payload["student"])
    else:
        model = initial
        warm_start_student(model, path, identity)
    if payload["identity"] != identity:
        raise ValueError("Wrong Teacher identity in offline audit")
    return model.eval()


def trained_path(args, name):
    for arm in ("decoder", "direct", "A", "B", "C", "D"):
        if name.startswith(arm):
            return args.output / arm / f"step_{int(name[len(arm):]):04d}.pt"
    return policy_paths(args)[name]


def condition(model, rows):
    return shared_condition_features(model.decoder, *(rows[k] for k in LABELS[:3]))


@torch.inference_mode()
def nearest(trace, fixed, model, args, *, mask=None):
    q = condition(model, {k: trace[k].to(args.device) for k in LABELS[:3]})
    best = q.new_full((len(q),), torch.inf)
    nearest_idx = torch.full((len(q),), -1, dtype=torch.long, device=q.device)
    for start in range(0, len(fixed["history"]), 2048):
        rows = slice(start, start + 2048)
        ref = condition(model, {k: fixed[k][rows].to(args.device) for k in LABELS[:3]})
        distances = torch.cdist(q, ref) / (q.shape[-1]**.5)
        if mask is not None:
            distances.masked_fill_(~mask[:, rows], torch.inf)
        values, ids = distances.min(-1)
        closest = values < best
        best[closest] = values[closest]
        nearest_idx[closest] = ids[closest] + start
    return best.cpu(), nearest_idx.cpu()


@torch.inference_mode()
def alias_audit(args, model, fixed):
    data = {k: torch.cat([rows[k] for rows in fixed["train"].values()]) for k in
            next(iter(fixed["train"].values()))}
    planned = fixed["plans"]["pair"][data["clip"], data["frame"]]
    valid = (planned >= 0) & (data["command"][:, 2].abs() >= .18) & (data["command"][:, :2].norm(dim=-1) < .07)
    data = {k: v[valid] for k, v in data.items()}
    planned = planned[valid]
    groups = {"empty": data["task"][:, 3] < .5,
              "carry_entry": (data["task"][:, 3] >= .5) & data["first_swing"],
              "carry_other": (data["task"][:, 3] >= .5) & ~data["first_swing"],
              "student_recovery": (data["snapshot_id"] >= 0) & (data["source"] == 1)}
    stats = {}
    for name, selected in groups.items():
        ids = selected.nonzero().flatten()
        if len(ids) > 768:
            ids = ids[torch.linspace(0, len(ids)-1, 768).long()]
        query = {k: v[ids] for k, v in data.items()}
        cmd, c = query["command"][:, 2, None], data["command"][None, :, 2]
        eligible = ((data["clip"][None] != query["clip"][:, None]) &
                    ((c - cmd).abs() <= .08) & (c.sign() == cmd.sign()) &
                    ((data["task"][None, :, 3] > .5) == (query["task"][:, None, 3] > .5)))
        distance, idx = nearest(query, data, model, args, mask=eligible.to(args.device))
        delta = query["teacher_motion"] - data["teacher_motion"][idx]
        leg = delta[:, list(ACTION_GROUPS["leg"])].square().mean(-1).sqrt()
        latent = (query["teacher_latent"] - data["teacher_latent"][idx]).square().mean(-1).sqrt()
        opposite = planned[ids] != planned[idx]
        stats[name] = {"queries": len(ids), "bins": {}, "examples": []}
        for threshold in (.02, .05, .10):
            close = distance <= threshold
            split = close & opposite
            stats[name]["bins"][str(threshold)] = {
                "close": int(close.sum()), "opposite": int(split.sum()),
                "opposite_leg_ge_05": int((split & (leg >= .05)).sum()),
                "leg_median_same": float(leg[close & ~opposite].median()) if (close & ~opposite).any() else None,
                "leg_median_opposite": float(leg[split].median()) if split.any() else None,
            }
        worst = torch.where((distance <= .05) & opposite, leg, 0.).argsort(descending=True)[:10]
        for j in worst.tolist():
            if leg[j] <= 0 or not opposite[j] or distance[j] > .05:
                continue
            k = int(idx[j])
            stats[name]["examples"].append({
                "distance_rms": float(distance[j]), "leg_rmse": float(leg[j]), "latent_rmse": float(latent[j]),
                "wheel_rmse": float(delta[j, list(ACTION_GROUPS["wheel"])].square().mean().sqrt()),
                "arm_rmse": float(delta[j, list(ACTION_GROUPS["arm"])].square().mean().sqrt()),
                "query_clip_frame_ball_pair": [int(query[v][j]) for v in ("clip", "frame", "target")] + [int(planned[ids[j]])],
                "neighbor_clip_frame_ball_pair": [int(data[v][k]) for v in ("clip", "frame", "target")] + [int(planned[k])],
            })
    return {"candidate_rows": len(planned), "groups": stats}


def changed_case(case, snapshot):
    copied = {k: v for k, v in case.items() if k not in ("first_z", "first_motion", "first_command", "contacts")}

    frame = int(snapshot["frame"][0])
    return copied | {"snapshot": {k: v for k, v in snapshot.items() if k != "audit_warmstart"},
                     "frame": frame, "score_first": max(frame, case["score_first"])}


def outcome(metrics):
    return metrics["completed"] and metrics["first_swing_success"]


@torch.inference_mode()
def closures(args, original, catalogue, teacher, models, recovery, cases, plan, fixed, out):
    summaries, detailed = {}, {}
    for name, model in models.items():
        test = torch.is_tensor(plan) and name in {"teacher", "30499", "33662", "local_A"}
        reruns, captures = rollout(args, original, catalogue, cases, plan, teacher, model, recovery,
                                   out / f"{name}.xml", detail=True, audit_capture=(15, 35, 55, 75, 95, 115, 145, 175) if test else ())
        summaries[name], detailed[name] = {}, {}
        for case, (m, trace) in zip(cases, reruns, strict=True):
            i = str(case["id"])
            data = fixed["train"]["recovery"]
            distance, ids = nearest(trace, data, model or teacher, args)
            timing = {"start": 0, "last": len(distance) - 1}
            if len(distance) > 50:
                timing["one_second"] = 50
            first = (trace["reference_frame"] >= case["swing_last"]).nonzero().flatten()
            if len(first):
                timing["after_first_swing"] = int(first[0])
            summaries[name][i] = m | {"cohort": case["cohort"], "episode": case["episode"],
                                       "nearest": {tag: {"rms": float(distance[t]),
                                                         "tick": t, "case_id": int(data["snapshot_id"][ids[t]])}
                                                   for tag, t in timing.items()}}
            detailed[name][i] = trace
        if test:
            diagnose_distribution(args, original, catalogue, teacher, model, recovery, cases, plan,
                                  reruns, captures, out, name)
        print("physics", name, sum(outcome(r) for r in summaries[name].values()), flush=True)
    return summaries, detailed


@torch.inference_mode()
def diagnose_distribution(args, original, catalogue, teacher, model, recovery, cases, plan,
                          live, captures, out, name):
    pairs = []
    measured = []
    for i, ((_, trace), saved) in enumerate(zip(live, captures, strict=True)):
        for t, snap in saved.items():
            if t >= len(trace["reference_frame"]) or not trace["valid"][t] or len(trace["reference_frame"]) - t < 5:
                continue
            case = changed_case(cases[i], snap)
            if case["turn_last"] - case["frame"] < 25:
                continue
            state = trace["robot_state"][t]
            tracking = trace["tracking"][t]
            contact = trace["wheel_contact"][t]
            yaw = trace["command"][t, 2]
            if name == "teacher":
                quality = "teacher_own"
            elif tracking[0] >= .18 or tracking[1] >= .32 or tracking[2] >= .15:
                quality = "severe"
            elif abs(yaw) >= .18 and contact.all() and abs(state[12]) < .7 * abs(yaw):
                quality = "drag"
            elif (trace["executed_motion"][t, list(ACTION_GROUPS["leg"])] -
                  trace["teacher_motion"][t, list(ACTION_GROUPS["leg"])]).square().mean().sqrt() >= .06:
                quality = "action_deviation"
            else:
                quality = "student_near"
            pairs.append((i, t, quality, case, snap["audit_warmstart"]))
    if not pairs:
        return
    for start in range(0, len(pairs), 16):
        subset = pairs[start:start+16]
        routed = [x[3] for x in subset]
        teacher_runs, _ = rollout(args, original, catalogue, routed, plan, teacher, None, recovery,
                                  out / f"takeover_{name}.xml", detail=True)
        for (i, t, quality, case, warm), (m, _) in zip(subset, teacher_runs, strict=True):
            measured.append({"source_case": cases[i]["id"], "tick": t, "class": quality,
                             "xy_yaw_tcp": live[i][1]["tracking"][t].tolist(),
                             "teacher_remainder": m,
                             "teacher_motion_recovered": (m["reached_end"] and m["alternations"] >= 2
                                                          and m["yaw_rate_rmse_complete"] <= .16)})
    # Keep the live prefix fixed. Replay the same policy after the capture with and without warmstart.
    comparison = [x for x in pairs if x[1] == 15][:6]
    checks = []
    if comparison:
        jobs = [x[3] for x in comparison]
        for preserve in (False, True):
            use = [x[3] | {"audit_warmstart": x[4]} for x in comparison] if preserve else jobs
            repeated, _ = rollout(args, original, catalogue, use, plan, teacher, model, recovery,
                                  out / f"warm_{name}_{int(preserve)}.xml", detail=True)
            for (i, t, _, _, warm), (metrics, replay) in zip(comparison, repeated, strict=True):
                reference = live[i][1]
                n = min(len(reference["qpos"]) - t, len(replay["qpos"]), 50)
                dif = {key: float((reference[key][t:t+n] - replay[key][:n]).abs().amax())
                       for key in ("qpos", "qvel")}
                checks.append({"case": cases[i]["id"], "warmstart_copied": preserve, "ticks_compared": n,
                               "initial_warmstart_abs_max": float(warm.abs().max()),
                               "first_action_max_abs": float((reference["executed_motion"][t] -
                                                             replay["executed_motion"][0]).abs().max()),
                               "first_teacher_latent_max_abs": float((reference["teacher_latent"][t] -
                                                                       replay["teacher_latent"][0]).abs().max()),
                               "first_contacts_equal": bool(torch.equal(reference["wheel_contact"][t],
                                                                       replay["wheel_contact"][0])),
                               "native_continuation": live[i][0], "replayed_window": metrics,
                               "physical_drift_max_abs": dif})
    write_json(out / f"recoverability_{name}.json", {"branches": measured, "continuation": checks})


@torch.inference_mode()
def contract_check(args, original, catalogue, teacher, model, cases, out):
    with closing(open_lane(args, original, catalogue, out / "contract.xml", len(cases))) as lane:
        snap = {k: torch.cat([case["snapshot"][k] for case in cases]) for k in cases[0]["snapshot"]}
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        restore(lane, lane.rows, snap, history=history)
        restore_reward(reward, lane.rows, snap)
        lane.controls.copy_(snap["controls"])
        lane.io.write_control(lane.controls)
        old = history.window.clone()
        state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
        expected = physical_observation(state, lane.last, lane.bank.signature[1])
        torch.testing.assert_close(inputs[0][:, :-1].cpu(), old[:, 1:], rtol=0, atol=0)
        torch.testing.assert_close(inputs[0][:, -1].cpu(), expected, rtol=0, atol=0)
        z, labels = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
        injection = model.decoder.motion(model.decoder.logits(*inputs[:3], z.to(args.device))).cpu()
        injection = reference_gripper_motion(injection, lane.bank, clip, frame, gate)
        torch.testing.assert_close(injection, labels, rtol=0, atol=1e-6)
        for key, values in (("first_z", z), ("first_motion", labels), ("first_command", inputs[2].cpu())):
            torch.testing.assert_close(values, torch.cat([case[key] for case in cases]), rtol=0,
                                       atol=5e-5 if key != "first_command" else 1e-6)
        student = reference_gripper_motion(model(*inputs[:3])[1].cpu(), lane.bank, clip, frame, gate)
        motor = motion_to_motor23(student, lane.bank.execution_spec)
        center, scale = motor_coordinates(lane.bank.execution_spec)
        expected_motor = center + scale * motor
        lane.step(motor)
        actual = lane.controls[:, lane.motors]
        expected_motor = torch.cat((expected_motor, expected_motor[:, -1:]), -1)
        torch.testing.assert_close(actual, expected_motor, rtol=0, atol=3e-6)
        write_json(out / "execution_contract.json", {"rows": len(cases), "condition_width": 790,
            "teacher_injected_motion_max_abs": float((injection-labels).abs().max()),
            "actuator_control_max_abs": float((actual-expected_motor).abs().max()),
            "first_label_max_abs": float((labels-torch.cat([case["first_motion"] for case in cases])).abs().max()),
            "condition_current_and_shift_bit_exact": True, "history_frames": list(inputs[0].shape[1:])})


@torch.inference_mode()
def phase_trials(args, original, catalogue, teacher, models, recovery, excluded, out):
    entries = load(args.dynamic)["student_rsi"]["entries"][0]
    jobs = []
    chosen = set(excluded)
    for phase in (0, 2, 3, 4, 6, 7):
        candidates = [(i, c) for i, c in entries.items() if c["phase"] == phase and c["clip"] not in chosen
                      and bool(c["snapshot"]["history_ready"][0]) and
                      (phase != 0 or float(c["first_command"][0, :2].norm()) >= .12)
                      and (phase != 4 or bool(c["snapshot"]["gate"][0, ASSIST_ACTIVE]))]
        if not candidates:
            continue
        for i, case in candidates[:2]:
            chosen.add(case["clip"])
            jobs.append(case | {"id": i, "episode": catalogue[case["clip"]]["episode_id"]})
    with closing(open_lane(args, original, catalogue, out / "phase.xml", 1)) as lane:
        return {name: [phase_branch(args, lane, teacher, model, recovery, job) for job in jobs]
                for name, model in models.items()}


@torch.inference_mode()
def phase_branch(args, lane, teacher, model, recovery, job):
    history = ObservationHistory(1)
    reward = ReferenceTrackingReward(lane)
    severe = SevereTracking(lane, **recovery)
    monitor = PhysicsMonitor(lane)
    snap = job["snapshot"]
    restore(lane, lane.rows, snap, history=history)
    restore_reward(reward, lane.rows, snap)
    lane.controls.copy_(snap["controls"])
    lane.io.write_control(lane.controls)
    trace = []
    reached = False
    stopped = None
    for tick in range(125):
        state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
        z, t = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
        if tick == 0:
            torch.testing.assert_close(t, job["first_motion"], rtol=0, atol=5e-5)
        choice = (t if model is None else reference_gripper_motion(model(*inputs[:3])[1].cpu(),
                                                                   lane.bank, clip, frame, gate))
        command = inputs[2].cpu()
        tracking = tracking_offsets(lane.bank, state, clip, frame)
        trace.append({"frame": int(frame[0]), "xy_yaw_tcp": tracking[0].tolist(), "command": command[0].tolist(),
                      "leg_rmse": float((t[:, list(ACTION_GROUPS["leg"])] -
                                          choice[:, list(ACTION_GROUPS["leg"])]).square().mean().sqrt())})
        native = monitor.before()
        follow, rf, done, switch, events, _ = lane.step(motion_to_motor23(choice, lane.bank.execution_spec))
        warn, reset = monitor.after(native)
        valid = healthy(lane, follow) & ~warn & ~reset
        failure = model is not None and bool(severe.observe(lane, state, follow, clip, rf, gate, done, switch, valid)[0])
        reached |= bool((switch | events[1] | events[3] | (lane.gate[:, ASSIST_ACTIVE] > gate[:, ASSIST_ACTIVE]))[0])
        if not valid[0] or failure or done[0] or switch[0]:
            stopped = "invalid" if not valid[0] else "severe" if failure else "done" if done[0] else "switch"
            break
    return {"case": job["id"], "episode": job["episode"], "target": job["target"], "phase": job["phase"],
            "steps": len(trace), "reference_progress": trace[-1]["frame"]-trace[0]["frame"],
            "task_event": reached, "stop": stopped, "trace": trace}


def target_height_probe(args, models, bank):
    from supermimic.sugarv2.command_latent_data import digest

    reference = load(args.best)["persistent_recovery"]["import_reference"]
    if digest(reference["path"]) != reference["sha256"]:
        raise ValueError("Archived raw Recovery Replay rows changed")
    bundle = load(reference["path"])
    values = {}
    for item in bundle["initial"]:
        case = item["case"]
        turning = []
        for source, rows in enumerate(item["rows"]):
            select = rows["first_swing"] & (rows["planned_contact"].sum(-1) == 2)
            if not select.any():
                continue
            state, planned = rows["robot_state"][select], rows["planned_contact"][select]
            target = target_clearance(state, rows["teacher_motion"][select], bank)[~planned]
            for name, model in models.items():
                if model is None:
                    continue
                with torch.inference_mode():
                    features = [rows[k][select].to(args.device) for k in LABELS[:3]]
                    motion = model(*features)[1].cpu()
                    height = target_clearance(state, motion, bank)[~planned]
                turning.append({"policy": name, "source": source, "rows": int(select.sum()),
                                "teacher_mean_mm": 1000*float(target.mean()),
                                "student_mean_mm": 1000*float(height.mean()),
                                "clearance_rmse_mm": 1000*float((height-target).square().mean().sqrt()),
                                "student_below_zero_fraction": float((height <= 0).float().mean())})
        values[str(case["id"])] = turning
    return values


@torch.inference_mode()
def posterior_counterfactual(args, teacher, reference_plan, out):
    """Swap only real archived future features while freezing the query Condition."""
    from supermimic.sugarv2.command_latent_data import digest

    parts = []
    rng = torch.Generator().manual_seed(args.seed)
    keys = (*LABELS, "future", "clip", "frame")
    for directory in (args.normal, args.disturbed):
        if directory is None:
            raise ValueError("The posterior probe needs verified normal and perturbed expert roots")
        manifest = json.loads((directory / "manifest.json").read_text())
        for shard in manifest["train"]["shards"]:
            path = directory / shard["file"]
            if digest(path) != shard["sha256"]:
                raise ValueError("Expert shard differs from its manifest")
            rows = load(path)
            pair = reference_plan[rows["clip"], rows["frame"]]
            cmd = rows["command"]
            eligible = ((pair >= 0) & (cmd[:, 2].abs() >= .18) &
                        (cmd[:, :2].norm(dim=-1) <= .07)).nonzero().flatten()
            ids = eligible[torch.randperm(len(eligible), generator=rng)[:max(96, shard["rows"] // 8)]]
            if len(ids):
                parts.append({k: rows[k][ids] for k in keys} | {"pair": pair[ids]})
    data = {k: torch.cat([r[k] for r in parts]) for k in parts[0]}
    order = torch.randperm(len(data["history"]), generator=rng)[:1200]
    probe = {k: v[order] for k, v in data.items()}
    cmd, ref_cmd = probe["command"][:, 2, None], data["command"][None, :, 2]
    allowed = ((probe["clip"][:, None] != data["clip"][None]) &
               (probe["pair"][:, None] != data["pair"][None]) &
               ((probe["task"][:, None, 3] > .5) == (data["task"][None, :, 3] > .5)) &
               ((cmd-ref_cmd).abs() <= .08) & (cmd.sign() == ref_cmd.sign()))
    distances, matches = nearest(probe, data, teacher, args, mask=allowed.to(args.device))
    legs = list(ACTION_GROUPS["leg"])
    actual_diff = (probe["teacher_motion"][:, legs]-data["teacher_motion"][matches][:, legs]).square().mean(-1).sqrt()
    tight = ((distances <= .08) & (actual_diff >= .05)).nonzero().flatten()
    feasible = (distances.isfinite() & (actual_diff >= .05)).nonzero().flatten()
    # A broader matched real reference is useful for mechanism sensitivity
    # when no tightly matched expert pair is available.
    picked = feasible[distances[feasible].argsort()[:32]]
    result = []
    for i in picked.tolist():
        j = int(matches[i])
        inputs = tuple(probe[k][i:i+1].to(args.device) for k in LABELS[:3])
        f0 = probe["future"][i:i+1].to(args.device)
        f1 = data["future"][j:j+1].to(args.device)
        selected = f0.clone().reshape(1, 10, 56)
        selected[:, 1:, :24] = f1.reshape(1, 10, 56)[:, 1:, :24]
        motions = [teacher.decoder(*inputs, teacher.encode_posterior(*inputs, f, sample=False)[2])[:, legs]
                   for f in (f0, f1, selected.flatten(1))]
        expected = probe["teacher_motion"][i:i+1, legs].to(args.device)
        torch.testing.assert_close(motions[0], expected, rtol=0, atol=5e-5)
        rmse = lambda a,b: float((a-b).square().mean().sqrt())
        result.append({"query": [int(probe[k][i]) for k in ("clip", "frame")],
                       "other": [int(data[k][j]) for k in ("clip", "frame")],
                       "condition_rms": float(distances[i]), "original_label_leg_rmse": float(actual_diff[i]),
                       "all_future_swap_leg_rmse": rmse(motions[0], motions[1]),
                       "later_reference_legs_only_swap_rmse": rmse(motions[0], motions[2])})
    write_json(out / "posterior_swap.json", {"expert_candidates": len(data["history"]),
               "queries": len(order), "tight_pairs_up_to_08": len(tight),
               "eligible_different_labels": len(feasible), "selected_real_pairs": result})


def run_full(args, original, teacher, model, recovery, out):
    dev = balanced_layouts(args.clean, "validation", 5, args.seed)
    results = []
    for i in range(0, 20, 10):
        folder = out / f"birth_{i}"
        folder.mkdir()
        results.extend(physical_evaluate(original, model, None, dev[i:i+10], args.cpus, folder,
            11100, reference_gripper=True, student_policy=True, oracle_gripper=True,
            student_recovery=recovery))
    write_json(out / "birth20.json", {"policy": args.candidate, "scenes": results})


def main():
    args = parse()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.evaluation_output or args.output / f"physics_{args.stage}"
    out.mkdir()
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    original = assets(args.controller)
    with closing(open_lane(args, original, catalogue, out / "assets.xml", 1)) as lane:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        recovery = load(args.historical.with_name("student.pt"))["recovery"]
        bank = lane.bank
    cases, plan, excluded = panel(args, catalogue)
    if args.stage == "posterior":
        fixed = load(args.output / "fixed.pt")
        posterior_counterfactual(args, teacher, fixed["plans"]["pair"], out)
        return
    if args.stage in ("tasks", "panel"):
        path = args.candidate_checkpoint or trained_path(args, args.candidate)
        chosen = load_arm(args, teacher, identity, args.candidate, path)
        if args.stage == "tasks":
            run_full(args, original, teacher, chosen, recovery, out)
        else:
            measures, _ = rollout(args, original, catalogue, cases, plan, teacher, chosen, recovery,
                                  out / "panel.xml")
            rows = {str(case["id"]): m | {"cohort": case["cohort"], "episode": case["episode"]}
                    for case, (m, _) in zip(cases, measures, strict=True)}
            write_json(out / "panel.json", {"policy":args.candidate, "cases":rows})
        return
    if args.stage in ("archives", "video"):
        models = {"teacher": None} | load_models(args, teacher, identity)
    else:
        names = [f"{arm}{step}" for arm in (args.arms or (("A", "B", "C") if args.stage == "fit" else
                                                         ("D", "decoder", "direct"))) for step in args.steps]
        models = {name: load_arm(args, teacher, identity, name, trained_path(args, name)) for name in names}
    if args.stage == "video":
        render_audit_video(args, original, catalogue, teacher, identity, recovery, cases, plan, out)
        return
    fixed = load(args.output / "fixed.pt")
    summary, details = closures(args, original, catalogue, teacher, models, recovery, cases, plan, fixed, out)
    write_json(out / "panel.json", summary)
    write_json(out / "target_height.json", target_height_probe(args, models, bank))
    if args.stage == "archives":
        contract_check(args, original, catalogue, teacher, models["30499"], cases, out)
        write_json(out / "neighbors.json", alias_audit(args, models["30499"], fixed))
    phase_models = models if args.stage != "fit" else {k: v for k, v in models.items() if k.endswith("3000")}
    write_json(out / "phases.json", phase_trials(args, original, catalogue, teacher, phase_models, recovery, excluded, out))
    chosen = "33662" if args.stage == "archives" else next(reversed(models))
    case = next(c for c in cases if c["id"] == 127751)
    key = str(case["id"])
    trace = details[chosen][key]
    heights_t = target_clearance(trace["robot_state"], trace["teacher_motion"], bank)
    heights_s = target_clearance(trace["robot_state"], trace["executed_motion"], bank)
    np.savez_compressed(out / "frame_trace.npz", **{k: trace[k].numpy() for k in (
        "reference_frame", "reference_clip", "phase", "ball_index", "valid", "command", "tracking",
        "teacher_latent", "teacher_motion", "executed_latent", "executed_motion", "wheel_contact",
        "wheel_clearance", "planned_contact")}, teacher_target_clearance=heights_t.numpy(),
        student_target_clearance=heights_s.numpy())
    if args.stage == "archives":
        render_audit_video(args, original, catalogue, teacher, identity, recovery, cases, plan, out)


def render_audit_video(args, original, catalogue, teacher, identity, recovery, cases, plan, out):
    case = next(c for c in cases if c["id"] == 127751)
    physical = {}
    for label, name in (("Final33662", "33662"), ("LocalA", "local_A")):
        model = load_arm(args, teacher, identity, name, policy_paths(args)[name])
        scene = out / "video_scene.xml"
        [sample], _ = rollout(args, original, catalogue, [case], plan, teacher, model, recovery, scene,
                              detail=True)
        physical[label] = sample
    render_comparison(out, case, physical, scene, names=("Final33662", "LocalA"),
                      filename="same_state.mp4")


if __name__ == "__main__":
    main()
