"""Cross-score physical and synthetic motion using exact admitted V9 commands."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from expert_bank_admission import validate_manifest
from reference_source import TOOL_DIR, aligned_source
from validate_phase_invariant_tracking import DT, GAMMA, config, synthetic_state, write_csv


def audit(args):
    from mjlab.utils.lab_api.math import matrix_from_quat
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.motion_estimator import exp
    from go2w_supermimic.core.phase_invariant_tracking import (
        PhaseWindows, WINDOW_LOSSES, body_losses, motion_features,
    )
    from go2w_supermimic.core.reference_tracking import (
        COMMAND, ReferenceBank, failure_cost, reference_error_step, tracking_regularizers, tracking_reward,
    )

    historic = [torch.load(args.audit / f"{name}.pt", map_location="cpu", weights_only=True) for name in ("v8", "v9")]
    default, limits = (historic[1]["constants"][key] for key in ("default_q", "limits"))
    bank = ReferenceBank.load(args.bank, default, "cpu")
    old, previous, cfg = config("_huber"), config("_phase_invariant"), json.loads(args.config.read_text())
    matchers = (PhaseWindows(bank, previous, DT), PhaseWindows(bank, cfg, DT))
    matcher = matchers[1]
    bank.configure_episodes(cfg, "C", matcher.horizon, DT)
    commands = bank.commands
    weights = GAMMA ** matcher.frames
    rows, synthetic, missing = [], [], Counter()

    def score_motion(values, ids, starts, penalty=0., continuity=True):
        result, phases = [], []
        for search in matchers:
            cursor = None
            costs, selected = [], []
            for index, start in enumerate(starts):
                if continuity and search.cycle_mode and index:
                    period = search.cycle_period[ids]
                    first = search.cycle_start[ids]
                    in_cycle = (phase >= first) & (phase < first + period)
                    cursor = torch.where(in_cycle, search.project(ids, phase, start-starts[index-1]), -1)
                cost, phase = search.loss(values[index], ids, start.expand_as(ids),
                                          weights.expand(len(ids), -1), cursor)
                costs.append(cost)
                selected.append(phase)
            terms = torch.stack(costs).mean((0, 1)) / weights.sum()
            phases.append(torch.stack(selected))
            result.append(terms)
        return result, phases

    def physical(label, idx, state, delta, *, ref_frame=0, start_tick=60, valid_count=None,
                 pose=None, center=None, contact=None, action=None, previous_action=None):
        """State t is measured after delta t. Window scoring uses the same absolute command clock."""
        n = min(len(state), len(delta), int(bank.lengths[idx]) - ref_frame - 1)
        if valid_count is not None:
            n = min(n, int(valid_count))
        state, delta = state[:n], delta[:n]
        if n < start_tick + matcher.horizon:
            missing[label + ":insufficient_valid_frames"] += 1
            return
        ref = bank.data[idx, ref_frame:ref_frame+n+1]
        errors = []
        for objective in (previous, cfg):
            error = delta.new_zeros((1, 3))
            values = []
            for t in range(n):
                error = reference_error_step(error, delta[t:t+1], ref[t:t+1], ref[t+1:t+2], DT,
                                             objective["reference_error_tau"],
                                             ideal_command=objective.get("ideal_body_command", False))
                values.append(error)
            errors.append(torch.cat(values))
        # Same overlapping, regularly strided starts for each objective and
        # rollout. Keep no frames from a reset or from beyond the reference.
        times = torch.arange(start_tick, n - matcher.horizon + 1, 8)
        frames = times[:, None] + matcher.frames
        target = ref[1:][frames]
        rates = []
        regs = 0.
        if action is not None:
            components = tracking_regularizers(state[frames], action[frames], previous_action[frames], default, limits)
            regs = sum(cfg["regularization"][k] * x for k, x in components.items())
        sustained = motion_features(state[frames])[:, None]
        terms, phases = score_motion(sustained, torch.tensor([idx]), times + ref_frame + 1)
        for objective, error, legs in zip((previous, cfg), errors, terms):
            body, _ = body_losses(state[frames], target, error[frames], objective)
            weighted = 1. - regs - sum(objective["weights"][key] * value for key, value in body.items())
            rates.append(float((weighted * weights).mean(0).sum()/weights.sum()
                               - sum(objective["weights"][key] * value for key, value in zip(WINDOW_LOSSES, legs))))
        fixed = None
        if pose is not None and center is not None and contact is not None:
            body, _ = tracking_reward(state[frames], pose[frames], pose[0], target, default,
                                      wheel_centers=center[frames], contact_probability=contact[frames], config=old,
                                      reference_error=errors[0][frames])
            fixed = float(((body-regs)*weights).mean(0).sum()/weights.sum())
        motion_id = bank.motion_ids[idx]
        period = int(matcher.cycle_period[idx])
        drift = None
        if period:
            phases = phases[1][:, 0]
            in_cycle = (phases >= matcher.cycle_start[idx]) & (phases < matcher.cycle_start[idx]+period)
            overlap = in_cycle[1:] & in_cycle[:-1]
            if overlap.any():
                jump = (phases.diff() - times.diff()).remainder(period)
                drift = float(torch.minimum(jump, period-jump)[overlap].float().max())
        rows.append(dict(policy=label, motion_id=motion_id, mode="physical", **dict(zip(("vx", "vy", "wz"), commands[idx].tolist())),
                         huber=fixed, previous_phase_invariant=rates[0], expert_phase_invariant=rates[1],
                         cycle_frames=period, max_overlap_phase_error_frames=drift,
                         reference_windows=len(times), action_penalty_included=action is not None,
                         **{name: float(value) for name, value in zip(WINDOW_LOSSES, terms[1])}))

    for label, archive in zip(("V8_physical", "V9_huber_physical"), historic):
        data = archive["data"]
        for col, command in enumerate(archive["command"][:26]):
            idx = bank.lookup_table.get(tuple(command.tolist()))
            if idx is None:
                missing[label + ":command_not_admitted"] += 1
                continue
            for mode, measured in ((label, col), ("real_standing", col % 2)):
                if mode == "real_standing" and label != "V9_huber_physical":
                    continue
                valid = data["valid"][:, measured].reshape(-1).cumprod(0).sum()
                physical(mode, idx, data["next_state"][:, measured], data["delta"][:, measured],
                         valid_count=valid, pose=data["next_pose"][:, measured], center=data["centers"][:, measured],
                         contact=data["contact"][:, measured], action=data["action"][:, measured],
                         previous_action=data["previous"][:, measured])

    def from_physics(record):
        position, quat = (torch.as_tensor(record[key], dtype=torch.float32) for key in ("base_pos", "base_quat"))
        rotation = matrix_from_quat(quat)
        to_body = rotation.transpose(-1, -2)
        gravity = to_body @ position.new_tensor([0., 0., -1.])
        velocities = [(torch.as_tensor(record[key], dtype=torch.float32)[:, None] @ rotation).squeeze(1)
                      for key in ("base_lin_vel", "base_ang_vel")]
        q, qd, wheels = (torch.as_tensor(record[key], dtype=torch.float32) for key in ("leg_q", "leg_qd", "wheel_qd"))
        state = torch.cat((position[:, 2:3], gravity, *velocities, q-default, qd, wheels), -1)
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        pose = torch.cat((position[:, :2], yaw[:, None]), -1)
        center = (torch.as_tensor(record["wheel_center"], dtype=torch.float32) - position[:, None]) @ rotation
        contact = torch.as_tensor(record["contact_mask"], dtype=torch.float32)
        return state[1:], pose_delta(pose[:-1], pose[1:]), pose[1:], center[1:], contact[1:]

    scored_native = set()
    for idx, item in enumerate(args.manifest["motions"]):
        name = item["motion_id"]
        if item["motion_category"] == "forward_backward" and round(abs(float(commands[idx, 0]))*100) not in (1, 5, 10, 30, 50, 75, 100):
            continue
        rollout = Path(item["validation"]["report"]).parent / "rollouts" / f"{name}.npz"
        source = item["source"]
        for label, path in (("validated_v9_rollout", rollout),
                            ("MPC_WBC_physical", Path(source["original_trajectory"]) if "original_trajectory" in source else None)):
            if path is None or not path.is_file():
                if path is not None:
                    missing[label + ":no_saved_rollout"] += 1
                continue
            with np.load(path, allow_pickle=False) as data:
                state, delta, pose, center, contact = from_physics(data)
                action = torch.as_tensor(data["action"], dtype=torch.float32) if "action" in data else None
                if label == "MPC_WBC_physical":
                    # Native logs retain their original pre/post capture. Use
                    # the admitted converted clip's aligned physical samples.
                    with np.load(args.bank / item["file_path"], allow_pickle=False) as converted:
                        record = dict(converted)
                    record["wheel_center"] = record["wheel_center_fk"]
                    state, delta, pose, center, contact = from_physics(record)
                    scored_native.add((idx, path))
                physical(label, idx, state, delta, pose=pose, center=center, contact=contact,
                         action=action[1:] if action is not None else None,
                         previous_action=action[:-1] if action is not None else None)

    for root in args.native_bank:
        manifest = json.loads((root / "manifest.json").read_text())
        for item in manifest["motions"]:
            command = torch.tensor(item["nominal_command"], dtype=torch.float32)
            idx = bank.lookup_table.get(tuple(command.tolist()))
            if idx is None:
                missing["MPC_WBC_physical:command_not_admitted"] += 1
                continue
            source = Path(item["source"]["original_trajectory"])
            if (idx, source) in scored_native:
                continue
            with np.load(root / item["file_path"], allow_pickle=False) as captured:
                record = dict(captured)
            record["wheel_center"] = record["wheel_center_fk"]
            state, delta, pose, center, contact = from_physics(record)
            physical("MPC_WBC_physical", idx, state, delta, pose=pose, center=center, contact=contact)
            scored_native.add((idx, source))

    for label, telemetry in args.policy_telemetry:
        with np.load(telemetry) as saved:
            values, states = saved["values"], saved["physical"]
            for col, (command, envelope, end) in enumerate(zip(saved["commands"], saved["envelope"], saved["first_done"])):
                if envelope:
                    continue
                idx = bank.lookup_table.get(tuple(command.tolist()))
                if idx is None:
                    missing[label + ":command_not_admitted"] += 1
                    continue
                # Compare the fixed-command steady portion with only reference
                # plateau windows. Wheel rates are finite differences of recorded
                # wheel angles, whose source is the closed-loop simulator.
                mask = (bank.data[idx, :, COMMAND] - commands[idx]).abs().amax(-1) <= 1.e-6
                plateau = torch.where(mask & (torch.arange(len(mask)) < bank.lengths[idx]))[0]
                if len(plateau) <= matcher.horizon:
                    continue
                first = int(plateau[0])
                count = max(0, min(int(end)-50, len(plateau)))
                series = torch.tensor(values[49:50+count, col])
                actual = torch.tensor(states[49:50+count, col])
                if count < matcher.horizon:
                    missing[label + ":insufficient_valid_frames"] += 1
                    continue
                zeros = actual.new_zeros((count, 3))
                gravity = zeros.clone()
                gravity[:, 2] = -1.
                joint_angles = actual[:, 7:23]
                state = torch.cat((actual[1:, 2:3], gravity, series[1:, :2], zeros[:, :1], zeros[:, :2],
                                   series[1:, 2:3], joint_angles[1:, :12]-default, joint_angles.diff(dim=0)/DT), -1)
                physical(label, idx, state, pose_delta(series[:-1, 3:6], series[1:, 3:6]),
                         ref_frame=max(first-1, 0), start_tick=0, action=actual[1:, 23:39],
                         previous_action=actual[:-1, 23:39])

    quantized = [sorted(set(torch.where(commands[:, axis] != 0)[0].tolist()), key=lambda i: abs(float(commands[i, axis])))
                 for axis in range(3)]
    selected_ids = set(quantized[0][::10]) | set(quantized[1]) | set(quantized[2][::3])
    selected_ids.add(bank.lookup(torch.zeros(3)))
    for idx in sorted(selected_ids):
        good = matcher.plateau_windows[idx].nonzero().flatten()
        if len(good):
            anchor = int(good[matcher.activity[idx, good].argmax()])
        else:
            anchor = 0
        if matcher.cycle_period[idx]:
            legal = matcher.cycle_candidates[idx]
            source = int(legal[matcher.activity[idx, legal].argmax()])
        else:
            source = anchor
        frames = torch.arange(matcher.horizon) + anchor
        ref = bank.data[idx, frames]
        target = bank.data[idx, source:source+matcher.horizon]
        perfect = synthetic_state(target)
        perfect[:, 1:4] = torch.tensor([0., 0., -1.])
        perfect[:, 4:6] = ref[:, COMMAND][:, :2]
        perfect[:, 7:10] = 0.
        perfect[:, 9] = ref[:, COMMAND][:, 2]
        mean = perfect[:, 10:22].mean(0)
        ids = torch.tensor([idx])
        focus = int(commands[idx].abs().argmax())
        rows_to_score = [(mode, amount) for mode in ("velocity", "joints", "combined") for amount in (0., .25, .5, .75, 1.)]
        rows_to_score.extend([("reverse", x) for x in (-.5, -1., -2.)])
        rows_to_score.extend([("off_axis", x) for x in (.1, .25, .5)])
        rows_to_score.extend([("jitter", x) for x in (.02, .04, .08)])
        rows_to_score.extend([("shift_frames", x) for x in (3, 5, 10, 15)])
        for mode, amount in rows_to_score:
            state = perfect.clone()
            if mode in ("velocity", "combined", "reverse"):
                state[:, (4, 5, 9)[focus]] *= amount
            if mode in ("joints", "combined"):
                state[:, 10:22] = mean + amount*(perfect[:, 10:22]-mean)
            if mode == "off_axis":
                state[:, (4, 5, 9)[(focus+1) % 3]] += amount
            if mode == "jitter":
                state[:, 10:22] += amount * (-1.) ** matcher.frames[:, None]
            if mode == "shift_frames":
                candidate = int(matcher.project(ids, torch.tensor([source]), amount)[0]) if matcher.cycle_period[idx] else source+amount
                if not matcher.plateau_windows[idx, candidate]:
                    continue
                shifted = synthetic_state(bank.data[idx, candidate:candidate+matcher.horizon])
                state[:, 10:22] = shifted[:, 10:22]
                state[:, 34:38] = shifted[:, 34:38]
            delta = exp(state[:, [4, 5, 9]] * DT)
            error = delta.new_zeros(3)
            errors = []
            for t in range(len(delta)):
                before = bank.data[idx, max(int(frames[t])-1, 0)]
                error = reference_error_step(error, delta[t], before, ref[t], DT, cfg["reference_error_tau"], ideal_command=True)
                errors.append(error)
            state.requires_grad_()
            body, _ = body_losses(state, ref, torch.stack(errors), cfg)
            body_return = DT * (weights*(1.-sum(cfg["weights"][name]*v for name, v in body.items()))).sum()
            rate = []
            for match in matchers:
                window, phase = match.loss(motion_features(state)[None], ids, torch.tensor([anchor]), weights[None])
                reward = body_return-DT*sum(match.config["weights"][name]*v for name, v in zip(WINDOW_LOSSES, window[0]))
                rate.append(reward / (DT*weights.sum()))
            (grad,) = torch.autograd.grad(rate[-1], state)
            synthetic.append(dict(motion_id=bank.motion_ids[idx], vx=float(commands[idx, 0]), vy=float(commands[idx, 1]),
                                  wz=float(commands[idx, 2]), mode=mode, amount=amount, cycle_frames=int(matcher.cycle_period[idx]),
                                  previous_phase_invariant=float(rate[0].detach()), expert_phase_invariant=float(rate[1].detach()),
                                  velocity_gradient=float(grad[:, 4:10].norm()), joint_gradient=float(grad[:, 10:22].norm())))

    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "expert_reference_physical_scores.csv", rows)
    write_csv(args.output / "expert_reference_synthetic_scores.csv", synthetic)
    torch.manual_seed(0)
    draws = bank.sample_ids(100_000)
    low = ((commands.abs().amax(-1) <= .05) & (commands.abs().amax(-1) > 0))
    actual_distribution = {category: dict(draws=int((bank.category_ids[draws] == i).sum()),
                                           low_speed_draws=int(((bank.category_ids[draws] == i) & low[draws]).sum()))
                           for i, category in enumerate(bank.category_names)}
    (args.output / "audit_summary.json").write_text(json.dumps(
        dict(excluded=dict(missing), sampling_on_verified_subset=actual_distribution,
             clips_with_detected_cycle=int((matcher.cycle_period > 0).sum()),
             immediate_failure_cost=float(failure_cost(cfg, torch.tensor([31]), GAMMA)[0] * DT)), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bank", "audit", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--policy-telemetry", nargs=2, action="append", default=[], metavar=("LABEL", "NPZ"))
    parser.add_argument("--native-bank", type=Path, action="append", default=[],
                        help="Converted measured expert bank, used as a scoring input only")
    args = parser.parse_args()
    args.manifest = json.loads((args.bank / "manifest.json").read_text())
    admission = validate_manifest(args.bank, args.manifest, full_grid=False, check_arrays=True)
    if not admission["passed"]:
        parser.error("; ".join(admission["issues"]))
    torch.set_num_threads(1)
    with aligned_source(args.reference, accelerated=True, optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        audit(args)
