"""Evaluate the HAD time checkpoints using the unchanged stock MJLab physics."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from benchmark_tracking import sha256
from reference_source import TOOL_DIR, aligned_source


TARGETS = (-.40, -.20, -.10, -.05, .05, .10, .20, .40)
EVALUATOR = Path(__file__).with_name("evaluate_reference_tracking.py")


def support_metrics(contacts, vy, lift, dt, speed):
    code = contacts.astype(int) @ np.array([1, 2, 4, 8])
    starts = np.r_[0, np.flatnonzero(np.diff(code)) + 1, len(code)]
    blocks = [(a, b) for a, b in zip(starts[:-1], starts[1:]) if code[a] in (6, 9)]
    stable = [(a, int(code[a])) for a, b in blocks if b - a >= 2]
    alternating = [n for (_, prev), (n, current) in zip(stable, stable[1:]) if prev != current]
    periods = np.diff(alternating) * dt
    four = code == 15
    signed = np.sign(speed) * vy
    return dict(
        diagonal_alternations=len(alternating),
        diagonal_alternations_hz=len(alternating) / (len(code) * dt),
        diagonal_max_hold_ms=max((b - a for a, b in blocks), default=0) * dt * 1000.,
        diagonal_frame_fraction=float(np.isin(code, [6, 9]).mean()),
        peak_lift_mm=float(max(0., lift.max()) * 1000.),
        four_support_motion_share=float(signed[four].sum() / signed.sum()) if signed.mean() > 1e-4 else None,
        alternation_interval_cv=float(periods.std() / periods.mean()) if len(periods) > 1 else None,
    )


def evaluate(args, checkpoint, label, elapsed, updates):
    output = args.output / label
    command = [sys.executable, "-u", str(EVALUATOR), "--reference", str(args.reference),
               "--motion-bank", str(args.motion_bank), "--tracking-config", str(args.tracking_config),
               "--checkpoint", str(checkpoint), "--output", str(output), "--device", args.device,
               "--seconds", str(args.seconds), "--seed", str(args.seed), "--repeats", str(args.repeats)]
    for target in TARGETS:
        command.extend(("--case", "vy", str(target)))
    with (args.output / f"{label}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((output / "results.json").read_text())
    with np.load(output / "telemetry.npz", allow_pickle=False) as data:
        dt = float(data["dt"])
        values, physical, ends = (data[key] for key in ("values", "physical", "first_done"))
    rows = []
    for trial in report["trials"]:
        if trial["mode"] != "fixed":
            continue
        lane, speed = trial["sample"], trial["target"]
        trial_end = min(round(args.seconds / dt), int(ends[lane]))
        measure = slice(round(2. / dt), trial_end)
        trace = values[measure, lane]
        row = dict(policy=label, elapsed_seconds=elapsed, effective_actor_updates=updates,
                   speed=speed, trial=trial["trial"], source="stock_MJLab", fall=trial["fall"],
                   collision=trial["severe_collision"], early_stop=trial["first_done_s"] is not None,
                   target_axis_mean_m_s=None, target_axis_rmse_m_s=None, target_axis_bias_m_s=None)
        if len(trace):
            attitude = Rotation.from_quat(physical[measure, lane, 3:7], scalar_first=True).as_euler("xyz")
            row.update(target_axis_mean_m_s=float(trace[:, 1].mean()),
                       target_axis_rmse_m_s=trial["velocity_rmse"][1],
                       target_axis_bias_m_s=float(trace[:, 1].mean() - speed),
                       target_axis_error_std_m_s=float(trace[:, 1].std()),
                       target_axis_h32_rmse_m_s=(trial.get("h32_velocity_rmse") or [None, None])[1],
                       mean_vx_m_s=float(trace[:, 0].mean()), mean_wz_rad_s=float(trace[:, 2].mean()),
                       roll_rms_rad=float(np.sqrt(np.mean(attitude[:, 0]**2))),
                       pitch_rms_rad=float(np.sqrt(np.mean(attitude[:, 1]**2))),
                       phase_matched_joint_rmse_rad=trial.get("phase_matched_joint_rmse_rad"),
                       phase_matched_joint_rate_rmse_rad_s=trial.get("phase_matched_joint_rate_rmse_rad_s"),
                       phase_matched_support_wheel_rmse_rad_s=trial.get("phase_matched_support_wheel_rmse_rad_s"),
                       support_axial_slip_m_s=trial.get("axial_support_slip_mean_m_s"),
                       **support_metrics(trace[:, 6:10] > .5, trace[:, 1], trace[:, 10:14], dt, speed))
        rows.append(row)
    return rows


def native_expert_rows(motion_bank):
    manifest = json.loads((motion_bank / "manifest.json").read_text())
    dt = manifest["dt"]
    for item in manifest["motions"]:
        vx, vy, wz = map(float, item["nominal_command"])
        if vx or wz or not any(np.isclose(vy, target) for target in TARGETS):
            continue
        with np.load(motion_bank / item["file_path"], allow_pickle=False) as data:
            steady = np.isclose(data["command"][:, 1], vy)
            orientation = Rotation.from_quat(data["base_quat"][steady], scalar_first=True)
            yaw = orientation.as_euler("xyz")[:, 2]
            x, y = data["base_lin_vel"][steady, :2].T
            speed = -np.sin(yaw) * x + np.cos(yaw) * y
            contacts = data["contact_mask"][steady].astype(bool)
            lift = np.asarray(data["contact_point"][steady, :, 2])
            yield dict(policy="expert", speed=vy, trial=0, source=item["source"]["type"],
                       target_axis_mean_m_s=float(speed.mean()),
                       target_axis_bias_m_s=float(speed.mean() - vy),
                       target_axis_rmse_m_s=float(np.sqrt(np.mean((speed - vy)**2))),
                       target_axis_error_std_m_s=float(speed.std()),
                       **support_metrics(contacts, speed, lift, dt, vy))


def score_tracking(args, rows):
    """Re-score the held-out plateau using the low-speed audit's H32 reduction."""
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows, WINDOW_LOSSES, body_losses, motion_features
    from go2w_supermimic.core.reference_tracking import COMMAND, ReferenceBank, reference_error_step
    from go2w_supermimic.core.wheel_axial_slip import axial_velocity
    from go2w_supermimic.robot.config import get_go2w_robot_cfg, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES
    from mjlab.utils.lab_api.string import resolve_matching_names_values

    all_joints = (*LEG_JOINT_NAMES, *WHEEL_JOINT_NAMES)
    default_pose = torch.zeros(len(all_joints))
    indices, _, values = resolve_matching_names_values(get_go2w_robot_cfg().init_state.joint_pos, all_joints)
    default_pose[indices] = torch.tensor(values)
    default_q = default_pose[:len(LEG_JOINT_NAMES)]
    bank = ReferenceBank.load(args.motion_bank, default_q, "cpu")
    config = json.loads(args.tracking_config.read_text())
    manifest = json.loads((args.motion_bank / "manifest.json").read_text())
    dt = manifest["dt"]
    matcher = PhaseWindows(bank, config, dt)
    horizon = matcher.horizon
    weights = .99 ** matcher.frames
    motions = {tuple(row["nominal_command"]): row for row in manifest["motions"]}
    telemetry, trial_lookup = {}, {}
    for label in {row["policy"] for row in rows if row["policy"] != "expert"}:
        folder = args.output / label
        with np.load(folder / "telemetry.npz", allow_pickle=False) as payload:
            telemetry[label] = {k: payload[k] for k in ("values", "state", "first_done")}
        results = json.loads((folder / "results.json").read_text())
        trial_lookup[label] = {(row["target"], row["trial"]): row["sample"]
                               for row in results["trials"] if row["mode"] == "fixed"}
    for row in rows:
        label, speed = row["policy"], row["speed"]
        command = (0., float(speed), 0.)
        idx = bank.lookup(torch.tensor(command))
        clip = bank.data[idx]
        plateau = ((clip[:bank.lengths[idx], COMMAND] - bank.commands[idx]).abs().amax(dim=-1) <= 1e-6)
        active = plateau.nonzero().flatten()
        first = int(active[0]) + 1
        ref_length = int(active[-1]) - first + 1
        if label == "expert":
            with np.load(args.motion_bank / motions[command]["file_path"], allow_pickle=False) as capture:
                sample = slice(first, first + ref_length)
                rotation = Rotation.from_quat(capture["base_quat"], scalar_first=True)
                rot = torch.as_tensor(rotation[sample].as_matrix(), dtype=torch.float32)
                gx = torch.tensor((0., 0., -1.))
                linear = torch.from_numpy(capture["base_lin_vel"][sample]).float()
                angular = torch.from_numpy(capture["base_ang_vel"][sample]).float()
                all_xy = capture["base_pos"][:, :2]
                all_yaw = rotation.as_euler("xyz")[:, 2:3]
                pose = torch.from_numpy(np.concatenate((all_xy, all_yaw), axis=-1)).float()
                before, poses = pose[first - 1], pose[sample]
                state = torch.cat((torch.from_numpy(capture["base_pos"][sample, 2:3]).float(),
                                   rot.transpose(-1, -2) @ gx,
                                   (linear[:, None] @ rot).squeeze(1), (angular[:, None] @ rot).squeeze(1),
                                   torch.from_numpy(capture["leg_q"][sample]).float() - default_q,
                                   torch.from_numpy(capture["leg_qd"][sample]).float(),
                                   torch.from_numpy(capture["wheel_qd"][sample]).float()), dim=-1)
                support = torch.from_numpy(capture["contact_mask"][sample]).bool()
                if support.any():
                    row["support_axial_slip_m_s"] = float(axial_velocity(state, default_q)[support].abs().mean())
        else:
            lane = trial_lookup[label][speed, row["trial"]]
            data = telemetry[label]
            start = round(2. / dt)
            stop = min(round(args.seconds / dt), int(data["first_done"][lane]), start + ref_length)
            state = torch.from_numpy(data["state"][start:stop, lane])
            pose = torch.from_numpy(data["values"][start - 1:stop, lane, 3:6])
            before, poses = pose[0], pose[1:]
        length = len(state) // horizon * horizon
        if not length:
            continue
        state, poses = state[:length], poses[:length]
        target = clip[first - 1:first + length]
        delta = pose_delta(torch.cat((before[None], poses[:-1])), poses)
        error = state.new_zeros((1, 3))
        errors = []
        for i in range(length):
            error = reference_error_step(error, delta[i:i + 1], target[i:i + 1], target[i + 1:i + 2],
                                         dt, config["reference_error_tau"], ideal_command=True)
            errors.append(error)
        body, _ = body_losses(state, target[1:], torch.cat(errors), config)
        body_penalty = sum(config["weights"][name] *
                           (loss.reshape(-1, horizon) * weights).sum(-1).mean() / weights.sum()
                           for name, loss in body.items())
        features = motion_features(state).reshape(-1, horizon, 16)
        reference_id = torch.tensor([idx])
        hint, motion = None, []
        for feature, anchor in zip(features, torch.arange(first, first + length, horizon), strict=True):
            terms, phase = matcher.loss(feature[None], reference_id, anchor.reshape(1), weights[None], hint)
            motion.append(terms[0])
            lo, period = matcher.cycle_start[reference_id], matcher.cycle_period[reference_id]
            hint = torch.where((phase >= lo) & (phase < lo + period),
                               matcher.project(reference_id, phase, horizon), -1)
        w = torch.tensor([config["weights"][name] for name in WINDOW_LOSSES])
        motion_penalty = torch.stack(motion).mean(0).dot(w) / weights.sum()
        row.update(phase_invariant_tracking_score=float(1 - body_penalty - motion_penalty),
                   phase_invariant_scored_seconds=length * dt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("reference", "motion-bank", "tracking-config", "checkpoints", "baseline", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--allow-interrupted", action="store_true",
                        help="Evaluate complete checkpoints already saved by a stopped run")
    parser.add_argument("--actor-updates", type=int,
                        help="Select a saved checkpoint by Actor updates since --baseline")
    args = parser.parse_args()
    manifest = json.loads((args.checkpoints / "checkpoint_manifest.json").read_text())
    if args.actor_updates is not None:
        if args.actor_updates <= 0 or args.allow_interrupted:
            parser.error("Use a positive Actor update count or the interrupted wall-clock schedule")
        baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
        starting_updates = baseline["optimizer_steps"]["actor"]
        staged = [row for row in manifest["checkpoints"]
                  if row["actor_optimizer_updates"] - starting_updates == args.actor_updates]
        if len(staged) != 1:
            parser.error(f"Expected one checkpoint at {args.actor_updates} Actor updates, found {len(staged)}")
        selections = [(staged[0], f"updates_{args.actor_updates}", staged[0].get("wall_clock", {}).get("elapsed_seconds"))]
    else:
        staged = sorted((row for row in manifest["checkpoints"] if "wall_clock" in row),
                        key=lambda row: row["global_iteration"])
        schedule = [row["wall_clock"]["scheduled_seconds"] for row in staged]
        expected = [[0.], [600.], [1200.], [1800.]]
        completed = schedule == expected and staged[-1]["wall_clock"]["final"]
        interrupted = (args.allow_interrupted and 2 <= len(staged) < len(expected)
                       and schedule == expected[:len(staged)] and not staged[-1]["wall_clock"]["final"])
        if not (completed or interrupted):
            parser.error("Expected complete HAD checkpoints at 0, 10, 20 and 30 minutes")
        starting_updates = staged[0]["actor_optimizer_updates"]
        selections = [(row, f"minute_{int(row['wall_clock']['scheduled_seconds'][0] / 60):02d}",
                       row["wall_clock"]["elapsed_seconds"]) for row in staged[1:]]
    for row in staged:
        if sha256(args.checkpoints / row["file"]) != row["sha256"]:
            parser.error(f"Checkpoint hash mismatch for {row['file']}")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = evaluate(args, args.baseline, "before", 0., 0)
    for row, name, elapsed_seconds in selections:
        rows.extend(evaluate(args, args.checkpoints / row["file"], name, elapsed_seconds,
                             row["actor_optimizer_updates"] - starting_updates))
    rows.extend(native_expert_rows(args.motion_bank))
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        score_tracking(args, rows)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "lateral_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
