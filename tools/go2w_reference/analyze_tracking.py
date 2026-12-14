"""Derive reproducible per-trial and condition-level tracking statistics."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from tracking_cases import AXES, Condition, direction, finish_x


def wilson(success, count, z=1.959963984540054):
    p = success / count
    q = 1 + z*z / count
    mid = (p + z*z/(2*count)) / q
    half = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / q
    return max(0., mid-half), min(1., mid+half)


def fields_to_slices(fields):
    result = {}
    offset = 0
    for name, width in fields.items():
        result[name] = slice(offset, offset + width)
        offset += width
    return result


def finite_summary(out, prefix, error):
    for i, axis in enumerate(AXES):
        e = error[:, i]
        out[f"{prefix}rmse_{axis}"] = rms(e)
        out[f"{prefix}mae_{axis}"] = np.abs(e).mean() if len(e) else np.nan
        out[f"{prefix}bias_{axis}"] = e.mean() if len(e) else np.nan
        out[f"{prefix}std_{axis}"] = e.std() if len(e) else np.nan
        out[f"{prefix}p95_{axis}"] = np.quantile(np.abs(e), .95) if len(e) else np.nan


def window_average(values, dt, seconds):
    width = seconds / dt
    n = math.floor(width + 1.e-10)
    frac = width - n
    if len(values) < math.ceil(width):
        return np.empty((0, values.shape[1]))
    total = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    size = len(values) - math.ceil(width) + 1
    start = np.arange(size)
    sums = total[start + n] - total[start]
    if frac > 1.e-9:
        sums += frac * values[start + n]
    return sums / width


def sustained(mask, n):
    if len(mask) < n:
        return None
    valid = np.flatnonzero(np.convolve(mask.astype(int), np.ones(n, dtype=int), mode="valid") == n)
    return int(valid[0]) if len(valid) else None


def roll_pitch_yaw(q):
    w, x, y, z = np.asarray(q).T
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.stack((roll, pitch, yaw), axis=-1)


def rms(x):
    return np.sqrt(np.mean(np.square(x))) if len(x) else np.nan


def trial_metrics(trial, condition, trace, s, dt, crossed, reason, config, flags):
    case = Condition(**condition)
    command, velocity = trace[:, s["command"]], trace[:, s["velocity_body"]]
    error = velocity - command
    xyz = trace[:, s["base_position"]]
    initial = np.asarray(trial["start"])
    path = np.vstack((initial, xyz))
    attitude = roll_pitch_yaw(np.vstack((trial["initial_quat"], trace[:, s["base_quat_wxyz"]])))
    yaw = np.unwrap(attitude[:, 2])
    # Rotate body-frame command to the horizontal world plane by the observed
    # yaw at the start of each step. This is separate from fixed course progress.
    c, sh = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    expected_xy = dt * np.stack((c*command[:, 0] - sh*command[:, 1], sh*command[:, 0] + c*command[:, 1]), -1)
    xy_error = (xyz[-1, :2] - initial[:2]) - expected_xy.sum(0)
    goal = np.asarray(case.command)
    limit = trial["timeout_budget_s"]
    fall, collision, course, timeout, channel = (bool(reason & flags[key]) for key in (
        "fall", "nonwheel_collision", "course_exit", "timeout", "channel_exit"))
    recovered_records = max(0, len(trace) - crossed) if crossed else 0
    if collision:
        outcome = "nonwheel_collision"
    elif fall:
        outcome = "fall"
    elif channel:
        outcome = "channel_exit"
    elif crossed:
        outcome = "success"
    elif course:
        outcome = "course_exit"
    elif timeout:
        deadline_progress = max(1, round(config["analysis"]["stuck_window_s"] / dt))
        late = xyz[-deadline_progress:, 0]
        outcome = "stuck_at_timeout" if len(late) > 1 and np.ptp(late) < config["analysis"]["stuck_progress_m"] else "timeout"
    else:
        outcome = "horizon"
    if traced_terrain(case) and outcome == "horizon":
        outcome = "censored"
    out = dict(trial, **{a: goal[i] for i, a in enumerate(AXES)}, profile=case.profile, sine_hz=case.sine_hz,
               tread=case.tread, yaw_deg=case.yaw_deg, wheel_friction=case.wheel_friction, spawn_x=case.spawn_x,
               pitch_deg=case.pitch_deg, elapsed_s=len(trace)*dt, available_samples=len(trace),
               complete_horizon=(len(trace)*dt >= limit - dt/4 and not (fall or collision or channel or course)),
               traversal_applicable=traced_terrain(case),
               fall=fall, nonwheel_collision=collision, course_exit=course, timeout=timeout,
               channel_exit=channel, reason_mask=int(reason), outcome=outcome,
               physical_crossing=bool(crossed), success=bool(crossed and not (fall or collision or channel)),
               crossing_s=crossed*dt if crossed else np.nan,
               recovery_recorded_s=recovered_records*dt,
               delta_x=xyz[-1, 0]-initial[0], delta_y=xyz[-1, 1]-initial[1],
               horizontal_path_m=np.linalg.norm(np.diff(path[:, :2], axis=0), axis=-1).sum(),
               xy_error_x=xy_error[0], xy_error_y=xy_error[1], yaw_drift_rad=yaw[-1]-yaw[0],
               yaw_error_rad=yaw[-1]-yaw[0]-command[:, 2].sum()*dt,
               course_progress_m=direction(case)*(xyz[-1, 0]-initial[0]),
               commanded_body_progress_m=command[:, 0].sum()*dt,
               horizontal_speed_mean_m_s=np.linalg.norm(trace[:, s["linear_velocity_world"]][:, :2], axis=-1).mean(),
               world_speed_3d_mean_m_s=np.linalg.norm(trace[:, s["linear_velocity_world"]], axis=-1).mean(),
               roll_peak_rad=np.abs(attitude[:, 0]).max(), pitch_peak_rad=np.abs(attitude[:, 1]).max(),
               min_vx=velocity[:, 0].min(), max_abs_vx_error=np.abs(error[:, 0]).max(),
               wheel_speed_rms=rms(trace[:, s["wheel_velocity"]]),
               wheel_torque_rms=rms(trace[:, s["wheel_torque"]]), leg_torque_rms=rms(trace[:, s["leg_torque"]]),
               leg_velocity_rms=rms(trace[:, s["leg_velocity"]]),
               nonwheel_peak_n=trace[:, s["nonwheel_peak_n"]].max(),
               outside_command_box=bool(np.any(command < np.asarray(config["training_command_box"])[:, 0] - 1.e-7)
                                        or np.any(command > np.asarray(config["training_command_box"])[:, 1] + 1.e-7)))
    finite_summary(out, "full_", error)
    cut = round(config["flat"]["steady_after_s"] / dt)
    steady, steady_v = error[cut:], velocity[cut:]
    finite_summary(out, "steady_", steady)
    common_end = round(5. / dt)
    common = error[cut:common_end] if len(error) >= common_end else error[:0]
    out["matched_2_5s_samples"] = len(common)
    finite_summary(out, "matched_2_5s_", common)
    out["steady_samples"] = len(steady)
    for i, axis in enumerate(AXES):
        out[f"mean_{axis}"] = steady_v[:, i].mean() if len(steady_v) else np.nan
        out[f"gain_{axis}"] = out[f"mean_{axis}"] / goal[i] if goal[i] != 0 and case.profile == "static" else np.nan
    tol = np.maximum(config["analysis"]["settling_floor"], np.abs(goal)*config["analysis"]["settling_relative"])
    steady_window = round(2. / dt)
    out["stationary_mean"] = (bool(np.all(np.abs(steady_v[-steady_window:].mean(0)
                                               - steady_v[-2*steady_window:-steady_window].mean(0)) <= tol/2))
                              if len(steady_v) >= 2*steady_window and case.profile == "static" else np.nan)
    out["target_dwell_reached"] = (sustained((np.abs(steady) <= tol).all(-1),
                                               round(config["analysis"]["minimum_dwell_s"]/dt)) is not None
                                    if len(steady) and case.profile == "static" else np.nan)
    if case.kind == "flat":
        for interval in config["flat"]["averaging_windows_s"]:
            avg = window_average(steady, dt, interval)
            for i, axis in enumerate(AXES):
                out[f"avg_{interval:g}s_rmse_{axis}"] = rms(avg[:, i])
        if len(steady) >= round(4. / dt):
            freq = np.fft.rfftfreq(len(steady), dt)
            spectrum = np.abs(np.fft.rfft((steady - steady.mean(0)) * np.hanning(len(steady))[:, None], axis=0))**2
            band = (freq >= .4) & (freq <= 8.)
            for i, axis in enumerate(AXES):
                k = spectrum[band, i].argmax()
                power = spectrum[1:, i].sum()
                out[f"dominant_hz_{axis}"] = freq[band][k] if power > 0. else np.nan
                out[f"dominant_power_fraction_{axis}"] = spectrum[band, i][k]/power if power > 0. else np.nan
    contact = trace[:, s["wheel_contact"]].astype(bool)
    force = trace[:, s["wheel_force_world"]].reshape(-1, 4, 3)
    force_mag = np.linalg.norm(force, axis=-1)
    slip = trace[:, s["slip_tangent_m_s"]]
    out["contact_fraction"] = contact.mean()
    out["slip_rms_m_s"] = rms(slip[contact])
    out["slip_p95_m_s"] = np.quantile(slip[contact], .95) if contact.any() else np.nan
    out["wheel_peak_force_n"] = force_mag.max()
    wheel_z = trace[:, s["wheel_position"]].reshape(-1, 4, 3)[:, :, 2]
    relative_z = wheel_z - xyz[:, 2:3]
    out["wheel_world_height_span_m"] = np.ptp(wheel_z, axis=0).max()
    out["wheel_lift_relative_to_base_peak_m"] = (relative_z - relative_z[:1]).max()
    wheels = trace[:, s["wheel_velocity"]]
    wheel_goal = trace[:, s["wheel_velocity_target"]]
    jam = (contact & (np.abs(wheel_goal) >= config["analysis"]["minimum_turning_speed_rad_s"])
           & (np.abs(wheels) < 1.) & (np.abs(trace[:, s["wheel_torque"]]) > 5.))
    out["wheel_jam_proxy_s"] = jam.any(-1).sum() * dt
    turning_still = (contact & (np.abs(wheels) >= config["analysis"]["minimum_turning_speed_rad_s"])).any(-1)
    out["turning_low_horizontal_speed_s"] = (turning_still & (
        np.linalg.norm(trace[:, s["linear_velocity_world"]][:, :2], axis=-1)
        < config["analysis"]["blocked_horizontal_speed_m_s"])).sum() * dt
    if case.kind != "flat":
        out.update(terrain_phases(case, trace, s, dt, crossed, contact, force_mag, error, tol, config))
    return out


def traced_terrain(case):
    return case.kind != "flat" and case.family != "aux_coupled"


def terrain_phases(case, trace, s, dt, crossed, contact, force, error, tol, config):
    values = {"progress_error_at_crossing_m": np.nan, "recovery_time_s": np.nan,
              "first_riser_contact_s": np.nan, "front_clear_s": np.nan, "rear_clear_s": np.nan}
    if crossed:
        j = crossed - 1
        x = trace[:, s["base_position"]][:, 0]
        # Relative displacement cancels origin. The caller records physical
        # starting position separately, and the commanded body integral is in
        # the trial row. Use the first sampled point here for same endpoints.
        values["progress_error_at_crossing_m"] = direction(case)*(x[j]-x[0]) - trace[1:crossed, s["command"]][:, 0].sum()*dt
        at = sustained((abs(error[crossed:, 0]) <= tol[0]),
                       round(config["analysis"]["minimum_dwell_s"]/dt))
        if at is not None:
            values["recovery_time_s"] = (at + 1)*dt
    count = 5 if case.kind in ("up", "down") else 1 if case.kind.startswith("single") else 0
    if not count:
        return values
    wheel_x = trace[:, s["wheel_position"]].reshape(-1, 4, 3)[:, :, 0]
    contact_x = trace[:, s["selected_contact_position"]].reshape(-1, 4, 3)[:, :, 0]
    normal = trace[:, s["selected_contact_normal"]].reshape(-1, 4, 3)
    first_contact, front_clear, rear_clear = [], [], []
    for k in range(count):
        x = 1. + k*case.tread
        # A force-bearing selected contact within the riser band. Upward
        # risers require a near-horizontal normal. Downward breakovers are
        # recorded as edge contacts when available, and can be unobserved.
        hit = ((np.abs(contact_x-x) <= config["analysis"]["first_riser_tolerance_m"])
               & (force > config["analysis"]["minimum_normal_force_n"]) & contact)
        if case.kind.endswith("up"):
            hit &= np.abs(normal[:, :, 0]) >= .45
        first_contact.append(sustained(hit.any(-1), 1))
        front_clear.append(sustained((wheel_x[:, :2] > x+.02).all(-1), 2))
        rear_clear.append(sustained((wheel_x[:, 2:] > x+.02).all(-1), 2))
    values["riser_contact_s"] = json.dumps([None if x is None else (x+1)*dt for x in first_contact])
    values["riser_front_clear_s"] = json.dumps([None if x is None else (x+1)*dt for x in front_clear])
    values["riser_rear_clear_s"] = json.dumps([None if x is None else (x+1)*dt for x in rear_clear])
    first, front, rear = first_contact[0], front_clear[-1], rear_clear[-1]
    valid = first is not None and front is not None and rear is not None and first < front <= rear
    if first is not None:
        values["first_riser_contact_s"] = (first+1)*dt
        values["approach_rmse_vx"] = rms(error[:first, 0])
    if front is not None:
        values["front_clear_s"] = (front+1)*dt
    if rear is not None:
        values["rear_clear_s"] = (rear+1)*dt
    values["phase_identified"] = valid
    if valid:
        values["contact_to_front_rmse_vx"] = rms(error[first:front, 0])
        values["front_to_rear_rmse_vx"] = rms(error[front:rear, 0])
        if crossed > rear:
            values["rear_to_clear_rmse_vx"] = rms(error[rear:crossed, 0])
    if crossed and crossed < len(trace):
        values["recovery_rmse_vx"] = rms(error[crossed:, 0])
    return values


def dynamic_metrics(row, condition, trace, s, dt, config):
    case = Condition(**condition)
    velocity, commands = trace[:, s["velocity_body"]], trace[:, s["command"]]
    events = []
    if case.profile == "steps":
        period = round(case.seconds / len(case.phases) / dt)
        floors = config["analysis"]["settling_floor"]
        dwell = round(config["analysis"]["minimum_dwell_s"] / dt)
        for i in range(1, len(case.phases)):
            start, end = i*period, (i+1)*period
            for a, axis in enumerate(AXES):
                before, goal = case.phases[i-1][a], case.phases[i][a]
                delta = goal-before
                if not delta:
                    continue
                data = velocity[start:end, a]
                response = (data-before)/delta
                t10, t90 = (sustained(response >= x, 3) for x in (.1, .9))
                tol = max(floors[a], abs(goal)*config["analysis"]["settling_relative"])
                stable = (np.abs(data-goal) <= tol)
                hits = np.flatnonzero(np.convolve(stable.astype(int), np.ones(dwell, dtype=int), "valid") == dwell) if len(data) >= dwell else []
                settle = next((int(v) for v in hits if stable[v:].mean() >= .9), None)
                brake_m = np.nan
                if a in (0, 1) and goal == 0 and settle is not None:
                    p = trace[start-1:start+settle+1, s["base_position"]][:, :2]
                    brake_m = np.linalg.norm(np.diff(p, axis=0), axis=-1).sum()
                events.append(dict(condition=row["condition"], seed=row["seed"], profile=case.profile, axis=axis,
                                   phase=i, source=before, target=goal, samples=len(data),
                                   reached_10pct=t10 is not None, reached_90pct=t90 is not None,
                                   response_latency_s=(t10+1)*dt if t10 is not None else np.nan,
                                   rise_10_90_s=(t90-t10)*dt if t10 is not None and t90 is not None else np.nan,
                                   settled=settle is not None, settle_s=(settle+1)*dt if settle is not None else np.nan,
                                   overshoot=max(0., np.max(response)-1.)*abs(delta) if len(data) else np.nan,
                                   braking_path_m=brake_m, post_switch_rmse=rms(data-goal)))
    elif case.profile in ("sine", "ramp"):
        a = int(np.argmax(np.abs(case.command)))
        freq = case.sine_hz
        t = np.arange(len(trace))*dt
        start = round((1/freq if freq else 0.)/dt)
        amp_ratio = phase_lag = np.nan
        if freq and len(trace) - start >= round(.9/freq/dt):
            # Fit only complete cycles after the first cycle, using the same
            # sample clock for the requested and measured speeds.
            end = start + round(math.floor((len(trace)-start)*dt*freq + 1.e-7)/freq/dt)
            design = np.stack((np.sin(2*np.pi*freq*t[start:end]), np.cos(2*np.pi*freq*t[start:end]),
                               np.ones(len(t[start:end]))), axis=-1)
            if len(design):
                coeff, *_ = np.linalg.lstsq(design, np.column_stack((commands[start:end, a], velocity[start:end, a])), rcond=None)
                amplitude = np.linalg.norm(coeff[:2], axis=0)
                phase = np.arctan2(coeff[1], coeff[0])
                amp_ratio = amplitude[1]/amplitude[0]
                phase_lag = np.rad2deg(np.angle(np.exp(1j*(phase[0]-phase[1]))))
        events.append(dict(condition=row["condition"], seed=row["seed"], profile=case.profile, axis=AXES[a],
                           frequency_hz=freq if freq else np.nan, amplitude_ratio=amp_ratio,
                           phase_lag_deg=phase_lag, post_switch_rmse=rms(velocity[:, a]-commands[:, a]),
                           samples=len(trace)))
    return events


def aggregate(frame, flat):
    out = []
    for name, rows in frame.groupby("condition", sort=False):
        first = rows.iloc[0]
        row = {k: first[k] for k in ("condition", "family", "kind", "level", "profile", "sine_hz",
                                     *AXES, "tread", "yaw_deg", "wheel_friction", "spawn_x", "pitch_deg")}
        row["n"] = len(rows)
        row["traversal_applicable"] = bool(first.get("traversal_applicable", first["kind"] != "flat"))
        for field in ("success", "physical_crossing", "fall", "nonwheel_collision", "course_exit", "channel_exit",
                      "timeout", "complete_horizon"):
            counts = int(rows[field].sum())
            row[field + "_count"] = counts
            row[field + "_rate"] = counts / len(rows)
            if field == "success":
                row["success_ci_low"], row["success_ci_high"] = wilson(counts, len(rows))
        if flat:
            analyzable = rows[rows["complete_horizon"]]
        else:
            analyzable = rows
        row["n_analyzable"] = len(analyzable)
        row["n_matched_2_5s"] = int((analyzable.matched_2_5s_samples > 0).sum())
        row["n_recovered"] = int(rows.get("recovery_time_s", pd.Series(dtype=float)).notna().sum())
        for col in ["elapsed_s", "course_progress_m", "crossing_s", "recovery_time_s", "recovery_recorded_s",
                    "wheel_jam_proxy_s", "slip_rms_m_s", "wheel_peak_force_n", "stationary_mean",
                    "target_dwell_reached", "yaw_drift_rad", "xy_error_x", "xy_error_y", "delta_x", "delta_y",
                    "horizontal_path_m", "phase_identified", "approach_rmse_vx", "contact_to_front_rmse_vx",
                    "front_to_rear_rmse_vx", "rear_to_clear_rmse_vx", "recovery_rmse_vx"]:
            if col in analyzable:
                row[col] = pd.to_numeric(analyzable[col]).mean()
        for axis in AXES:
            for base in ("full_rmse_", "full_mae_", "steady_rmse_", "steady_mae_", "steady_p95_", "steady_std_",
                         "matched_2_5s_rmse_", "matched_2_5s_bias_",
                         "steady_bias_", "mean_", "gain_"):
                col = base + axis
                row[col] = analyzable[col].mean()
            values = analyzable[f"mean_{axis}"].dropna()
            row[f"mean_{axis}_q05"] = values.quantile(.05)
            row[f"mean_{axis}_q95"] = values.quantile(.95)
            row[f"steady_bias2_{axis}"] = (analyzable[f"steady_bias_{axis}"]**2).mean()
            row[f"steady_var_{axis}"] = (analyzable[f"steady_std_{axis}"]**2).mean()
            for col in (k for k in analyzable if k.startswith("avg_") and k.endswith(f"_rmse_{axis}")):
                row[col] = analyzable[col].mean()
            for column in (f"dominant_hz_{axis}", f"dominant_power_fraction_{axis}"):
                if column in analyzable:
                    row[column] = analyzable[column].median()
        out.append(row)
    return pd.DataFrame(out)


def paired_flat(flat, output):
    singles = flat[(flat.family == "single") & flat.complete_horizon]
    single = {(tuple(np.round(r[list(AXES)].to_numpy(dtype=float), 5)), int(r.seed)): r
              for _, r in singles.iterrows()}
    signs, interactions = [], []
    for _, row in singles.iterrows():
        command = row[list(AXES)].to_numpy(dtype=float)
        axis = int(np.argmax(np.abs(command)))
        v = float(command[axis])
        opposite = single.get((tuple(np.round(-command, 5)), int(row.seed)))
        if v > 0. and opposite is not None:
            name = AXES[axis]
            signs.append(dict(axis=name, speed=v, seed=int(row.seed),
                              positive_rmse=row[f"steady_rmse_{name}"], negative_rmse=opposite[f"steady_rmse_{name}"],
                              rmse_difference=row[f"steady_rmse_{name}"] - opposite[f"steady_rmse_{name}"],
                              speed_magnitude_difference=row[f"mean_{name}"] + opposite[f"mean_{name}"]))
    for _, row in flat[(flat.family == "coupled") & flat.complete_horizon].iterrows():
        cmd = np.round(row[list(AXES)].to_numpy(dtype=float), 5)
        a, b = np.flatnonzero(cmd)
        one = tuple(v if i == a else 0. for i, v in enumerate(cmd))
        two = tuple(v if i == b else 0. for i, v in enumerate(cmd))
        parts = [single.get((value, int(row.seed))) for value in (one, two, (0., 0., 0.))]
        if any(part is None for part in parts):
            continue
        item = dict(condition=row.condition, seed=int(row.seed), **dict(zip(AXES, cmd)))
        for i, axis in enumerate(AXES):
            key = f"mean_{axis}"
            item[f"interaction_{axis}"] = row[key] - parts[0][key] - parts[1][key] + parts[2][key]
            if i in (a, b):
                item[f"rmse_increase_{axis}"] = row[f"steady_rmse_{axis}"] - parts[int(i == b)][f"steady_rmse_{axis}"]
        interactions.append(item)
    if signs:
        signs = pd.DataFrame(signs)
        signs.groupby(["axis", "speed"], as_index=False).agg(
            n=("seed", "size"), positive_rmse=("positive_rmse", "mean"), negative_rmse=("negative_rmse", "mean"),
            rmse_difference=("rmse_difference", "mean"), speed_magnitude_difference=("speed_magnitude_difference", "mean"),
            rmse_difference_p05=("rmse_difference", lambda s: s.quantile(.05)),
            rmse_difference_p95=("rmse_difference", lambda s: s.quantile(.95)),
        ).to_csv(output / "direction_pairs.csv", index=False, float_format="%.8g")
    if interactions:
        interactions = pd.DataFrame(interactions)
        interactions.groupby(["condition", *AXES], as_index=False).agg(
            n=("seed", "size"), **{c: (c, "mean") for c in interactions if c.startswith(("interaction_", "rmse_increase_"))}
        ).to_csv(output / "coupled_interactions.csv", index=False, float_format="%.8g")


def summarize_dynamic(events):
    keys = ["condition", "profile", "axis", "phase"]
    flags = ("reached_10pct", "reached_90pct", "settled")
    events = events.copy()
    for flag in flags:
        if flag in events:
            events[flag] = events[flag].map({True: 1., False: 0., "True": 1., "False": 0.})
    return events.groupby(keys, dropna=False).agg(
        **{k: (k, "mean") for k in events.select_dtypes(include="number") if k not in keys + ["seed"]},
        **{f"n_{flag}": (flag, "sum") for flag in flags if flag in events},
        n=("seed", "size"), n_uncensored=("post_switch_rmse", "count"),
    ).reset_index()


def run(raw_root, output, config, suites, partial=False):
    output.mkdir(parents=True, exist_ok=True)
    records, dynamic, sources = [], [], []
    handed_off = []
    for suite in suites:
        root = raw_root / suite
        plan = json.loads((root / "plan.json").read_text())
        files = sorted(root.glob("[0-9][0-9][0-9][0-9].json"))
        if len(files) != plan["shards"] and not partial:
            handoff_path = root / "handoff.json"
            if not handoff_path.exists():
                raise RuntimeError(f"Incomplete suite {suite}: {len(files)}/{plan['shards']}")
            handoff = json.loads(handoff_path.read_text())
            if handoff["continuation"] not in suites or handoff["retained_shards"] != len(files):
                raise RuntimeError(f"Missing or invalid continuation of {suite}")
            handed_off.append((suite, handoff["continuation"], plan))
        slices = fields_to_slices(plan["fields"])
        dt = plan["control_dt_s"]
        for f in files:
            spec = json.loads(f.read_text())
            raw = f.with_suffix(".npz")
            with raw.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != spec["raw_sha256"]:
                    raise RuntimeError(f"Corrupt telemetry {raw}")
            print(f"Analyzing {suite} {f.stem} ({len(spec['trials'])} trials)", flush=True)
            with np.load(raw) as data:
                trace, lengths, crossed, reasons = (data[k] for k in ("trace", "lengths", "crossed", "reasons"))
                for i, trial in enumerate(spec["trials"]):
                    condition = spec["conditions"][trial["condition"]]
                    samples = trace[:lengths[i], i]
                    row = trial_metrics(trial, condition, samples, slices, dt,
                                        int(crossed[i]), int(reasons[i]), config, plan["reason_flags"])
                    row["trace_file"] = str(raw.relative_to(raw_root))
                    row["trace_row"] = i
                    row["suite"] = suite
                    records.append(row)
                    if row["profile"] != "static":
                        dynamic.extend(dynamic_metrics(row, condition, samples, slices, dt, config))
            sources.append(dict(path=str(raw.relative_to(raw_root)), sha256=spec["raw_sha256"], bytes=spec["size_bytes"],
                                trials=len(spec["trials"]), transitions=int(lengths.sum()), collection_s=spec["elapsed_s"]))
    frame = pd.DataFrame(records)
    for suite, continuation, plan in handed_off:
        completed = frame[frame.suite.isin((suite, continuation))]
        expected = {(c["name"], seed) for c in plan["conditions"] for seed in plan["seeds"]}
        if len(completed) != len(expected) or set(zip(completed.condition, completed.seed)) != expected:
            raise RuntimeError(f"The combined {suite} and {continuation} trial IDs do not match their original plan")
    flat = frame[frame["kind"] == "flat"]
    terrain = frame[frame["kind"] != "flat"]
    for values, stem in ((flat, "precision"), (terrain, "terrain")):
        if not values.empty:
            values.to_csv(output / f"{stem}_trials.csv", index=False, float_format="%.8g")
            summary = aggregate(values, stem == "precision")
            summary.to_csv(output / f"{stem}_summary.csv", index=False, float_format="%.8g")
            if stem == "precision":
                paired_flat(values, output)
            else:
                summary[~summary["family"].isin(("stairs", "aux", "aux_coupled"))].to_csv(
                    output / "robustness_summary.csv", index=False)
    if dynamic:
        events = pd.DataFrame(dynamic)
        events.to_csv(output / "dynamic_tracking_trials.csv", index=False)
        summarize_dynamic(events).to_csv(output / "dynamic_tracking_summary.csv", index=False)
    summary = dict(raw_root=str(raw_root.resolve()), shards=sources, n_trials=len(records),
                   suites=suites, partial=partial)
    (output / "raw_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--suites", nargs="+", default=["flat", "stairs", "aux", "robust"])
    p.add_argument("--partial", action="store_true", help="Analyze the completed shards of an in-progress suite")
    args = p.parse_args()
    run(args.raw, args.output, json.loads(args.config.read_text()), args.suites, args.partial)


if __name__ == "__main__":
    main()
