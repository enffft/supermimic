"""Render publication figures and retain the corresponding representative traces."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_tracking import fields_to_slices
from matplotlib.ticker import PercentFormatter
from tracking_cases import AXES

COLORS = ("#17649a", "#bd4b24", "#00846b")
UNITS = ("m/s", "m/s", "rad/s")
LABELS = (r"$v_x$", r"$v_y$", r"$\omega_z$")
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .24,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 200})


def save(fig, destination, name):
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(destination / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def layout(rows, cols, width=4.0, height=3.05, **kwargs):
    return plt.subplots(rows, cols, figsize=(width*cols, height*rows), layout="constrained", **kwargs)


def axis_rows(summary, axis):
    other = [x for x in AXES if x != axis]
    return summary[(summary.family == "single") & (summary[other].abs().sum(axis=1) < 1.e-7)].sort_values(axis)


def flat_figures(summary, dynamic, traces, dest):
    for zoom in (False, True):
        fig, axes = layout(1, 3, height=3.3)
        for i, (axis, a) in enumerate(zip(AXES, axes)):
            d = axis_rows(summary, axis)
            if zoom:
                d = d[d[axis].abs() <= (.2 if i == 2 else .1) + 1.e-8]
            x, y = d[axis], d[f"mean_{axis}"]
            a.plot(x, x, "--", color=".36", lw=1, label="Ideal")
            a.fill_between(x, d[f"mean_{axis}_q05"], d[f"mean_{axis}_q95"], color=COLORS[i], alpha=.24,
                           label="5th–95th percentile")
            a.plot(x, y, color=COLORS[i], lw=1.4, label="Steady mean")
            a.set(xlabel=f"Command {LABELS[i]} ({UNITS[i]})", ylabel=f"Measured {LABELS[i]} ({UNITS[i]})")
            a.axhline(0, color=".55", lw=.7)
            if i == 0:
                a.legend(loc="upper left", fontsize=8)
        save(fig, dest, "low_speed_tracking" if zoom else "single_axis_response")

    fig, axes = layout(3, 3, height=2.6)
    for a, axis in enumerate(AXES):
        rows = axis_rows(summary, axis)
        for b, other in enumerate(AXES):
            ax = axes[a, b]
            ax.plot(rows[axis], rows[f"steady_rmse_{other}"], color=COLORS[b], label="RMSE")
            ax.plot(rows[axis], rows[f"steady_bias_{other}"], color=COLORS[b], ls="--", label="Bias")
            ax.axhline(0, color=".55", lw=.6)
            ax.set(xlabel=f"Command {LABELS[a]} ({UNITS[a]})", ylabel=f"{LABELS[b]} error ({UNITS[b]})")
    axes[0, 0].legend(fontsize=8)
    save(fig, dest, "three_axis_errors")

    fig, axes = layout(1, 3)
    for i, (ax, axis) in enumerate(zip(axes, AXES)):
        d = axis_rows(summary, axis)
        for sign in (1, -1):
            selected = d[np.sign(d[axis]) == sign].copy()
            selected["speed"] = selected[axis].abs()
            selected = selected.sort_values("speed")
            ax.plot(selected.speed, selected[f"steady_rmse_{axis}"], color=COLORS[(i+(sign < 0)) % 3],
                    label="Positive" if sign > 0 else "Negative")
        ax.set(xlabel=f"Command magnitude ({UNITS[i]})", ylabel=f"{LABELS[i]} RMSE ({UNITS[i]})")
    axes[0].legend()
    save(fig, dest, "direction_asymmetry")

    fig, axes = layout(4, 3, width=3.8, height=2.75)
    for col, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        a, b = AXES[i], AXES[j]
        rows = summary[(summary.family.isin(("single", "coupled"))) &
                       (summary[list(set(AXES) - {a, b})[0]].abs() <= 1.e-8)].copy()
        couples = rows[rows.family == "coupled"]
        xs, ys = np.unique(np.r_[0., couples[a].unique()]), np.unique(np.r_[0., couples[b].unique()])
        rows = rows[rows[a].round(5).isin(xs.round(5)) & rows[b].round(5).isin(ys.round(5))]
        for k, (axis, metric) in enumerate(((a, "rmse"), (b, "rmse"), (a, "bias"), (b, "bias"))):
            ax = axes[k, col]
            pivot = rows.pivot(index=b, columns=a, values=f"steady_{metric}_{axis}").reindex(index=ys, columns=xs)
            values = pivot.to_numpy()
            magnitude = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.
            cmap = "coolwarm" if metric == "bias" else "viridis"
            m = ax.imshow(values, origin="lower", aspect="auto", cmap=cmap,
                          vmin=-magnitude if metric == "bias" else 0., vmax=magnitude)
            ax.set_xticks(np.arange(len(xs)), [f"{v:g}" for v in xs], rotation=45, fontsize=7)
            ax.set_yticks(np.arange(len(ys)), [f"{v:g}" for v in ys], fontsize=7)
            ax.set(xlabel=f"{LABELS[i]} cmd ({UNITS[i]})", ylabel=f"{LABELS[j]} cmd ({UNITS[j]})",
                   title=f"{LABELS[AXES.index(axis)]} {metric.upper()}")
            ax.grid(False)
            fig.colorbar(m, ax=ax, shrink=.8, label=UNITS[AXES.index(axis)])
    save(fig, dest, "coupled_tracking_maps")

    fig, axes = layout(1, 3)
    for i, axis in enumerate(AXES):
        ax = axes[i]
        d = axis_rows(summary, axis)
        for k, w in enumerate(("instantaneous", "0.1", "0.25", "0.5", "1")):
            col = f"steady_rmse_{axis}" if k == 0 else f"avg_{w}s_rmse_{axis}"
            ax.plot(d[axis], d[col], label=w + ("" if k == 0 else " s"), lw=1.05)
        ax.set(xlabel=f"{LABELS[i]} command ({UNITS[i]})", ylabel=f"Steady error ({UNITS[i]})")
    axes[0].legend(fontsize=8)
    save(fig, dest, "temporal_averaging_error")

    if traces:
        fig, axes = layout(2, 3, height=2.65)
        labels = ("Low-speed launch", "Brake", "Reverse lateral", "Reverse yaw", "Mode change", "Ramped forward")
        names = ("start_vx_+0.050", "brake_vx", "reverse_vy_+1", "reverse_wz_+1", "switch_modes", "ramp_vx")
        for ax, name, label in zip(axes.flat, names, labels):
            if name in traces:
                draw_velocity(ax, traces[name], label)
            else:
                ax.set_visible(False)
        figure_legend(fig, axes.flat)
        save(fig, dest, "step_and_switch_tracking")
        fig, axes = layout(2, 3, height=2.55)
        for i, axis in enumerate(AXES):
            key = f"sine_{axis}_0.25hz"
            if key in traces:
                draw_velocity(axes[0, i], traces[key], f"{LABELS[i]} at 0.25 Hz", single_axis=i)
            d = dynamic[(dynamic.profile == "sine") & (dynamic.axis == axis)].sort_values("frequency_hz")
            ax, p = axes[1, i], axes[1, i].twinx()
            ax.plot(d.frequency_hz, d.amplitude_ratio, "o-", color=COLORS[0])
            p.plot(d.frequency_hz, d.phase_lag_deg, "s--", color=COLORS[1])
            p.spines["right"].set_visible(True)
            p.grid(False)
            ax.set(xlabel="Frequency (Hz)", ylabel="Amplitude ratio")
            p.set_ylabel("Lag (deg)", color=COLORS[1])
        save(fig, dest, "sine_frequency_response")
        fig, axes = layout(1, 3, height=3.2)
        for i, (name, ax) in enumerate(zip(("vx_+0.300", "vy_+0.200", "wz_+0.400"), axes)):
            if name not in traces:
                continue
            trace, s, dt, trial = traces[name]
            xy = trace[:, s["base_position"]][:, :2] - np.asarray(trial["start"][:2])
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS[i])
            ax.scatter(xy[0, 0], xy[0, 1], marker="o", color=".4", label="Start")
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="x", color="#202734", label="End")
            ax.set(xlabel="World X (m)", ylabel="World Y (m)", title=name.split("_")[0])
            ax.set_aspect("equal", adjustable="datalim")
        axes[0].legend(fontsize=8)
        save(fig, dest, "world_xy_trajectories")
        names = [k for k in ("vx_+0.300", "vy_+0.200", "wz_+0.400") if k in traces]
        if names:
            signals(traces, names, dest, "flat_wheel_leg_coordination")


def draw_velocity(ax, item, title, single_axis=None):
    trace, s, dt, row = item
    time_s = (np.arange(len(trace)) + 1) * dt
    command, actual = trace[:, s["command"]], trace[:, s["velocity_body"]]
    for i in range(3) if single_axis is None else (single_axis,):
        if single_axis is None and i == 2 and np.abs(command[:, 2]).max() == 0:
            continue
        ax.plot(time_s, actual[:, i], lw=1.05, color=COLORS[i], label=f"{LABELS[i]} measured")
        ax.plot(time_s, command[:, i], "--", lw=.9, color=COLORS[i], label=f"{LABELS[i]} command")
    ax.set(xlabel="Time (s)", title=title, ylabel=(UNITS[single_axis] if single_axis is not None else "m/s or rad/s"))


def figure_legend(fig, axes):
    handles = {}
    for a in axes:
        h, labels = a.get_legend_handles_labels()
        handles.update(zip(labels, h))
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncol=min(6, len(handles)), fontsize=8)


def signals(traces, names, destination, name):
    fig, axes = layout(5, len(names), width=4.1, height=1.95, squeeze=False)
    for col, key in enumerate(names):
        trace, s, dt, trial = traces[key]
        t = (np.arange(len(trace))+1)*dt
        row = axes[:, col]
        draw_velocity(row[0], traces[key], key.replace("_", " "), single_axis=0 if trial["kind"] != "flat" else None)
        plots = [
            (np.linalg.norm(trace[:, s["wheel_force_world"]].reshape(-1, 4, 3), axis=-1), "Wheel force (N)"),
            (trace[:, s["wheel_velocity"]], "Wheel speed (rad/s)"),
            (trace[:, s["slip_tangent_m_s"]], "Tangential slip (m/s)"),
            (trace[:, s["leg_velocity"]][:, (2, 5, 8, 11)], "Calf speed (rad/s)"),
        ]
        for idx, (values, label) in enumerate(plots, 1):
            for w, color in enumerate((*COLORS, "#7260a5")):
                y = values[:, w]
                if idx == 3:
                    y = np.where(trace[:, s["wheel_contact"]][:, w].astype(bool), y, np.nan)
                row[idx].plot(t, y, lw=.85, color=color, label=("FL", "FR", "RL", "RR")[w])
                if idx == 2:
                    row[idx].plot(t, trace[:, s["wheel_velocity_target"]][:, w], "--", lw=.65, color=color)
            row[idx].set(ylabel=label, xlabel="Time (s)")
        markers = [(trial.get(k), label) for k, label in (("first_riser_contact_s", "Contact"),
                   ("front_clear_s", "Front"), ("rear_clear_s", "Rear"), ("crossing_s", "Pass"))]
        for event_time, label in markers:
            if event_time is None:
                continue
            for ax in row:
                ax.axvline(event_time, color=".30", lw=.7, ls=":")
            row[0].annotate(label, (event_time, .94), xycoords=("data", "axes fraction"),
                            ha="right", fontsize=7, rotation=90, va="top")
        row[1].legend(ncol=4, fontsize=8)
    save(fig, destination, name)


def terrain_figures(summary, trials, flat, traces, dest, config):
    stairs = summary[summary.family == "stairs"].sort_values("vx")
    if stairs.empty:
        return
    heights = np.array(config["terrain"]["stair_heights_m"])*100
    fig, axes = layout(2, 4, width=3.5, height=3.25)
    for i, kind in enumerate(("up", "down")):
        d = stairs[stairs.kind == kind]
        for j, (field, title, cmap) in enumerate((
            ("success_rate", "Success", "viridis"), ("full_rmse_vx", "RMSE (m/s)", "magma"),
            ("steady_bias_vx", "Bias (m/s)", "coolwarm"), ("crossing_s", "Crossing time (s)", "cividis"),
        )):
            a = axes[i, j]
            tab = d.pivot(index="level", columns="vx", values=field).reindex(range(len(heights)))
            low = -np.nanmax(np.abs(tab)) if field == "steady_bias_vx" and np.isfinite(tab).any().any() else 0.
            high = 1. if j == 0 else None
            m = a.imshow(tab, origin="lower", aspect="auto", cmap=cmap, vmin=low, vmax=high)
            a.set_xticks(np.arange(len(tab.columns)), [f"{v:g}" for v in tab.columns], rotation=45, fontsize=7)
            a.set_yticks(np.arange(len(heights)), [f"{h:g}" for h in heights], fontsize=8)
            a.set(xlabel="Forward command (m/s)", ylabel="Riser height (cm)", title=f"{kind.title()} · {title}")
            a.grid(False)
            if j == 0:
                for row, level in enumerate(tab.index):
                    for col, v in enumerate(tab.columns):
                        c = d[(d.level == level) & np.isclose(d.vx, v)]
                        if len(c):
                            s, n = int(c.iloc[0].success_count), int(c.iloc[0].n)
                            a.text(col, row, f"{s}/{n}", va="center", ha="center", fontsize=6,
                                   color="white" if s/n < .65 else "#142013")
            fig.colorbar(m, ax=a, shrink=.76)
    save(fig, dest, "stair_height_speed_heatmaps")

    fig, axes = layout(1, 2, width=5.2, height=3.5)
    for a, kind in zip(axes, ("up", "down")):
        for level, d in stairs[stairs.kind == kind].groupby("level"):
            color = plt.cm.viridis(level/(len(heights)-1))
            a.fill_between(d.vx, d.success_ci_low, d.success_ci_high, color=color, alpha=.13)
            a.plot(d.vx, d.success_rate, "o-", ms=3, color=color, label=f"{heights[level]:g} cm")
        a.set(xlabel="Forward command (m/s)", ylabel="Success rate", ylim=(-.025, 1.025), title=kind.title())
        a.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(ncol=2, fontsize=8)
    save(fig, dest, "stair_success_by_speed")

    if not flat.empty and not summary[summary.family == "aux"].empty:
        fig, axes = layout(1, 2, width=5.4, height=3.55)
        for i, (ax, metric) in enumerate(zip(axes, ("matched_2_5s_rmse_vx", "matched_2_5s_bias_vx"))):
            commands = config["terrain"]["aux_vx"]
            base = axis_rows(flat, "vx")
            base = base[base.vx.round(4).isin(commands)]
            ax.plot(base.vx, base[metric], "o-", color="#222222", label="Flat")
            for t, d in summary[summary.family == "aux"].groupby("kind"):
                level = 2 if 2 in set(d.level) else d.level.min()
                median = d[d.level == level].sort_values("vx")
                bounds = d.groupby("vx")[metric].agg(["min", "max"])
                curve, = ax.plot(median.vx, median[metric], "o-", ms=3, label=t.replace("_", " ") + f" L{level}")
                ax.fill_between(bounds.index, bounds["min"], bounds["max"], color=curve.get_color(), alpha=.10)
            ax.set(xlabel="Forward command (m/s)", ylabel="Body $v_x$ " + ("RMSE" if i == 0 else "bias") + " (m/s)",
                   title="Common interval 2–5 s")
        axes[1].legend(fontsize=8, ncol=2)
        save(fig, dest, "terrain_vs_flat")

    fig, axes = layout(1, 3, width=4.1, height=3.6)
    keys = ["approach_rmse_vx", "contact_to_front_rmse_vx", "front_to_rear_rmse_vx",
            "rear_to_clear_rmse_vx", "recovery_rmse_vx"]
    clean = trials[(trials.family == "stairs") & trials.success]
    for i, kind in enumerate(("up", "down")):
        g = clean[clean.kind == kind]
        data = [g[k].dropna().to_numpy() for k in keys if k in g]
        if data:
            axes[0].boxplot(data, positions=np.arange(len(data))+.25*i, widths=.22, showfliers=False,
                            patch_artist=True, boxprops={"facecolor": COLORS[i], "alpha": .5})
        recovered = g[g.recovery_time_s.notna()]
        if len(recovered):
            axes[1].hist(recovered.recovery_time_s, bins=np.arange(0, 3.15, .15), alpha=.55,
                         color=COLORS[i], label=f"{kind} ({len(recovered)}/{len(g)})")
    axes[0].set_xticks(np.arange(len(keys))+.125, ("Approach", "Contact to front", "Front to rear", "Rear to pass", "Recovery"),
                       rotation=30, ha="right", fontsize=8)
    axes[0].set(ylabel="Body $v_x$ RMSE (m/s)")
    axes[1].set(xlabel="Recovery onset (s)", ylabel="Trials")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=8)
    outcomes = trials[(trials.family == "stairs") & ~trials.success].groupby(["kind", "outcome"]).size().unstack(fill_value=0)
    if not outcomes.empty:
        outcomes.plot.bar(ax=axes[2], stacked=True, rot=0, colormap="tab20c", legend=True)
        axes[2].legend(fontsize=7)
    axes[2].set(xlabel="Terrain", ylabel="Failed trials")
    save(fig, dest, "terrain_phases_recovery_failures")

    sensitivity = summary[summary.family.isin(("yaw", "friction", "spawn", "tread", "pitch", "joint"))]
    if not sensitivity.empty:
        fields = [(family, field) for family, field in (("yaw", "yaw_deg"), ("friction", "wheel_friction"),
                  ("spawn", "spawn_x"), ("tread", "tread"), ("pitch", "pitch_deg"), ("joint", "joint"))
                  if family in set(sensitivity.family)]
        cols = min(3, len(fields))
        fig, axes = layout((len(fields)+cols-1)//cols, cols, height=3.0, squeeze=False)
        for ax, (family, field) in zip(axes.flat, fields):
            fs = sensitivity[(sensitivity.family == family) & (sensitivity.level == 5)]
            for (kind, v), g in fs.groupby(["kind", "vx"]):
                if field not in g:
                    x = np.asarray([.0])
                else:
                    g = g.sort_values(field)
                    x = g[field].to_numpy()
                ax.plot(x, g.success_rate, "o-", ms=3, label=f"{kind}, {v:g} m/s")
                ax.fill_between(x, g.success_ci_low, g.success_ci_high, alpha=.13)
            ax.set(title=family, ylabel="Success rate", ylim=(-.02, 1.02))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        for ax in list(axes.flat)[len(fields):]:
            ax.set_visible(False)
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend(fontsize=7)
        save(fig, dest, "terrain_robustness")

    en = [key for key in ("low_speed_20cm_failure", "mid_speed_20cm_success", "high_tracking_error_success",
                          "slow_or_censored_recovery", "high_slip_or_wheel_blockage") if key in traces]
    if en:
        fig, ax = layout(len(en), 1, width=8., height=2.35, squeeze=False)
        for a, key in zip(ax.flat, en):
            draw_velocity(a, traces[key], key.replace("_", " "), single_axis=0)
        figure_legend(fig, ax.flat)
        save(fig, dest, "terrain_representative_responses")
        for i in range(0, len(en), 3):
            signals(traces, en[i:i+3], dest, "terrain_contact_coordination" + ("_additional" if i else ""))


def representative_cases(flat, terrain):
    selected = {}
    stage = ("start_vx_+0.050", "brake_vx", "reverse_vy_+1", "reverse_wz_+1", "switch_modes", "ramp_vx",
             "vx_+0.300", "vy_+0.200", "wz_+0.400", *(f"sine_{a}_0.25hz" for a in AXES))
    if not flat.empty:
        for name in stage:
            d = flat[flat.condition == name].sort_values("seed")
            if len(d):
                selected[name] = d.iloc[0]
    if not terrain.empty:
        up = terrain[(terrain.kind == "up") & (terrain.level == 5) & (terrain.family == "stairs")]
        success = terrain[(terrain.family == "stairs") & terrain.success]
        candidates = (
            ("low_speed_20cm_failure", up[(up.vx <= .10) & ~up.success].sort_values(["vx", "seed"])),
            ("mid_speed_20cm_success", up[(up.vx.between(.30, .50)) & up.success].sort_values(["vx", "seed"])),
            ("high_tracking_error_success", success.sort_values("full_rmse_vx", ascending=False)),
            ("slow_or_censored_recovery", success[(success.recovery_recorded_s >= 2.98) &
                                                  (success.recovery_time_s.isna() | (success.recovery_time_s > 1.5))]
                                                 .sort_values("recovery_time_s", ascending=False, na_position="first")),
            ("high_slip_or_wheel_blockage", terrain[(terrain.family == "stairs") & ((terrain.slip_rms_m_s >= .3) |
                                           (terrain.wheel_jam_proxy_s >= .5))].sort_values("slip_rms_m_s", ascending=False)),
        )
        for name, d in candidates:
            if len(d):
                selected[name] = d.iloc[0]
    return selected


def load_representative(raw, selections, output):
    by_shard = {}
    for key, row in selections.items():
        by_shard.setdefault(row.trace_file, []).append((key, row))
    output.parent.mkdir(parents=True, exist_ok=True)
    traces, arrays, meta = {}, {}, {}
    for file, cases in by_shard.items():
        p = raw / file
        plan = json.loads((p.parent / "plan.json").read_text())
        collected = json.loads(p.with_suffix(".json").read_text())
        s, dt = fields_to_slices(plan["fields"]), plan["control_dt_s"]
        with np.load(p) as r:
            trace, lengths = r["trace"], r["lengths"]
            for name, row in cases:
                index = int(row.trace_row)
                values = trace[:lengths[index], index].copy()
                trial = dict(collected["trials"][index])
                for event in ("first_riser_contact_s", "front_clear_s", "rear_clear_s", "crossing_s"):
                    time_s = row.get(event)
                    trial[event] = float(time_s) if pd.notna(time_s) else None
                traces[name] = (values, s, dt, trial)
                arrays[name] = values
                meta[name] = dict(trial=trial, condition=collected["conditions"][row.condition],
                                  fields=plan["fields"], control_dt_s=dt, outcome=row.outcome)
    np.savez_compressed(output, **arrays)
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return traces


def frame(path):
    return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    flat, flat_trials, dynamic = (frame(a.data / name) for name in ("precision_summary.csv", "precision_trials.csv",
                                                                     "dynamic_tracking_summary.csv"))
    terrain, terrain_trials = (frame(a.data / name) for name in ("terrain_summary.csv", "terrain_trials.csv"))
    traces = load_representative(a.raw, representative_cases(flat_trials, terrain_trials), a.data / "representative_traces.npz")
    config = json.loads(a.config.read_text())
    if not flat.empty:
        flat_figures(flat, dynamic, traces, a.figures)
    if not terrain.empty:
        terrain_figures(terrain, terrain_trials, flat, traces, a.figures, config)


if __name__ == "__main__":
    main()
