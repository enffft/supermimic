"""Three fixed-policy benchmark and arc-length timed meeting trajectories."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from evaluate_structured_joint import (
    CONFIG,
    Trial,
    cartesian_groups,
    load_entries,
    roll_batch,
    trial_sets,
)
from external_actor import WEIGHT_SHA, ExternalRollout, default_q, external_entry, joints, wheels
from group_meeting_materials import TERRAIN_ROWS, save_csv
from group_meeting_original import paths
from group_meeting_rollouts import (
    DT,
    OURS_SHA,
    StateRecorder,
    angle_difference,
    integrate_commands,
    metrics,
    sha,
)
from reference_source import aligned_source
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from training_acceleration import ordered_physics

METHODS = ("uw_rl_mjlab", "go2w_supermimic", "Ours")
CASES = ("irregular_loop", "figure8", "low_speed_lateral", "low_speed_stairs")
STAIR_MANEUVERS = ("stair12_up_vy015", "stair16_up_vy015", "stair12_up_wz030", "stair16_up_wz030")
# Actual stored V7 stage 1 and V8 command box, intersected with PPO final configuration.
BOX = np.array([[-0.5, 1.0], [-0.4, 0.4], [-1.0, 1.0]])
PPO_START = np.array([[-0.3, 0.8], [-0.2, 0.2], [-0.8, 0.8]])
POINTS = np.array(
    [
        [-1.0, -1.0],
        [-0.96, -0.72],
        [-1.28, -0.35],
        [-1.38, 0.05],
        [-1.05, 0.30],
        [-0.79, 0.57],
        [-0.67, 1.02],
        [-0.37, 1.15],
        [0.02, 1.12],
        [0.19, 0.72],
        [0.43, 0.59],
        [0.82, 0.83],
        [1.12, 0.90],
        [1.40, 0.65],
        [1.48, 0.23],
        [1.45, -0.05],
        [1.12, -0.12],
        [1.07, -0.42],
        [1.15, -0.91],
        [0.90, -1.06],
        [0.48, -1.08],
        [0.18, -1.06],
        [-0.05, -0.82],
        [-0.34, -0.72],
        [-0.60, -0.79],
        [-0.82, -1.02],
        [-1.0, -1.0],
    ]
)


class OriginalActor:
    """V7 ONNX with its own native observation history and physical targets."""

    def __init__(self, reference, step):
        import onnxruntime as ort

        self.source = paths(reference, step)
        meta = json.loads(self.source["json"].read_text())
        assert meta["env_action_order"] == list(range(16)) and meta["history"] == 5
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.source["onnx"]), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        assert self.session.get_inputs()[0].shape == ["batch", 245]

    def bind(self, bridge, index):
        return OriginalRollout(self.session, bridge, index)


class OriginalRollout:
    def __init__(self, session, bridge, index):
        self.session, self.index, self.data = session, index, bridge.robot.data
        self.legs, _ = bridge.robot.find_joints(
            joints(("FL", "FR", "RL", "RR")), preserve_order=True
        )
        names = joints(("FL", "FR", "RL", "RR"))
        wheel_names = wheels(("FL", "FR", "RL", "RR"))
        self.position = bridge.env.action_manager.get_term("joint_pos")
        self.velocity = bridge.env.action_manager.get_term("wheel_vel")
        self.leg_order = [names.index(n) for n in self.position.target_names]
        self.wheel_order = [wheel_names.index(n) for n in self.velocity.target_names]
        self.nominal = self.data.joint_pos.new_tensor(default_q(("FL", "FR", "RL", "RR")))
        self.scale = self.nominal.new_tensor([0.25, 0.6, 0.8] * 4)
        n = len(self.data.joint_pos[index])
        self.age = self.nominal.new_zeros(n, dtype=torch.long)
        self.previous = self.nominal.new_zeros(n, 16)
        self.history = None

    def reset(self, local_mask=None):
        ExternalRollout.reset(self, local_mask)

    def __call__(self, command):
        d, i = self.data, self.index
        terms = (
            d.root_link_ang_vel_b[i],
            d.projected_gravity_b[i],
            d.joint_pos[i][:, self.legs] - self.nominal,
            d.joint_vel[i][:, self.legs] * 0.05,
            self.previous,
            command,
        )
        if self.history is None:
            self.history = [x[:, None].expand(-1, 5, -1).clone() for x in terms]
        else:
            reset = (self.age == 0)[:, None, None]
            self.history = [
                torch.where(reset, x[:, None], torch.cat((h[:, 1:], x[:, None]), 1))
                for h, x in zip(self.history, terms)
            ]
        obs = torch.cat([h.flatten(1) for h in self.history], 1).cpu().numpy()
        raw = self.session.run(["action"], {"proprioception": obs})[0]
        if not np.isfinite(obs).all() or not np.isfinite(raw).all():
            raise FloatingPointError("V7 ONNX produced nonfinite observation/action")
        self.previous = torch.as_tensor(raw, device=command.device)
        self.age += 1
        legs = (self.nominal + self.scale * self.previous[:, :12])[:, self.leg_order]
        wheel = (35 * self.previous[:, 12:]).clamp(-35, 35)[:, self.wheel_order]
        return torch.cat(
            (
                ExternalRollout.encode(self, self.position, legs),
                ExternalRollout.encode(self, self.velocity, wheel),
            ),
            1,
        )


def trajectory_schedule(name, initial_yaw):
    # Shape is fixed before simulation. Use chord-length knots for the periodic spline.
    u = np.linspace(0.0, 1.0, 40001)
    if name == "irregular_loop":
        points = POINTS * 1.2
        knots = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        spline = CubicSpline(knots / knots[-1], points, bc_type="periodic")
        pos, derivative = spline(u), spline(u, 1)
    else:
        phase = 2 * np.pi * u
        pos = np.column_stack((1.8 * np.sin(phase), 0.6 * np.sin(2 * phase)))
        derivative = 2 * np.pi * np.column_stack((1.8 * np.cos(phase), 1.2 * np.cos(2 * phase)))
    arc = np.r_[0.0, cumulative_trapezoid(np.linalg.norm(derivative, axis=1), u)]
    length = arc[-1]
    fraction = arc / length
    yaw = initial_yaw + (
        0.4 * np.sin(2 * np.pi * fraction) + 0.15 * np.sin(4 * np.pi * fraction)
        if name == "irregular_loop"
        else np.zeros_like(u)
    )
    tangent = derivative / np.linalg.norm(derivative, axis=1)[:, None]
    c, s = np.cos(yaw), np.sin(yaw)
    body = np.column_stack(
        (c * tangent[:, 0] + s * tangent[:, 1], -s * tangent[:, 0] + c * tangent[:, 1])
    )
    # Time parameterization respects directional speed limits, including the
    # shared negative vx and lateral limits, without clipping any command axis.
    desired = PchipInterpolator(
        [0, 0.04, 0.055, 0.09, 0.14, 0.21, 0.26, 0.88, 0.94, 0.98, 1],
        [0.08, 0.08, 0.12, 0.12, 0.32, 0.32, 0.55, 0.55, 0.32, 0.12, 0.08],
    )(fraction)
    x_limit = np.where(body[:, 0] >= 0.0, 0.98, 0.495)
    pressure = (np.abs(body[:, 0]) / x_limit) ** 16 + (np.abs(body[:, 1]) / 0.395) ** 16
    speed = (desired**-16 + pressure) ** (-1 / 16)
    edge = np.minimum(arc, length - arc)
    taper = np.clip(edge / 0.075, 0, 1)
    speed *= np.sqrt(taper * (2 - taper))
    # Integration on arc intervals using midpoints avoids the zero-speed endpoints.
    mids = 0.5 * (arc[1:] + arc[:-1])
    speed_mid = np.interp(mids, arc, speed)
    time = np.r_[0.0, np.cumsum(np.diff(arc) / speed_mid)]
    duration = np.ceil(time[-1] / DT) * DT
    grid = np.arange(round(duration / DT) + 1) * DT
    progress = PchipInterpolator(time / time[-1] * duration, arc)(grid)
    xy = np.column_stack([PchipInterpolator(arc, pos[:, i])(progress) for i in range(2)])
    xy -= xy[0]
    heading = PchipInterpolator(arc, yaw)(progress)
    theta = np.diff(heading)
    sinc = np.sinc(theta / np.pi)
    curn = 0.5 * theta * np.sinc(theta / (2 * np.pi)) ** 2
    delta = np.diff(xy, axis=0) / DT
    c, s = np.cos(heading[:-1]), np.sin(heading[:-1])
    body_delta = np.column_stack(
        (c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1])
    )
    den = sinc**2 + curn**2
    command = np.column_stack(
        (
            (sinc * body_delta[:, 0] + curn * body_delta[:, 1]) / den,
            (-curn * body_delta[:, 0] + sinc * body_delta[:, 1]) / den,
            theta / DT,
        )
    )
    # One zero-command control interval at reset, one at the end. Both motion
    # endpoints are already near zero due to the arc-length taper.
    sequence = np.vstack((np.zeros(3), command, np.zeros(3), np.zeros(3))).astype(np.float32)
    duration = (len(sequence) - 1) * DT
    ref = integrate_commands([0.0, 0.0, initial_yaw], sequence[:-1])
    np.testing.assert_allclose(ref[1:-1, :2], xy, atol=2e-6)
    assert np.max(np.abs(ref[-1, :2])) < 2e-6
    assert np.all(sequence >= BOX[:, 0] - 1e-6) and np.all(sequence <= BOX[:, 1] + 1e-6)
    return duration, sequence, float(length)


BINS = (
    ("startup/stop", 0.0, 0.079),
    ("very low", 0.079, 0.10),
    ("low", 0.10, 0.16),
    ("transition", 0.16, 0.20),
    ("normal", 0.20, 0.40),
    ("transition high", 0.40, 0.50),
    ("medium-high", 0.50, 0.61),
)


def speed_summary(command):
    speed = np.linalg.norm(command[:, :2], axis=1)
    return {label: float(np.sum((speed >= a) & (speed < b)) * DT) for label, a, b in BINS}


def outside(command, box):
    return bool(((command < box[:, 0] - 1e-6) | (command > box[:, 1] + 1e-6)).any())


def entries_for(args, selected):
    ppo = external_entry(args.external)
    ppo["iteration"] = METHODS[0]
    orig = OriginalActor(args.reference, selected)
    baseline = dict(
        iteration=METHODS[1],
        path=str(orig.source["onnx"].resolve()),
        sha256=sha(orig.source["onnx"]),
        dt=0.02,
        external=orig,
    )
    (ours,) = load_entries([args.ours], args.device)
    ours["iteration"] = METHODS[2]
    return [ppo, baseline, ours]


def benchmark(args, entries):
    cases = trial_sets()
    terrain_names = {row[1] for row in TERRAIN_ROWS} | {"slope_7p8_vx030", "rubble_8cm_vx030"}
    # Choose only the needed historical conditions and a compact supplemental range.
    suites = {
        "precision_flat": cases["precision_flat"],
        "complex_terrain": [t for t in cases["complex_terrain"] if t.name in terrain_names],
        "low_speed": cases["low_speed"],
        "range": [Trial(f"vx={v:+.2f}", (v, 0.0, 0.0)) for v in (0.2, 0.4, 0.5, 0.6, -0.2, -0.5)]
        + [
            Trial("mixed_forward_left_turn", (0.3, 0.1, 0.2)),
            Trial("mixed_reverse_right_turn", (-0.3, -0.1, -0.2)),
        ],
        "fixed_stop": [
            Trial(
                "flat_stop_restart",
                (0.3, 0.0, 0.0),
                15.0,
                phases=((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), (0.3, 0.0, 0.0)),
                phase_durations=(5.0, 5.0, 5.0),
            ),
            replace(
                next(t for t in cases["start_stop"] if t.name == "stop_rubble_vx030"),
                seconds=14.0,
                stop_trigger=None,
            ),
            replace(
                next(t for t in cases["start_stop"] if t.name == "stop_slope_up_vx030"),
                seconds=16.0,
                stop_trigger=None,
            ),
        ],
    }
    target = args.output / "data"
    all_rows, protocols, traces = {}, {}, {}
    for suite, trials in suites.items():
        rows = []
        protocols[suite] = []
        for group in cartesian_groups(entries, trials, suite):
            result, trace, protocol = roll_batch(
                group, args.device, suite, True, extended_telemetry=True
            )
            protocols[suite].append(protocol)
            for row in result:
                t = next(t for t in trials if t.name == row["case"])
                data = trace[f"{row['iteration']}_{row['case']}"]
                cmd = data[:, 41:44]
                analysis = data[data[:, 0] > t.entry_prefix_s]
                row.update(
                    suite=suite,
                    outside_common_box=outside(cmd, BOX),
                    outside_ppo_initial_box=outside(cmd, PPO_START),
                    post_entry_command_rmse=np.sqrt(
                        np.mean((analysis[:, 4:7] - analysis[:, 41:44]) ** 2, axis=0)
                    ).tolist()
                    if len(analysis)
                    else None,
                )
                rows.append(row)
                traces[f"{suite}_{row['iteration']}_{row['case']}"] = data
            print(suite, protocol["terrain"], len(result), flush=True)
        all_rows[suite] = rows
    cols = [r for rows in all_rows.values() for r in rows]
    # CSV array fields are JSON so the existing table/report readers can reuse them.
    save_csv(
        target / "common_trials.csv",
        [
            {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()}
            for r in cols
        ],
    )
    (target / "common_protocols.json").write_text(json.dumps(protocols, indent=2) + "\n")
    np.savez_compressed(target / "raw_rollouts" / "common_traces.npz", **traces)


def capture(args, entries, name, yaw):
    # Reuse the original evaluator's paired reset, actuator mapping and termination.
    from group_meeting_rollouts import capture as capture_shared

    trial_override = next((t for t in trial_sets()["complex_terrain"] if t.name == name), None)
    if name in ("irregular_loop", "figure8"):
        duration, sequence, length = trajectory_schedule(name, yaw)
        meta = dict(
            duration_s=duration,
            arc_length_m=length,
            speed_duration_s=speed_summary(sequence[:-1]),
            command_min=sequence.min(0).tolist(),
            command_max=sequence.max(0).tolist(),
            outside_common_box=outside(sequence, BOX),
            outside_ppo_initial_box=outside(sequence, PPO_START),
        )
        print(name, meta, flush=True)
    else:
        sequence = None
        meta = {}
    capture_shared(
        name,
        entries,
        args,
        {"common": {"low_speed": {"protocols": [{"reset_pose_offset": [yaw]}]}}},
        methods=METHODS,
        continuous_sequence=sequence,
        trial_override=trial_override,
    )
    path = args.output / "data" / f"{name}_evaluation.json"
    report = json.loads(path.read_text())
    report["schedule"] = meta
    path.write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("benchmark", "capture"))
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--ours", type=Path, required=True)
    p.add_argument("--external", type=Path, required=True)
    p.add_argument("--benchmark-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cases", nargs="+", choices=CASES + STAIR_MANEUVERS, default=CASES)
    args = p.parse_args()
    if args.operation == "benchmark" and (args.output / "data" / "common_trials.csv").exists():
        p.error("Choose a new benchmark output directory")
    if args.operation == "capture":
        for case in args.cases:
            if any((args.output / "data").glob(case + "_*")):
                p.error(f"Choose a new destination for {case}")
    assert sha(args.ours) == OURS_SHA and sha(args.external) == WEIGHT_SHA
    selected = json.loads((args.output / "data" / "policy_selection.json").read_text())[
        "selected_step"
    ]
    yaw = json.loads(args.benchmark_manifest.read_text())["common"]["low_speed"]["protocols"][0][
        "reset_pose_offset"
    ][-1]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with aligned_source(args.reference, accelerated=True, optimization_config=CONFIG) as source:
        sys.path[:0] = [str(source), str(source / "scripts")]
        with ordered_physics("queued", args.device), torch.no_grad():
            entries = entries_for(args, selected)
            if args.operation == "benchmark":
                benchmark(args, entries)
            else:
                for name in args.cases:
                    capture(args, entries, name, yaw)


if __name__ == "__main__":
    main()
