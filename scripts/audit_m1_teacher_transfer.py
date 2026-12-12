"""First-ball probes on the dynamic M1 banks. No assistance, optimizer or policy changes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, quat_apply, quat_apply_inverse, wrap_to_pi
from supermimic.sugarv2.ball_teacher import (
    BALL,
    BALL_VEL,
    CONTACT,
    STATE_SIZE,
    TCP,
    Teacher,
    TeacherTask,
    reference_motor_targets,
)
from supermimic.sugarv2.control import TCP_OFFSET
from supermimic.sugarv2.dynamic_actions import (
    install_limits,
    motor_coordinates,
    observation_coordinates,
)
from supermimic.sugarv2.dynamic_reference import (
    ATTACHED,
    GRASP_END,
    IMPACT,
    JOINTS,
    LIFT,
    RECOVER,
    REF_BALL,
    REF_TCP,
    TCP_VEL,
    VELOCITIES,
    CommandTeacher,
    MotionBank,
)
from supermimic.sugarv2.dynamic_train import (
    checkpoint,
    evaluation_references,
    make_model,
    policy_config,
)
from supermimic.sugarv2.dynamic_unilab import END_REASONS, BallCollectionLane

ROOT = Path("logs/m1_multiball")
FINAL = ROOT / "teacher_full_residual_dynamic_bank_240min/teacher.pt"
MIDDLE = ROOT / "teacher_aligned_stability_slip_wait_60min/teacher_000513.pt"
LEGACY = Path("logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt")


def describe(ref):
    end = ref.events[0, IMPACT]
    root = ref.frames[: end + 1, :13]
    yaw = heading_yaw(torch.from_numpy(root[:, 3:7])).numpy()
    return {
        "id": ref.record["id"],
        "seed": ref.record["seed"],
        "balls": len(ref.order),
        "grasp_frame": int(end),
        "j4_rad": float(ref.joints[end, 19]),
        "yaw_travel_rad": float(np.abs(np.diff(np.unwrap(yaw))).sum()),
        "path_m": float(np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum()),
        "base_ball_xy_m": float(np.linalg.norm(root[0, :2] - ref.frames[0, REF_BALL][:2])),
    }


class Legacy:
    """Bridge 1049 to the new scene only for a distribution-shift diagnostic."""

    index = TeacherTask.index
    goals = TeacherTask.goals

    def __init__(self, lane, refs, path):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        meta = saved["metadata"]
        self.actor = Teacher().eval()
        self.actor.load_state_dict(saved["teacher"])
        center, scale = meta["motor_center"], meta["motor_scales"]
        bank = lane.bank
        self.center, self.scale = torch.tensor(center), torch.tensor(scale)
        self.q_center = torch.tensor((*center, 0.025, 0.025))
        self.q_scale = torch.tensor((*scale, 0.025, 0.025))
        self.basket, self.wheel_idx, self.future = bank.basket, bank.wheels, bank.future
        self.origin = bank.state_origin[:STATE_SIZE].clone()
        self.norm = bank.state_scale[:STATE_SIZE].clone()
        self.origin[JOINTS], self.norm[JOINTS] = self.q_center, self.q_scale
        # Cover the delayed lift cap, preview and 100 consecutive post-lift steps.
        self.length = bank.events[:, 0, LIFT] + 180
        clips, tcp = [], []
        for r, n in zip(refs, self.length.tolist(), strict=True):
            f = r.frames[:n]
            clips.append(
                SimpleNamespace(root=f[:, :13], joints=f[:, JOINTS], velocities=f[:, VELOCITIES])
            )
            with np.load(r.path / "episode.npz") as archive:
                tcp.append(archive["ee_pose_reference_world"][:n, :3])

        def pad(arrays):
            return torch.tensor(
                np.stack(
                    [a[np.minimum(np.arange(int(self.length.max())), len(a) - 1)] for a in arrays]
                ),
                dtype=torch.float32,
            )

        f = pad([r.frames for r in refs])
        self.data = {
            "root": f[..., :13],
            "joints": f[..., JOINTS],
            "velocities": f[..., VELOCITIES],
            "ball": f[..., REF_BALL],
            "attached": f[..., ATTACHED].squeeze(-1),
            "tcp": pad(tcp),
        }
        self.prior = pad(
            reference_motor_targets(lane.model, clips, np.array(center), np.array(scale))
        )
        self.calibrated = pad(
            reference_motor_targets(lane.model, clips, lane.center.numpy(), lane.scale.numpy())
        )
        self.offset = torch.tensor(TCP_OFFSET)

    def action(self, lane, state, variant, last):
        rows, frame = lane.rows, lane.frame
        # Already stopped rows still have to participate in the fixed-size batch.
        index = (frame + 1).minimum(self.length - 1)
        if variant == "calibrated":
            return self.calibrated[rows, index], last
        prior = self.prior[rows, index]
        if variant == "legacy":
            s = state[:, :STATE_SIZE].clone()
            s[:, :3] -= self.basket
            s[:, BALL] -= self.basket
            s[:, TCP] = (
                lane.tool + quat_apply(lane.tool_q, self.offset.expand_as(lane.tool)) - self.basket
            )
            prior = self.actor(
                (s - self.origin) / self.norm, last, self.goals(s, rows, frame), prior
            ).tanh()
        result = prior.clone()
        result[:, :-1] = (self.center + prior[:, :-1] * self.scale - lane.center) / lane.scale
        return result, prior


def contact_probe(model, bank, trace):
    """Open-loop prediction on recorded actions ending before or at the first lift/termination."""
    states, actions, targets, valid = (torch.stack(x) for x in zip(*trace, strict=True))
    output = {}
    for horizon in (1, 8, 32):
        # Keep every bilateral endpoint; subsample non-contacts for speed.
        truth = targets[..., CONTACT].gt(0.5).all(-1)
        select = truth | (torch.arange(len(trace))[:, None] % 16 == 0)
        end, row = (select & valid).nonzero(as_tuple=True)
        enough = end >= horizon - 1
        end, row = end[enough], row[enough]
        start = end - horizon + 1
        state = states[start, row]
        for t in range(horizon):
            state = model(bank, state, actions[start + t, row])
        actual = truth[end, row]
        predicted = state[:, CONTACT].gt(0.5).all(-1)
        error = (state[:, TCP] - targets[end, row, TCP]).norm(dim=-1)
        output[horizon] = {
            "positive": int(actual.sum()),
            "tp": int((actual & predicted).sum()),
            "negative_sample": int((~actual).sum()),
            "fp_sample": int((~actual & predicted).sum()),
            "tcp_rmse_positive_m": float(error[actual].square().mean().sqrt())
            if actual.any()
            else None,
            "tcp_rmse_negative_sample_m": float(error[~actual].square().mean().sqrt()),
        }
    return output


def run(lane, actor, variant, back, legacy=None, model=None):
    bank, rows = lane.bank, lane.rows
    impact = bank.events[:, 0, IMPACT]
    start = torch.zeros_like(rows) if back is None else impact - back
    lane.reset(rows, reference=rows, frame=start, jitter=False)
    previous = torch.zeros_like(lane.last)
    active = torch.ones_like(rows, dtype=torch.bool)
    nearest = torch.full_like(rows, torch.inf, dtype=torch.float32)
    milestones = {}
    flags = torch.zeros((len(rows), 5), dtype=torch.bool)
    trace = []
    for _ in range(int((impact - start).max()) + 400):
        f = lane.frame
        state = lane.state()
        if variant in ("legacy", "legacy_prior", "calibrated"):
            action, previous = legacy.action(lane, state, variant, previous)
        else:
            logits = torch.zeros_like(lane.last)
            if variant != "zero":
                logits = actor(*bank.condition(state, lane.last, rows, f, lane.gate))
            if variant == "no_arm_jaw":
                logits[:, 16:] = 0.0
            if variant == "no_jaw":
                logits[:, -1] = 0.0
            action = bank.execute(logits, rows, f, gate=lane.gate)
            if variant.startswith("limit_"):
                ref = bank.at(rows, f, stationary=bank.stationary(rows, f, lane.gate))
                target = ref[:, JOINTS][:, :22].clone()
                target[:, bank.wheels] = ref[:, VELOCITIES][:, bank.wheels]
                group = {
                    "leg": bank.legs,
                    "wheel": bank.wheels,
                    "arm": bank.arms,
                    "all": torch.arange(22),
                }[variant.removeprefix("limit_")]
                nominal = (target - bank.motor_center) / bank.motor_scale
                span = bank.motor_residual / bank.motor_scale
                action[:, group] = action[:, group].clamp(
                    (nominal - span)[:, group], (nominal + span)[:, group]
                )
        after, frame, done, switch, events, _ = lane.step(action)
        if model is not None:
            trace.append((state, action, after, active))
        touches = after[:, CONTACT] > 0.5
        lift = events[1]
        flags |= active[:, None] & torch.stack(
            (touches.any(-1), touches.all(-1), lift, events[0], lane.grasp_wait_step.timeout), 1
        )
        dist = (after[:, TCP] - after[:, BALL]).norm(dim=-1)
        nearest = torch.where(active, nearest.minimum(dist), nearest)
        for name, mark in (("close", impact), ("end", bank.events[:, 0, GRASP_END])):
            if name not in milestones:
                milestones[name] = torch.full((len(rows), 5), torch.nan)
            selected = active & (frame == mark) & milestones[name][:, 0].isnan()
            if selected.any():
                ref = bank.at(rows, frame)
                xy = (after[:, :2] - ref[:, :2]).norm(dim=-1)
                yaw = wrap_to_pi(heading_yaw(after[:, 3:7]) - heading_yaw(ref[:, 3:7])).abs()
                values = torch.stack((xy, yaw, dist, after[:, 2], (action[:, -1] + 1) * 0.025), 1)
                milestones[name][selected] = values[selected]
        active = active & ~(done | switch | lift)
        if not active.any():
            break
    assert not active.any()
    totals = dict(
        zip(("touch", "both", "lift", "fall", "timeout"), flags.sum(0).tolist(), strict=True)
    )
    data = dict(**totals, nearest_m=nearest.tolist(), by_scene=flags.int().tolist())
    for key, values in milestones.items():
        data[key] = [[v if np.isfinite(v) else None for v in item] for item in values.tolist()]
    if model is not None:
        data["wm"] = contact_probe(model, bank, trace)
    print(variant, back, totals, round(float(np.median(nearest.numpy())), 4), flush=True)
    return data


def feedback(lane, state, action, mode):
    """Diagnostic servo using the privileged base pose and reference only."""
    bank = lane.bank
    ref = bank.at(lane.rows, lane.frame)
    yaw = heading_yaw(state[:, 3:7])
    dx, dy = (ref[:, :2] - state[:, :2]).unbind(1)
    forward = dx * yaw.cos() + dy * yaw.sin()
    left = dy * yaw.cos() - dx * yaw.sin()
    err = wrap_to_pi(heading_yaw(ref[:, 3:7]) - yaw)
    turn = (err + left / 0.75) * 1.5 if mode in ("steer", "combined") else torch.zeros_like(err)
    side = action.new_tensor([1.0, -1.0, 1.0, -1.0])
    correction = (3.0 * forward[:, None] + side * turn[:, None]) / 0.0975
    action[:, bank.wheels] += correction.clamp(-3.0, 3.0) / lane.scale[bank.wheels]
    if mode in ("arm", "combined"):
        # Rotate J1 by the change in bearing from the shoulder to the nominal TCP.
        tcp = ref[:, REF_TCP][:, :3]

        def bearing(root):
            local = quat_apply_inverse(root[:, 3:7], tcp - root[:, :3])
            return torch.atan2(local[:, 1], local[:, 0] - 0.155)

        blend = ((lane.frame - bank.events[:, 0, IMPACT] + 100) / 50).clamp(0.0, 1.0)
        delta = wrap_to_pi(bearing(state) - bearing(ref)).clamp(-0.35, 0.35)
        action[:, 16] += blend * delta / lane.scale[16]
    return action.clamp(bank.action_low, bank.action_high)


def gate_probe(lane, legacy, wm, back, extra, mode=None, ablation=None):
    """Delay only the reference cap. Keep all physical thresholds and timeouts."""
    bank, rows = lane.bank, lane.rows
    impact = bank.events[:, 0, IMPACT]
    ceiling = bank.events[:, 0, LIFT].clone()
    initial_z = bank.scene[rows, bank.order[:, 0], 2]
    bank.events[:, 0, LIFT] += extra
    start = torch.zeros_like(rows) if back is None else impact - back
    lane.reset(rows, reference=rows, frame=start, jitter=False)
    active = torch.ones_like(rows, dtype=torch.bool)
    flags = torch.zeros((len(rows), 6), dtype=torch.bool)
    peak = torch.zeros_like(initial_z)
    trace = []
    for _ in range(int((impact - start).max()) + 500):
        state = lane.state()
        assert ((lane.frame + 1 < legacy.length) | ~active).all()
        action, _ = legacy.action(lane, state, "calibrated", lane.last)
        if ablation == "current":
            action = legacy.calibrated[rows, lane.frame.minimum(legacy.length - 1)]
        elif ablation in ("no_pd", "no_preload", "raw"):
            ref = bank.at(rows, (lane.frame + 1).minimum(bank.length - 1))
            if ablation != "no_preload":
                q = ref[:, JOINTS][:, :22].clone()
                q[:, bank.wheels] = ref[:, VELOCITIES][:, bank.wheels]
                action[:, :-1] = ((q - lane.center) / lane.scale).clamp(-0.97, 0.97)
            if ablation != "no_pd":
                action[:, -1] = (ref[:, JOINTS][:, -2:].mean(1) / 0.025 - 1).clamp(-0.97, 0.97)
        if mode:
            action = feedback(lane, state, action, mode)
        after, _, done, switch, events, long_hold = lane.step(action)
        if not extra and back:
            trace.append((state, action, after, active))
        peak = torch.where(
            active & ~flags[:, 2], peak.maximum(after[:, BALL.stop - 1] - initial_z), peak
        )
        flags |= active[:, None] & torch.stack(
            (
                after[:, CONTACT].gt(0.5).all(-1),
                lane.grasp_wait_step.resumed,
                events[1],
                long_hold,
                events[0],
                lane.end_reason == 1,
            ),
            1,
        )
        active = active & ~(done | switch | long_hold)
        if not active.any():
            break
    assert not active.any()
    planned = bank.at(rows, ceiling + extra)[:, REF_BALL.stop - 1] - initial_z
    bank.events[:, 0, LIFT] = ceiling
    results = dict(
        zip(
            ("both", "resume", "lift", "hold_2s", "fall", "lift_timeout"),
            flags.sum(0).tolist(),
            strict=True,
        )
    )
    print("gate", mode, back, extra, results, flush=True)
    results.update(
        by_scene=flags.int().tolist(),
        peak_to_lift_m=peak.tolist(),
        reference_lift_m=planned.tolist(),
    )
    if trace:
        results["wm"] = contact_probe(wm, bank, trace)
    return results


def carry_probe(lane, refs):
    """Continue the combined servo through first-ball termination or handoff."""
    bank, rows = lane.bank, lane.rows
    length = torch.where(bank.ball_count == 1, bank.length, bank.events[:, 0, RECOVER] + 1)
    clips = []
    for ref, n in zip(refs, length.tolist(), strict=True):
        f = ref.frames[:n]
        clips.append(
            SimpleNamespace(root=f[:, :13], joints=f[:, JOINTS], velocities=f[:, VELOCITIES])
        )
    controls = reference_motor_targets(lane.model, clips, lane.center.numpy(), lane.scale.numpy())
    controls = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(c, dtype=torch.float32) for c in controls], batch_first=True
    )
    bank.events[:, 0, LIFT] += 12
    lane.reset(rows, reference=rows, frame=torch.zeros_like(rows), jitter=False)
    active = torch.ones_like(rows, dtype=torch.bool)
    result = torch.zeros(len(rows), 7, dtype=torch.long)
    lift_step = torch.zeros_like(rows)
    last_three = torch.zeros(len(rows), 3, 6)
    target = bank.order[:, 0]
    for _ in range(int(length.max()) + 1000):
        state = lane.state()
        index = (lane.frame + 1).minimum(length - 1)
        action = feedback(lane, state, controls[rows, index], "combined")
        after, _, done, switch, events, long_hold = lane.step(action)
        lift_step[active & events[1]] = lane.elapsed[active & events[1]]
        measured = torch.column_stack(
            (
                lane.normal[rows, target],
                (after[:, TCP] - after[:, BALL]).norm(dim=-1),
                (after[:, TCP_VEL] - after[:, BALL_VEL]).norm(dim=-1),
                after[:, BALL.stop - 1] - bank.scene[rows, target, 2],
                (action[:, -1] + 1.0) * 0.025,
            )
        )
        last_three[active] = torch.cat((last_three[active, 1:], measured[active, None]), 1)
        result += active[:, None] * torch.stack(
            (
                torch.ones_like(rows),
                events[1],
                long_hold,
                events[3],
                events[4],
                switch,
                torch.where(done, lane.end_reason, 0),
            ),
            1,
        )
        active = active & ~(done | switch)
        if not active.any():
            break
    assert not active.any()
    fields = ("steps", "lift", "hold_2s", "placed", "full_success", "switch", "end")
    cases = [dict(zip(fields, row, strict=True)) for row in result.tolist()]
    for case, step, tail in zip(cases, lift_step.tolist(), last_three.tolist(), strict=True):
        case["lift_step"] = step or None
        case["last_three"] = tail
        case["end"] = "handoff" if case["switch"] else END_REASONS[case["end"]]
    print({k: sum(c[k] for c in cases) for k in fields[:-1]})
    return cases


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, default=FINAL)
    parser.add_argument("--middle", type=Path, default=MIDDLE)
    parser.add_argument("--legacy", type=Path, default=LEGACY)
    parser.add_argument("--bank", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--baseline-only", action="store_true")
    modes.add_argument("--feedback-only", action="store_true")
    modes.add_argument("--carry-only", action="store_true")
    modes.add_argument("--components-only", action="store_true")
    modes.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = args.bank or [ROOT / f"eval_{i}" for i in range(1, 5)]
    data = {
        "torch": str(torch.__version__),
        "mujoco": mujoco.__version__,
        "flags": ["touch", "both", "lift", "fall", "timeout"],
        "milestones": ["xy_m", "abs_yaw_rad", "tcp_ball_m", "z_m", "jaw_command_m"],
        "sha256": {},
    }
    if args.feedback_only or args.gate_only or args.components_only:
        data["flags"] = ["both", "resume", "lift", "hold_2s", "fall", "lift_timeout"]
        del data["milestones"]
    for name, path in (("final", args.final), ("middle", args.middle)):
        saved = checkpoint(path)
        meta = saved["metadata"]
        data["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        refs = evaluation_references(saved, sources)
        scenes = [describe(r) for r in refs]
        assert data.setdefault("scenes", scenes) == scenes
        cfg = policy_config(meta)
        drives = meta["action_definition"]
        bank = MotionBank(
            refs, *observation_coordinates(drives), "cpu", action=cfg.action, task=cfg.task
        )
        bank.set_action_bounds(drives)
        actor, wm = CommandTeacher().eval(), make_model(cfg, "cpu").eval()
        actor.load_state_dict(saved["teacher"])
        wm.load_state_dict(saved["model"])
        with TemporaryDirectory() as tmp:
            lane = BallCollectionLane(
                bank,
                Path(meta["source_scene"]),
                Path(tmp) / "scene.xml",
                len(refs),
                sorted(os.sched_getaffinity(0))[:4],
                *motor_coordinates(drives),
                torch.Generator().manual_seed(0),
                evaluation=True,
                wheel_contacts=True,
            )
            try:
                install_limits(lane, drives)
                if args.carry_only:
                    del data["flags"], data["milestones"]
                    data["last_three_fields"] = [
                        "pad_0_N",
                        "pad_1_N",
                        "distance_m",
                        "relative_speed_m_s",
                        "rise_m",
                        "jaw_command_m",
                    ]
                    data["cases"] = carry_probe(lane, refs)
                    break
                legacy = None
                variants = [("original", None)]
                if not args.baseline_only:
                    if name == "final":
                        legacy = Legacy(lane, refs, args.legacy)
                        data["sha256"]["legacy"] = hashlib.sha256(
                            args.legacy.read_bytes()
                        ).hexdigest()
                        variants += [
                            (v, b)
                            for v in ("zero", "calibrated", "legacy_prior", "legacy", "no_arm_jaw")
                            for b in (None, 150)
                        ]
                        variants += [("original", 150), ("no_jaw", None)]
                    else:
                        variants += [(f"limit_{g}", None) for g in ("wheel", "leg", "arm", "all")]
                results = data[name] = {}
                if args.components_only:
                    for part in ("current", "no_pd", "no_preload", "raw"):
                        results[part] = gate_probe(lane, legacy, wm, None, 12, "combined", part)
                    break
                if args.feedback_only:
                    for mode in ("straight", "steer", "arm", "combined"):
                        results[mode] = gate_probe(lane, legacy, wm, None, 12, mode)
                    for mode in ("arm", "combined"):
                        results[f"{mode}_original_cap"] = gate_probe(
                            lane, legacy, wm, None, 0, mode
                        )
                    break
                if args.gate_only:
                    for back in (150, None):
                        for extra in (0, 6, 12, 24):
                            results[f"start_{back or 'birth'}_plus_{extra}"] = gate_probe(
                                lane, legacy, wm, back, extra
                            )
                    break
                for variant, back in variants:
                    key = variant if back is None else f"{variant}_{back}"
                    results[key] = run(
                        lane, actor, variant, back, legacy, wm if key == "original" else None
                    )
            finally:
                lane.close()
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
