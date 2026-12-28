#!/usr/bin/env python3
"""Paired CVAE latent errors and same-state MuJoCo takeovers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_m1_teacher_student_latent import planned_contacts, trace_row, write
from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.sugarv2.ball_teacher import ASSIST_OPENING_M, BALL, Q, TCP, CONTACT
from supermimic.sugarv2.command_latent import ObservationHistory
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import (
    SNAPSHOT_FIELDS, balanced_layouts, restore,
)
from supermimic.sugarv2.dynamic_control import jaw_slide
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, DT, PLACE, PLACED, RELEASED, TASK, TOOL
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.student_dagger import LatentStudent, load_teacher, teacher_labels
from supermimic.sugarv2.student_dagger_expert import ExpertReplay
from supermimic.sugarv2.student_dagger_train import (
    EXPERT_SCHEMA, SevereTracking, healthy, open_lane, packed_inputs, reference_contract,
)
from supermimic.sugarv2.tracking_rsi import phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows

# Pre-control ticks selected from the previously archived Best8467 validation traces.
SNAPSHOTS = {
    588: (("second_switch", 1896), ("second_turn_drift", 2076)),
    352: (("second_turn_start", 1885), ("second_yaw_drift", 1925)),
    77: (("second_approach", 2355), ("second_pregrasp_drift", 2495)),
    741: (("first_carry_approach", 1367), ("first_carry_drift", 1470)),
}
POLICIES = ("student", "oracle_motion", "teacher")
FORWARD_TOLERANCE = 1e-7


def models(args, lane):
    teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    saved = torch.load(args.student, weights_only=True, map_location="cpu")
    student = LatentStudent(teacher).to(args.device).eval().requires_grad_(False)
    if (saved["iteration"], saved["identity"], saved["contract"], student.uses_prior) != (
        8467, identity, student.contract, True
    ):
        raise ValueError("Expected Best8467 and its exact CVAE Final Teacher contract")
    student.load_state_dict(saved["student"], strict=True)
    prior = getattr(args, "prior", None)
    if prior is not None:
        candidate = torch.load(prior, weights_only=True, map_location="cpu")
        if (candidate["identity"], candidate["contract"], candidate["prior_parent_sha256"]) != (
            identity, student.contract, digest(args.student)
        ):
            raise ValueError("The diagnostic Prior must start from this exact Best8467 policy")
        for key, value in saved["student"].items():
            if not key.startswith("encoder.") and not torch.equal(value, candidate["student"][key]):
                raise ValueError(f"The diagnostic Prior changed frozen tensor {key}")
        student.load_state_dict(candidate["student"], strict=True)
    counts = {}
    for member in ("named_parameters", "named_buffers"):
        src = dict(getattr(teacher.decoder, member)())
        dst = dict(getattr(student.decoder, member)())
        if src.keys() != dst.keys() or any(not torch.equal(src[k], dst[k]) for k in src):
            raise ValueError(f"Shared Decoder tensor mismatch in {member}")
        counts[member] = len(src)
    return teacher, student, identity, saved["recovery"], counts


def shared_forward(teacher, student, bank, clip, frame, gate, inputs):
    z_student, student_motion, _ = student(*inputs[:3])
    z_teacher, teacher_motion = teacher_labels(teacher, bank, *inputs, clip, frame, gate)
    oracle = student.decoder(*inputs[:3], z_teacher)
    torch.testing.assert_close(
        oracle[..., :-1], teacher_motion[..., :-1], atol=FORWARD_TOLERANCE, rtol=0
    )
    return z_student, student_motion, z_teacher, teacher_motion, oracle


def capture(lane, history, tracker, monitor, index):
    return {
        **{k: getattr(lane, k)[index].clone() for k in (*SNAPSHOT_FIELDS, "qpos", "qvel", "controls")},
        **history.capture(index),
        **{"severe_" + k: v[index].clone() for k, v in tracker.state_dict().items()},
        "packed_state": lane.state()[index].clone(),
        "native_time": monitor.time[index].clone(),
        "wheel_contact": lane.wheel_ground_contacts[index].clone(),
        "end_reason": lane.end_reason[index].clone(),
    }


def restore_batch(lane, history, tracker, monitor, snapshots, branches):
    expanded = {key: torch.cat([snapshots[r["snapshot_id"]][key] for r in branches])
                for key in snapshots[0]}
    restore(lane, lane.rows, expanded, history=history)
    lane.controls.copy_(expanded["controls"])
    lane.io.write_control(lane.controls)
    lane.end_reason = expanded["end_reason"].clone()
    tracker.load_state_dict({key: expanded["severe_" + key] for key in tracker.state_dict()})
    errors = {}
    for key in (*SNAPSHOT_FIELDS, "qpos", "qvel", "controls", "end_reason"):
        actual = getattr(lane, key)
        torch.testing.assert_close(actual, expanded[key], atol=1e-6, rtol=0)
        errors[key] = float((actual.double() - expanded[key].double()).abs().max())
    for key, value in history.capture(lane.rows).items():
        torch.testing.assert_close(value, expanded[key], atol=0, rtol=0)
        errors[key] = 0
    for key, value in tracker.state_dict().items():
        torch.testing.assert_close(value, expanded["severe_" + key], atol=0, rtol=0)
    state = lane.state()
    return errors | {
        "packed_state_max_abs": float((state - expanded["packed_state"]).abs().max()),
        "finger_contact_disagreement_rows": int((state[:, CONTACT] != expanded["packed_state"][:, CONTACT]).any(-1).sum()),
        "wheel_contact_disagreement_rows": int((lane.wheel_ground_contacts != expanded["wheel_contact"]).any(-1).sum()),
        "native_time_max_abs_s": float((monitor.time - expanded["native_time"]).abs().max()),
        "native_time_restored": False, "solver_warmstart_restored": False,
    }


def fixed_validation(args, cases, teacher, student, identity):
    manifest = json.loads((args.expert / "manifest.json").read_text())
    refs = [reference_contract(Path(row["path"])) for row in cases]
    if (manifest["schema"], manifest["identity"], manifest["contract"],
        [tuple(r) for r in manifest["validation"]["references"]]) != (
        EXPERT_SCHEMA, identity, student.contract, refs
    ):
        raise ValueError("Fixed expert validation identity or reference list differs")
    split = manifest["validation"]
    samples = ExpertReplay.load_shards(args.expert.resolve(), split)
    output = []
    archive_max = 0.
    for entry, shard in zip(split["shards"], samples, strict=True):
        archived = torch.load(args.expert / entry["file"], map_location="cpu", weights_only=True, mmap=True)
        for start in range(0, entry["rows"], 2048):
            rows = slice(start, start + 2048)
            inputs = tuple(shard[k][rows].to(args.device) for k in ("history", "task", "command"))
            z, motion, _ = student(*inputs)
            z_t = shard["teacher_latent"][rows].to(args.device)
            teacher_motion = shard["teacher_motion"][rows].to(args.device)
            with_z = teacher.decoder(*inputs, z_t)
            oracle = student.decoder(*inputs, z_t)
            # The archive was collected with 20 lanes. The archived controls
            # and this larger CUDA batch can use different GEMM kernels.
            torch.testing.assert_close(with_z[:, :-1], teacher_motion[:, :-1], rtol=0, atol=2e-5)
            archive_max = max(archive_max, float((with_z[:, :-1] - teacher_motion[:, :-1]).abs().max()))
            torch.testing.assert_close(oracle[:, :-1], with_z[:, :-1], rtol=0, atol=FORWARD_TOLERANCE)
            output.append({
                "student_latent": z.cpu().numpy(), "teacher_latent": z_t.cpu().numpy(),
                "student_motion": motion.cpu().numpy(), "paired_teacher_motion": teacher_motion.cpu().numpy(),
                "phase": shard["phase"][rows].numpy(), "task": archived["target"][rows].numpy(),
                "clip": archived["clip"][rows].numpy(), "frame": archived["frame"][rows].numpy(),
            })
    np.savez_compressed(args.output / "fixed_expert.npz", **{
        key: np.concatenate([batch[key] for batch in output]) for key in output[0]
    })
    write(args.output / "fixed_expert_contract.json", {
        "manifest_sha256": digest(args.expert / "manifest.json"),
        "archive_motion_recompute_max_abs": archive_max,
    })


def rollout(args, original, cases, folder, branches, snapshots=None, *, collect=False):
    folder.mkdir()
    lane = open_lane(args, original, cases, folder / "scene.xml", len(branches))
    saved_snapshots, metadata = [], []
    try:
        teacher, student, identity, recovery, counts = models(args, lane)
        plan = planned_contacts(lane.bank)
        history = ObservationHistory(lane.count)
        monitor = PhysicsMonitor(lane)
        tracker = SevereTracking(lane, **recovery)
        refs = torch.tensor([row["clip"] for row in branches])
        if snapshots is None:
            lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        else:
            write(folder / "restore.json", restore_batch(lane, history, tracker, monitor, snapshots, branches))
        initial_elapsed = lane.elapsed.clone()
        initial_target = lane.gate[:, TASK].clone()
        initial_placed = lane.completed_balls.sum(-1)
        indices = {policy: torch.tensor([i for i, r in enumerate(branches) if r["policy"] == policy], dtype=torch.long,
                                       device=args.device) for policy in (*POLICIES, "reference_jaw")}
        severe_enabled = torch.full_like(refs, snapshots is not None or branches[0]["policy"] == "student",
                                         dtype=torch.bool)
        max_diff = 0.
        alive = torch.ones_like(refs, dtype=torch.bool)
        lengths = torch.zeros_like(refs)
        reasons = torch.zeros_like(refs)
        record = []
        for step in range(args.steps):
            if collect:
                for index, branch in enumerate(branches):
                    for label, tick in SNAPSHOTS.get(branch["episode"], ()):
                        if step == tick:
                            if not alive[index]:
                                raise RuntimeError(f"Selected snapshot {label} was already terminal")
                            snapshot = capture(lane, history, tracker, monitor, torch.tensor([index]))
                            saved_snapshots.append(snapshot)
                            metadata.append(branch | {"label": label, "step": step,
                                                       "snapshot_id": len(saved_snapshots) - 1})
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
            z_s, motion_s, z_t, motion_t, oracle = shared_forward(teacher, student, lane.bank, clip, frame, gate, inputs)
            max_diff = max(max_diff, float((oracle[:, :-1] - motion_t[:, :-1]).abs().max()))
            if collect and step == 0:
                write(args.output / "contract.json", {
                    "identity": identity, "student_sha256": digest(args.student), "tensor_counts": counts,
                    "decoder_equal": True, "tolerance": FORWARD_TOLERANCE, "recovery": recovery,
                    "references": [reference_contract(Path(r["path"])) for r in cases],
                })
                fixed_validation(args, cases, teacher, student, identity)
            motion = motion_s.clone()
            motion[indices["oracle_motion"], :-1] = oracle[indices["oracle_motion"], :-1]
            motion[indices["teacher"]] = motion_t[indices["teacher"]]
            motion[indices["reference_jaw"], -1] = motion_t[indices["reference_jaw"], -1]
            motion = motion.cpu()
            if not finite_rows(*inputs, z_s, z_t, motion_s, motion_t).cpu()[alive].all():
                raise RuntimeError("Nonfinite active lane before physics")
            motor = motion_to_motor23(motion, lane.bank.execution_spec)
            row = trace_row(lane, state, lane.bank.at(clip, frame), clip, frame, gate, plan, inputs[2].cpu())
            local = quat_apply_inverse(state[:, TOOL], state[:, BALL] - state[:, TCP])
            jaw = jaw_slide(motor[:, -1])
            eligible = ~gate[:, [PLACE, PLACED, RELEASED, ASSIST_ACTIVE]].bool().any(-1)
            gap = local[:, 0].abs() <= state[:, Q][:, -2:].mean(-1).maximum(jaw)
            capture_ok = eligible & gap & (local.norm(dim=-1) <= .045) & (jaw < ASSIST_OPENING_M)
            phase = phases(lane.bank, clip, frame, gate)
            before = monitor.before()
            following, _, done, switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            valid = healthy(lane, following) & ~warning & ~reset
            severe = tracker.observe(lane, state, following, clip, lane.frame, gate, done, switch, valid)
            severe &= severe_enabled
            ending = alive & (done | severe | ~valid | (lane.elapsed >= args.steps))
            end = lane.end_reason.clone()
            end[severe] = 10
            end[~valid] = 11
            reasons[ending] = end[ending]
            lengths += alive.long()
            engage = lane.assist_step[:, 0] & alive & valid
            connected = lane.eq_active[lane.rows, lane.hold_ids[row["target_ball"]]].clone()
            if not (capture_ok[engage].all() and connected[engage].all()):
                raise RuntimeError("Capture violated native geometry or CONNECT contract")
            row.update(
                motion=motion, motor23=motor, student_latent=z_s.cpu(), teacher_latent=z_t.cpu(),
                student_motion=motion_s.cpu(), paired_teacher_motion=motion_t.cpu(), executed_jaw=jaw,
                eligible=eligible, joint_capture_eligible=capture_ok, phase=phase,
                valid=valid, events=torch.stack(events, -1), assist=lane.assist_step.clone(),
            )
            record.append({key: value.numpy() for key, value in row.items()})
            alive &= ~ending
            if not alive.any():
                break
            if step % 1000 == 0:
                print(f"{folder.name} at tick {step}: {int(alive.sum())}/{lane.count}", flush=True)
        assert not alive.any(), "Incomplete branch rollout"
        results = []
        for index, branch in enumerate(branches):
            length = int(lengths[index])
            trace = {key: np.stack([row[key][index] for row in record[:length]]) for key in record[0]}
            trace["time_s"] = np.arange(length) * DT
            trace["source_time_s"] = int(initial_elapsed[index]) * DT + trace["time_s"]
            filename = f"{index:03d}_{branch['episode']}_{branch['policy']}.npz"
            np.savez_compressed(folder / filename, **trace)
            results.append(branch | {"trace": filename, "frames": length,
                                    "reason": END_REASONS[reasons[index]],
                                    "initial_task": int(initial_target[index]),
                                    "initial_placed": int(initial_placed[index])})
        write(folder / "runs.json", results)
        write(folder / "decoder.json", {"max_abs_motion_difference": max_diff})
        return results, saved_snapshots, metadata
    finally:
        lane.close()


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    cases = balanced_layouts(args.clean, "validation", 5, args.seed)
    assert len(cases) == 20
    original = assets(args.controller)
    if args.jaw_only or args.takeovers_only:
        metadata = json.loads((args.output / "snapshots.json").read_text())
        snapshots = torch.load(args.output / "snapshots.pt", weights_only=True, map_location="cpu")
        policies = ("reference_jaw",) if args.jaw_only else POLICIES
        folder = "jaw_only" if args.jaw_only else "takeovers"
        branches = [row | {"policy": policy} for row in metadata for policy in policies]
        rollout(args, original, cases, args.output / folder, branches, snapshots=snapshots)
        return
    args.output.mkdir(parents=True)
    initial = [{"clip": i, "episode": case["episode_id"], "policy": "student"} for i, case in enumerate(cases)]
    _, snapshots, metadata = rollout(args, original, cases, args.output / "student", initial, collect=True)
    assert len(snapshots) == 8
    write(args.output / "snapshots.json", metadata)
    torch.save(snapshots, args.output / "snapshots.pt")
    rollout(args, original, cases, args.output / "teacher", [r | {"policy": "teacher"} for r in initial])
    takeover = [row | {"policy": policy} for row in metadata for policy in POLICIES]
    rollout(args, original, cases, args.output / "takeovers", takeover, snapshots=snapshots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "student", "expert", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
    parser.add_argument("--steps", type=int, default=11100)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="cuda")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--jaw-only", action="store_true", help="Run the optional fourth branch from saved snapshots")
    replay.add_argument("--takeovers-only", action="store_true", help="Run A/B/C from saved snapshots")
    parsed = parser.parse_args()
    main(parsed)
