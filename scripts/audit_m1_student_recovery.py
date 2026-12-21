#!/usr/bin/env python3
"""Audit mixed physical RSI restores and paired expert recovery from Student states."""

import argparse
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent import ObservationHistory
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, RELEASED, TASK
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.learned_dynamics_eval import tracking
from supermimic.sugarv2.student_dagger import LatentStudent, load_teacher
from supermimic.sugarv2.student_dagger_train import (
    open_lane, packed_inputs, physical_snapshot, query_teacher, healthy,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward, rotation_error_squared
from supermimic.sugarv2.tracking_validity import PhysicsMonitor
from supermimic.sugarv2.tracking_rsi import phases


@torch.no_grad()
def audit(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "train", 1, args.seed)
    # Replicas of the same ordered catalogue allow every snapshot to migrate
    # freely between lanes without changing its reference identity.
    lane = open_lane(args, original, catalog, args.output / "scene.xml", 5)
    history = ObservationHistory(lane.count)
    reward = ReferenceTrackingReward(lane)
    teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    student = LatentStudent(teacher).to(args.device).eval()
    monitor = PhysicsMonitor(lane)

    def take():
        return physical_snapshot(lane, history, reward, lane.rows)

    def restore_all(snap):
        restore(lane, lane.rows, snap, history=history)
        lane.controls.copy_(snap["controls"])
        lane.io.write_control(lane.controls)

    def step(expert):
        state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
        if expert:
            _, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
        else:
            _, motion, _ = student(*inputs[:3])
            motion = motion.cpu()
        before = monitor.before()
        following, frame, done, switch, events, _ = lane.step(
            motion_to_motor23(motion, lane.bank.execution_spec))
        warning, reset = monitor.after(before)
        return done, events, healthy(lane, following) & ~warning & ~reset

    def errors():
        state = lane.state()
        ref = lane.bank.at(lane.reference, lane.frame)
        e = tracking(state, ref)
        return torch.stack((e[:, 0], rotation_error_squared(state[:, 3:7], ref[:, 3:7]).sqrt(),
                            e[:, 6], e[:, 4], e[:, 5]), -1)

    try:
        refs = torch.ones_like(lane.rows)
        lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        history.reset(lane.rows)
        snapshots = {}
        for _ in range(6000):
            done, _, valid = step(True)
            gate = lane.gate[0]
            conditions = {
                "approach": not gate[ASSIST_ACTIVE] and not gate[PLACE] and int(lane.frame[0]) > 30,
                "connected": bool(gate[ASSIST_ACTIVE] and not gate[PLACE]),
                "lifted": bool(gate[ASSIST_ACTIVE] and gate[PLACE]),
                "transport": bool(gate[ASSIST_ACTIVE]) and int(
                    phases(lane.bank, lane.reference, lane.frame, lane.gate)[0]) == 4
                    and "lifted" in snapshots and int(lane.frame[0]) > int(snapshots["lifted"]["frame"][0]) + 100,
                "released": bool(gate[RELEASED]),
                "second_ball": int(gate[TASK]) == 1,
            }
            for name, condition in conditions.items():
                if condition and valid[0] and not done[0] and name not in snapshots:
                    snapshots[name] = physical_snapshot(lane, history, reward, lane.rows[:1])
            if len(snapshots) == 6 or done[0]:
                break
        names = ["approach", "connected", "lifted", "released", "second_ball"]
        if not (set(names) | {"transport"}).issubset(snapshots):
            raise RuntimeError(f"Missing expert phases: {(set(names) | {'transport'}) - snapshots.keys()}")
        mixed = {k: torch.cat([snapshots[n][k] for n in names]) for k in snapshots[names[0]]}
        restore_all(mixed)
        observed = take()
        differences = {k: float((observed[k].double() - v.double()).abs().max()) for k, v in mixed.items()}
        assert all(v <= 1e-6 for v in differences.values()), differences
        _, _, valid = step(True)
        assert valid.all()
        expected = lane.state().clone()
        # Permute all physical states including CONNECT-on/off in both directions.
        permutation = torch.tensor([2, 3, 4, 0, 1])
        reordered = {k: v[permutation] for k, v in mixed.items()}
        restore_all(reordered)
        restored = take()
        assert all(torch.equal(restored[k], v) for k, v in reordered.items())
        _, _, valid = step(True)
        assert valid.all()
        next_error = (lane.state() - expected[permutation]).abs().amax(-1)
        assert (next_error < 0.08).all(), next_error
        result = {
            "teacher": identity,
            "episode_id": catalog[1]["episode_id"],
            "mixed_restore": {"phases": names, "frames": mixed["frame"].tolist(),
                              "max_field_errors": differences,
                              "permuted_next_step_max_error": next_error.tolist()},
            "error_columns": ["base_xy_m", "orientation_rad", "tcp_m", "leg_rad", "arm_rad"],
            "recovery": [],
        }
        for phase in ("approach", "connected", "lifted", "transport"):
            initial = snapshots[phase]
            restore_all({k: v.expand(lane.count, *v.shape[1:]).clone() for k, v in initial.items()})
            start = errors()[0].tolist()
            # Collect an actual Student-visited deviation from this expert start.
            for n in range(25):
                done, _, valid = step(False)
                e = errors()[0]
                if not valid[0] or done[0]:
                    raise RuntimeError(f"Student failed before recoverable snapshot: {phase}")
                if (e[0] > .035 or e[1] > .14 or e[2] > .075) and n >= 3:
                    break
            disturbed = take()
            entry = {"phase": phase, "student_disturbance_steps": n + 1,
                     "initial_errors": start, "deviation_errors": e.tolist(),
                     "frame": disturbed["frame"][0].item()}
            for name, expert in (("student", False), ("teacher", True)):
                restore_all(disturbed)
                start_frame = int(lane.frame[0])
                fall = drop = False
                trajectory = []
                for t in range(50):
                    done, events, valid = step(expert)
                    trajectory.append(errors()[0].tolist())
                    fall |= bool(events[0][0])
                    drop |= bool(lane.assist_step[0, 3]) or int(lane.end_reason[0]) == 4
                    if done[0] or not valid[0]:
                        break
                entry[name] = {"steps": t + 1, "errors": trajectory[-1],
                               "mean_errors": torch.tensor(trajectory).mean(0).tolist(),
                               "frame_advance": int(lane.frame[0]) - start_frame,
                               "fall": fall, "drop": drop, "valid": bool(valid[0]),
                               "end_reason": int(lane.end_reason[0])}
            result["recovery"].append(entry)
        write_json(args.output / "recovery.json", result)
        print(result, flush=True)
    finally:
        lane.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    audit(parser.parse_args())
