#!/usr/bin/env python3
"""Replay a fixed panel of difficult training snapshots across Student checkpoints."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from supermimic.sugarv2.command_latent import ObservationHistory
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore, restore_reward
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, RELEASED
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking,
    healthy,
    load_student,
    open_lane,
    packed_inputs,
    paths_contract,
    tracking_offsets,
)
from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT, RecoveryWindow
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows


@torch.inference_mode()
def replay(args, original, catalogue, jobs, checkpoint, folder):
    folder.mkdir()
    (folder / "policy").mkdir()
    lane = open_lane(args, original, catalogue, folder / "scene.xml", len(jobs))
    try:
        student = load_student(
            SimpleNamespace(**vars(args), checkpoint=checkpoint),
            original,
            catalogue[0],
            folder / "policy",
        )
        assert student.motion_only
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        termination = SevereTracking(lane, **student.recovery_options)
        snapshot = {
            key: torch.cat([job["snapshot"][key] for job in jobs]) for key in jobs[0]["snapshot"]
        }
        restore(lane, lane.rows, snapshot, history=history)
        restore_reward(reward, lane.rows, snapshot)
        lane.controls.copy_(snapshot["controls"])
        lane.io.write_control(lane.controls)
        window = RecoveryWindow(lane.count)
        window.reset(lane.rows, lane.frame, torch.tensor([job["spin"] for job in jobs]))
        alive = torch.ones(lane.count, dtype=torch.bool)
        recorded = torch.zeros_like(alive)
        succeeded = torch.zeros_like(alive)
        invalid = torch.zeros_like(alive)
        for step in range(STUDENT_RSI_CONTRACT["horizon"]):
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device, host=True)
            _, motion, _ = student(*(field.to(args.device) for field in inputs[:3]))
            motion = reference_gripper_motion(motion.cpu(), lane.bank, clip, frame, gate)
            valid = healthy(lane, state) & finite_rows(*inputs, motion)
            tracking = tracking_offsets(lane.bank, state, clip, frame)
            window.observe(
                alive & valid, inputs[2], state[:, 12], lane.wheel_ground_contacts, tracking
            )
            motor = motion_to_motor23(
                torch.where(valid[:, None], motion, student.decoder.action_center.cpu()),
                lane.bank.execution_spec,
            )
            before = monitor.before()
            following, score_frame, done, switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            valid &= healthy(lane, following) & ~warning & ~reset
            severe = termination.observe(
                lane, state, following, clip, score_frame, gate, done, switch, valid
            )
            milestone = events[1] | events[3] | switch
            for field in (ASSIST_ACTIVE, PLACE, RELEASED):
                milestone |= lane.gate[:, field].bool() & ~gate[:, field].bool()
            window.milestone |= alive & valid & milestone
            complete = alive & (
                done | severe | switch | ~valid | (step == STUDENT_RSI_CONTRACT["horizon"] - 1)
            )
            recorded |= complete & valid
            invalid |= complete & ~valid
            failed = (done | severe) & ~events[-1]
            succeeded |= complete & valid & ~failed & window.recovered(lane.frame)
            alive &= ~complete
            if not alive.any():
                break
        iteration = torch.load(checkpoint, map_location="meta", mmap=True, weights_only=True)[
            "iteration"
        ]
        return {
            "iteration": iteration,
            "checkpoint": str(checkpoint),
            "valid": recorded.tolist(),
            "recovered": succeeded.tolist(),
            "invalid": invalid.tolist(),
            "steps": window.age.tolist(),
            "alternations": window.alternations.tolist(),
            "yaw_rate_rmse_rad_s": [
                float((ss / n).sqrt()) if n else None
                for ss, n in zip(window.yaw_square, window.spin_steps, strict=True)
            ],
        }
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "state-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--student", action="append", required=True, metavar="NAME=STUDENT.PT")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    source = torch.load(args.state_source, map_location="cpu", mmap=True, weights_only=True)
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    original = assets(args.controller)
    lane = open_lane(args, original, catalogue, args.output / "catalogue.xml", 1)
    try:
        if paths_contract(lane.bank) != source["contract"]["references"]:
            raise ValueError("Snapshots require the original ordered training catalogue")
    finally:
        lane.close()
    entries = source["student_rsi"]["entries"][1]
    panel = []
    # Declare hard cases before scoring any candidate checkpoint.
    for target in range(4):
        cases = sorted(
            ((key, job) for key, job in entries.items() if job["target"] == target),
            key=lambda item: (-item[1]["failures"], -item[1]["results"], item[0]),
        )
        panel.extend(cases[:3])
    descriptors = [
        {
            "id": serial,
            "episode": catalogue[job["clip"]]["episode_id"],
            **{
                key: job[key]
                for key in ("target", "phase", "frame", "starts", "results", "failures", "spin")
            },
        }
        for serial, job in panel
    ]
    result = {"snapshot_source": str(args.state_source), "cases": descriptors, "policies": {}}
    for option in args.student:
        name, _, checkpoint = option.partition("=")
        if not name.isidentifier() or name in result["policies"]:
            raise ValueError("Use a unique NAME=STUDENT.PT for each policy")
        result["policies"][name] = replay(
            args,
            original,
            catalogue,
            [job for _, job in panel],
            Path(checkpoint),
            args.output / name,
        )
    write_json(args.output / "practice.json", result)


if __name__ == "__main__":
    main()
