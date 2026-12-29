#!/usr/bin/env python3
"""Compare Student and Teacher after restoring identical second-ball turn states."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audit_m1_student_rotation import Trial, reference_turns, simulate
from summarize_m1_student_rotation import summarize, support
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_reference import RECOVER
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import load_student, open_lane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "student", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=(730481, 730578, 730744))
    parser.add_argument("--snapshots-from", type=Path, help="Reuse an earlier diagnostic's physical states")
    parser.add_argument("--cpus", type=int, nargs="+", default=(0, 2, 4, 6))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {row["episode_id"]: row for row in balanced_layouts(args.clean, "validation", 5, args.seed)}
    original = assets(args.controller)
    summary = []
    for episode in args.episodes:
        row = rows[episode]
        catalog = [row]
        root = args.output / str(episode)
        root.mkdir()
        lane = open_lane(args, original, catalog, root / "scene.xml")
        try:
            teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
            recover = int(lane.bank.events[0, 0, RECOVER])
        finally:
            lane.close()
        student = load_student(SimpleNamespace(**vars(args), checkpoint=args.student), original, row, root)
        if not student.motion_only or student.teacher_identity != identity:
            raise ValueError("The Student must share the configured Teacher and motion contract")
        for name, tensor in teacher.decoder.state_dict().items():
            torch.testing.assert_close(student.decoder.state_dict()[name], tensor, rtol=0, atol=0)
        models = {"teacher": teacher, "student90": student, "student120": student}
        turns, plan = reference_turns(Path(row["path"]))
        turn = next(t for t in turns[False] if t.first > recover)
        contact_pair = support(plan.numpy())
        first_swing = turn.first + int(np.flatnonzero(contact_pair[turn.first:turn.last] >= 0)[0])
        frames = {"pre": max(recover + 2, turn.first - 10), "early": first_swing + 6}
        if args.snapshots_from is None:
            source = Trial(episode, "student120", "capture", "birth",
                           replace(turn, last=frames["early"] + 1), 0)
            args.max_steps = 4000
            _, captured = simulate(args, original, catalog, {}, models, [source], plan[None], root / "birth",
                                   capture_frames={episode: frames})
        else:
            states = torch.load(args.snapshots_from / str(episode) / "physical_snapshots.pt",
                                map_location="cpu", weights_only=True)
            captured = {(episode, name): state for name, state in states.items()}
        trials, snapshots = [], []
        for name in frames:
            pair = captured.get((episode, name))
            if pair is not None:
                trials.extend(Trial(episode, policy, name, "student120", turn, 0)
                              for policy in ("student120", "teacher"))
                snapshots.extend((pair, pair))
        if not snapshots:
            raise RuntimeError(f"No physical Student snapshots for {episode}")
        torch.save({k[1]: v for k, v in captured.items()}, root / "physical_snapshots.pt")
        args.max_steps = 500
        paired, _ = simulate(args, original, catalog, {}, models, trials, plan[None], root / "paired",
                             snapshots=snapshots)
        for item in paired:
            with np.load(args.output / item["file"]) as raw:
                trace = dict(raw)
            ids = np.flatnonzero((trace["frame"] >= turn.first) & (trace["frame"] <= turn.last)
                                 & trace["valid"].astype(bool))[:300]
            time = int(item["initial_frame"])
            assert time == frames[item["condition"]]
            summary.append(item | {
                "nominal_turn": vars(turn), "first_swing": first_swing,
                "task": trace["task"][0].tolist(), "first_command": trace["command"][0].tolist(),
                "yaw_error_deg": float(np.rad2deg(trace["yaw_error"][0])),
                "body_height_m": float(trace["qpos"][0, 2]), "base_quaternion_wxyz": trace["qpos"][0, 3:7].tolist(),
                "last_action": trace["last_action"][0].tolist(),
                "first_leg_target_rmse_rad": float(np.sqrt(np.mean(
                    (trace["leg_target"][0, 0] - trace["leg_target"][0, 2]) ** 2))),
                "given_pose_target_height_mm": (1e3 * trace["target_height"][0, (0, 2), :]).tolist(),
                "initial_wheels": trace["contact"][0].tolist(),
                "planned_wheels": trace["plan"][0].tolist(),
                "all": summarize(trace, item["policy"], ids),
                "first_2s": summarize(trace, item["policy"], ids[:100]),
                "later": summarize(trace, item["policy"], ids[100:]),
            })
    write_json(args.output / "paired_rotation.json", summary)


if __name__ == "__main__":
    main()
