#!/usr/bin/env python3
"""Run two Student policies from the archived, identical M1 rotation states."""

import argparse
import shutil
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from audit_m1_student_rotation import Turn, Trial, reference_turns, simulate
from summarize_m1_student_rotation import summarize_trial
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import load_student, open_lane

LAYOUTS = (730481, 730578, 730917, 730200, 730204, 730755)
POLICIES = {"student90": "baseline120", "student120": "gait_recovery"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "clean", "teacher", "baseline", "candidate", "snapshots", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    known = {row["episode_id"]: row for split in ("train", "validation")
             for row in balanced_layouts(args.clean, split, None, args.seed)}
    catalog = [known[layout] for layout in LAYOUTS]
    original = assets(args.controller)
    lane = open_lane(args, original, catalog, args.output / "scene.xml")
    try:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    finally:
        lane.close()
    models = {"teacher": teacher}
    for key, filename in zip(POLICIES, (args.baseline, args.candidate), strict=True):
        loader = SimpleNamespace(**(vars(args) | {"checkpoint": filename}))
        policy = load_student(loader, original, catalog[0], args.output)
        assert policy.motion_only and policy.teacher_identity == identity
        assert all(torch.equal(value, teacher.decoder.state_dict()[name])
                   for name, value in policy.decoder.state_dict().items())
        models[key] = policy.requires_grad_(False)
    archived = torch.load(args.snapshots, map_location="cpu", weights_only=True)["snapshots"]
    birth, paired, states, plans = [], [], [], []
    contract = {"turns": {}}
    for clip, layout in enumerate(LAYOUTS):
        turns, plan = reference_turns(Path(known[layout]["path"]))
        empty, carry = turns[False][0], turns[True][0]
        plans.append(plan)
        contract["turns"][str(layout)] = {"empty": vars(empty), "carry": vars(carry)}
        if clip >= 4:
            birth.extend(Trial(layout, policy, "A", "birth", empty, clip) for policy in POLICIES)
        else:
            state = archived[layout, "student120", "C"]
            if int(state[0]["reference"][0]) != clip:
                raise ValueError("Archived snapshots require the original ordered reference catalogue")
            paired.extend(Trial(layout, policy, "C", "student120", carry, clip) for policy in POLICIES)
            states.extend((state,) * len(POLICIES))
    plan = torch.nn.utils.rnn.pad_sequence(plans, batch_first=True)
    from_birth, _ = simulate(args, original, catalog, contract, models, birth, plan, args.output / "birth")
    restored, _ = simulate(args, original, catalog, contract, models, paired, plan, args.output / "paired", snapshots=states)
    rows = from_birth + restored
    summary = [summarize_trial(args.output, row, contract) | {"evaluated_policy": POLICIES[row["policy"]]}
               for row in rows]
    write_json(args.output / "rotation_comparison.json", summary)
    selected = [row for row in restored if row["episode"] == 730481]
    fig, axes = plt.subplots(3, 2, figsize=(11, 6), layout="constrained", sharex="col")
    for j, row in enumerate(selected):
        with np.load(args.output / row["file"]) as d:
            t = np.arange(len(d["frame"])) / 50
            axes[0, j].plot(t, d["command"][:, 2], "--", label="Command")
            axes[0, j].plot(t, d["state"][:, 12], label="Actual")
            axes[0, j].set(title=POLICIES[row["policy"]], ylabel="Yaw rate (rad/s)")
            axes[0, j].legend()
            for i, (name, key) in enumerate((("Planned support", "plan"), ("Actual support", "contact")), 1):
                axes[i, j].imshow(d[key].T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1,
                                  extent=(0, len(t)/50, -.5, 3.5))
                axes[i, j].set(ylabel=name, yticks=range(4), yticklabels=("FAR", "FBL", "RAR", "RBL"))
            axes[-1, j].set_xlabel("Seconds since restoring the same C snapshot")
    fig.savefig(args.output / "contact_comparison_730481.png", dpi=145)
    plt.close(fig)
    if args.video:
        from render_m1_tracking_comparison import render

        video = args.output / "replay"
        video.mkdir()
        candidate = next(row for row in selected if row["policy"] == "student120")
        with np.load(args.output / candidate["file"]) as d:
            np.savez(video / "730481.npz", qpos=d["qpos"], reference_qpos=d["reference_qpos"])
        shutil.copyfile(args.output / "paired" / "scene.xml", video / "scene.xml")
        render(video, 730481, fps=20, filename="gait_recovery_730481.mp4")


if __name__ == "__main__":
    main()
