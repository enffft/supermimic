"""Run a multi-task M1 teacher live in the MuJoCo viewer."""

import argparse
import os
from pathlib import Path
from time import monotonic, sleep

import mujoco
import torch
from mujoco import viewer

from supermimic.sugarv2.ball_teacher import Teacher
from supermimic.sugarv2.interaction_reference import DT, TASKS, load_clip
from supermimic.sugarv2.interaction_train import SCHEMA, ReferenceBank, evaluation_step
from supermimic.sugarv2.interaction_unilab import Lane


def load_case(checkpoint, task, scenario, assist):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved.get("schema") != SCHEMA:
        raise ValueError("Expected a multi-task M1 teacher checkpoint")
    meta = saved["metadata"]
    cases = {row["scenario"]: row for row in meta["evaluations"] if row["task"] == task}
    scenario = scenario or next(iter(cases), None)
    if scenario not in cases:
        raise ValueError(f"Available {task} scenarios: {', '.join(cases)}")
    case = cases[scenario]
    name = f"{task}_{scenario}" if scenario.startswith("variant_") else task
    scenes = list((checkpoint.resolve().parent / "scenes").glob(f"[0-9][0-9]_{name}.xml"))
    if len(scenes) != 1:
        raise ValueError(f"Expected the evaluated scene {name}.xml in the checkpoint's scenes directory")
    xml = scenes[0]
    clip = load_clip(Path(case["path"]))
    source = torch.load(meta["teacher"], weights_only=True, map_location="cpu")
    center, scale = meta["motor_center"], meta["motor_scales"]
    bank = ReferenceBank([clip], [xml], source["metadata"], center, scale)
    teacher = Teacher().eval()
    teacher.load_state_dict(saved["teacher"], strict=True)
    lane = Lane(clip, xml, 1, [min(os.sched_getaffinity(0))], center, scale,
                torch.Generator().manual_seed(42), assist=assist, evaluation=True, offset=case["offset"])
    return lane, bank, teacher, scenario, saved["iteration"]


def sync_pose(lane, display):
    display.qpos[:] = lane.qpos[0].numpy()
    display.qvel[:] = lane.qvel[0].numpy()
    display.time = lane.elapsed.item() * DT
    mujoco.mj_forward(lane.model, display)


@torch.no_grad()
def play(lane, bank, teacher, label):
    clip_id = torch.zeros(1, dtype=torch.long)
    display = mujoco.MjData(lane.model)
    lane.reset(lane.rows)
    sync_pose(lane, display)
    assist = "on" if lane.assist else "off"
    print(f"{label} | assist {assist}", flush=True)
    with viewer.launch_passive(lane.model, display, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = lane.model.body("robot/BASE_LINK").id
            window.cam.distance = 2.8
            window.cam.azimuth = 135.
            window.cam.elevation = -30.
        restart_at = None
        outcome = ""
        while window.is_running():
            now = monotonic()
            if restart_at is not None and now >= restart_at:
                lane.reset(lane.rows)
                restart_at = None
                outcome = ""
            if restart_at is None:
                _, fallen, timeout, _, _ = evaluation_step(bank, lane, teacher, clip_id)
                if fallen.item() or timeout.item():
                    passed = lane.success().sum().item()
                    outcome = f"Goals {passed}/{len(lane.clip.targets)} | {'Fell' if fallen.item() else 'Finished'}"
                    print(outcome, flush=True)
                    restart_at = monotonic() + 1.5
            with window.lock():
                sync_pose(lane, display)
            window.set_texts((None, None, label,
                              f"Assist {assist} | active {lane.eq_active.sum().item()}\n{outcome}"))
            window.sync()
            sleep(max(0., now + DT - monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--task", choices=tuple(TASKS), default="ball_collection")
    parser.add_argument("--scenario", help="Evaluation variant or reset offset. Defaults to the first case for the task.")
    parser.add_argument("--assist", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        lane, bank, teacher, scenario, iteration = load_case(args.checkpoint, args.task, args.scenario, args.assist)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        play(lane, bank, teacher, f"M1 teacher {iteration} | {args.task} | {scenario}")
    finally:
        lane.close()


if __name__ == "__main__":
    main()
