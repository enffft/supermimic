"""Run a staged Tracker live in the MuJoCo viewer."""

import argparse
from pathlib import Path
from time import monotonic, sleep

import mujoco
import torch
from mujoco import viewer

from supermimic.sugarv2.ball_manipulation import BallManipulation
from supermimic.sugarv2.ball_reference import DT, load_split
from supermimic.sugarv2.ball_tracker_config import checkpoint_gait
from supermimic.sugarv2.ball_train import (
    STAGED_SCHEMA,
    add_hold_assist_options,
    checkpoint_space,
    verify_inputs,
)
from supermimic.sugarv2.hierarchical import StagedActor


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    add_hold_assist_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)

    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    meta = saved["metadata"]
    if meta.get("schema") != STAGED_SCHEMA or meta.get("stage") != "tracker":
        parser.error("Expected a Stage 1 Tracker checkpoint")
    config = meta["config"]
    dataset, xml = Path(config["dataset"]), Path(config["scene"])
    verify_inputs(meta, dataset, xml)
    refs, scene, _ = load_split(dataset, args.split)
    lanes = {ref.episode: lane for lane, ref in enumerate(refs)}
    if args.episode not in lanes:
        parser.error(f"{args.episode} is outside {args.split}. Choices: {', '.join(lanes)}")
    lane = lanes[args.episode]
    commands = checkpoint_space(saved)
    gait = checkpoint_gait(meta)
    actor = StagedActor(commands, config["latent_dim"], contact_gait=gait).eval()
    actor.load_state_dict(saved["actor"])
    task = BallManipulation(
        refs, scene, xml, commands, (meta["motor_center"], meta["motor_scale"]),
        count=len(refs), seed=config["seed"], cpu_ids=config["cpu_ids"], training=False,
        pickup=config["task"] == "pickup", stage="tracker",
        clock_mode=config["reference_clock"], wait_seconds=config["wait_seconds"],
        assist_hold=args.hold_assist_mode == "force", follow_hold=args.hold_assist_mode == "follow",
        contact_gait=gait,
    )
    env = task.env
    try:
        env.reset()
        model = env.sim.mj_model
        display = mujoco.MjData(model)
        display.qpos[:] = env.sim.data.qpos[lane].numpy()
        mujoco.mj_forward(model, display)
        with viewer.launch_passive(model, display, show_left_ui=False, show_right_ui=False) as view:
            with view.lock():
                view.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                view.cam.trackbodyid = model.body("robot/BASE_LINK").id
                view.cam.distance = 2.5
                view.cam.azimuth = 135.0
                view.cam.elevation = -30.0
            print(f"Live Tracker {saved['iteration']} | {args.episode}", flush=True)
            restart_at = None
            longest_hold = 0
            while view.is_running():
                deadline = monotonic() + DT
                if restart_at is not None and monotonic() >= restart_at:
                    env.reset()
                    restart_at = None
                    longest_hold = 0
                if restart_at is None:
                    _, local, _, command, _ = task.observations()
                    mean, _ = actor.tracker(local, command, task.gait_condition())
                    _, _, terminated, timeout, info = task.step(mean.tanh(), command)
                    longest_hold = max(longest_hold, int(task.counter["hold"][lane]))
                    if terminated[lane] or timeout[lane]:
                        restart_at = monotonic() + 1.0
                        print(
                            f"Longest airborne hold {longest_hold * DT:.2f} s | "
                            f"drop {bool(info['dropped'][lane])}",
                            flush=True,
                        )
                with view.lock():
                    display.qpos[:] = env.sim.data.qpos[lane].numpy()
                    display.qvel[:] = env.sim.data.qvel[lane].numpy()
                    display.time = int(env.episode_length_buf[lane]) * DT
                    mujoco.mj_forward(model, display)
                view.sync()
                sleep(max(0.0, deadline - monotonic()))
    finally:
        env.close()


if __name__ == "__main__":
    main()
