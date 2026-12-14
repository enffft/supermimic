"""Closed-loop tracker evaluation and contact markers on MuJoCo physics."""

import json
import time
from pathlib import Path
from queue import SimpleQueue
from threading import enumerate as running_threads
from types import SimpleNamespace

import mujoco as mj
import torch

from ..contact_planning import visualization
from ..contact_planning.cli import write
from ..scene import LEGS
from ..unilab.model import FEET
from . import ppo
from .data import OUTPUT, PHASES
from .task import OUTCOMES

MODES = ("flat", "flat_stop", "approach", "wall", "transition_rsi", "hold_rsi")


class TrackerPlayback:
    def __init__(self, env):
        self.env = env
        self.model = env.render_model
        self.data = mj.MjData(self.model)
        self.foot = [self.model.geom(name).id for name in FEET]
        self.dt = env.step_dt
        self.view = 1

    def snapshot(self):
        task = self.env.task
        positions, velocities = task.qstate()
        self.data.qpos[:] = positions[0].cpu()
        self.data.qvel[:] = velocities[0].cpu()
        mj.mj_forward(self.model, self.data)
        frame = task._frame()
        actual = task.contact_status()[0][0].cpu().numpy()
        offset = task.terrain_offset[0]
        desired = frame["desired"][0].cpu().numpy()
        current = SimpleNamespace(
            contact_positions=(frame["anchor"][0] + offset).cpu().numpy(), contact_mask=desired
        )
        following = SimpleNamespace(
            contact_positions=(frame["next_position"][0] + offset).cpu().numpy(),
            contact_mask=frame["valid"][0].cpu().numpy(),
        )
        return current, following, desired, actual, PHASES[int(frame["stage"][0])]

    def terminal_pose(self):
        state = self.env.task.current_state[0].cpu().numpy()
        self.data.qpos[:19] = state[:19]
        self.data.qvel[:18] = state[19:]
        mj.mj_forward(self.model, self.data)

    def label(self, packet, step, status):
        _, _, desired, actual, phase = packet
        contacts = lambda mask: "/".join(
            name if active else "--" for name, active in zip(LEGS, mask, strict=True)
        )
        return f"{step * self.dt:.2f}s  {phase}  want {contacts(desired)}  have {contacts(actual)}  {status}"

    def draw(self, scene, packet, **options):
        current, following, desired, actual, _ = packet
        visualization.draw_goals(
            scene, self, current, following, desired, measured=actual, **options
        )


def context(checkpoint, mode, envs, seed, variation, visual, backend):
    payload = ppo.read_checkpoint(checkpoint)
    cfg = {**payload["run_config"], "seed": seed}
    torch.manual_seed(seed)
    env = ppo.build_env(
        cfg, num_envs=envs, backend=backend, evaluation=mode, variation=variation, visual=visual
    )
    try:
        vector, actor = ppo.load_actor(env, cfg, payload)
        return env, vector, actor
    except BaseException:
        env.close()
        raise


@torch.inference_mode()
def evaluate(
    checkpoint,
    mode,
    *,
    envs=8,
    seed=2027,
    variation=0.0,
    sampled=False,
    backend="mujoco",
    video=None,
    seconds=None,
):
    if video and envs != 1:
        raise ValueError("Record one physics world per video")
    env, vector, actor = context(checkpoint, mode, envs, seed, variation, bool(video), backend)
    task = env.task
    obs = vector.get_observations()
    renderer = None
    if video:
        playback = TrackerPlayback(env)
        renderer = mj.Renderer(playback.model, width=640, height=400)
    try:
        max_steps = (
            env.max_episode_length
            if seconds is None
            else min(env.max_episode_length, round(seconds / task.dt))
        )
        reset_labels = [task.labels[index] for index in task.seq.tolist()]
        length = 0

        def run():
            from PIL import Image, ImageDraw

            nonlocal obs, length
            for i in range(max_steps):
                if video:
                    packet = playback.snapshot()
                action = actor(obs, stochastic_output=sampled)
                obs, _, done, _ = vector.step(action)
                length += 1
                if video and (i % 2 == 0 or done[0]):
                    status = (
                        (
                            "success"
                            if task.last_episode[0, OUTCOMES.index("success")]
                            else "terminated"
                        )
                        if done[0]
                        else ""
                    )
                    if done[0]:
                        playback.terminal_pose()
                    visualization.camera(camera, playback, playback.view)
                    renderer.update_scene(playback.data, camera=camera)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                    playback.draw(renderer.scene, packet)
                    last = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(last)
                    draw.rectangle((0, 0, last.width, 24), fill=(24, 29, 40))
                    draw.text((9, 5), playback.label(packet, i + 1, status), fill="white")
                    yield last
                    if done[0]:
                        last.save(video.with_suffix(".jpg"), quality=90)
                if (task.last_episode_id > 0).all():
                    break

        if video:
            camera = mj.MjvCamera()
            video.parent.mkdir(parents=True, exist_ok=True)
            visualization._encode(video, run(), 25)
        else:
            for _ in run():
                pass
        stats = task.climbing_metrics()
        group = {"flat_stop": "flat", "approach": "autonomous", "wall": "autonomous"}.get(
            mode, mode
        )
        result = {
            key.removeprefix(group + "/"): value
            for key, value in stats.items()
            if key.startswith(group + "/")
        }
        return {
            "mode": mode,
            "worlds": envs,
            "finished": int((task.last_episode_id > 0).sum()),
            "sampled": sampled,
            "seed": seed,
            "lateral_offset_max_m": variation,
            "steps": length,
            "overflow_mask": int(env.overflow),
            "sequences": reset_labels,
            "metrics": result,
        }
    finally:
        if renderer is not None:
            renderer.close()
        env.close()


@torch.inference_mode()
def view(args):
    from mujoco import viewer as mj_viewer

    env, vector, actor = context(
        args.checkpoint, args.mode, 1, args.seed, args.variation, True, "mujoco"
    )
    commands = SimpleQueue()
    playback = TrackerPlayback(env)
    obs = vector.get_observations()
    packet = playback.snapshot()
    paused = done = False
    step = 0
    show_current = show_future = True
    print("Space pause, R restart, N single step, C current, F future, V camera", flush=True)
    threads = set(running_threads())
    try:
        with mj_viewer.launch_passive(
            playback.model, playback.data, key_callback=commands.put
        ) as display:
            new_threads = [
                t for t in running_threads() if t not in threads and "_launch_internal" in t.name
            ]
            while display.is_running():
                start = time.monotonic()
                single = False
                with display.lock():
                    while not commands.empty():
                        key = commands.get()
                        if key == 32:
                            paused = not paused
                        elif key == ord("R"):
                            env.reset()
                            obs, packet = vector.get_observations(), playback.snapshot()
                            step, done = 0, False
                        elif key == ord("N"):
                            single = True
                        elif key == ord("C"):
                            show_current = not show_current
                        elif key == ord("F"):
                            show_future = not show_future
                        elif key == ord("V"):
                            playback.view = (playback.view + 1) % 3
                    if not done and (single or not paused):
                        obs, _, ended, _ = vector.step(actor(obs, stochastic_output=args.sampled))
                        step += 1
                        done = bool(ended[0])
                        if done:
                            playback.terminal_pose()
                        else:
                            packet = playback.snapshot()
                    display.user_scn.ngeom = 0
                    playback.draw(
                        display.user_scn, packet, show_current=show_current, show_future=show_future
                    )
                    if playback.view < 2:
                        visualization.camera(display.cam, playback, playback.view)
                status = "terminated · R restart" if done else "paused" if paused else ""
                display.set_texts((None, None, playback.label(packet, step, status), ""))
                display.sync(state_only=True)
                time.sleep(max(0, playback.dt - (time.monotonic() - start)))
        for thread in new_threads:
            thread.join(timeout=2)
    finally:
        env.close()


def suite(args):
    """Evaluate each milestone under both action modes once training has finished."""
    run = args.run_dir
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    milestones = [
        run / "checkpoint_000000.pt",
        *(run / f"checkpoint_{minute:03d}min.pt" for minute in (15, 30, 60, 90, 120)),
        *(
            run / f"checkpoint_best_{group}.pt"
            for group in ("flat", "autonomous", "transition_rsi", "hold_rsi")
        ),
        run / "checkpoint.pt",
    ]
    result = {}
    cached = {}
    for path in milestones:
        if not path.exists():
            continue
        update = ppo.read_checkpoint(path)["update"]
        if update not in cached:
            cached[update] = [
                evaluate(
                    path,
                    mode,
                    envs=args.envs,
                    seed=args.seed,
                    sampled=sampled,
                    backend=args.backend,
                )
                for sampled in (False, True)
                for mode in MODES
            ]
        result[path.stem] = {"update": update, "cases": cached[update]}
        write(output / "checkpoint_evaluation.json", result)
        print(f"Evaluated {path.name} at update {update}", flush=True)
    final = run / "checkpoint.pt"
    varied = [
        evaluate(
            final,
            mode,
            envs=args.envs,
            seed=args.seed + 3,
            variation=0.04,
            sampled=sampled,
            backend=args.backend,
        )
        for sampled in (False, True)
        for mode in ("approach", "wall")
    ]
    write(output / "variation_evaluation.json", varied)
    write_training_summary(run, output, result)
    if not args.skip_video:
        videos = {}
        for mode in MODES:
            path = output / "videos" / f"final_{mode}.mp4"
            videos[mode] = evaluate(final, mode, envs=1, seed=args.seed, video=path)
        write(output / "video_outcomes.json", videos)


def write_training_summary(run, output, evaluations):
    status = json.loads((run / "status.json").read_text())
    lines = [
        "# Go2 Unified Contact Tracker V1 训练结果",
        "",
        f"训练在 Update {status['update']} 结束，累计更新用时 {status['elapsed_seconds'] / 60:.2f} 分钟。",
        "",
        "| 权重 | Update | 动作 | 平地速度 m/s | 对角支撑 | 墙前稳定 | 首前足 | 双前足 | 自主 2 s | 自主 5 s | 保持 RSI 5 s |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in evaluations.items():
        for sampled in (False, True):
            selected = {
                case["mode"]: case["metrics"]
                for case in entry["cases"]
                if case["sampled"] == sampled
            }
            flat, wall, hold = (selected[mode] for mode in ("flat", "wall", "hold_rsi"))
            values = (
                flat["diagonal_support"],
                wall["wall_front_stand"],
                wall["first_front"],
                wall["second_front"],
                wall["stable_2s"],
                wall["stable_5s"],
                hold["stable_5s"],
            )
            row = [
                name,
                str(entry["update"]),
                "采样" if sampled else "确定性",
                f"{flat['vx_mps']:.3f}",
            ]
            row.extend(f"{value:.1%}" for value in values)
            lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        (
            "",
            "完整逐足误差、接触时序、滑移、碰撞和各阶段超时数据见 [里程碑评估](checkpoint_evaluation.json)。",
            "横向偏移评估见 [扰动评估](variation_evaluation.json)。",
        )
    )
    (output / "training_results.md").write_text("\n".join(lines) + "\n")


def add_arguments(sub):
    for name in ("view", "evaluate"):
        parser = sub.add_parser(name)
        parser.add_argument("checkpoint", type=Path)
        parser.add_argument("--mode", choices=MODES, default="wall")
        parser.add_argument("--seed", type=int, default=2027)
        parser.add_argument("--variation", type=float, default=0.0)
        parser.add_argument("--sampled", action="store_true")
        if name == "view":
            parser.set_defaults(entry=view)
        else:
            parser.add_argument("--envs", type=int, default=8)
            parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
            parser.add_argument("--video", type=Path)
            parser.add_argument("--output", type=Path)
            parser.add_argument("--seconds", type=float)
            parser.set_defaults(entry=run_evaluation)
    parser = sub.add_parser("evaluate-run")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
    parser.add_argument("--skip-video", action="store_true")
    parser.set_defaults(entry=suite)


def run_evaluation(args):
    result = evaluate(
        args.checkpoint,
        args.mode,
        envs=args.envs,
        seed=args.seed,
        variation=args.variation,
        sampled=args.sampled,
        backend=args.backend,
        video=args.video,
        seconds=args.seconds,
    )
    if args.output:
        write(args.output, result)
    print(json.dumps(result, indent=2))
