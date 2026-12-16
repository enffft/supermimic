"""Evaluate a checkpoint on the physical Mani task and overlay final contacts."""

import time
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from ..contact_planning import visualization
from ..contact_planning.cli import write
from ..unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from ..unilab.model import FEET
from . import ppo
from .data import SLOPES
from .pspi import OUTCOMES


def context(args, *, visual=False, video=False):
    payload = ppo.read_checkpoint(args.checkpoint)
    cfg = {**payload["run_config"], "seed": args.seed}
    level = SLOPES.index(args.slope)
    env = ppo.build_env(
        cfg,
        num_envs=1 if visual else args.envs,
        backend="mujoco" if visual else args.backend,
        visual=visual or video,
        evaluation=(level, args.node),
    )
    try:
        node = env.task.pspi.nodes.index(args.node)
        if node:
            state = payload["curriculum"]["pspi"]
            if not int(state["count"][level * len(env.task.pspi.nodes) + node]):
                raise ValueError("Requested slope and node have no physical policy snapshots")
            env.task.pspi.load(state, pool_only=True)
            env.reset()
        return env, *ppo.load_actor(env, cfg, payload), payload["update"]
    except BaseException:
        env.close()
        raise


def goals(task, ended=False):
    goal = task.terminal_goal if ended else task.goal
    index = task.terminal_active if ended else task.active_index
    points, normals = task.active_contacts(goal, task.terrain_level, index)
    mask = np.ones(4, dtype=bool)
    active = SimpleNamespace(
        contact_positions=points[0].cpu().numpy(),
        contact_mask=mask,
        contact_normals=normals[0].cpu().numpy(),
    )
    final = SimpleNamespace(
        contact_positions=task.positions[goal[0]].cpu().numpy(),
        contact_mask=mask,
    )
    return active, final


def evaluation_frames(env, vector, actor, args, metrics, *, renderer=None):
    task = env.task
    obs = vector.get_observations()
    initial = task.pose_state()
    max_forward = torch.zeros_like(task.slip)
    max_height_change = torch.zeros_like(task.slip)
    max_pitch_change = torch.zeros_like(task.slip)
    min_front_error = torch.full_like(task.slip, torch.inf)
    samples = {
        key: [] for key in ("target_jump_rad", "foot_tangent_mps", "base_speed_mps", "spin_rad_s")
    }
    if renderer is not None:
        data = mj.MjData(env.render_model)
        plant = SimpleNamespace(data=data, foot=[env.render_model.geom(name).id for name in FEET])
    initial_pitch = torch.asin(
        (2 * (initial[:, 3] * initial[:, 5] - initial[:, 6] * initial[:, 4])).clamp(-1, 1)
    )
    for step in range(env.max_episode_length):
        live = task.episode_count == 0
        obs, _, _, _ = vector.step(actor(obs, stochastic_output=args.sampled))
        state = task.current_state
        feet = go2_feet_world(state)[0]
        q_w, q_x, q_y, q_z = state[:, 3:7].unbind(-1)
        pitch = torch.asin((2 * (q_w * q_y - q_z * q_x)).clamp(-1, 1))
        supported = live & task.step_dual
        for name, values in (
            ("target_jump_rad", task.step_target_jump),
            ("foot_tangent_mps", task.step_slip),
            ("base_speed_mps", state[:, 19:22].norm(dim=-1)),
            ("spin_rad_s", state[:, 22:25].norm(dim=-1)),
        ):
            samples[name].append(values[supported])
        max_forward[live] = torch.maximum(max_forward[live], (state[:, 0] - initial[:, 0])[live])
        dz = (state[:, 2] - initial[:, 2]).abs()
        max_height_change[live] = torch.maximum(max_height_change[live], dz[live])
        dp = (pitch - initial_pitch).abs().rad2deg()
        max_pitch_change[live] = torch.maximum(max_pitch_change[live], dp[live])
        # The reset may already have changed the goal/observation on an ended row.
        if renderer is not None and (step % 4 == 0 or task.episode_count[0]):
            data.qpos[:] = state[0, :19].cpu().numpy()
            data.qvel[:] = state[0, 19:].cpu().numpy()
            mj.mj_forward(env.render_model, data)
            ground, ramp = task.contact_status()
            measured = (ground[0] > 0.1) | (ramp[0] > 0.1)
            if task.episode_count[0]:
                measured = task.terminal_contact[0]
            label = (
                f"{args.slope} deg  {args.node}  "
                f"{'sampled' if args.sampled else 'deterministic'}  t={(step + 1) * task.dt:.2f}s"
            )
            active, final = goals(task, bool(task.episode_count[0]))
            yield visualization.render_frame(
                plant,
                renderer,
                active,
                final,
                active.contact_mask,
                label,
                1,
                measured=measured.cpu().numpy(),
            )
        errors = (
            feet
            - GO2_FOOT_RADIUS * task.normals[task.terminal_goal]
            - task.positions[task.terminal_goal]
        ).norm(dim=-1)
        min_front_error[live] = torch.minimum(min_front_error[live], errors[live, :2].mean(-1))
        if task.episode_count.all():
            break
    for name, chunks in samples.items():
        values = torch.cat(chunks)
        metrics[f"dual/{name}_p50_p90"] = (
            values.quantile(values.new_tensor([0.5, 0.9])).tolist() if values.numel() else None
        )
    metrics.update(
        {
            "peak_forward_m_mean": float(max_forward.mean()),
            "peak_height_change_m_mean": float(max_height_change.mean()),
            "peak_pitch_change_deg_mean": float(max_pitch_change.mean()),
            "min_front_error_m_mean": float(min_front_error.mean()),
        }
    )


@torch.inference_mode()
def evaluate(args):
    if args.video and (args.envs != 1 or args.backend != "mujoco"):
        raise ValueError("Video evaluation uses one MuJoCo world")
    torch.manual_seed(args.seed)
    env, vector, actor, update = context(args, video=bool(args.video))
    try:
        movement = {}
        if args.video:
            args.video.parent.mkdir(exist_ok=True, parents=True)
            with mj.Renderer(env.render_model, 400, 640) as renderer:
                visualization._encode(
                    args.video,
                    evaluation_frames(env, vector, actor, args, movement, renderer=renderer),
                    fps=12.5,
                )
        else:
            for _ in evaluation_frames(env, vector, actor, args, movement):
                pass
        values = env.task.last_episode
        totals = dict(zip(OUTCOMES, values.sum(0).tolist(), strict=True))
        totals["peak_seconds"] = float(values[:, OUTCOMES.index("peak_seconds")].mean())
        result = {
            "update": update,
            "slope": args.slope,
            "node": args.node,
            "sampled": args.sampled,
            "backend": args.backend,
            "seed": args.seed,
            **totals,
            **movement,
            "success_rate": totals["success"] / max(totals["episodes"], 1),
        }
        for name in (
            "physical_progress",
            *(key for key in OUTCOMES if key.startswith("final_") and key.endswith("_m")),
        ):
            result[name] = float(values[:, OUTCOMES.index(name)].mean())
        result["stable3_rate"] = totals["stable3"] / max(totals["episodes"], 1)
        result["correct_contact_rate"] = totals["dual"] / max(totals["episodes"], 1)
        result["precise5_rate"] = totals["precise5"] / max(totals["episodes"], 1)
        print(result, flush=True)
        if args.output:
            write(args.output, result)
    finally:
        env.close()


@torch.inference_mode()
def view(args):
    from mujoco import viewer

    torch.manual_seed(args.seed)
    env, vector, actor, _ = context(args, visual=True)
    task = env.task
    data = mj.MjData(env.render_model)
    plant = SimpleNamespace(data=data, foot=[env.render_model.geom(name).id for name in FEET])
    keys = SimpleQueue()
    try:
        obs = vector.get_observations()
        paused = done = False
        step = 0
        print("Space pause · R restart · N single step", flush=True)
        with viewer.launch_passive(env.render_model, data, key_callback=keys.put) as display:
            while display.is_running():
                start = time.monotonic()
                single = False
                while not keys.empty():
                    key = keys.get()
                    if key == 32:
                        paused = not paused
                    elif key == ord("R"):
                        task.episode_count.zero_()
                        env.reset()
                        task.episode_count.zero_()
                        obs = vector.get_observations()
                        done, step = False, 0
                    elif key == ord("N"):
                        single = True
                with display.lock():
                    if not done:
                        if not paused or single:
                            obs, _, ended, _ = vector.step(
                                actor(obs, stochastic_output=args.sampled)
                            )
                            done = bool(ended[0])
                            step += 1
                        if done:
                            pose = task.current_state[0]
                            hold = int(task.terminal_hold[0]) * task.dt
                            contact = task.terminal_contact[0].numpy()
                            node = task.pspi.nodes[int(task.terminal_node[0])]
                            active_index, reached = (
                                task.terminal_active[0],
                                task.terminal_reached[0],
                            )
                        else:
                            pose = task.pose_state()[0]
                            hold = int(task.hold[0]) * task.dt
                            contact = task.history[0, -1, 42:].bool().numpy()
                            node = task.pspi.nodes[int(task.node[0])]
                            active_index, reached = task.active_index[0], task.reached_index[0]
                        data.qpos[:] = pose[:19].numpy()
                        data.qvel[:] = pose[19:].numpy()
                        mj.mj_forward(env.render_model, data)
                    active, final = goals(task, done)
                    display.user_scn.ngeom = 0
                    visualization.draw_goals(
                        display.user_scn,
                        plant,
                        active,
                        final,
                        active.contact_mask,
                        measured=contact,
                    )
                    visualization.camera(display.cam, plant, 1)
                marks = "".join("+" if flag else "-" for flag in contact)
                status = "terminated" if done else "paused" if paused else "running"
                display.set_texts(
                    (
                        None,
                        None,
                        (
                            f"{args.slope} deg · reset {args.node} · state {node} · "
                            f"command {int(active_index) + 1}/{int(task.sequence_counts[task.terrain_level[0]]) + 1} · "
                            f"ground reached {int(reached) + 1}"
                        ),
                        f"{status} · {step * task.dt:.2f}s · FL/FR/RL/RR {marks} · stable {hold:.2f}s",
                    )
                )
                display.sync(state_only=True)
                time.sleep(max(0.0, task.dt - (time.monotonic() - start)))
    finally:
        env.close()


def add_arguments(sub):
    for name, entry in (("evaluate", evaluate), ("view", view)):
        parser = sub.add_parser(name)
        parser.add_argument("checkpoint", type=Path)
        parser.add_argument("--slope", type=int, choices=SLOPES, default=20)
        parser.add_argument(
            "--node",
            default="standing",
            help="standing, ground_N, near_wall, single, dual, or stable",
        )
        parser.add_argument("--sampled", action="store_true")
        parser.add_argument("--seed", type=int, default=2027)
        if name == "evaluate":
            parser.add_argument("--envs", type=int, default=32)
            parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
            parser.add_argument("--output", type=Path)
            parser.add_argument("--video", type=Path)
        parser.set_defaults(entry=entry)
