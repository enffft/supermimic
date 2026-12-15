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
from ..unilab.model import FEET
from . import ppo
from .data import SLOPES
from .pspi import NODES, OUTCOMES


def context(args, *, visual=False):
    payload = ppo.read_checkpoint(args.checkpoint)
    cfg = {**payload["run_config"], "seed": args.seed}
    level = SLOPES.index(args.slope)
    node = NODES.index(args.node)
    env = ppo.build_env(
        cfg,
        num_envs=1 if visual else args.envs,
        backend="mujoco" if visual else args.backend,
        visual=visual,
        evaluation=(level, node),
    )
    try:
        if node:
            state = payload["curriculum"]["pspi"]
            if not int(state["count"][level * len(NODES) + node]):
                raise ValueError("Requested slope and node have no physical policy snapshots")
            env.task.pspi.load(state, pool_only=True)
            env.reset()
        return env, *ppo.load_actor(env, cfg, payload), payload["update"]
    except BaseException:
        env.close()
        raise


@torch.inference_mode()
def evaluate(args):
    torch.manual_seed(args.seed)
    env, vector, actor, update = context(args)
    try:
        obs = vector.get_observations()
        for _ in range(env.max_episode_length):
            obs, _, _, _ = vector.step(actor(obs, stochastic_output=args.sampled))
            if env.task.episode_count.all():
                break
        values = env.task.last_episode
        totals = dict(zip(OUTCOMES, values.sum(0).tolist(), strict=True))
        totals["peak_seconds"] = float(values[:, -1].mean())
        result = {
            "update": update,
            "slope": args.slope,
            "node": args.node,
            "sampled": args.sampled,
            "backend": args.backend,
            "seed": args.seed,
            **totals,
            "success_rate": totals["success"] / max(totals["episodes"], 1),
        }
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
                        env.reset()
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
                            hold = float(task.last_episode[0, -1])
                            contact = task.terminal_contact[0].numpy()
                            node = NODES[int(task.terminal_node[0])]
                            points = task.positions[task.terminal_goal[0]].numpy()
                        else:
                            pose = task.pose_state()[0]
                            hold = int(task.hold[0]) * task.dt
                            contact = (task.contact_status()[0][0] > 0.1).numpy() | (
                                task.contact_status()[1][0] > 0.1
                            ).numpy()
                            node = NODES[int(task.node[0])]
                            points = task.positions[task.goal[0]].numpy()
                        data.qpos[:] = pose[:19].numpy()
                        data.qvel[:] = pose[19:].numpy()
                        mj.mj_forward(env.render_model, data)
                    goal = SimpleNamespace(
                        contact_positions=points, contact_mask=np.ones(4, dtype=bool)
                    )
                    display.user_scn.ngeom = 0
                    visualization.draw_goals(
                        display.user_scn,
                        plant,
                        goal,
                        goal,
                        goal.contact_mask,
                        measured=contact,
                        show_future=False,
                    )
                    visualization.camera(display.cam, plant, 1)
                marks = "".join("+" if flag else "-" for flag in contact)
                status = "terminated" if done else "paused" if paused else "running"
                display.set_texts(
                    (
                        None,
                        None,
                        f"{args.slope} deg · reset {args.node} · state {node}",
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
        parser.add_argument("--node", choices=NODES, default="standing")
        parser.add_argument("--sampled", action="store_true")
        parser.add_argument("--seed", type=int, default=2027)
        if name == "evaluate":
            parser.add_argument("--envs", type=int, default=32)
            parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
            parser.add_argument("--output", type=Path)
        parser.set_defaults(entry=entry)
