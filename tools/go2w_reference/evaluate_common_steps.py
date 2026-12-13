"""Compare the Blind policies on the same four obstacle layouts from the TGI atlas."""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate import HEIGHTS, FixedCommand, configure, shared_yaw

GOAL = (.5, 0., 0.)
KINDS = ("single_up", "single_down", "stairs_up", "stairs_down")
FIRST_RISER = .80  # 1.4 m from tile start, minus TGI's .6 m spawn offset.
TREAD = .30


def margins(kind, level):
    count = 4 if kind.startswith("stairs") else 1
    rise = HEIGHTS[level] * count * (1 if kind.endswith("up") else -1)
    return FIRST_RISER + (count - 1) * TREAD + .35, rise


def crossed(kind, level, position, gravity_xy, support):
    x, y, z = position
    end, rise = margins(kind, level)
    return (x >= end and abs(y) <= 2.5 and rise + .20 < z < rise + .62
            and gravity_xy < .4 and support >= 2)


def make_reference_scene(checkpoint, kind, level, controls):
    from go2w_supermimic.env.terrain import CourseCfg
    from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

    @dataclass
    class Obstacles(CourseCfg):
        def function(self, difficulty, spec, rng):
            body = spec.body("terrain")
            h = HEIGHTS[level]
            count = 4 if kind.startswith("stairs") else 1
            up = kind.endswith("up")
            floor_level = 0. if up else count * h
            geoms = []

            def box(left, right, z, depth):
                geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                     pos=((left + right) / 2, 4., z),
                                     size=((right - left) / 2, 4., depth / 2))
                geoms.append(TerrainGeometry(geom=geom, color=(.5, .48, .42, 1.)))

            box(0., 8., -.1, .2)
            for i in range(count):
                x = .6 + FIRST_RISER + i * TREAD
                left, right = (x, 8.) if up else (0., x)
                height = (i + 1) * h if up else (count - i) * h
                box(left, right, height / 2, height)
            return TerrainOutput(origin=np.array([.6, 4., floor_level]), geometries=geoms)

    cfg = configure(checkpoint, "flat", 0, controls)
    gen = cfg.scene.terrain.terrain_generator
    gen.size = (8., 8.)
    gen.sub_terrains = {kind: Obstacles(kind=kind, proportion=1.)}
    return cfg


def result(kind, level, seed, passed, fall, collision, step, dt, position):
    return {"kind": kind, "level": level, "height_cm": HEIGHTS[level] * 100,
            "seed": seed, "pass": bool(passed and not (fall or collision)), "fall": bool(fall),
            "collision": bool(collision), "duration_s": (step + 1) * dt,
            "end_position_from_spawn": [float(value) for value in position]}


@torch.no_grad()
def reference_trial(plant, actor, kind, level, seed):
    from go2w_supermimic.core.policy import push_history

    plant.reset(seed=seed)
    qpos = plant.data.qpos
    pos_id = plant.root_qpos
    angle = shared_yaw(seed)
    qpos[pos_id:pos_id + 3] = plant.origin + [0., 0., .4]
    qpos[pos_id + 3:pos_id + 7] = math.cos(angle / 2), 0., 0., math.sin(angle / 2)
    qpos[plant.qpos_ids] = np.concatenate((plant.nominal, np.zeros(4)))
    plant.data.qvel[:] = 0.
    mujoco.mj_forward(plant.model, plant.data)
    frame = (np.zeros(3), (0., 0., -1.), np.zeros(12), np.zeros(12), np.zeros(16), GOAL)
    history = torch.tensor([np.concatenate([np.tile(term, actor.history)
                                           for term in frame]).tolist()], dtype=torch.float32)
    for step in range(round(16. / plant.step_dt)):
        action = actor(history)[0].numpy()
        peak, contacts = plant.step(action)
        position, gravity, _, angular, q, qd = plant.state()
        passed = crossed(kind, level, position, np.linalg.norm(gravity[:2]), contacts)
        fall = -gravity[2] < plant.fall_cos
        collision = peak > plant.collision_threshold
        if passed or fall or collision or abs(position[1]) > 2.5 or position[0] < -.4:
            break
        frame = np.concatenate((angular, gravity, q[:12] - plant.nominal, qd[:12] * .05,
                                action[plant.to_env], GOAL))
        history = push_history(history, history.new_tensor([frame.tolist()]), actor.history)
    return result(kind, level, seed, passed, fall, collision, step, plant.step_dt, position)


@torch.no_grad()
def tgi_trials(checkpoint, args):
    from dataclasses import replace

    from unisupermimic.tasks.velocity.go2w.tgi_diagnostics import (
        NativeProbe,
        checkpoint_environment,
        inference_learner,
    )

    env = checkpoint_environment(args.checkpoint, checkpoint)
    try:
        learner = inference_learner(env, checkpoint)
        probe = NativeProbe(env, learner)
        for domain, kind in enumerate(KINDS, 4):
            for level in args.levels:
                for seed in args.seeds:
                    start = probe.start(domain, level, GOAL, seed=seed)
                    angle = shared_yaw(seed)
                    probe.data.qpos[probe.root_q[:2]] = start.origin[0].numpy()
                    probe.data.qpos[probe.root_q[3:7]] = math.cos(angle / 2), 0., 0., math.sin(angle / 2)
                    probe.data.qpos[probe.q_index[:12]] = probe.mdp.default_q.numpy()
                    probe.data.qpos[probe.q_index[12:]] = 0.
                    probe.data.qvel[:] = 0.
                    mujoco.mj_forward(probe.model, probe.data)
                    state = probe.state()
                    source = state[0][0].clone()
                    source[2] = probe.mdp.terrain.ground_height(state[0][:, :2])[0]
                    obs = probe.mdp.obs(state, start.action, start.context, probe.term.f)
                    s = replace(start, state=state, integration=probe.integration(),
                                history=obs[:, None].expand(-1, learner.cfg.hist, -1).clone())
                    dt = probe.mdp.control.dt
                    for step in range(round(16. / dt)):
                        action = learner.pi(s.history, s.goal)
                        s, _, _, labels = probe.advance(s, action)
                        position = s.state[0][0] - source
                        upright = float(s.state[1][0, 2, :2].norm())
                        passed = crossed(kind, level, position.tolist(), upright, int(s.wheel_contact.sum()))
                        fall = bool(probe.mdp.hard_termination(s.state)[0])
                        collision = bool(labels["nonwheel_collision"][0, 1])
                        if passed or fall or collision or position[1].abs() > 2.5 or position[0] < -.4:
                            break
                    yield result(kind, level, seed, passed, fall, collision, step, dt, position)
    finally:
        env.close()
        env.backend.close()


def reference_trials(checkpoint, args):
    sys.path[:0] = [str(args.reference.resolve()), str(args.reference.resolve() / "scripts")]
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.policy import load_actor
    from mjlab.envs import ManagerBasedRlEnv
    from native import NativeEnvironment

    actor = load_actor(checkpoint)
    controls = FixedCommand()
    controls.value = GOAL
    for kind in KINDS:
        for level in args.levels:
            env = ManagerBasedRlEnv(make_reference_scene(checkpoint, kind, level, controls), device="cpu")
            bridge = Go2WBridge(env)
            if bridge.to_env != checkpoint["env_action_order"] or env.step_dt != checkpoint["dt"]:
                env.close()
                raise ValueError("Reference action order or control timestep changed")
            plant = NativeEnvironment(env, bridge, False)
            try:
                for seed in args.seeds:
                    yield reference_trial(plant, actor, kind, level, seed)
            finally:
                plant.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Supply for reference PT; omit for a TGI checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", choices=range(6), default=range(6))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    trial_iterator = reference_trials(checkpoint, args) if args.reference else tgi_trials(checkpoint, args)
    rows = []
    for case in trial_iterator:
        rows.append(case)
        print(case, flush=True)
    with args.output.open("x") as file:
        json.dump({"checkpoint": str(args.checkpoint), "command": GOAL,
                   "first_riser_m": FIRST_RISER, "tread_m": TREAD, "trials": rows},
                  file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
