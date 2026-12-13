"""Run the common flat evaluation against a TGI checkpoint and its own controller."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate import FLAT_SECONDS, cases, flat_metrics, shared_yaw

from unisupermimic.rl.algos.supermimic.geometry import matvec
from unisupermimic.tasks.velocity.go2w.tgi_diagnostics import (
    NativeProbe,
    checkpoint_environment,
    inference_learner,
)


@torch.no_grad()
def evaluate(probe, case, seed):
    snapshot = probe.start(0, 0, case.commands[0], seed=seed)
    angle = shared_yaw(seed)
    probe.data.qpos[probe.root_q[:2]] = snapshot.origin[0].numpy()
    probe.data.qpos[probe.root_q[3:7]] = [math.cos(angle / 2), 0., 0., math.sin(angle / 2)]
    probe.data.qpos[probe.q_index[:12]] = probe.mdp.default_q[:12].numpy()
    probe.data.qpos[probe.q_index[12:]] = 0.
    probe.data.qvel[:] = 0.
    mujoco.mj_forward(probe.model, probe.data)
    state = probe.state()
    obs = probe.mdp.obs(state, snapshot.action, snapshot.context, probe.term.f)
    history = obs[:, None].expand(-1, probe.learner.cfg.hist, -1).clone()
    snapshot = replace(snapshot, state=state, history=history, integration=probe.integration())
    dt = probe.mdp.control.dt
    count = round(FLAT_SECONDS / dt)
    samples, phases = [], []
    fall, collision = False, False
    for i in range(count):
        phase = i * len(case.commands) // count
        goal = snapshot.goal.new_tensor([case.commands[phase]])
        snapshot = replace(snapshot, goal=goal)
        action = probe.learner.pi(snapshot.history, goal)
        snapshot, _, ended, labels = probe.advance(snapshot, action)
        state = snapshot.state
        inverse = state[1].transpose(-1, -2)
        linear = matvec(inverse, state[2])[0]
        angular = matvec(inverse, state[3])[0]
        samples.append([float(linear[0]), float(linear[1]), float(angular[2])])
        phases.append(phase)
        fall = bool(probe.mdp.hard_termination(state)[0])
        collision = bool(labels["nonwheel_collision"][0, 1])
        if ended:
            break
    metrics = flat_metrics(np.asarray(samples), case.commands, np.asarray(phases), dt)
    return {
        "case": case.name, "terrain": "flat", "skill": case.skill,
        "seed": seed, "steps": len(samples), "duration_s": dt * len(samples),
        "pass": len(samples) == count and not (fall or collision) and all(m["pass"] for m in metrics),
        "fall": fall, "nonwheel_collision": collision, "phases": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    full = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    env = checkpoint_environment(args.checkpoint, full)
    try:
        probe = NativeProbe(env, inference_learner(env, full))
        results = [evaluate(probe, case, seed) for case in cases(False)
                   if case.terrain == "flat" for seed in args.seeds]
    finally:
        env.close()
        env.backend.close()
    with args.output.open("x") as output:
        json.dump({"checkpoint": str(args.checkpoint), "backend": "TGI native MuJoCo",
                   "shared_flat_reset": True, "trials": results}, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
