"""Paired closed loops with a frozen omnidirectional actor and identical inputs."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from tools.go2w_had.env import Environment, lanes, make_mjlab
from tools.go2w_had.physics import Go2WState, PhysicsState
from tools.go2w_had.policy import Actor, actor_frame, append
from tools.go2w_had.reference_tracking import body_twist

COMMANDS = (
    (0.05, 0, 0),
    (-0.20, 0, 0),
    (0, -0.10, 0),
    (0, 0.05, 0),
    (0, -0.40, 0),
    (0, 0.40, 0),
    (0, 0, -0.05),
    (0, 0, 0.40),
    (0, 0, 0.80),
    (0, 0, 0),
)
DEVICE = "cuda:0"


def make_initial(env, commands):
    count = env.num_envs
    original_sample = env.reference.sample
    env.reference.sample = lambda size, rng: torch.tensor(
        [env.reference.lookup(row) for row in commands.cpu().numpy()], device=DEVICE
    )
    rsi_fraction = env.settings["rsi_fraction"]
    env.settings["rsi_fraction"] = 1.0
    try:
        expert = env.reset(count)
    finally:
        env.reference.sample = original_sample
        env.settings["rsi_fraction"] = rsi_fraction
    rsi = torch.arange(count, device=DEVICE) % 4 >= 2
    state = PhysicsState(
        *(
            lanes(rsi, a, b)
            for a, b in zip(vars(expert.physics).values(), vars(env.stand).values(), strict=True)
        )
    )
    physical = env.physics.decode(state.qpos, state.qvel)[0]
    frame = actor_frame(physical, expert.previous_action, commands, env.bias)
    return expert._replace(
        physics=state,
        actor_history=frame[:, None].expand_as(expert.actor_history),
        rsi=rsi,
        next_reference_id=expert.reference_id,
        switch_at=torch.full_like(expert.age, 501),
    )


@torch.no_grad()
def had(args, ckpt, actor):
    cmds = torch.tensor(COMMANDS, device=DEVICE).repeat_interleave(4, 0)
    settings = dict(ckpt["config"], num_envs=len(cmds), switch_fraction=0.0)
    env = Environment(settings, args.bank, DEVICE, compile_search=False)
    try:
        start = make_initial(env, cmds)
        p = args.output / f"match_{args.minutes:03d}.pt"
        torch.save(
            dict(
                physics=asdict(start.physics),
                actor_history=start.actor_history,
                rsi=start.rsi,
                commands=cmds,
            ),
            p,
        )
        env.current = start
        # Use the training physics wrapper and control mapping, with a fixed
        # external command per lane. Rewards and scheduling are irrelevant here.
        state, history = start.physics, start.actor_history
        done_at = torch.full_like(start.age, args.steps)
        history_trace, clip = [], []
        for t in range(args.steps):
            action = actor(history)
            state, fall, collision, bad = env.physics.step(state, action)
            assert not (bad & env.physics.hard_flags).any()
            proprio = env.physics.decode(state.qpos, state.qvel)[0]
            history_trace.append(body_twist(proprio))
            clip.append(proprio)
            done = fall | collision
            done_at = torch.where(done & (done_at == args.steps), t + 1, done_at)
            history = append(history, actor_frame(proprio, action, cmds, env.bias))
            state = PhysicsState(
                *(
                    lanes(done, a, b)
                    for a, b in zip(vars(env.stand).values(), vars(state).values(), strict=True)
                )
            )
        export(args, "had", cmds, start.rsi, done_at, history_trace, clip)
    finally:
        env.close()


@torch.no_grad()
def stock(args, actor):
    initial = torch.load(
        args.output / f"match_{args.minutes:03d}.pt", map_location=DEVICE, weights_only=True
    )
    cmds = initial["commands"]
    env, bridge, control = make_mjlab(len(cmds), 0, DEVICE, 20.0)
    try:
        env.reset(seed=0)
        control.value.copy_(cmds)
        decode = Go2WState(bridge)
        bias = bridge.robot.data.encoder_bias[:, bridge.legs]
        data = env.sim.data
        for key, tensor in initial["physics"].items():
            getattr(data, "qacc_warmstart" if key == "warmstart" else key).copy_(tensor)
        env.sim.forward()
        env.sim.sense()
        history = initial["actor_history"]
        done_at = torch.full((len(cmds),), args.steps, device=DEVICE)
        history_trace, clip = [], []
        for t in range(args.steps):
            action = actor(history)
            _, _, fall, timeout, _ = env.step(bridge.env_action(action))
            done = fall | timeout
            proprio = decode(data.qpos, data.qvel)[0]
            history_trace.append(body_twist(proprio))
            clip.append(proprio)
            done_at = torch.where(done & (done_at == args.steps), t + 1, done_at)
            finished = done.nonzero().flatten()
            if len(finished):
                env.reset(env_ids=finished)
            history = append(history, actor_frame(proprio, action, cmds, bias))
        export(args, "stock", cmds, initial["rsi"], done_at, history_trace, clip)
    finally:
        env.close()


def export(args, backend, commands, rsi, end, twists, state):
    np.savez_compressed(
        args.output / f"{backend}_{args.minutes:03d}.npz",
        velocity=torch.stack(twists).cpu().numpy(),
        state=torch.stack(state).cpu().numpy(),
        ends=end.cpu().numpy(),
        commands=commands.cpu().numpy(),
        rsi=rsi.cpu().numpy(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("had", "stock"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    ckpt = torch.load(
        args.run / "training" / f"checkpoint_{60 * args.minutes:05d}s.pt",
        map_location="cpu",
        weights_only=True,
    )
    torch.set_float32_matmul_precision("highest")
    actor = Actor().to(DEVICE).eval()
    actor.load_state_dict(ckpt["actor"])
    if args.mode == "had":
        had(args, ckpt, actor)
    else:
        stock(args, actor)


if __name__ == "__main__":
    main()
