"""Incremental acceptance checks for the omnidirectional reference and schedule."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import Environment
from .policy import actor_frame
from .reference_tracking import CATEGORIES, STAND, body_twist
from .shac import SHAC
from .train import DEFAULT_CONFIG, restore

PROBES = ((-20, 0, 0), (20, 0, 0), (0, -5, 0), (0, 5, 0), (0, 0, -20), (0, 0, 20), STAND)


@torch.no_grad()
def reference_checks(bank, rng):
    actual = bank.coverage()
    assert sum(item["count"] for item in actual.values()) == 431
    assert actual["standing"]["count"] == 1 and actual["composite"]["count"] == 0
    assert all(bank.lookup(np.asarray(key) / 100) == i for key, i in bank.id_from_tick.items())
    for unsupported in ((0.05, 0.05, 0.0), (0.0505, 0.0, 0.0)):
        try:
            bank.lookup(unsupported)
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError(f"Accepted unsupported command {unsupported}")
    ids = torch.arange(len(bank.commands), device=bank.device)
    phase = bank.candidate_counts // 2
    target = bank.target_windows(ids, phase)
    count = bank.lengths[ids]
    cost, _, _ = bank.match(target[..., :16], ids, count)
    assert cost.abs().max() < 1e-6

    gait = [(0, -5, 0), (0, 5, 0), (0, 0, -20), (0, 0, 20), (0, 0, -1), (0, 0, 1)]
    idx = bank.tensor([bank.id_from_tick[key] for key in gait])
    motion = target[idx, :, :16]
    still = motion[:, -1:].expand_as(motion)
    static_cost = bank.match(still, idx, bank.lengths[idx])[0] @ bank.weights[:3]
    other = bank.tensor([bank.id_from_tick[tuple(-x for x in key)] for key in gait])
    opposite_cost = bank.match(motion, other, bank.lengths[other])[0] @ bank.weights[:3]
    assert (static_cost > 0.01).all() and (opposite_cost > 0.01).all()

    samples = bank.sample(120_000, rng)
    groups = bank.categories[samples]
    sampled = {}
    cmds = bank.commands[samples]
    for i, name in enumerate(CATEGORIES):
        selected = cmds[groups == i]
        fraction = len(selected) / len(samples)
        assert abs(fraction - bank.category_probability[name]) < 0.01
        if name in CATEGORIES[:3]:
            assert abs(float((selected[:, i] > 0).float().mean()) - 0.5) < 0.015
            assert abs(float((selected[:, i].abs() <= 0.10).float().mean()) - 0.6) < 0.015
        sampled[name] = dict(
            count=len(selected),
            fraction=fraction,
            positive=(selected > 0).sum(0).tolist(),
            negative=(selected < 0).sum(0).tolist(),
            low_speed=int((selected.abs().amax(-1) <= 0.10).sum()),
        )
    secondary = bank.sample_switch(samples[:4096], rng)
    assert not (secondary == samples[:4096]).any()
    return dict(
        coverage=actual,
        max_expert_self_cost=cost.abs().max().item(),
        static_cost=dict(zip(map(str, gait), static_cost.tolist(), strict=True)),
        opposite_cost=dict(zip(map(str, gait), opposite_cost.tolist(), strict=True)),
        primary_sample=sampled,
    )


def velocity_checks(bank):
    state = torch.zeros(4, 38, device=bank.device)
    state[:, 3] = -1.0
    command = bank.tensor([[0.05, 0.0, 0.0], [0.0, -0.05, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.0]])
    state[:, 4:6] = command[:, :2]
    state[:, 9] = command[:, 2]
    torch.testing.assert_close(body_twist(state), command)
    torch.testing.assert_close(bank.body_cost(state, command), state.new_zeros((4, 2)))
    # Add error on moving and idle axes, including a low-speed yaw command.
    state[:, [4, 5, 9]] += state.new_tensor([0.012, 0.006, 0.008])
    state.requires_grad_()
    cost = bank.body_cost(state, command)
    (grad,) = torch.autograd.grad(cost.sum(), state)
    assert (grad[:, [4, 5, 9]] > 0.0).all()
    # A rolled body translating horizontally yields the same yaw-aligned velocity.
    roll = torch.tensor(0.23, device=bank.device)
    level = state[:1].detach().clone()
    angled = level.clone()
    y = angled[:, 5].clone()
    angled[:, 2:4] = torch.stack((-roll.sin(), -roll.cos()))
    angled[:, 5], angled[:, 6] = y * roll.cos(), -y * roll.sin()
    torch.testing.assert_close(body_twist(level), body_twist(angled))
    return {"gradient_vx_vy_wz": grad[:, [4, 5, 9]].tolist()}


@torch.no_grad()
def environment_checks(env):
    bank = env.reference
    before = env.current
    n = env.num_envs
    start_ids = bank.tensor([bank.id_from_tick[PROBES[i % len(PROBES)]] for i in range(n)])

    # Force each tested category through the real RSI reset and compare the chart
    # against the exact frames returned by the same RNG draw.
    sample = bank.sample
    reset_sample = bank.reset_sample
    captured = []

    def record(ids, rng):
        result = reset_sample(ids, rng)
        captured.append(result)
        return result

    bank.sample = lambda count, rng: start_ids
    bank.reset_sample = record
    rsi = env.settings["rsi_fraction"]
    env.settings["rsi_fraction"] = 1.0
    try:
        episode = env.reset(n)
    finally:
        bank.sample = sample
        bank.reset_sample = reset_sample
        env.settings["rsi_fraction"] = rsi
    decode = env.physics.decode
    q, v = episode.physics.qpos, episode.physics.qvel
    ref = captured[0]
    torch.testing.assert_close(q[:, decode.base_q[2:]], ref[:, :5])
    torch.testing.assert_close(q[:, decode.leg_q], ref[:, 5:17])
    torch.testing.assert_close(v[:, decode.base_v[:3]], ref[:, 21:24])
    torch.testing.assert_close(v[:, decode.leg_v], ref[:, 27:39])
    torch.testing.assert_close(v[:, decode.wheel_v], ref[:, 39:43])
    world_ang = decode.rotate(q[:, decode.base_q[3:]], v[:, decode.base_v[3:]])
    torch.testing.assert_close(world_ang, ref[:, 24:27], rtol=1e-5, atol=1e-6)
    _, falls, collisions, _ = env.physics.step(episode.physics, episode.previous_action)
    assert not (falls | collisions).any()

    next_ids = start_ids.roll(-1)
    command = bank.commands[start_ids]
    previous_action = torch.full_like(before.previous_action, 0.02)
    frame = actor_frame(
        decode(before.physics.qpos, before.physics.qvel)[0], previous_action, command, env.bias
    )
    env.current = before._replace(
        reference_id=start_ids,
        next_reference_id=next_ids,
        switch_at=torch.full_like(start_ids, 200),
        age=torch.full_like(start_ids, 199),
        previous_action=previous_action,
        actor_history=frame[:, None].expand_as(before.actor_history),
        motion_count=torch.full_like(start_ids, 7),
    )
    prior_critic = env.critic_input(env.current)
    torch.testing.assert_close(prior_critic[:, -4:-1], bank.commands[next_ids])
    first_physics, _, _, _ = env.physics.step(env.current.physics, previous_action)
    expected_cost = bank.body_cost(decode(first_physics.qpos, first_physics.qvel)[0], command)
    result = env.transition(previous_action, reset=False)
    switch = start_ids != next_ids
    torch.testing.assert_close(env.current.physics.qpos, first_physics.qpos, rtol=0.0, atol=0.0)
    torch.testing.assert_close(env.current.physics.qvel, first_physics.qvel, rtol=0.0, atol=0.0)
    torch.testing.assert_close(env.current.actor_history[:, :-1], frame[:, None].expand(-1, 4, -1))
    torch.testing.assert_close(env.current.actor_history[:, -1, -3:], bank.commands[next_ids])
    torch.testing.assert_close(env.current.previous_action, previous_action)
    assert (env.current.motion_count[switch] == 1).all()
    assert (env.current.motion_count[~switch] == 8).all()
    assert (result.category == bank.categories[start_ids]).all()
    torch.testing.assert_close(result.cost[:, -2:], expected_cost)
    torch.testing.assert_close(result.next_value_input[:, -4:-1], torch.zeros_like(command))
    # A second control step sees only post-switch frames and the new command.
    next_step = env.transition(previous_action, reset=False)
    assert (next_step.category == bank.categories[next_ids]).all()
    assert (env.current.motion_count[switch] == 2).all()
    env.current = before
    return dict(
        rsi_lanes=n,
        switches=int(switch.sum()),
        rsi_failures=0,
        position_continuity_exact=True,
        previous_reward_uses_old_command=True,
        next_observation_uses_new_command=True,
    )


def checkpoint_checks(path, env, cfg):
    record = torch.load(path, map_location="cpu", weights_only=True)
    learner = SHAC(env, cfg)
    elapsed = restore(path, learner, cfg)
    assert elapsed == record["wall_seconds"]
    for key, value in env.current._asdict().items():
        if key == "physics":
            for name, tensor in vars(value).items():
                assert torch.equal(tensor.cpu(), record["current_episode"][key][name])
        else:
            assert torch.equal(value.cpu(), record["current_episode"][key])
    assert torch.equal(env.rng.get_state(), record["env_rng"])
    assert torch.equal(torch.cuda.get_rng_state(env.device), record["cuda_rng"])
    return dict(
        state_exact=True,
        rng_exact=True,
        actor_updates=learner.actor_updates,
        critic_updates=learner.critic_updates,
        physical_steps=learner.physical_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = json.loads(DEFAULT_CONFIG.read_text())
    if args.checkpoint:
        metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = metadata["config"]
    else:
        cfg["num_envs"] = 28
    env = Environment(cfg, args.motion_bank, args.device, compile_search=False)
    try:
        if args.checkpoint:
            results = checkpoint_checks(args.checkpoint, env, cfg)
        else:
            results = dict(
                reference=reference_checks(env.reference, env.rng),
                velocities=velocity_checks(env.reference),
                environment=environment_checks(env),
            )
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
