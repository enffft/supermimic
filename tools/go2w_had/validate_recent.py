"""Acceptance checks for full phase selection and a suffix-only motion reward."""

import argparse
import json
from pathlib import Path

import torch

from .env import Environment
from .reference_tracking import ReferenceTracking, motion_features
from .shac import n_step_returns
from .validate import returns_test
from .validate_omni import environment_checks

PROBES = ((0, -5, 0), (0, 5, 0), (0, 0, -5), (0, 0, 5), (0, 0, 2))


def long_return_checks(device):
    starts, steps, gamma = 16, 64, 0.99
    length = starts + steps - 1
    reward = (torch.arange(length, dtype=torch.float64) / 7).view(-1, 1).repeat(1, 4)
    values = reward * 2 + 3
    failed = torch.zeros_like(reward, dtype=torch.bool)
    truncated = torch.zeros_like(failed)
    failed[19, 0] = True
    truncated[36, 1] = True
    failed[9, 2] = truncated[9, 2] = True
    reward[20:, 0] += 20
    reward[37:, 1] += 30
    target = n_step_returns(
        *(x.to(device) for x in (reward, values, failed, truncated)), gamma, steps, starts
    )
    expected = torch.zeros_like(target, device="cpu")
    for start in range(starts):
        for lane in range(4):
            for age in range(steps):
                t = start + age
                expected[start, lane] += gamma**age * reward[t, lane]
                if failed[t, lane]:
                    break
                if truncated[t, lane] or age == steps - 1:
                    expected[start, lane] += gamma ** (age + 1) * values[t, lane]
                    break
    torch.testing.assert_close(target.cpu(), expected, rtol=1e-12, atol=1e-12)
    return dict(
        starts=starts,
        return_steps=steps,
        physical_steps=length,
        max_error=(target.cpu() - expected).abs().max().item(),
    )


def window_checks(bank, baseline):
    rng = torch.Generator(device=bank.device).manual_seed(219)
    result = []
    for ticks in PROBES:
        i = bank.id_from_tick[ticks]
        length = bank.periods[ticks]
        ids = torch.full((6,), i, device=bank.device)
        choices = torch.arange(6, device=bank.device) * (bank.candidate_sizes[ticks] - 1) // 5
        target = bank.target_windows(ids, choices)[..., :16]
        count = torch.as_tensor([1, 2, 7, 15, 16, length], device=bank.device)
        short, picked, valid = bank.match(target, ids, count)
        _, old_picked, old_valid = baseline.match(target, ids, count)
        torch.testing.assert_close(picked, old_picked, rtol=0.0, atol=0.0)
        assert torch.equal(valid, old_valid) and short.abs().max() < 1e-7
        observed = target + 0.03 * torch.randn(target.shape, generator=rng, device=bank.device)
        short, picked, valid = bank.match(observed, ids, count)
        old_cost, old_picked, _ = baseline.match(observed, ids, count)
        torch.testing.assert_close(picked, old_picked, rtol=0.0, atol=0.0)
        direct = []
        for row, n in enumerate(count.tolist()):
            k = min(n, 16, length)
            direct.append(
                bank._cost(
                    observed[row : row + 1, -k:],
                    picked[row : row + 1, -k:],
                    bank.stats[ids[row : row + 1], None],
                    torch.ones(1, k, dtype=torch.bool, device=bank.device),
                    torch.ones(1, 1, dtype=torch.bool, device=bank.device),
                )[0]
            )
        torch.testing.assert_close(short, torch.stack(direct))
        assert short[0, 1] == 0.0
        changed_padding = torch.where(valid[..., None], observed, 345.0)
        pad_cost, pad_picked, _ = bank.match(changed_padding, ids, count)
        torch.testing.assert_close(pad_picked, picked, rtol=0.0, atol=0.0)
        torch.testing.assert_close(pad_cost, short, rtol=0.0, atol=0.0)

        # Start from two dynamic phases in the same full clip. The wrong-sign
        # target and a frozen pose preserve a scalar gradient-free comparison.
        full_count = torch.full_like(ids, length)
        constant = target[:, -1:].expand_as(target)
        flipped = bank.id_from_tick[tuple(-x for x in ticks)]
        reversed_ids = torch.full_like(ids, flipped)
        static = bank.match(constant, ids, full_count)[0] @ bank.weights[:3]
        opposite = bank.match(target, reversed_ids, full_count)[0] @ bank.weights[:3]
        assert static.max() > 0.005 and opposite.max() > 0.005
        result.append(
            dict(
                ticks=ticks,
                phase_window=length,
                valid_reward_frames=count.clamp_max(16).tolist(),
                max_static_cost=static.max().item(),
                max_opposite_cost=opposite.max().item(),
                max_recent_full_difference=(short - old_cost).abs().max().item(),
            )
        )
    assert max(row["phase_window"] for row in result) == 248
    return result


@torch.no_grad()
def reward_checks(env):
    ep = env.current
    action = torch.zeros_like(ep.previous_action)
    sample = env.transition(action, monitor_full=True, reset=False)
    current = env.current
    state = env.physics.decode(current.physics.qpos, current.physics.qvel)[0]
    ids = env.active_reference(ep)
    count = (ep.motion_count + 1).clamp_max(env.reference.history)
    reward, cost = env.reference.reward(
        state,
        current.motion_history,
        ids,
        count,
        action,
        ep.previous_action,
        env.default_q,
        env.limits,
        sample.failed,
    )
    torch.testing.assert_close(sample.reward, reward, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sample.cost, cost, rtol=0.0, atol=0.0)
    assert torch.isfinite(sample.full_motion_cost).all()
    torch.testing.assert_close(current.motion_history[:, -1], motion_features(state))
    env.current = ep
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion-bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    config = json.loads(
        Path(__file__).with_name("config").joinpath("omni_recent_h16.json").read_text()
    )
    config["num_envs"] = 28
    env = Environment(config, args.motion_bank, args.device, compile_search=False)
    try:
        baseline = ReferenceTracking(args.motion_bank, env.default_q, 0.02, args.device)
        report = dict(
            windows=window_checks(env.reference, baseline),
            reward_consistency=reward_checks(env),
            schedule=environment_checks(env),
            td_lambda_boundary=returns_test(args.device),
            n_step_boundary=long_return_checks(args.device),
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
