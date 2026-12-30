"""Compare critics on the same held-out rewards, actor, states and exploration."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from critic_gradient import DEVICE, cohort_views, select
from tools.go2w_had.env import Environment
from tools.go2w_had.policy import Actor, Critic
from tools.go2w_had.shac import td_lambda


def value_stats(prediction, target):
    error = prediction - target
    return {
        "mae": (error.abs().mean()).item(),
        "bias": error.mean().item(),
        "mse": error.square().mean().item(),
        "correlation": F.cosine_similarity(
            prediction - prediction.mean(), target - target.mean(), dim=0
        ).item(),
    }


@torch.no_grad()
def audit(args):
    before, after, states = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (args.before, args.after, args.states_from or args.before)
    ]
    if not all(torch.equal(value, after["actor"][key]) for key, value in before["actor"].items()):
        raise ValueError("The calibration audit requires identical Actor weights")
    cfg = dict(after["config"], num_envs=args.per_group * 7)
    env = Environment(cfg, args.motion_bank, DEVICE, compile_search=False)
    try:
        actor = Actor().to(DEVICE).eval()
        actor.load_state_dict(after["actor"])
        networks = {}
        for label, weights in (("before", before), ("after", after)):
            target = Critic(env.reference.history, scheduled=env.task == "omni").to(DEVICE).eval()
            online = Critic(env.reference.history, scheduled=env.task == "omni").to(DEVICE).eval()
            target.load_state_dict(weights["target_critic"])
            online.load_state_dict(weights["critic"])
            networks[label] = (target, online)
        current, indices = select(states, env.reference.commands.cpu(), args.per_group, args.seed)
        env.current = current
        initial = env.critic_input(current)
        rng = torch.Generator(device=DEVICE).manual_seed(args.seed + 19)
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=DEVICE)
        first_target = networks["before"][0]
        alive_return = torch.zeros_like(first_target(initial))
        boundary_value = torch.zeros_like(alive_return)
        rewards, failed, truncated, next_values = [], [], [], []
        online_predictions = {label: [] for label in networks}
        gamma = cfg["gamma"]
        for tick in range(args.steps):
            if tick < cfg["horizon"]:
                obs = env.critic_input(env.current)
                for label, (_, online) in networks.items():
                    online_predictions[label].append(online(obs))
            history = env.current.actor_history
            noise = (
                torch.randn((env.num_envs, 16), generator=rng, device=DEVICE) * cfg["action_noise"]
            )
            step = env.transition(actor(history, noise))
            discount = gamma**tick
            alive_return += discount * torch.where(alive, step.reward, 0.0)
            if tick < cfg["horizon"] or (alive & step.truncated).any():
                v_next = first_target(step.next_value_input)
                boundary_value += (
                    discount * gamma * torch.where(alive & step.truncated, v_next, 0.0)
                )
            if tick < cfg["horizon"]:
                rewards.append(step.reward)
                failed.append(step.failed)
                truncated.append(step.truncated)
                next_values.append(v_next)
            alive &= ~(step.failed | step.truncated)
        horizon_obs = env.critic_input(env.current)
        tail = boundary_value + gamma**args.steps * torch.where(
            alive, first_target(horizon_obs), 0.0
        )
        common = alive_return + tail
        td = td_lambda(
            *(torch.stack(x) for x in (rewards, next_values, failed, truncated)),
            gamma,
            cfg["gae_lambda"],
        )
        result = {}
        for kind, mask in cohort_views(args.per_group).items():
            row = dict(
                states=int(mask.sum()),
                alive=int(alive[mask].sum()),
                observed_mean=alive_return[mask].mean().item(),
                shared_tail_mean=tail[mask].mean().item(),
            )
            for label, (target, _) in networks.items():
                prediction = target(initial)[mask]
                row[label] = dict(
                    target_range=[prediction.min().item(), prediction.max().item()],
                    observed_220=value_stats(prediction, alive_return[mask]),
                    common_tail=value_stats(prediction, common[mask]),
                    heldout_td_mse=(torch.stack(online_predictions[label])[:, mask] - td[:, mask])
                    .square()
                    .mean()
                    .item(),
                )
            result[kind] = row
        return dict(steps=args.steps, source_lanes=indices.tolist(), results=result)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion-bank", type=Path, required=True)
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--states-from", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--per-group", type=int, default=20)
    p.add_argument("--seed", type=int, default=731)
    args = p.parse_args()
    data = audit(args)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: data["results"][key] for key in ("all", "lateral", "yaw")}, indent=2))


if __name__ == "__main__":
    main()
