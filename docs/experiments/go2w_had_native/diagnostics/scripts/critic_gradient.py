"""Critic calibration and paired short/long return sensitivity at learned states."""

import argparse
import json
from pathlib import Path

import torch
from tools.go2w_had.env import Environment, Episode
from tools.go2w_had.physics import PhysicsState
from tools.go2w_had.policy import Actor, Critic
from tools.go2w_had.shac import actor_returns
from torch.nn.functional import cosine_similarity

DEVICE = "cuda:0"
GROUPS = ("forward", "backward", "lateral_pos", "lateral_neg", "yaw_pos", "yaw_neg", "stand")


def select(ckpt, commands, per_group, seed):
    episode = ckpt["current_episode"]
    age = episode["age"]
    cmd = commands[episode["reference_id"]]
    # Keep actual learned histories and avoid initially imminent task switches
    # or the scheduled stop during the 220-step value calibration.
    steady = (age >= 35) & (age <= 215) & (episode["switch_at"] > 460)
    masks = [
        operator(cmd[:, axis])
        for axis in range(3)
        for operator in (lambda x: x > 0, lambda x: x < 0)
    ]
    masks.append(cmd.abs().sum(-1) == 0)
    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for mask in masks:
        ids = (steady & mask).nonzero().flatten()
        if len(ids) < per_group:
            raise ValueError("Insufficient learned states for a balanced cohort")
        chosen.append(ids[torch.randperm(len(ids), generator=generator)[:per_group]])
    ids = torch.cat(chosen)
    return Episode(
        **{
            name: PhysicsState(**{k: v[ids].to(DEVICE) for k, v in value.items()})
            if name == "physics"
            else value[ids].to(DEVICE)
            for name, value in episode.items()
        }
    ), ids


def stats(a, b):
    finite = (a.abs() > 1e-7) | (b.abs() > 1e-7)
    a, b = a[finite], b[finite]
    if not len(a):
        return dict(count=0)
    return dict(
        count=len(a),
        cosine=float(cosine_similarity(a, b, dim=0)),
        sign_agreement=float(((a * b) > 0).float().mean()),
        relative_l2=float((a - b).norm() / b.norm().clamp_min(1e-9)),
        predicted_median=float(a.median()),
        actual_median=float(b.median()),
    )


def quantile(value):
    if not len(value):
        return None
    return torch.quantile(
        value.float(), torch.tensor([0.10, 0.50, 0.90], device=value.device)
    ).tolist()


def cohort_views(size):
    masks = {"all": torch.ones(size * len(GROUPS), dtype=torch.bool, device=DEVICE)}
    cohort = torch.arange(size * len(GROUPS), device=DEVICE) // size
    for label, ids in (
        ("forward_backward", (0, 1)),
        ("lateral", (2, 3)),
        ("yaw", (4, 5)),
        ("standing", (6,)),
    ):
        masks[label] = torch.isin(cohort, torch.tensor(ids, device=DEVICE))
    for i, label in enumerate(GROUPS):
        masks[label] = cohort == i
    return masks


class Probe:
    def __init__(self, env, policy, value, start, gamma, steps, noise, seed):
        self.env, self.actor, self.critic = env, policy, value
        self.start, self.gamma, self.steps = start, gamma, steps
        self.rng = env.rng.get_state()
        noise_rng = torch.Generator(device=DEVICE).manual_seed(seed + 19)
        self.noise = noise * torch.randn(
            steps, env.num_envs, 16, device=DEVICE, generator=noise_rng
        )
        self.backend = env.physics.backend
        model = env.env.sim.mj_model
        sensor = env.env.scene["wheel_ground_contact"]
        self.wheels = [
            int(model.sensor(slot.sensor_name).adr[0])
            for slot in sensor._slots
            if slot.field_name == "found"
        ]

    def prefix(self, delta, horizon=16, record_contacts=False):
        env = self.env
        env.current = self.start
        env.rng.set_state(self.rng)
        steps, contact = [], []
        original = self.backend.substep
        if record_contacts:

            def record(state, controls):
                state = original(state, controls)
                with torch.no_grad():
                    output = self.backend.outputs
                    wheels = self.backend.wp.to_torch(output.sensordata)[:, self.wheels] > 0
                    nefc = self.backend.wp.to_torch(output.nefc).reshape(env.num_envs, -1)
                    iters = self.backend.wp.to_torch(output.solver_niter).reshape(env.num_envs, -1)
                    contact.append(torch.cat((wheels, nefc, iters), -1))
                return state

            self.backend.substep = record
        try:
            for t in range(horizon):
                steps.append(
                    env.transition(self.actor(env.current.actor_history, delta + self.noise[t]))
                )
        finally:
            self.backend.substep = original
        rewards = torch.stack([step.reward for step in steps])
        costs = torch.stack([step.cost for step in steps])
        failed = torch.stack([step.failed for step in steps])
        truncated = torch.stack([step.truncated for step in steps])
        values = self.critic(torch.stack([step.next_value_input for step in steps]))
        physical = actor_returns(rewards, torch.zeros_like(values), failed, truncated, self.gamma)
        full = actor_returns(rewards, values, failed, truncated, self.gamma)
        return dict(
            full=full,
            physical=physical,
            failed=failed,
            truncated=truncated,
            costs=costs,
            values=values,
            rewards=rewards,
            signatures=torch.stack(contact) if contact else None,
        )

    @torch.no_grad()
    def continuation(self, data):
        alive = torch.ones(self.env.num_envs, dtype=torch.bool, device=DEVICE)
        discounted = torch.zeros(self.env.num_envs, device=DEVICE)
        stopped_value = torch.zeros_like(discounted)
        for t in range(len(data["rewards"])):
            discount = self.gamma**t
            discounted += discount * torch.where(alive, data["rewards"][t], 0.0)
            stopped_value += (
                discount
                * self.gamma
                * torch.where(alive & data["truncated"][t], data["values"][t], 0.0)
            )
            alive &= ~(data["failed"][t] | data["truncated"][t])
        for t in range(len(data["rewards"]), self.steps):
            epoch = self.env.current
            step = self.env.transition(self.actor(epoch.actor_history, self.noise[t]))
            discount = self.gamma**t
            discounted += discount * torch.where(alive, step.reward, 0.0)
            if step.truncated.any():
                stopped_value += (
                    discount
                    * self.gamma
                    * torch.where(alive & step.truncated, self.critic(step.next_value_input), 0.0)
                )
            alive &= ~(step.failed | step.truncated)
        residual = self.gamma**self.steps * torch.where(
            alive, self.critic(self.env.critic_input(self.env.current)), 0.0
        )
        return discounted, discounted + stopped_value + residual, alive, stopped_value + residual


def evaluate(args, minutes):
    path = args.checkpoint or args.run / "training" / f"checkpoint_{60 * minutes:05d}s.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    states = (
        torch.load(args.states_from, map_location="cpu", weights_only=True)
        if args.states_from
        else ckpt
    )
    count = args.per_group * len(GROUPS)
    cfg = dict(ckpt["config"], num_envs=count)
    if args.motion_reward_window is not None:
        cfg["motion_reward_window"] = args.motion_reward_window
    env = Environment(cfg, args.bank, DEVICE, compile_search=False)
    try:
        actor = Actor().to(DEVICE).eval()
        actor.load_state_dict(ckpt["actor"])
        critic = (
            Critic(env.reference.history, scheduled=True).to(DEVICE).eval().requires_grad_(False)
        )
        critic.load_state_dict(ckpt["target_critic"])
        initial, indices = select(states, env.reference.commands.cpu(), args.per_group, args.seed)
        probe = Probe(env, actor, critic, initial, cfg["gamma"], args.steps, args.noise, args.seed)
        pure = torch.zeros((count, 16), device=DEVICE, requires_grad=True)
        base = probe.prefix(pure, record_contacts=True)
        (grad_r,) = torch.autograd.grad(base["physical"].sum(), pure, retain_graph=True)
        # Decompose the physical reward gradient into the motion contribution.
        # Stop the derivative through the outer reciprocal scaling coefficient.
        w = env.reference.weights
        motion = (base["costs"][..., :3] * w[:3]).sum(-1)
        scale = (1.0 + (base["costs"] * w).sum(-1)).detach().reciprocal().square()
        discount = cfg["gamma"] ** torch.arange(16, device=DEVICE)
        alive = ~(base["failed"] | base["truncated"]).float().cumsum(0).bool()
        eligible = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        motion_return = -(discount[:, None] * motion * scale * eligible).sum()
        (grad_m,) = torch.autograd.grad(motion_return, pure, retain_graph=True)
        (grad_full,) = torch.autograd.grad(base["full"].sum(), pure)
        grad_b = grad_full - grad_r
        signed = torch.stack(
            (
                grad_r.norm(dim=-1),
                grad_b.norm(dim=-1),
                grad_m.norm(dim=-1),
                (grad_r - grad_m).norm(dim=-1),
                cosine_similarity(grad_r, grad_b, dim=-1),
            ),
            -1,
        )
        signatures = base["signatures"].detach()
        env.current = initial
        del base
        torch.cuda.empty_cache()
        masks = cohort_views(args.per_group)
        result = {
            "minutes": minutes,
            "motion_reward_window": cfg.get("motion_reward_window"),
            "states": count,
            "indices": indices.tolist(),
            "long_steps": args.steps,
            "noise_std": args.noise,
            "commands": env.reference.commands.cpu()[initial.reference_id.cpu()].tolist(),
            "gradient_groups": {},
            "calibration": {},
            "paired": {},
        }
        for name, chosen in masks.items():
            result["gradient_groups"][name] = dict(
                zip(
                    (
                        "physical_norm",
                        "bootstrap_norm",
                        "motion_norm",
                        "other_physical_norm",
                        "reward_bootstrap_cosine",
                    ),
                    [quantile(column[chosen]) for column in signed.T],
                    strict=True,
                )
            )
        with torch.no_grad():
            prediction = critic(env.critic_input(initial))
            unperturbed = probe.prefix(0.0)
            prefix = unperturbed["full"].clone()
            observed, estimated, alive, tail = probe.continuation(unperturbed)
            for name, chosen in masks.items():

                def centered_corr(a, b):
                    return float(cosine_similarity(a - a.mean(), b - b.mean(), dim=0))

                result["calibration"][name] = dict(
                    predicted=quantile(prediction[chosen]),
                    observed_discounted=quantile(observed[chosen]),
                    empirical_with_tail=quantile(estimated[chosen]),
                    tail=quantile(tail[chosen]),
                    bias=float((prediction[chosen] - estimated[chosen]).mean()),
                    mae=float((prediction[chosen] - estimated[chosen]).abs().mean()),
                    correlation=centered_corr(prediction[chosen], estimated[chosen]),
                    finished_without_failure=int(alive[chosen].sum()),
                    states=int(chosen.sum()),
                )
            for label, grad in (("physical", grad_r), ("shac", grad_full)):
                delta = args.shift * torch.nn.functional.normalize(grad, dim=-1)
                plus = probe.prefix(delta, record_contacts=True)
                plus_observed, plus_long, _, _ = probe.continuation(plus)
                minus = probe.prefix(-delta, record_contacts=True)
                minus_observed, minus_long, _, _ = probe.continuation(minus)
                first_order = (grad_full * delta).sum(-1)
                actual = (plus["full"] - minus["full"]) / 2
                long_delta = (plus_long - minus_long) / 2
                boot_delta = actual - (plus["physical"] - minus["physical"]) / 2
                plus_gain = plus_long - estimated
                contact_width = len(probe.wheels) + 1
                prefix_fail = (plus["failed"] | minus["failed"]).any(0)
                change = (plus["signatures"] != signatures) | (minus["signatures"] != signatures)
                changed_contacts = change[..., :contact_width].any(0).any(-1)
                changed_solver = change[..., contact_width:].any(0).any(-1)
                sub = {}
                for name, chosen in masks.items():
                    stable = chosen & ~changed_contacts & ~changed_solver & ~prefix_fail
                    sub[name] = dict(
                        analytic_vs_actual_short=stats(first_order[chosen], actual[chosen]),
                        analytic_vs_short_same_path=stats(first_order[stable], actual[stable]),
                        short_vs_long=stats(actual[chosen], long_delta[chosen]),
                        bootstrap_vs_long=stats(boot_delta[chosen], long_delta[chosen]),
                        short_vs_observed_220=stats(
                            actual[chosen], ((plus_observed - minus_observed) / 2)[chosen]
                        ),
                        bootstrap_vs_observed_220=stats(
                            boot_delta[chosen], ((plus_observed - minus_observed) / 2)[chosen]
                        ),
                        plus_long_gain=quantile(plus_gain[chosen]),
                        plus_short_gain=quantile((plus["full"] - prefix)[chosen]),
                        survived_prefix_changes=int(prefix_fail[chosen].sum()),
                        contact_signature_changes=int(changed_contacts[chosen].sum()),
                        solver_iteration_changes=int(changed_solver[chosen].sum()),
                    )
                result["paired"][label] = sub
        (args.output / f"critic_gradient_{minutes:03d}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(f"{minutes}: calibration {result['calibration']['all']}", flush=True)
        for label, tests in result["paired"].items():
            print(f"{minutes}: {label} {tests['all']}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--states-from", type=Path)
    parser.add_argument("--motion-reward-window", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--minutes", type=int, nargs="+", default=(270, 300))
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--shift", type=float, default=0.006)
    parser.add_argument("--noise", type=float, default=0.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for minutes in args.minutes[:1] if args.checkpoint else args.minutes:
        evaluate(args, minutes)


if __name__ == "__main__":
    main()
