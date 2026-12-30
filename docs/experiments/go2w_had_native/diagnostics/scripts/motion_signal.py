"""Inspect causal motion-history reduction at fixed expert phases and states."""

import argparse
import json
from pathlib import Path

import torch
from critic_gradient import DEVICE, cohort_views, quantile, select
from tools.go2w_had.env import Environment
from tools.go2w_had.policy import Actor
from torch.nn.functional import cosine_similarity

SPANS = (8, 16, None)


def evaluate(args):
    ckpt = torch.load(
        args.run / "training" / f"checkpoint_{60 * args.minutes:05d}s.pt",
        map_location="cpu",
        weights_only=True,
    )
    cfg = dict(ckpt["config"], num_envs=70)
    env = Environment(cfg, args.bank, DEVICE, compile_search=False)
    try:
        actor = Actor().to(DEVICE).eval()
        actor.load_state_dict(ckpt["actor"])
        start, _ = select(ckpt, env.reference.commands.cpu(), 10, 301)
        env.current = start
        bank = env.reference
        shift = torch.zeros((env.num_envs, 16), device=DEVICE, requires_grad=True)
        totals = dict.fromkeys(SPANS, 0.0)
        for step in range(16):
            episode = env.current
            ids = env.active_reference(episode)
            transition = env.transition(actor(episode.actor_history, shift), reset=False)
            if (transition.failed | transition.truncated).any():
                raise ValueError(
                    "The sampled cohort must keep a fixed episode throughout the short adjoint"
                )
            history = env.current.motion_history
            count = torch.minimum(env.current.motion_count, bank.lengths[ids])
            selected = bank.search(history.detach(), ids, count)
            target = bank.target_windows(ids, selected)
            valid = bank.lag < count[:, None]
            weight = (
                cfg["gamma"] ** step
                * (1 + (transition.cost * bank.weights).sum(-1)).detach().reciprocal().square()
            )
            for span in SPANS:
                take = slice(-span, None) if span else slice(None)
                cost = bank._cost(
                    history[:, take],
                    target[:, take],
                    bank.stats[ids, None],
                    valid[:, take],
                    (ids != bank.stand_id)[:, None],
                )
                totals[span] = totals[span] - (cost @ bank.weights[:3] * weight).sum()
        grads = {}
        for span in SPANS:
            (grads[span],) = torch.autograd.grad(totals[span], shift, retain_graph=span is not None)
        baseline = grads[None]
        groups = {}
        for name, mask in cohort_views(10).items():
            norm = baseline[mask].norm(dim=-1)
            groups[name] = dict(
                full_norm=quantile(norm),
                window_frames=quantile(bank.lengths[env.active_reference(start)][mask]),
                variants={
                    str(span): dict(
                        norm=quantile(grads[span][mask].norm(dim=-1)),
                        norm_ratio=quantile(grads[span][mask].norm(dim=-1) / norm.clamp_min(1e-8)),
                        cosine=quantile(
                            cosine_similarity(grads[span][mask], baseline[mask], dim=-1)
                        ),
                    )
                    for span in (8, 16)
                },
            )
        print({name: groups[name] for name in ("lateral", "yaw")}, flush=True)
        out = args.output / f"motion_signal_{args.minutes:03d}.json"
        out.write_text(
            json.dumps(
                dict(
                    minutes=args.minutes,
                    scope="Candidate phase and reciprocal reward coefficient held fixed at each timestep. "
                    "Only the history slice used for the motion derivative is changed.",
                    group=groups,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--minutes", type=int, default=300)
    evaluate(p.parse_args())
