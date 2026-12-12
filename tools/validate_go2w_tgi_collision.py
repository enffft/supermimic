"""Measure TGI collision probability on two disjoint, CPU-only physical holdouts."""

import argparse
import json
import math
from pathlib import Path

import torch

from unisupermimic.tasks.velocity.go2w.tgi_diagnostics import (
    NativeProbe,
    checkpoint_environment,
    inference_learner,
    measured_rollout_tensors,
)

HORIZONS = (1, 8, 16, 32)


def collision_scores(probability, target):
    """Threshold metrics at 0.5, tie-aware average precision and calibration bins."""
    if probability.shape != target.shape or not bool(torch.isfinite(probability).all()):
        raise ValueError("Expected finite aligned collision probabilities and targets")
    if not bool(((probability >= 0) & (probability <= 1)).all()):
        raise ValueError("Collision scores must be probabilities")
    target = target.bool()
    positives = int(target.sum())
    negatives = len(target) - positives
    predicted = probability >= .5
    tp = int((predicted & target).sum())
    fp = int((predicted & ~target).sum())
    fn = positives - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / positives if positives else None
    pr_auc = None
    if positives and negatives:
        ordered, index = probability.sort(descending=True, stable=True)
        ranks = torch.arange(1, len(index) + 1, dtype=torch.float64)
        tp_curve = target[index].double().cumsum(0)
        group_end = torch.cat((ordered[:-1] != ordered[1:], torch.ones(1, dtype=torch.bool)))
        ranks, hits = ranks[group_end], tp_curve[group_end]
        increments = torch.diff(hits, prepend=hits.new_zeros(1)) / positives
        pr_auc = float((increments * hits / ranks).sum())

    def distribution(values):
        if not len(values):
            return None
        return {
            "mean": float(values.mean()),
            "quantiles_05_50_95": torch.quantile(values, values.new_tensor([.05, .5, .95])).tolist(),
        }

    bins = (10 * probability).long().clamp(0, 9)
    reliability = []
    for index in range(10):
        mask = bins == index
        if mask.any():
            reliability.append({
                "lower": index / 10, "upper": (index + 1) / 10, "count": int(mask.sum()),
                "mean_probability": float(probability[mask].mean()),
                "label_rate": float(target[mask].float().mean()),
            })
    return {
        "count": len(target), "positives": positives, "negatives": negatives,
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if positives else None,
        "pr_auc": pr_auc, "false_positive_rate": fp / negatives if negatives else None,
        "brier_score": float((probability - target.float()).square().mean()) if len(target) else None,
        "positive_probabilities": distribution(probability[target]),
        "negative_probabilities": distribution(probability[~target]),
        "reliability": reliability,
    }


@torch.no_grad()
def score_windows(learner, cases, horizon):
    predictions, targets, records = [], [], []
    for episode, offset, rows, contact_context in cases:
        trajectory, actions = measured_rollout_tensors(rows)
        final = rows[-1][2]
        if not bool(final["contact_valid"]):
            continue
        start = episode[offset]
        packed = start[0]
        # Use only the true preceding state of the first transition, including history
        # retained by the simulator but outside the WM's compact observation.
        initial = packed.context.new_zeros((1, horizon, learner.state_layout.state_dim))
        from unisupermimic.rl.algos.supermimic.geometry import flatten_state

        initial[:, 0] = flatten_state(packed.state)
        context = packed.context[:, None].expand(-1, horizon, -1)
        _, auxiliary = learner._rollout_predictions(initial, actions, context, auxiliary=True)
        probability = auxiliary["nonwheel_collision"][0, -1, 1].sigmoid()
        target = final["nonwheel_collision"][0, 1]
        predictions.append(probability)
        targets.append(target)
        records.append({
            "seed": start[1], "domain": int(packed.domain[0]), "start_step": packed.step,
            "contact_context": contact_context, "probability": float(probability), "label": bool(target),
            "executed_actions": actions[0].tolist(), "start": initial[0, 0].tolist(),
            "next_states": trajectory[0].tolist(),
            "contact_valid": [bool(row[2]["contact_valid"]) for row in rows],
            "contacts": [row[2]["wheel_contact"][0].tolist() for row in rows],
        })
    p = torch.stack(predictions) if predictions else torch.empty(0)
    y = torch.stack(targets) if targets else torch.empty(0, dtype=torch.bool)
    return p, y, records


@torch.no_grad()
def collect(probe, n, length, seed, events):
    """Separate seeds and episode starts. Never insert held-out data into training Replay."""
    rng = torch.Generator().manual_seed(seed)
    domains = torch.multinomial(torch.tensor(probe.term.cfg.curriculum.domain_weights), n,
                                replacement=True, generator=rng).tolist()
    episodes = []
    for i, domain in enumerate(domains):
        if events:
            # Deliberately sample harder obstacles while retaining valid ordinary randomized cases.
            domain = (i % 4) + 4 if i % 4 else domain
        level = int(torch.randint(2 if events else 0, 6 if events else 3, (), generator=rng))
        start = probe.start(domain, level, None, seed=seed + i)
        rows = probe.real_rollout(start, length)
        preceding = [start, *(r[0] for r in rows[:-1])]
        episodes.append(([(snapshot, seed + i) for snapshot in preceding], rows))
    return episodes


def windows(episodes, horizon, events):
    for preceding, rows in episodes:
        if len(rows) < horizon:
            continue
        if events:
            tail = rows[-1][2]
            starts = [len(rows) - horizon] if bool(tail["nonwheel_collision"][0, 1]) else [0]
        else:
            starts = range(0, len(rows) - horizon + 1, horizon)
        for offset in starts:
            part = rows[offset:offset + horizon]
            contact = [preceding[offset][0].wheel_contact, *(row[2]["wheel_contact"] for row in part)]
            group = "contact_switch" if any(
                bool((old != new).any()) for old, new in zip(contact[:-1], contact[1:], strict=True)
            ) else "stable_support" if int(contact[0].sum()) >= 2 else "low_support"
            yield preceding, offset, part, group


def prior_corrected(p, target_prior, sample_prior, pos_weight):
    if not 0 < target_prior < 1 or not 0 < sample_prior < 1:
        raise ValueError("Prior correction needs two probabilities strictly in (0, 1)")
    offset = (
        math.log(target_prior / (1 - target_prior))
        - math.log(sample_prior / (1 - sample_prior)) - math.log(pos_weight)
    )
    return (torch.logit(p.clamp(1e-7, 1 - 1e-7)) + offset).sigmoid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64, help="Per independent holdout")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=83000)
    parser.add_argument("--min-events", type=int, default=10)
    parser.add_argument("--training-positive-rate", type=float)
    parser.add_argument("--save-windows", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0 or args.steps < max(HORIZONS) or args.min_events <= 0:
        parser.error("Provide positive episode and event counts, with at least 32 steps")
    if args.training_positive_rate is not None and not 0 < args.training_positive_rate < 1:
        parser.error("Training positive rate must be in (0, 1)")
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if "wm" not in saved:
        parser.error("The collision validation requires a full WM checkpoint")
    env = checkpoint_environment(args.checkpoint, saved)
    try:
        learner = inference_learner(env, saved)
        if "nonwheel_collision" not in learner.mdp.auxiliary_dims:
            parser.error("The checkpoint has no collision head")
        probe = NativeProbe(env, learner)
        seeds = {"nominal": args.seed, "events": args.seed + args.episodes + 1000}
        report = {
            "checkpoint": args.checkpoint.name, "iteration": saved["iteration"], "independent_seeds": seeds,
            "nominal": {}, "events": {}, "minimum_event_positives_per_horizon": args.min_events,
            "nominal_distribution": "Actor collection without exploration, configured domain quotas, levels 0–2",
            "events_distribution": "Independent Actor collection, higher-level obstacle coverage and terminal-event selection",
        }
        data = {}
        for name, seed in seeds.items():
            episodes = collect(probe, args.episodes, args.steps, seed, name == "events")
            data[name] = {}
            for h in HORIZONS:
                p, target, records = score_windows(learner, windows(episodes, h, name == "events"), h)
                result = collision_scores(p, target)
                result["support"] = {}
                for group in sorted({row["contact_context"] for row in records}):
                    selector = torch.tensor([row["contact_context"] == group for row in records])
                    result["support"][group] = collision_scores(p[selector], target[selector])
                if name == "nominal" and args.training_positive_rate and 0 < int(target.sum()) < len(target):
                    prior = int(target.sum()) / len(target)
                    calibrated = prior_corrected(p, prior, args.training_positive_rate, learner.mdp.grounding.severe_pos_weight)
                    result["prior_correction_sensitivity"] = collision_scores(calibrated, target)
                if name == "events":
                    result["sufficient_positives"] = result["positives"] >= args.min_events
                report[name][f"H{h}"] = result
                data[name][f"H{h}"] = records if args.save_windows else [
                    {k: v for k, v in row.items() if k not in ("executed_actions", "start", "next_states")}
                    for row in records
                ]
        args.output.mkdir(parents=True, exist_ok=False)
        for name, values in (("collision_validation", report), ("collision_cases", data)):
            (args.output / f"{name}.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
        if not all(x["sufficient_positives"] for x in report["events"].values()):
            raise SystemExit("Insufficient held-out severe events for at least one horizon; report saved")
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
