"""Compare same-snapshot physical and TGI responses on CPU. No training or replay writes."""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import torch

from unisupermimic.tasks.velocity.go2w.curriculum import DOMAINS
from unisupermimic.tasks.velocity.go2w.tgi_diagnostics import (
    NativeProbe,
    checkpoint_environment,
    imagined_rollout,
    inference_learner,
    measured_rollout_tensors,
    physical_response_vector,
)
from unisupermimic.tasks.velocity.go2w.tgi_logging import (
    paired_action_response,
    paired_perturbations,
    paired_trajectory_response,
)

HORIZONS = (1, 8, 16, 32)
AXES = ("vx", "vy", "yaw")


@dataclass(frozen=True)
class Scenario:
    skill: str
    goal: tuple
    direction: str
    domain: int = 0
    level: int = 0
    anchor: str = "settled"


def directions():
    entries = {
        "all_wheels": {12: 1, 13: 1, 14: 1, 15: 1},
        "wheel_differential": {12: -1, 13: 1, 14: -1, 15: 1},
        "hip_lateral": {0: 1, 3: 1, 6: 1, 9: 1},
        "front_left_thigh": {1: 1},
        "front_left_calf": {2: -1},
        "diagonal_lift": {1: 0.4, 2: -1, 10: 0.4, 11: -1},
        "front_lift": {1: 0.4, 2: -1, 4: 0.4, 5: -1},
    }
    result = {}
    for name, axes in entries.items():
        vector = torch.zeros(1, 16)
        for i, weight in axes.items():
            vector[0, i] = weight
        result[name] = vector
    return result


def scenarios():
    flat = [
        Scenario("stand", (0, 0, 0), "all_wheels"),
        Scenario("forward", (.30, 0, 0), "all_wheels"),
        Scenario("backward", (-.25, 0, 0), "all_wheels"),
        Scenario("left", (0, .20, 0), "hip_lateral"),
        Scenario("right", (0, -.20, 0), "hip_lateral"),
        Scenario("yaw_left", (0, 0, .50), "wheel_differential"),
        Scenario("yaw_right", (0, 0, -.50), "wheel_differential"),
        Scenario("wheel_differential", (0, 0, 0), "wheel_differential"),
        Scenario("thigh_lift", (0, 0, 0), "front_left_thigh"),
        Scenario("calf_lift", (0, 0, 0), "front_left_calf"),
        Scenario("diagonal_transfer", (0, 0, 0), "diagonal_lift"),
    ]
    stairs = [
        Scenario(f"step_{level + 1}_approach", (.3, 0, 0), "front_lift", 4, level, "approach")
        for level in range(3)
    ] + [
        Scenario(f"stair_{level + 1}_front_contact", (.3, 0, 0), "front_lift", 6, level, "riser")
        for level in range(3)
    ]
    return flat + stairs


@torch.no_grad()
def anchor(probe, scenario):
    snapshot = probe.start(scenario.domain, scenario.level, scenario.goal)
    for step in range(250 if scenario.domain else 45):
        action = (
            torch.zeros_like(snapshot.action) if scenario.goal == (0, 0, 0)
            else probe.learner.pi(snapshot.history, snapshot.goal)
        )
        snapshot, _, ended, tags = probe.advance(snapshot, action)
        if ended:
            return None
        if scenario.anchor == "riser" and probe.front_riser_contact(scenario.domain, scenario.level):
            return snapshot
        x_gap = snapshot.target[0, 3] - snapshot.state[0][0, 0]
        if scenario.anchor == "approach" and 0.27 <= x_gap <= 0.52 and int(tags["wheel_contact"].sum()) >= 2:
            return snapshot
        if scenario.anchor == "settled" and step == 44:
            return snapshot
    return None


def pad_window(trace, length):
    return torch.cat((trace, trace[:, -1:].expand(-1, length - trace.shape[1], -1)), 1)


def signs_and_cosine(predicted, measured, valid, floor):
    error = predicted - measured
    low = measured.norm() <= floor
    ratio = float(predicted.norm() / measured.norm()) if not low and valid else None
    cosine = (
        float(torch.nn.functional.cosine_similarity(predicted, measured, dim=0))
        if not low and valid else None
    )
    return {
        "valid": bool(valid), "low_signal": bool(low) if valid else None,
        "cosine": cosine, "norm_ratio": ratio,
        **{
            f"{axis}_{key}": value
            for j, axis in enumerate(AXES)
            for key, value in (
                ("measured", float(measured[j]) if valid else None),
                ("predicted", float(predicted[j]) if valid else None),
                ("error", float(error[j]) if valid else None),
                ("sign_match", (
                    bool(predicted[j].sign() == measured[j].sign())
                    if valid and measured[j].abs() > floor else None
                )),
            )
        },
    }


def contact_group(start, plus, minus, horizon):
    if min(len(plus), len(minus)) < horizon:
        return "terminated"
    before = start.wheel_contact
    for rows in (plus[:horizon], minus[:horizon]):
        history = [before, *(row[2]["wheel_contact"] for row in rows)]
        tags = [row[2] for row in rows]
        if any(not bool(tag["contact_valid"]) for tag in tags):
            return "invalid_sensor"
        if any(bool((a != b).any()) for a, b in zip(history[:-1], history[1:], strict=True)):
            return "contact_switch"
        if any(bool(tag["nonwheel_collision"].any()) for tag in tags):
            return "nonwheel_contact"
    return "stable_support" if int(before.sum()) >= 2 else "low_support"


def real_return(rows, horizon, gamma):
    return sum(gamma**i * float(row[1]) for i, row in enumerate(rows[:horizon]))


def gradients(learner, start, horizon, nominal, direction, include_terms):
    delta = torch.zeros((), requires_grad=True)
    result = imagined_rollout(learner, start, horizon, nominal + delta * direction)
    output = {}
    for key in ("reward", "bootstrap"):
        value = result[key]
        grad = torch.autograd.grad(value, delta, retain_graph=True)[0] if value.requires_grad else 0.0
        output[f"autograd_{key}"] = float(grad)
    output["autograd_total"] = output["autograd_reward"] + output["autograd_bootstrap"]
    if include_terms:
        for key, value in result["terms"].items():
            grad = torch.autograd.grad(value, delta, retain_graph=True)[0] if value.requires_grad else 0.0
            output[f"autograd_term_{key}"] = float(grad)
    return output, result["survival_weights"]


def predict_return(learner, start, h, plus, minus, span, survival_weights):
    with torch.no_grad():
        p = imagined_rollout(learner, start, h, plus)
        m = imagined_rollout(learner, start, h, minus)
        fp = imagined_rollout(learner, start, h, plus, survival_weights=survival_weights)
        fm = imagined_rollout(learner, start, h, minus, survival_weights=survival_weights)
    cols = {}
    for key in ("reward", "bootstrap"):
        cols[f"wm_fd_{key}"] = float((p[key] - m[key]) / span)
        cols[f"wm_frozen_survival_fd_{key}"] = float((fp[key] - fm[key]) / span)
    return cols


def report_pair(probe, spec, start, mode, eps, horizons, direction, floor, debug_terms):
    maximum = max(horizons)
    learner = probe.learner
    with torch.no_grad():
        nominal = learner.pi(start.history, start.goal)
        plus, minus, span, unclipped = paired_perturbations(nominal, direction, eps)
    base = {
        "skill": spec.skill, "terrain": DOMAINS[spec.domain], "level": spec.level,
        "direction": spec.direction, "mode": mode, "epsilon": eps,
        "actual_span": float(span), "clipped": not bool(unclipped),
        "anchor": spec.anchor, "anchor_step": start.step,
    }
    if not bool(unclipped):
        return [base | {"horizon": h, "valid": False, "exclusion": "action_clipping"} for h in horizons]
    fixed = None
    if mode == "fixed":
        sequence = probe.real_rollout(start, maximum, initial_action=nominal)
        fixed = pad_window(measured_rollout_tensors(sequence)[1], maximum)
    a = probe.real_rollout(start, maximum, initial_action=plus, fixed_actions=fixed)
    b = probe.real_rollout(start, maximum, initial_action=minus, fixed_actions=fixed)
    actual_a, actions_a = measured_rollout_tensors(a)
    actual_b, actions_b = measured_rollout_tensors(b)
    real_a, real_b = pad_window(actual_a, maximum), pad_window(actual_b, maximum)
    action_a, action_b = pad_window(actions_a, maximum), pad_window(actions_b, maximum)
    valid = (torch.arange(maximum) < min(len(a), len(b)))[None]
    initial = action_a.new_zeros((1, maximum, learner.state_layout.state_dim))
    from unisupermimic.rl.algos.supermimic.geometry import flatten_state

    initial[:, 0] = flatten_state(start.state)
    contexts = start.context[:, None].expand(-1, maximum, -1)
    with torch.no_grad():
        true_a = learner._unflatten_state(real_a)
        true_b = learner._unflatten_state(real_b)
        if mode == "fixed":
            compared = paired_action_response(
                learner, initial, action_a, action_b, contexts, real_a, real_b, valid,
                span=span, signal_floor=floor,
            )
            p = learner._wm_rollout(initial, action_a, contexts)
            m = learner._wm_rollout(initial, action_b, contexts)
        else:
            p = tuple(x[None] for x in imagined_rollout(learner, start, maximum, plus)["trajectory"])
            m = tuple(x[None] for x in imagined_rollout(learner, start, maximum, minus)["trajectory"])
            compared = paired_trajectory_response(p, m, true_a, true_b, valid, span=span, signal_floor=floor)
        wheel_pred = (physical_response_vector(p) - physical_response_vector(m)) / span
        wheel_true = (physical_response_vector(true_a) - physical_response_vector(true_b)) / span
    result = []
    for h in horizons:
        prefix = f"h{h}_"
        good = bool(valid[0, h - 1]) and contact_group(start, a, b, h) != "invalid_sensor"
        row = base | {"horizon": h, "contact_group": contact_group(start, a, b, h)}
        row.update(signs_and_cosine(
            compared[prefix + "predicted"][0], compared[prefix + "measured"][0], good, floor
        ))
        for key in ("base_linvel", "base_angvel", "joint_position", "joint_velocity"):
            row[f"{key}_rmse"] = float(compared[prefix + key + "_rmse"]) if good else None
        for key, sl in (("wheel_xyz", slice(0, 12)), ("vertical", slice(12, 13)), ("roll", slice(13, 14))):
            if good:
                tangent_error = wheel_pred[0, h - 1, sl] - wheel_true[0, h - 1, sl]
                if key == "roll":
                    raw_angle = tangent_error * span
                    tangent_error = torch.atan2(raw_angle.sin(), raw_angle.cos()) / span
                row[f"{key}_response_rmse"] = float(tangent_error.square().mean().sqrt())
            else:
                row[f"{key}_response_rmse"] = None
        if mode == "actor":
            row["real_fd_reward"] = (
                real_return(a, h, learner.cfg.gamma) - real_return(b, h, learner.cfg.gamma)
            ) / float(span)
            local, weights = gradients(learner, start, h, nominal, direction, debug_terms)
            row.update(local)
            row.update(predict_return(learner, start, h, plus, minus, span, weights))
            row["bootstrap_vs_reward_gradient"] = (
                abs(local["autograd_bootstrap"] / local["autograd_reward"])
                if abs(local["autograd_reward"]) > 1e-6 else None
            )
            row["real_vs_wm_reward_sign_match"] = (
                row["wm_fd_reward"] * row["real_fd_reward"] > 0
                if min(abs(row["real_fd_reward"]), abs(row["wm_fd_reward"])) > 1e-6 else None
            )
        result.append(row)
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregates(rows):
    bins = defaultdict(list)
    for row in rows:
        key = tuple(row.get(x) for x in ("mode", "horizon", "skill", "terrain", "level", "direction", "contact_group"))
        bins[key].append(row)
    result = []
    for key, values in bins.items():
        record = dict(zip(("mode", "horizon", "skill", "terrain", "level", "direction", "contact_group"), key, strict=True))
        record.update(
            cases=len(values), valid=sum(bool(r["valid"]) for r in values),
            low_signal=sum(bool(r.get("low_signal")) for r in values),
            clipped=sum(bool(r.get("clipped")) for r in values),
        )
        for metric in (
            "cosine", "norm_ratio", "base_linvel_rmse", "base_angvel_rmse", "joint_position_rmse",
            "joint_velocity_rmse", "wheel_xyz_response_rmse", "vertical_response_rmse", "roll_response_rmse",
            "bootstrap_vs_reward_gradient", "real_vs_wm_reward_sign_match",
            *(f"{axis}_sign_match" for axis in AXES),
        ):
            valid = [r[metric] for r in values if r.get(metric) is not None]
            record[metric] = median(valid) if valid and metric == "norm_ratio" else mean(valid) if valid else None
        for axis in AXES:
            errors = [r[f"{axis}_error"] for r in values if r.get(f"{axis}_error") is not None]
            record[f"{axis}_response_rmse"] = math.sqrt(mean(e**2 for e in errors)) if errors else None
        result.append(record)
    return result


def plots(rows, output, horizons):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["valid"]]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for j, (ax, axis) in enumerate(zip(axs, AXES, strict=True)):
        for h in horizons:
            subset = [r for r in rows if r["horizon"] == h]
            ax.scatter([r[f"{axis}_measured"] for r in subset], [r[f"{axis}_predicted"] for r in subset],
                       label=f"H{h}", s=12, alpha=.55)
        low, high = ax.get_xlim()
        ax.plot([low, high], [low, high], "--", color="#808080", lw=1)
        ax.set(xlabel=f"Physical {axis} derivative", ylabel=f"WM {axis} derivative")
        if j == 0:
            ax.legend()
    fig.savefig(output / "response_direction.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for h in horizons:
        ratios = [r["norm_ratio"] for r in rows if r["horizon"] == h and r["norm_ratio"] is not None]
        ax.scatter([h] * len(ratios), ratios, alpha=.45, s=14)
    ax.axhline(1, color="#808080", linestyle="--")
    ax.set(xlabel="Control steps", ylabel="WM / measured response magnitude", xticks=horizons)
    fig.savefig(output / "response_magnitude.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for group in sorted({r["contact_group"] for r in rows}):
        ys = []
        for h in horizons:
            values = [r["cosine"] for r in rows if r["horizon"] == h and r["contact_group"] == group
                      and r["cosine"] is not None]
            ys.append(mean(values) if values else math.nan)
        ax.plot(horizons, ys, "o-", label=group)
    ax.set(xlabel="Control steps", ylabel="Response direction cosine", xticks=horizons, ylim=(-1.05, 1.05))
    if ax.lines:
        ax.legend()
    fig.savefig(output / "horizon_comparison.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("fixed", "actor", "both"), default="both")
    parser.add_argument("--eps", nargs="+", type=float, default=[.01, .03, .05])
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
    parser.add_argument("--skill", action="append", help="Optional exact scenario name")
    parser.add_argument("--signal-floor", type=float, default=.01)
    parser.add_argument("--reward-gradients", action="store_true")
    args = parser.parse_args()
    if args.signal_floor <= 0 or not math.isfinite(args.signal_floor) or any(
        not 0 < x <= .25 for x in args.eps
    ):
        parser.error("Positive signal floor and perturbations in (0, .25] required")
    torch.set_num_threads(1)
    config = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if "wm" not in config:
        parser.error("Use full last.pt for WM diagnosis. best.pt and latest_actor.pt contain only Actor")
    if args.mode != "fixed" and not {"critic", "value_normalization"} <= config.keys():
        parser.error("Closed-loop gradient mode requires the trained Critic and its value normalization")
    env = checkpoint_environment(args.checkpoint, config)
    try:
        learner = inference_learner(env, config)
        probe = NativeProbe(env, learner)
        scenarios_to_run = [s for s in scenarios() if not args.skill or s.skill in args.skill]
        if not scenarios_to_run:
            parser.error("No matching diagnostic scenarios")
        rows, missing = [], []
        vectors = directions()
        for spec in scenarios_to_run:
            start = anchor(probe, spec)
            if start is None:
                missing.append({"skill": spec.skill, "terrain": DOMAINS[spec.domain], "anchor": spec.anchor})
                continue
            modes = ("fixed", "actor") if args.mode == "both" else (args.mode,)
            for mode in modes:
                for eps in args.eps:
                    rows.extend(report_pair(
                        probe, spec, start, mode, eps, sorted(set(args.horizons)),
                        vectors[spec.direction], args.signal_floor, args.reward_gradients,
                    ))
        args.output.mkdir(parents=True, exist_ok=False)
        grouped = aggregates(rows)
        write_csv(args.output / "action_response_cases.csv", rows)
        write_csv(args.output / "action_response_by_skill.csv", grouped)
        plots(rows, args.output, args.horizons)
        summary = {
            "checkpoint": args.checkpoint.name, "iteration": config["iteration"],
            "schema": config["task_contract"]["schema"],
            "snapshot": "MuJoCo mjSTATE_INTEGRATION; deterministic controller and full wheel qpos",
            "perturbation": "first control interval only; clipped pairs excluded",
            "signal_floor": args.signal_floor, "missing_anchors": missing, "groups": grouped,
            "survival_gradient": "detached during Actor autograd; paired frozen-survival FD also recorded",
        }
        (args.output / "action_response_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
