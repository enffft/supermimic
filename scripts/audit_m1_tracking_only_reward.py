"""Paired real rewards and termination-incentive audit on frozen M1 policies."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import QD, TCP, Q
from supermimic.sugarv2.command_latent import TeacherControl
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_ppo_reward import RewardContext
from supermimic.sugarv2.dynamic_reference import JOINTS, REF_TCP, VELOCITIES
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_rollout import observation
from supermimic.sugarv2.tracking_imagination import execute_teacher
from supermimic.sugarv2.tracking_model_train import evaluation_actor
from supermimic.sugarv2.tracking_reward import REWARD_CONFIGS, ReferenceTrackingReward


def summary(values):
    v = np.asarray(values)
    return {
        "mean": float(v.mean()),
        "min": float(v.min()),
        "max": float(v.max()),
        "p1_p50_p99": np.quantile(v, [0.01, 0.5, 0.99]).tolist(),
    }


def perturbations(lane):
    bank = lane.bank
    clip, frame, gate = lane.reference, lane.frame, lane.gate
    ref = bank.at(clip, frame)
    ideal = lane.state().clone()
    ideal[:, :13] = ref[:, :13]
    ideal[:, Q] = ref[:, JOINTS]
    ideal[:, QD] = ref[:, VELOCITIES]
    ideal[:, TCP] = ref[:, REF_TCP][:, :3]
    off = torch.zeros(lane.count, dtype=torch.bool)
    context = RewardContext(gate, off, off, off, off, off)
    probes = {}
    for name, index, amounts in [
        ("height", 2, [-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30]),
        ("xy", 0, [-1.0, -0.2, 0.0, 0.2, 1.0]),
        ("leg", Q.start + int(bank.legs[0]), [-2.0, -0.5, 0.0, 0.5, 2.0]),
        ("arm", Q.start + int(bank.arms[1]), [-2.0, -0.5, 0.0, 0.5, 2.0]),
    ]:
        probes[name] = []
        for amount in amounts:
            state = ideal.clone()
            state[:, index] += amount
            state.requires_grad_()
            values = {}
            for version, cfg in REWARD_CONFIGS.items():
                reward = ReferenceTrackingReward(lane, cfg)
                total, terms, _, _ = reward.evaluate(
                    state,
                    clip,
                    frame,
                    gate,
                    lane.last,
                    lane.last,
                    (off,) * 5,
                    off,
                    off,
                    context,
                    stationary=off,
                )
                gradient = torch.autograd.grad(total.sum(), state)[0][0, index]
                values[version] = {
                    "reward": float(total.detach()[0]),
                    "gradient": float(gradient),
                    "terms": {k: float(v.detach()[0]) for k, v in terms.items()},
                }
            probes[name].append({"offset": amount, **values})
    return probes


@torch.no_grad()
def rollout_rewards(args, original, case, actor, output):
    lane = original.open([Path(case["path"])], output / "scene.xml", args.cpus, with_tables=False)
    bank = lane.bank
    bank.reference_gripper = True
    controller = TeacherControl(actor, None, bank.execution_spec, lane.count)
    rewards = {k: ReferenceTrackingReward(lane, v) for k, v in REWARD_CONFIGS.items()}
    rows, difference = [], 0.0
    try:
        for step in range(11100):
            state, previous = lane.state(), lane.last.clone()
            clip, frame, gate = lane.reference.clone(), lane.frame.clone(), lane.gate.clone()
            _, phase = observation(lane, state)
            raw = actor(*controller.condition(bank, state, previous, clip, frame, gate))
            motor = execute_teacher(actor, bank, raw, clip, frame, gate)
            following, reward_frame, done, switch, events, _ = lane.step(motor)
            stationary = reward_frame <= frame
            for wait in (lane.grasp_wait_step, lane.basket_wait_step):
                if wait is not None:
                    stationary |= wait.frozen
            row = {
                "step": step,
                "phase": int(phase[0]),
                "frame": int(frame[0]),
                "done": bool(done[0]),
                "switch": bool(switch[0]),
                "events": [bool(e[0]) for e in events],
            }
            for version, reward in rewards.items():
                context = RewardContext(
                    lane.gate,
                    lane.assist_step[:, 1],
                    lane.assist_step[:, 3],
                    lane.robot_basket_contact,
                    reward.cleared.clone(),
                    reward.touched_basket.clone(),
                )
                shared, terms, _, _ = reward.evaluate(
                    following,
                    clip,
                    reward_frame,
                    gate,
                    motor,
                    previous,
                    events,
                    done,
                    switch,
                    context,
                    stationary=stationary,
                )
                total, actual = reward(
                    following,
                    clip,
                    reward_frame,
                    gate,
                    motor,
                    previous,
                    events,
                    done,
                    switch,
                    stationary=stationary,
                )
                difference = max(
                    difference,
                    float((total - shared).abs().max()),
                    *(float((actual[k] - v).abs().max()) for k, v in terms.items()),
                )
                row[version] = {
                    "total": float(total[0]),
                    **{k: float(v[0]) for k, v in actual.items()},
                }
            rows.append(row)
            if done.any():
                break
        result = {
            "steps": len(rows),
            "shared_real_max_abs_error": difference,
            "phases": {},
            "overall": {},
        }
        for k in rewards:
            values = [r[k]["total"] for r in rows]
            result["overall"][k] = {
                name: summary([r[k][name] for r in rows]) for name in rows[0][k]
            }
            returns = np.empty(len(rows))
            carry = 0.0
            for i in reversed(range(len(rows))):
                if rows[i]["done"] or rows[i]["switch"]:
                    carry = 0.0
                carry = values[i] + 0.99 * carry
                returns[i] = carry
            # Hypothetical same-step fall with unchanged tracking terms. All
            # actual falls excluded, since they already incur the fall penalty.
            alive = np.array([not r["done"] and not r["switch"] for r in rows])
            advantage = np.asarray(values) - 7 - returns
            result["overall"][k]["termination_incentive"] = {
                "complete_rollout": rows[-1]["done"],
                "fraction_hypothetical_fall_better": float((advantage[alive] > 0).mean()),
                "max_advantage": float(advantage[alive].max()),
                "return_min": float(returns.min()),
            }
        for phase in sorted({r["phase"] for r in rows}):
            subset = [r for r in rows if r["phase"] == phase]
            result["phases"][str(phase)] = {
                "steps": len(subset),
                **{
                    k: {name: summary([r[k][name] for r in subset]) for name in rows[0][k]}
                    for k in rewards
                },
            }
        return result
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("controller", "clean", "best", "final", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, default=[0, 2])
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    args.device = "cpu"
    torch.set_num_threads(1)
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "test", None, 731)
    result = {}
    for label, episode in (("best", 16), ("final", 319)):
        case = next(r for r in catalog if r["episode_id"] == episode)
        directory = args.output / label
        directory.mkdir()
        actor = evaluation_actor(
            SimpleNamespace(
                controller=args.controller,
                checkpoint=getattr(args, label),
                device="cpu",
                cpus=args.cpus,
            ),
            original,
            case,
            directory,
        )
        if label == "best":
            lane = original.open(
                [Path(case["path"])], directory / "scene.xml", args.cpus, with_tables=False
            )
            try:
                result["perturbations"] = perturbations(lane)
            finally:
                lane.close()
        result[label] = rollout_rewards(args, original, case, actor, directory)
        print(
            label,
            result[label]["steps"],
            result[label]["overall"]["tracking_only_v1"]["total"],
            flush=True,
        )
    write_json(args.output / "paired_rewards.json", result)


if __name__ == "__main__":
    main()
