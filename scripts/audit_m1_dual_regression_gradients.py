#!/usr/bin/env python3
"""Split the production four-step objective on paired physical starts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from audit_m1_dual_regression_wm import context, load_trace, select, write_csv

from supermimic.sugarv2 import dynamic_learning as learner
from supermimic.sugarv2 import dynamic_train as trainer
from supermimic.sugarv2.dynamic_dual_head import DUAL_CRITIC_INPUT, DualHeadCritic, DualHeadTeacher
from supermimic.sugarv2.dynamic_execution import TORQUE_JOINT_NAMES, map_control
from supermimic.sugarv2.dynamic_reference import RELEASED, WAIT


def networks(root, tag, cfg):
    names = {"B": "wm_030min", "early07": "teacher_000125", "C15": "rl_015min", "C90": "rl_090min"}
    saved = trainer.checkpoint(root / f"train/{names[tag]}.pt", training=True)
    actor, critic, model = (
        DualHeadTeacher().eval(),
        DualHeadCritic().eval(),
        trainer.make_model(cfg, "cpu").eval(),
    )
    for net, key in ((actor, "teacher"), (critic, "critic"), (model, "model")):
        net.load_state_dict(saved[key])
    critic.requires_grad_(False)
    model.requires_grad_(False)
    return actor, critic, model, saved


def starts_for(trace, count):
    samples = [
        (phase, step, col) for phase, indexes in select(trace, count, 42) for step, col in indexes
    ]
    _, t, c = zip(*samples, strict=True)
    keys = ("control_state", "last_motor23", "control_reference", "control_frame", "control_gate")
    return samples, tuple(torch.from_numpy(trace[key][t, c]) for key in keys)


def objectives(
    bank, actor, critic, model, starts, cfg, *, mode="total", direct=True, dynamics=True
):
    motors = []
    execute = bank.execute

    def collect_motor(*args, **kwargs):
        motor = execute(*args, **kwargs)
        motors.append(motor)
        return motor

    def zero_value(_critic, features):
        return features.new_zeros(features.shape[0])

    def features_without_direct_action(bank, state, last, clip, frame, gate):
        return original_features(bank, state, last.detach(), clip, frame, gate)

    def prediction_without_action_gradient(bank, model, state, action, active):
        return original_predict(bank, model, state, action.detach(), active)

    value = learner.value_of if mode == "total" else zero_value
    original_features = learner.features_at
    original_predict = learner.predict_model
    features = original_features if direct else features_without_direct_action
    prediction = original_predict if dynamics else prediction_without_action_gradient
    with (
        patch.object(bank, "execute", collect_motor),
        patch.object(learner, "value_of", value),
        patch.object(learner, "features_at", features),
        patch.object(learner, "predict_model", prediction),
    ):
        total, data = learner.imagine_rollout(bank, actor, critic, model, starts, cfg)
    assert len(motors) == cfg.actor.horizon
    return total, data, motors


def grad_vectors(
    bank, actor, critic, model, starts, cfg, *, mode="total", direct=True, dynamics=True
):
    params = list(actor.named_parameters())
    total, _, motors = objectives(
        bank, actor, critic, model, starts, cfg, mode=mode, direct=direct, dynamics=dynamics
    )
    gradients = torch.autograd.grad(
        total.mean(), [p for _, p in params] + motors, allow_unused=True
    )
    names = [name.split(".")[0] for name, _ in params] + ["motor23"] * len(motors)
    tensors = [p for _, p in params] + motors
    return total.detach(), {
        name: torch.cat(
            [
                (gradient if gradient is not None else torch.zeros_like(ref)).flatten()
                for key, gradient, ref in zip(names, gradients, tensors, strict=True)
                if key == name
            ]
        )
        for name in dict.fromkeys(names)
    }


def norm(vector):
    return float(vector.norm())


def cosine(a, b):
    denominator = norm(a) * norm(b)
    return float(torch.dot(a, b) / denominator) if denominator > 1e-15 else None


@torch.no_grad()
def values(bank, actor, critic, model, starts, cfg, samples, trace, tag):
    total, data, _ = objectives(bank, actor, critic, model, starts, cfg)
    reward, _, _ = objectives(bank, actor, critic, model, starts, cfg, mode="reward")
    # Record both the hard shared H=4 truncation and the production soft-survival objective.
    value_now = learner.value_of(critic, learner.features_at(bank, *starts))
    assert learner.features_at(bank, *starts).shape[-1] == DUAL_CRITIC_INPUT
    _, times, cols = zip(*samples, strict=True)
    times = np.arange(4)[:, None] + np.asarray(times)[None, :]

    def recorded(key):
        return torch.from_numpy(trace[key][times, cols])

    actions = recorded("motor23")
    following = learner.rollout_model(
        bank, model, starts[0], actions, recorded("applied_eq_active")
    )
    replay_inputs = tuple(
        map(
            recorded,
            (
                "control_reference",
                "reference_frame",
                "reward_gate",
                "motor23",
                "last_motor23",
                "events",
                "stationary",
                "grasp_stationary",
                "next_gate",
            ),
        )
    )
    locked = []
    for step, (
        clip,
        frame,
        gate,
        action,
        last,
        events,
        stationary,
        grasp_wait,
        next_gate,
    ) in enumerate(zip(*replay_inputs, strict=True)):
        locked.append(
            bank.dense_reward(
                following[step],
                clip,
                frame,
                gate,
                action,
                last,
                tuple(events.unbind(-1)),
                **cfg.reward.dense_kwargs(),
                stationary=stationary,
                grasp_stationary=grasp_wait,
                released=next_gate[:, RELEASED].bool(),
                wait_count=next_gate[:, WAIT],
            )
        )
    locked = torch.stack(locked).cpu().numpy()
    rows = []
    for idx, (phase, t, col) in enumerate(samples):
        done = np.flatnonzero(trace["control_done"][t:, col] & trace["tracking_alive"][t:, col])
        if not len(done):
            continue
        h = int(done[0]) + 1
        actual = trace["reward"][t : t + h, col]
        multipliers = cfg.learning.gamma ** np.arange(h)
        actual_4 = float(np.dot(multipliers[:4], actual[:4]))
        img = data[1][:, idx].cpu().numpy()
        valid = data[4][:, idx].cpu().numpy()
        common = min(len(img), h)
        imagined_4_hard = float(np.dot(multipliers[:common], img[:common] * valid[:common]))
        rows.append(
            {
                "policy": tag,
                "phase": phase,
                "ref": str(trace["reference_ids"][col]),
                "step": t,
                "frames_to_end": h,
                "critic": float(value_now[idx]),
                "real_discounted": float(np.dot(multipliers, actual)),
                "real_4": actual_4,
                "imagined_4_soft": float(reward[idx]),
                "imagined_4_hard": imagined_4_hard,
                "wm_recorded_4": float(np.dot(multipliers[:4], locked[:4, idx])),
                "imagined_bootstrapped": float(total[idx]),
                "bootstrap": float(total[idx] - reward[idx]),
                "imagined_valid4": int(valid.sum()),
                "after_start_assisted": bool(trace["applied_eq_active"][t : t + h, col].any()),
            }
        )
    return rows


@torch.no_grad()
def exploration(bank, actor, starts, cfg):
    state, _, clip, frame, gate = starts
    move, torque = actor(*bank.condition(*starts))
    gen = torch.Generator().manual_seed(11)
    per_move = torch.full((23,), cfg.exploration.action_std[0])
    per_move[bank.wheels] = cfg.exploration.action_std[1]
    per_move[16:22] = cfg.exploration.action_std[2]
    per_move[-1] = cfg.exploration.action_std[3]
    baseline = []
    bank.execute((move, torque), clip, frame, gate=gate, state=state, motor_diagnostics=baseline)
    observed = baseline[0]
    spec = bank.execution_spec
    delta_move, delta_torque, delta_motor = [], [], []
    for _ in range(64):
        movement = move + torch.randn(move.shape, generator=gen) * per_move
        force = torque + torch.randn(torque.shape, generator=gen) * cfg.exploration.torque_std
        applied = map_control(observed["base23"], movement, force, spec)
        delta_move.append(applied.residual23 - observed["residual23"])
        delta_torque.append(applied.exec41[..., 23:] - observed["exec41"][..., 23:])
        delta_motor.append(applied.motor23 - observed["motor23"])

    def rms(tensors):
        return torch.cat(tensors).square().mean(dim=0).sqrt()

    motion, force, motor = rms(delta_move), rms(delta_torque), rms(delta_motor)
    rows = [
        {
            "domain": "action",
            "axis": j,
            "physical_rms": float(motion[j]),
            "unit": ("m" if j == 22 else "rad/s" if j in bank.wheels.tolist() else "rad"),
            "combined_motor_rms_si": float(motor[j] * (spec.motor_scale[j] if j < 22 else 0.025)),
        }
        for j in range(23)
    ]
    rows.extend(
        {
            "domain": "torque",
            "axis": joint,
            "physical_rms": float(force[j]),
            "unit": "N m",
            "equivalent_position_rms_rad": float(force[j] / spec.kp[j]),
        }
        for j, joint in enumerate(TORQUE_JOINT_NAMES)
    )
    return rows


def micro_updates(bank, actor, critic, model, starts, cfg, saved, dest):
    rows = []
    for objective in ("reward", "value", "total"):
        copy = DualHeadTeacher().eval()
        copy.load_state_dict(actor.state_dict())
        optimizer = torch.optim.Adam(
            copy.parameters(), lr=cfg.actor.learning_rate, betas=(0.9, cfg.actor.beta2)
        )
        if "actor_opt" in saved:
            optimizer.load_state_dict(saved["actor_opt"])
        prior = {key: value.detach().clone() for key, value in copy.named_parameters()}
        for _ in range(8):
            optimizer.zero_grad()
            total, _, _ = objectives(
                bank,
                copy,
                critic,
                model,
                starts,
                cfg,
                mode="reward" if objective == "reward" else "total",
            )
            if objective == "value":
                reward, _, _ = objectives(bank, copy, critic, model, starts, cfg, mode="reward")
                total = total - reward
            (-total.mean()).backward()
            torch.nn.utils.clip_grad_norm_(copy.parameters(), 1.0, error_if_nonfinite=True)
            if cfg.actor.clip_value:
                torch.nn.utils.clip_grad_value_(copy.parameters(), cfg.actor.clip_value)
            optimizer.step()
        torch.save({**saved, "teacher": copy.state_dict()}, dest / f"micro_{objective}.pt")
        for key, value in copy.named_parameters():
            rows.append(
                {
                    "objective": objective,
                    "parameter": key,
                    "delta": float((value.detach() - prior[key]).norm()),
                }
            )
    return rows


def run(root, dest):
    bank, lane, cfg, _ = context(root, dest / "gradient_scene.xml")
    try:
        shared_trace = load_trace(dest / "B.npz")
        phases, shared = starts_for(shared_trace, 10)
        rows, values_rows = [], []
        for tag, file in (("B", "B"), ("early07", "early07"), ("C15", "C15"), ("C90", "C90")):
            actor, critic, model, saved = networks(root, tag, cfg)
            # Evaluate the full assisted continuation and both H=4 objectives on the same starts.
            trace = shared_trace if file == "B" else load_trace(dest / f"{file}.npz")
            matched, own = starts_for(trace, 10)
            values_rows.extend(values(bank, actor, critic, model, own, cfg, matched, trace, tag))
            bank.assist_hold = False
            try:
                for phase in ("all", *dict.fromkeys(phase for phase, _, _ in phases)):
                    subset = [
                        i
                        for i, (name, _, _) in enumerate(phases)
                        if name == phase or phase == "all"
                    ]
                    batch = tuple(item[subset] for item in shared)
                    total, gt = grad_vectors(bank, actor, critic, model, batch, cfg)
                    reward, gr = grad_vectors(bank, actor, critic, model, batch, cfg, mode="reward")
                    detached, gd = grad_vectors(
                        bank, actor, critic, model, batch, cfg, direct=False
                    )
                    detached_dyn, gtd = grad_vectors(
                        bank, actor, critic, model, batch, cfg, dynamics=False
                    )
                    detached_reward, grd = grad_vectors(
                        bank, actor, critic, model, batch, cfg, mode="reward", dynamics=False
                    )
                    torch.testing.assert_close(detached, total, rtol=0, atol=0)
                    torch.testing.assert_close(detached_dyn, total, rtol=0, atol=0)
                    torch.testing.assert_close(detached_reward, reward, rtol=0, atol=0)
                    for key, gradient in gt.items():
                        v = gradient - gr[key]
                        direct = gradient - gd[key]
                        rows.append(
                            {
                                "policy": tag,
                                "phase": phase,
                                "n": len(subset),
                                "parameter": key,
                                "j_reward": float(reward.mean()),
                                "j_value": float((total - reward).mean()),
                                "grad_reward": norm(gr[key]),
                                "grad_value": norm(v),
                                "grad_total": norm(gradient),
                                "cosine_reward_value": cosine(gr[key], v),
                                "cosine_total_reward": cosine(gradient, gr[key]),
                                "cosine_total_value": cosine(gradient, v),
                                "grad_value_direct_motor_history": norm(direct),
                                "grad_value_without_direct_motor_history": norm(v - direct),
                                "grad_reward_without_wm_action": norm(grd[key]),
                                "grad_value_without_wm_action": norm(gtd[key] - grd[key]),
                            }
                        )
                if tag == "B":
                    write_csv(dest / "exploration_si.csv", exploration(bank, actor, shared, cfg))
                    write_csv(
                        dest / "micro_updates.csv",
                        micro_updates(bank, actor, critic, model, shared, cfg, saved, dest),
                    )
            finally:
                bank.assist_hold = True
        write_csv(dest / "bptt_gradients.csv", rows)
        write_csv(dest / "critic_values.csv", values_rows)
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.destination)


if __name__ == "__main__":
    main()
