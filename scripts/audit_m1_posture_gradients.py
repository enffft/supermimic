"""Read-only physical and H32 action-gradient probes on a saved M1 policy."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from supermimic.sugarv2 import tracking_imagination as imagination
from supermimic.sugarv2.ball_teacher import QD, TCP, Q
from supermimic.sugarv2.command_latent import TeacherControl, motor_coordinates
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, capture, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.dynamic_reference import JOINTS, REF_TCP, VELOCITIES
from supermimic.sugarv2.dynamic_wheels import wheel_soft_contact
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.tracking_model_diagnostics import model_path, physical_path
from supermimic.sugarv2.tracking_model_replay import TrackingReplay
from supermimic.sugarv2.tracking_model_train import MODEL_CONTRACT, contact_labels, evaluation_actor
from supermimic.sugarv2.tracking_reward import REWARD_CONFIGS, ReferenceTrackingReward
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel

PROBES = (50, 250, 354)
JOINTS_PROBED = {"FAR_HIP": 1, "FBL_ABAD": 4, "RAR_HIP": 9, "RBL_KNEE": 14}


def gradient(objective, inputs):
    if not objective.requires_grad:
        return [torch.zeros_like(x) for x in inputs]
    return [
        torch.zeros_like(x) if g is None else g
        for x, g in zip(
            inputs,
            torch.autograd.grad(objective, inputs, retain_graph=True, allow_unused=True),
            strict=True,
        )
    ]


def candidate_rewards(learner, clip, details):
    """Rescore the same differentiable trajectory, using unchanged target weights."""
    cfg = learner.reward.config
    bank = learner.bank
    terms = {name: torch.stack([d["terms"][name] for d in details]) for name in details[0]["terms"]}
    state = torch.stack([d["state"] for d in details])
    frame = torch.stack([d["frame"] for d in details])
    ref = bank.at(clip[None, :].expand_as(frame), frame)
    _, clearance, lateral = bank.wheel_contact(state)
    contact = wheel_soft_contact(clearance, cfg.contact_height, cfg.contact_softness)
    x = lateral / cfg.slip[1]
    # Same local quadratic curvature, linear tails for lateral-speed error.
    robust_slip = -2 * cfg.slip[0] * (contact * (torch.sqrt(1 + x.square()) - 1)).mean(-1)
    tcp_error = (state[..., TCP] - ref[..., REF_TCP][..., :3]).square().sum(-1)
    # Same peak and local curvature as the fine exponential, heavier tails.
    rational_tcp = cfg.tcp_fine[0] / (1 + tcp_error / cfg.tcp_fine[1] ** 2)
    hard_active = torch.stack([d["hard_active"] for d in details])
    survival = torch.stack([d["survival"] for d in details])
    weight = survival * state.new_tensor([0.99**t for t in range(len(details))])[:, None]

    def discounted(values):
        return (weight * torch.where(hard_active, values, 0.0)).sum(0).mean()

    original = sum(terms.values())
    variants = {
        "current": original,
        "slip_removed": original - terms["slip"],
        "slip_half": original - 0.5 * terms["slip"],
        "slip_pseudo_huber": original - terms["slip"] + robust_slip,
        "tcp_fine_removed": original - terms["tcp_fine"],
        "tcp_fine_half": original - 0.5 * terms["tcp_fine"],
        "tcp_fine_rational": original - terms["tcp_fine"] + rational_tcp,
        "both_half": original - 0.5 * (terms["slip"] + terms["tcp_fine"]),
        "both_new_forms": original - terms["slip"] - terms["tcp_fine"] + robust_slip + rational_tcp,
    }
    return {name: discounted(v) for name, v in variants.items()}, discounted(terms["leg_position"])


def probe_gradients(learner, seed, target, scale, ref):
    # Independent SI perturbation at the first motor only. Subsequent policy
    # calls stay in the ordinary differentiable closed-loop rollout.
    delta = torch.zeros_like(seed["previous"], requires_grad=True)
    raw_outputs = []
    execute = imagination.execute_teacher

    def first_action(actor, bank, raw, clip, frame, gate):
        motor = execute(actor, bank, raw, clip, frame, gate)
        raw_outputs.append(raw)
        return motor + delta / scale if len(raw_outputs) == 1 else motor

    details = []
    with patch.object(imagination, "execute_teacher", first_action):
        process, terminal, _, _, _ = learner.rollout(seed, target, 32, 0.99, 0.95, details=details)
    raw = raw_outputs[0]
    center, _ = motor_coordinates(learner.spec)
    motor_si = center + details[0]["motor"].detach() * scale
    reference_motion = ref[:, JOINTS][:, :22].clone()
    reference_motion[:, learner.bank.wheels] = ref[:, VELOCITIES][:, learner.bank.wheels]
    correction = (reference_motion - motor_si[:, :22]).sign()
    correction = torch.cat((correction, torch.zeros_like(motor_si[:, -1:])), -1)
    result = {
        "first_raw": raw.detach().tolist()[0],
        "first_motor_si": motor_si.tolist()[0],
        "correction_sign": correction.tolist()[0],
        "soft_survival": [float(d["survival"].detach()[0]) for d in details],
        "hard_active": [bool(d["hard_active"][0]) for d in details],
        "horizons": {},
    }
    for horizon in (1, 8, 32):
        terms = {}
        for name in details[0]["terms"]:
            objective = sum(
                0.99**t * d["survival"] * torch.where(d["hard_active"], d["terms"][name], 0.0)
                for t, d in enumerate(details[:horizon])
            ).mean()
            terms[name] = objective
        total = sum(terms.values())
        objectives = terms | {"process": total}
        if horizon == 32:
            assert torch.allclose(total, process, atol=1e-5, rtol=1e-5)
            objectives |= {"bootstrap": terminal, "total": process + terminal}
        entries = {}
        for name, objective in objectives.items():
            g, r = gradient(objective, (delta, raw))
            entries[name] = {
                "value": float(objective.detach()),
                "si_gradient": g.detach().tolist()[0],
                "raw_gradient": r.detach().tolist()[0],
                "toward_reference_si": (g * correction).detach().tolist()[0],
                "toward_reference_raw": (r * correction).detach().tolist()[0],
            }
        result["horizons"][str(horizon)] = entries
    if learner.reward.config == REWARD_CONFIGS["baseline"]:
        variants, _ = candidate_rewards(learner, seed["clip"], details)
        result["reward_variants"] = {}
        for name, value in variants.items():
            g, r = gradient(value + terminal, (delta, raw))
            result["reward_variants"][name] = {
                "process": float(value.detach()),
                "bootstrap": float(terminal.detach()),
                "toward_reference_si": (g * correction).detach().tolist()[0],
                "toward_reference_raw": (r * correction).detach().tolist()[0],
            }
    return result


def record(args, original, case, actor, model, target):
    lane = original.open(
        [Path(case["path"])], args.output / "scene.xml", args.cpus, with_tables=False
    )
    bank = lane.bank
    bank.reference_gripper = True
    reward = ReferenceTrackingReward(lane, REWARD_CONFIGS[args.reward_version])
    control = TeacherControl(actor, None, bank.execution_spec, lane.count)
    center, scale = motor_coordinates(bank.execution_spec)
    learner = imagination.TrackingImagination(bank, actor, model, reward)
    seeds, tape, native_error = {}, [], 0.0
    try:
        with torch.no_grad():
            for step in range(max(PROBES) + 32):
                clip, frame, gate = lane.reference.clone(), lane.frame.clone(), lane.gate.clone()
                state, previous = lane.state(), lane.last.clone()
                history, task, command, future = control.condition(
                    bank, state, previous, clip, frame, gate
                )
                raw = actor(history, task, command, future)
                motor = imagination.execute_teacher(actor, bank, raw, clip, frame, gate)
                if step in PROBES:
                    seed = {
                        "state": state,
                        "previous": previous,
                        "contacts": contact_labels(lane, bank.target(clip, gate)),
                        "history": history.clone(),
                        "gate": gate,
                        "frame": frame,
                        "cleared": reward.cleared.clone(),
                        "touched": reward.touched_basket.clone(),
                        "clip": clip,
                    }
                    seeds[step] = (seed, capture(lane, lane.rows), bank.at(clip, frame).clone())
                tape.append(motor.clone())
                following, reward_frame, done, switch, events, _ = lane.step(motor)
                stationary = reward_frame <= frame
                for wait in (lane.grasp_wait_step, lane.basket_wait_step):
                    if wait is not None:
                        stationary |= wait.frozen
                reward(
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
                si = center + motor * scale
                expected = torch.cat((si, si[:, -1:]), -1)
                native_error = max(
                    native_error, float((lane.controls[:, lane.motors] - expected).abs().max())
                )
                if done.any() or switch.any():
                    raise RuntimeError("Probe crossed a task boundary")
        result = {
            "scene": case["episode_id"],
            "native_ctrl_max_error_si": native_error,
            "probes": {},
        }
        for step, (seed, snapshot, ref) in seeds.items():
            gradients = probe_gradients(learner, seed, target, scale, ref)
            commands = torch.stack(tape[step : step + 32])
            with torch.no_grad():
                restore(lane, lane.rows, snapshot)
                baseline, baseline_valid = physical_path(lane, commands)
                baseline_wm = model_path(
                    model,
                    bank,
                    seed["state"],
                    seed["contacts"],
                    seed["previous"],
                    seed["gate"],
                    commands,
                )
                responses = {}
                for name, index in JOINTS_PROBED.items():
                    si = center + commands[0] * scale
                    direction = (ref[0, JOINTS][index] - si[0, index]).sign()
                    changed = commands.clone()
                    changed[0, 0, index] += direction * 0.15 / scale[index]
                    assert changed.abs().max() <= 1.000001
                    changed_si = center + changed[0] * scale
                    assert (changed_si[:, :-1] >= actor.decoder.action_lower[:-1] - 2e-6).all()
                    assert (changed_si[:, :-1] <= actor.decoder.action_upper[:-1] + 2e-6).all()
                    restore(lane, lane.rows, snapshot)
                    real, valid = physical_path(lane, changed)
                    predicted = model_path(
                        model,
                        bank,
                        seed["state"],
                        seed["contacts"],
                        seed["previous"],
                        seed["gate"],
                        changed,
                    )
                    rd, wd = real - baseline, predicted - baseline_wm
                    responses[name] = {"si_delta": float(direction * 0.15), "horizons": {}}
                    for h in (1, 4, 8, 16, 32):
                        i = h - 1
                        rq, wq = rd[i, 0, Q], wd[i, 0, Q]
                        responses[name]["horizons"][str(h)] = {
                            "valid": bool(valid[i, 0] & baseline_valid[i, 0]),
                            "real_joint_position_delta": float(rq[index]),
                            "wm_joint_position_delta": float(wq[index]),
                            "real_joint_velocity_delta": float(rd[i, 0, QD][index]),
                            "wm_joint_velocity_delta": float(wd[i, 0, QD][index]),
                            "real_tcp_delta_m": float(rd[i, 0, TCP].norm()),
                            "wm_tcp_delta_m": float(wd[i, 0, TCP].norm()),
                            "joint_response_cosine": float(
                                torch.nn.functional.cosine_similarity(
                                    rq[bank.legs], wq[bank.legs], dim=0
                                )
                            ),
                        }
                result["probes"][str(step)] = {
                    "gradients": gradients,
                    "responses": responses,
                    "state_q": seed["state"][0, Q].tolist(),
                    "reference_q": ref[0, JOINTS].tolist(),
                    "frame": int(seed["frame"][0]),
                }
            print("completed", step, flush=True)
        return result
    finally:
        lane.close()


@torch.no_grad()
def physical_counterfactual(args, original, case, actor):
    results = {}
    for variant in ("actor", "reference_legs", "reference_all"):
        lane = original.open(
            [Path(case["path"])], args.output / "scene.xml", args.cpus, with_tables=False
        )
        bank = lane.bank
        bank.reference_gripper = True
        reward = ReferenceTrackingReward(lane, REWARD_CONFIGS[args.reward_version])
        control = TeacherControl(actor, None, bank.execution_spec, lane.count)
        center, scale = motor_coordinates(bank.execution_spec)
        trajectory = []
        try:
            for step in range(250):
                clip, frame, gate = lane.reference.clone(), lane.frame.clone(), lane.gate.clone()
                state, previous = lane.state(), lane.last.clone()
                ref = bank.at(clip, frame)
                history, task, command, future = control.condition(
                    bank, state, previous, clip, frame, gate
                )
                raw = actor(history, task, command, future)
                motor = imagination.execute_teacher(actor, bank, raw, clip, frame, gate)
                reference = bank.at(clip, bank.command_frame(clip, frame, gate))
                motion = center + motor * scale
                if variant != "actor":
                    motion[:, bank.legs] = reference[:, JOINTS][:, bank.legs]
                    if variant == "reference_all":
                        motion[:, bank.arms] = reference[:, JOINTS][:, bank.arms]
                        motion[:, bank.wheels] = reference[:, VELOCITIES][:, bank.wheels]
                    motor = motion_to_motor23(motion, bank.execution_spec)
                qpos = lane.qpos[0].clone()
                reference_qpos = lane.reference_state(lane.rows, clip, frame)[0][0].clone()
                contacts = lane.wheel_ground_contacts[0].clone()
                following, reward_frame, done, switch, events, _ = lane.step(motor)
                stationary = reward_frame <= frame
                for wait in (lane.grasp_wait_step, lane.basket_wait_step):
                    if wait is not None:
                        stationary |= wait.frozen
                total, terms = reward(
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
                trajectory.append(
                    {
                        "step": step,
                        "frame": int(frame[0]),
                        "qpos": qpos.tolist(),
                        "reference_qpos": reference_qpos.tolist(),
                        "wheel_contacts": contacts.tolist(),
                        "leg_squared_error": float(
                            (state[:, Q][:, bank.legs] - ref[:, JOINTS][:, bank.legs])
                            .square()
                            .mean()
                        ),
                        "base_squared_error": float((state[:, :3] - ref[:, :3]).square().sum()),
                        "tcp_squared_error": float(
                            (state[:, TCP] - ref[:, REF_TCP][:, :3]).square().sum()
                        ),
                        "reward": float(total[0]),
                        "terms": {k: float(v[0]) for k, v in terms.items()},
                        "fall": bool(events[0][0]),
                        "done": bool(done[0]),
                        "switch": bool(switch[0]),
                    }
                )
                if done.any() or switch.any():
                    break
            results[variant] = {
                "steps": len(trajectory),
                "fall": any(r["fall"] for r in trajectory),
                "leg_rmse_rad": float(
                    np.sqrt(np.mean([r["leg_squared_error"] for r in trajectory]))
                ),
                "base_rmse_m": float(
                    np.sqrt(np.mean([r["base_squared_error"] for r in trajectory]))
                ),
                "tcp_rmse_m": float(np.sqrt(np.mean([r["tcp_squared_error"] for r in trajectory]))),
                "wheel_contact_fraction": np.mean(
                    [r["wheel_contacts"] for r in trajectory], axis=0
                ).tolist(),
                "mean_reward": float(np.mean([r["reward"] for r in trajectory])),
                "mean_terms": {
                    k: float(np.mean([r["terms"][k] for r in trajectory]))
                    for k in trajectory[0]["terms"]
                },
                "snapshots": [r for r in trajectory if r["step"] in (0, 50, 100, 249)],
            }
            print(
                "physical",
                variant,
                results[variant]["steps"],
                results[variant]["leg_rmse_rad"],
                flush=True,
            )
        finally:
            lane.close()
    return results


def replay_variant_probe(args, original, actor, model, target, saved, floor):
    """Compare parameter gradients on the same training Replay starts."""
    cfg = saved["configuration"]
    replay = TrackingReplay(
        cfg["replay_frames"], cfg["envs"], model.motor_center, model.motor_scale, floor
    )
    replay.clock, replay.data = saved["replay"]["clock"], saved["replay"]["data"]
    seed, indices = replay.sample_actor(
        32, replay.actor_candidates(), torch.Generator().manual_seed(731), indices=True
    )
    refs, inverse = seed["clip"].unique(sorted=True, return_inverse=True)
    # Use exactly the saved training catalogue order; only load sampled clips.
    paths = [Path(saved["contract"]["references"][int(i)][0]) for i in refs]
    seed["clip"] = inverse
    lane = original.open(
        paths, args.output / "replay_scene.xml", args.cpus, replicas=1, with_tables=False
    )
    try:
        lane.bank.reference_gripper = True
        reward = ReferenceTrackingReward(lane, REWARD_CONFIGS[args.reward_version])
        learner = imagination.TrackingImagination(lane.bank, actor, model, reward)
        details = []
        process, terminal, _, _, _ = learner.rollout(seed, target, 32, 0.99, 0.95, details=details)
        if args.reward_version == "baseline":
            variants, leg = candidate_rewards(learner, seed["clip"], details)
        else:
            variants = {"current": process}
            core = ("base_xy_tracking", "base_height_tracking", "base_orientation", "leg_position", "arm_position")
            leg = sum((.99**t * d["survival"] * torch.where(d["hard_active"],
                       sum(d["terms"][k] for k in core), 0.)).mean() for t, d in enumerate(details))

        torch.testing.assert_close(variants["current"], process, atol=1e-4, rtol=1e-5)
        params = tuple(actor.parameters())
        leg_gradient = torch.cat([g.flatten() for g in gradient(leg, params)]).double()
        boot_gradient = torch.cat([g.flatten() for g in gradient(terminal, params)]).double()
        result = {
            "indices": indices.tolist(),
            "original_clip_ids": refs[inverse].tolist(),
            "leg_gradient_norm": float(leg_gradient.norm()),
            "bootstrap_gradient_norm": float(boot_gradient.norm()),
            "bootstrap": float(terminal.detach()),
            "variants": {},
        }
        for name, value in variants.items():
            g = torch.cat([x.flatten() for x in gradient(value, params)]).double()
            combined = g + boot_gradient
            result["variants"][name] = {
                "process": float(value.detach()),
                "process_gradient_norm": float(g.norm()),
                "total_gradient_norm": float(combined.norm()),
                "process_leg_gradient_cosine": float(
                    torch.nn.functional.cosine_similarity(g, leg_gradient, dim=0)
                ),
                "total_leg_gradient_cosine": float(
                    torch.nn.functional.cosine_similarity(combined, leg_gradient, dim=0)
                ),
            }
            print("replay", name, result["variants"][name], flush=True)
        return result
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--reward-version", choices=tuple(REWARD_CONFIGS), default="baseline")
    parser.add_argument("--episode-id", type=int, default=16)
    parser.add_argument("--cpus", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    args.device = "cpu"
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    original = assets(args.controller)
    case = next(
        r
        for r in balanced_layouts(args.clean, "test", None, 731)
        if r["episode_id"] == args.episode_id
    )
    actor = evaluation_actor(args, original, case, args.output)
    saved = torch.load(
        args.checkpoint / "state.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if saved["contract"]["model_contract"] != MODEL_CONTRACT:
        raise ValueError("Expected current tracking control contract")
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, saved["models"]["actor"][name], rtol=0, atol=0)
    lane = original.open(
        [Path(case["path"])], args.output / "scene.xml", args.cpus, with_tables=False
    )
    try:
        model = TrackingWorldModel(
            lane.bank.execution_spec, lane.floor, TcpKinematics(lane, "cpu"), joint_limits=True
        )
        model.load_state_dict(saved["models"]["world_model"])
        model.eval().requires_grad_(False)
        target = imagination.TrackingImagination.critic("cpu")
        target.load_state_dict(saved["models"]["target"])
        target.eval().requires_grad_(False)
    finally:
        lane.close()
    if args.replay_only:
        write_json(
            args.output / "reward_variants_replay.json",
            replay_variant_probe(args, original, actor, model, target, saved, model.floor),
        )
        return
    result = record(args, original, case, actor, model, target)
    result["checkpoint"] = str(args.checkpoint.resolve())
    result["reward_version"] = args.reward_version
    result["contract"] = saved["contract"]["model_contract"]
    result["counts"] = saved["counts"]
    write_json(args.output / "posture_gradients.json", result)
    write_json(
        args.output / "physical_counterfactual.json",
        physical_counterfactual(args, original, case, actor),
    )
    write_json(
        args.output / "reward_variants_replay.json",
        replay_variant_probe(args, original, actor, model, target, saved, model.floor),
    )


if __name__ == "__main__":
    main()
