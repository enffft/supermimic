#!/usr/bin/env python3
"""Read-only real reward distributions and fixed-Replay time scaling diagnostics."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, QD, TCP
from supermimic.sugarv2.command_latent import TeacherControl, motor_coordinates
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.dynamic_wheels import wheel_soft_contact
from supermimic.sugarv2.student_rollout import Demonstrations
from supermimic.sugarv2.tracking_control import new_pd_actor, reference_gripper_motion
from supermimic.sugarv2.tracking_imagination import TrackingImagination, lambda_returns
from supermimic.sugarv2.tracking_model_learning import GAMMA, LAMBDA, optimizer_step
from supermimic.sugarv2.tracking_model_replay import TrackingReplay
from supermimic.sugarv2.tracking_model_train import bank_on
from supermimic.sugarv2.tracking_reward import REWARD_CONFIG, ReferenceTrackingReward
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, valid_state
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel


def distribution(values):
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    return {"count": len(a), "mean": float(a.mean()), "std": float(a.std()),
            "min_p1_p50_p99_max": np.quantile(a, [0, .01, .5, .99, 1]).tolist()}


def terms_summary(terms, contexts):
    total = sum(terms.values())
    abs_sum = sum(float(np.abs(value).sum()) for value in terms.values())
    result = {"total": distribution(total), "terms": {}}
    for name, values in terms.items():
        index = int(np.abs(values).argmax())
        result["terms"][name] = distribution(values) | {
            "fraction_of_absolute_term_sum": float(np.abs(values).sum() / max(abs_sum, 1e-10)),
            "max_abs_sample": {key: value[index].tolist() for key, value in contexts.items()},
        }
    worst = int(total.argmin())
    result["minimum_total_sample"] = ({key: value[worst].tolist() for key, value in contexts.items()} |
                                      {"reward": float(total[worst]), "terms": {k: float(v[worst]) for k, v in terms.items()}})
    return result


@torch.inference_mode()
def physical_probe(args, label, paths, actor_path=None, *, residual=False, legacy=False):
    original = Demonstrations(args.controller, "cpu") if residual else assets(args.controller)
    with TemporaryDirectory(prefix="m1-reward-") as directory:
        lane = original.open([Path(row["path"]) for row in paths], Path(directory) / "scene.xml",
                             args.cpus, with_tables=residual)
        try:
            bank = lane.bank
            bank.reference_gripper = True
            reward = ReferenceTrackingReward(lane)
            monitor = PhysicsMonitor(lane)
            control = None
            if not residual:
                torch.manual_seed(731)
                actor = new_pd_actor(bank.execution_spec, "cpu", historical=legacy)
                if actor_path:
                    weights = torch.load(actor_path / "teacher.pt", map_location="cpu", weights_only=True)
                    actor.load_state_dict(weights["actor"])
                control = TeacherControl(actor, None, bank.execution_spec, lane.count)
            alive = torch.ones(lane.count, dtype=torch.bool)
            terms_rows, contexts, lateral_rows, contact_rows = [], [], [], []
            completed = torch.zeros(lane.count, 5, dtype=torch.long)
            assist_events = [[] for _ in paths]
            steps = torch.zeros(lane.count, dtype=torch.long)
            synthetic = None
            for t in range(args.steps):
                state, clip, frame, gate, previous = lane.state(), lane.reference, lane.frame, lane.gate, lane.last.clone()
                if residual:
                    inputs = bank.condition(state, previous, clip, frame, gate)
                    motor = bank.execute(original.actor(*inputs), clip, frame, gate=gate, state=state)
                    motor[:, -1:] = bank.reference_jaw(clip, frame, gate) * 40 - 1
                else:
                    history, task, command, ref = control.condition(bank, state, previous, clip, frame, gate)
                    raw = actor(history, task, command, ref)
                    motion = reference_gripper_motion(actor.decoder.motion(raw), bank, clip, frame, gate)
                    motor = motion_to_motor23(motion, bank.execution_spec)
                before = monitor.before()
                following, ref_frame, done, switch, events, _ = lane.step(motor)
                stationary = ref_frame <= frame
                for wait in (lane.grasp_wait_step, lane.basket_wait_step):
                    if wait is not None:
                        stationary |= wait.frozen
                value, terms = reward(following, clip, ref_frame, gate, motor, previous, events, done, switch,
                                      stationary=stationary)
                warning, reset = monitor.after(before)
                invalid = warning | reset | ~valid_state(following, lane.qpos, lane.qvel) | ~value.isfinite()
                mask = alive & ~invalid
                for i in (mask & (lane.assist_step[:, 0] | lane.assist_step[:, 2] | lane.assist_step[:, 3])).nonzero(as_tuple=True)[0].tolist():
                    ball_id = bank.target(clip, gate)[i]
                    assist_events[i].append({
                        "control_step": t + 1,
                        "capture": bool(lane.assist_step[i, 0]),
                        "release": bool(lane.assist_step[i, 2]),
                        "drop": bool(lane.assist_step[i, 3]),
                        "ball_height_above_spawn_m": float(state[i, BALL.start + 2] - bank.scene[clip[i], ball_id, 2]),
                        "tcp_ball_distance_m": float((state[i, TCP] - state[i, BALL]).norm()),
                        "jaw_command_m": float((motor[i, -1] + 1) / 40),
                    })
                indices = mask.nonzero(as_tuple=True)[0]
                if len(indices):
                    terms_rows.append({name: term[indices].numpy().copy() for name, term in terms.items()})
                    contexts.append({"state": following[indices].numpy().copy(), "motor": motor[indices].numpy().copy(),
                                     "previous": previous[indices].numpy().copy(), "reference_frame": ref_frame[indices].numpy().copy(),
                                     "episode_id": np.array([paths[i]["episode_id"] for i in indices]),
                                     "control_step": np.full(len(indices), t + 1)})
                    _, clearance, lateral = bank.wheel_contact(following[indices])
                    contact = wheel_soft_contact(clearance, REWARD_CONFIG.contact_height, REWARD_CONFIG.contact_softness)
                    lateral_rows.append(lateral.numpy())
                    contact_rows.append(contact.numpy())
                    if synthetic is None:
                        probe = following[indices[:1]].repeat(4, 1)
                        probe[:, 8] = probe.new_tensor([0., 100., 1000., 10000.])
                        _, gap, lat = bank.wheel_contact(probe)
                        soft = wheel_soft_contact(gap, REWARD_CONFIG.contact_height, REWARD_CONFIG.contact_softness)
                        changed = probe.clone()
                        changed[:, QD][:, bank.wheels] += 100.
                        _, _, spin_lateral = bank.wheel_contact(changed)
                        synthetic = {"world_y_velocity_m_s": probe[:, 8].tolist(), "lateral_m_s": lat.tolist(),
                                     "soft_contact": soft.tolist(),
                                     "slip_reward": (-.5*(soft*(lat/.15).square()).mean(-1)).tolist(),
                                     "wheel_spin_only_lateral_max_difference": float((lat-spin_lateral).abs().max())}
                steps += alive.long()
                completed += torch.stack(events, -1).long() * mask[:, None]
                alive &= ~(done | invalid)
                if not alive.any():
                    break
            ctx = {key: np.concatenate([item[key] for item in contexts]) for key in contexts[0]}
            values = {key: np.concatenate([item[key] for item in terms_rows]) for key in terms_rows[0]}
            result = terms_summary(values, ctx)
            result.update({"policy": label, "steps_by_scene": steps.tolist(), "events_by_scene": completed.tolist(),
                           "assist_events_by_scene": assist_events,
                           "lateral_m_s": distribution(np.concatenate(lateral_rows)),
                           "soft_contact": distribution(np.concatenate(contact_rows)), "synthetic_slip": synthetic})
            return result
        finally:
            lane.close()


def gradient(objective, parameters):
    values = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g.detach() for p, g in zip(parameters, values, strict=True))


def grad_norm(values):
    return float(torch.stack([g.double().norm() for g in values]).norm())


def imagined_probe(args):
    checkpoint = args.checkpoint / "state.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = saved["configuration"]
    paths = balanced_layouts(args.clean, "train", cfg["per_count"], cfg["seed"])
    device = torch.device(args.device)
    with TemporaryDirectory(prefix="m1-dt-") as directory:
        lane = assets(args.controller).open([Path(row["path"]) for row in paths],
                                            Path(directory) / "scene.xml", args.cpus, replicas=1, with_tables=False)
        try:
            lane.bank.reference_gripper = True
            bank = bank_on(lane.bank, device)
            actor = new_pd_actor(bank.execution_spec, device)
            actor.load_state_dict(saved["models"]["actor"])
            model = TrackingWorldModel(bank.execution_spec, lane.floor, TcpKinematics(lane, device), joint_limits=True).to(device)
            model.load_state_dict(saved["models"]["world_model"])
            model.requires_grad_(False)
            reward = ReferenceTrackingReward(lane)
            reward.bank = bank
            imagination = TrackingImagination(bank, actor, model, reward)
            target = imagination.critic(device)
            target.load_state_dict(saved["models"]["target"])
            target.requires_grad_(False)
            replay = TrackingReplay(cfg["replay_frames"], cfg["envs"], model.motor_center.cpu(),
                                    model.motor_scale.cpu(), lane.floor)
            replay.clock, replay.data = saved["replay"]["clock"], saved["replay"]["data"]
            seed, indices = replay.sample_actor(args.micro, replay.actor_candidates(), torch.Generator().manual_seed(731), indices=True)
            seed = {key: value.to(device) for key, value in seed.items()}
            trace = []
            process, terminal, features, targets, _ = imagination.rollout(seed, target, 32, GAMMA, LAMBDA, details=trace)
            terms = {name: torch.stack([torch.where(row["hard_active"], row["terms"][name], 0.)
                                        for row in trace]) for name in trace[0]["terms"]}
            survival = torch.stack([row["survival"] for row in trace])
            weights = seed["state"].new_tensor([GAMMA**t for t in range(32)])[:, None] * survival
            continuation = torch.stack([torch.where(row["hard_active"], row["continuation"], 0.) for row in trace])
            with torch.no_grad():
                next_values = torch.cat((target(features[1:]).squeeze(-1), trace[-1]["terminal_value"].detach()[None]))
                next_values = torch.where(continuation != 0, next_values, 0.)
            params = list(actor.parameters())
            term_gradients = {name: grad_norm(gradient((weights*values).sum(0).mean(), params))
                              for name, values in terms.items()}
            boot_grad = grad_norm(gradient(terminal, params))
            modes = {}
            discrete = {"grasp", "placement", "collision", "fall", "drop"}
            for name, coefficients in {
                "A_current": {k: 1. for k in terms},
                "B_all_dt": {k: .02 for k in terms},
                "C_continuous_dt": {k: 1. if k in discrete else .02 for k in terms},
            }.items():
                scaled = sum(value * coefficients[k] for k, value in terms.items())
                p = (weights * scaled).sum(0).mean()
                td = lambda_returns(scaled.detach(), continuation.detach(), next_values)
                grads = gradient(-(p+terminal), params)
                p_gradient = grad_norm(gradient(p, params))
                clone = deepcopy(actor)
                optimizer = torch.optim.Adam(clone.parameters(), lr=cfg["actor_lr"])
                optimizer.load_state_dict(deepcopy(saved["optimizers"]["actor"]))
                for param, grad in zip(clone.parameters(), grads, strict=True):
                    param.grad = grad.clone()
                optimizer_step(optimizer, clone.parameters(), .1)
                delta = tuple(a.detach() - b.detach() for a, b in zip(clone.parameters(), params, strict=True))
                modes[name] = {"process": float(p.detach()), "bootstrap": float(terminal.detach()), "total": float((p+terminal).detach()),
                               "td_targets": distribution(td.cpu().numpy()), "actor_gradient_norm": grad_norm(grads),
                               "process_gradient_norm": p_gradient, "bootstrap_gradient_norm": boot_grad,
                               "process_to_bootstrap_gradient_ratio": p_gradient/max(boot_grad, 1e-20),
                               "hypothetical_adam_parameter_delta_norm": grad_norm(delta),
                               "per_term_process_gradient_norm": {k: v*coefficients[k] for k,v in term_gradients.items()},
                               "per_term_mean_return": {k: float((weights*v).sum(0).mean().detach())*coefficients[k] for k,v in terms.items()}}
                if name == "A_current":
                    torch.testing.assert_close(p, process, rtol=2e-5, atol=2e-5)
                    torch.testing.assert_close(td, targets, rtol=2e-5, atol=2e-5)
            active = torch.stack([row["hard_active"] for row in trace])
            states = torch.stack([row["state"] for row in trace])[active].detach()
            motors = torch.stack([row["motor"] for row in trace])[active].detach()
            distributions = terms_summary({k: v[active].detach().cpu().numpy() for k,v in terms.items()},
                                          {"state": states.cpu().numpy(), "motor": motors.cpu().numpy()})
            _, clearance, lateral = bank.wheel_contact(states)
            distributions["lateral_m_s"] = distribution(lateral.cpu().numpy())
            distributions["soft_contact"] = distribution(wheel_soft_contact(
                clearance, REWARD_CONFIG.contact_height, REWARD_CONFIG.contact_softness).cpu().numpy())
            trace_stats = []
            for t, row in enumerate(trace):
                mask = row["hard_active"]
                state = row["state"][mask].detach()
                velocities = {
                    "base_linear_m_s": state[:, 7:10], "base_angular_rad_s": state[:, 10:13],
                    "leg_rad_s": state[:, QD][:, bank.legs], "wheel_rad_s": state[:, QD][:, bank.wheels],
                    "arm_rad_s": state[:, QD][:, bank.arms], "ball_m_s": state[:, BALL_VEL],
                }
                trace_stats.append({
                    "step": t + 1, "active_rows": int(mask.sum()), "all_finite": bool(torch.isfinite(state).all()),
                    "mean_survival": float(row["survival"].detach().mean()),
                    "max_raw_abs": float(row["raw"][mask].detach().abs().max()) if len(state) else None,
                    "max_abs_speeds": {k: float(v.abs().max()) if len(v) else None for k, v in velocities.items()},
                    "terms": {k: distribution(v[t, mask].detach().cpu().numpy()) for k, v in terms.items()} if len(state) else {},
                    "critic_output": distribution(row["value"][mask].detach().cpu().numpy()) if len(state) else None,
                })
            return {"checkpoint": str(checkpoint), "block": saved["blocks"], "indices": indices.tolist(),
                    "return_modes": modes, "term_distribution": distributions, "step_statistics": trace_stats}
        finally:
            lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--previous-best", type=Path)
    parser.add_argument("--historical-best", type=Path)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Full Replay checkpoint for H32 diagnostic")
    parser.add_argument("--imagined-only", action="store_true")
    parser.add_argument("--trained-only", action="store_true", help="Only audit the supplied trained policy")
    parser.add_argument("--steps", type=int, default=11100)
    parser.add_argument("--micro", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", type=int, nargs="+", default=[10, 12, 14, 16])
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {}
    if not args.imagined_only:
        catalog = balanced_layouts(args.clean, "validation", 1, 731)
        for name, weights, residual, legacy in (
            ("successful_controller", None, True, False), ("legacy_random", None, False, True),
            ("previous_failed_best", args.previous_best, False, True), ("historical_best", args.historical_best, False, True),
            ("new_initial", args.initial, False, False), ("new_trained", args.trained, False, False),
        ):
            if args.trained_only and name != "new_trained":
                continue
            if weights is None and name not in ("successful_controller", "legacy_random"):
                continue
            result[name] = physical_probe(args, name, catalog, weights, residual=residual, legacy=legacy)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.checkpoint:
        result["imagined"] = imagined_probe(args)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
