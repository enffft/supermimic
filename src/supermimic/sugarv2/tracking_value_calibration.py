"""One-time calibration against complete, valid real task segments."""

from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.command_latent import TeacherControl
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.tracking_imagination import (
    ImaginationState,
    TrackingImagination,
    execute_teacher,
    lambda_returns,
)
from supermimic.sugarv2.tracking_model_learning import GAMMA, optimizer_step
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward, return_upper_bound
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, valid_state


@torch.no_grad()
def real_returns(
    args, original, actor, model, reward_config, bank_on, contact_labels, rows, output
):
    """Use exact online rewards; discard invalid/censored segments, stop at switch."""
    device = next(model.parameters()).device
    lane = original.open([Path(row["path"]) for row in rows], output, args.cpus, with_tables=False)
    lane.bank.reference_gripper = True
    bank = bank_on(lane.bank, device)
    reward = ReferenceTrackingReward(lane, reward_config)
    imagined_reward = ReferenceTrackingReward(lane, reward_config)
    imagined_reward.bank = bank
    imagination = TrackingImagination(bank, actor, model, imagined_reward)
    controller = TeacherControl(actor, None, lane.bank.execution_spec, lane.count)
    monitor = PhysicsMonitor(lane)
    alive = torch.ones(lane.count, dtype=torch.bool)
    buffers = [[] for _ in rows]
    complete = [[] for _ in rows]
    invalid = 0
    try:
        for step in range(args.eval_steps):
            state, previous = lane.state(), lane.last.clone()
            clip, frame, gate = lane.reference.clone(), lane.frame.clone(), lane.gate.clone()
            contacts = contact_labels(lane, lane.bank.target(clip, gate))
            history, task, command, future = controller.condition(
                lane.bank, state, previous, clip, frame, gate
            )
            history, task, command, future = (
                v.to(device) for v in (history, task, command, future)
            )
            raw = actor(history, task, command, future)
            motor = execute_teacher(
                actor, bank, raw, clip.to(device), frame.to(device), gate.to(device)
            ).cpu()
            current = ImaginationState(
                *(
                    v.to(device)
                    for v in (
                        state,
                        previous,
                        contacts,
                        history,
                        gate,
                        frame,
                        reward.cleared,
                        reward.touched_basket,
                    )
                )
            )
            features = imagination.critic_features(current, task, command, future).cpu()
            pre_valid = valid_state(state, lane.qpos, lane.qvel) & motor.isfinite().all(-1)
            pre_valid &= (motor.abs() <= 1.000001).all(-1) & previous.isfinite().all(-1)
            before = monitor.before()
            following, reward_frame, done, switch, events, _ = lane.step(motor)
            stationary = reward_frame <= frame
            for wait in (lane.grasp_wait_step, lane.basket_wait_step):
                if wait is not None:
                    stationary |= wait.frozen
            values, _ = reward(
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
            warning, reset = monitor.after(before)
            valid = (
                valid_state(following, lane.qpos, lane.qvel)
                & values.isfinite()
                & features.isfinite().all(-1)
            )
            valid &= pre_valid & ~warning & ~reset
            for i in alive.nonzero(as_tuple=True)[0].tolist():
                if not valid[i]:
                    buffers[i].clear()
                    alive[i] = False
                    invalid += 1
                    continue
                buffers[i].append((features[i].clone(), float(values[i])))
                if done[i] or switch[i]:
                    x, r = zip(*buffers[i], strict=True)
                    returns = np.empty(len(r), np.float32)
                    carry = 0.0
                    for j in reversed(range(len(r))):
                        carry = r[j] + GAMMA * carry
                        returns[j] = carry
                    complete[i].append((torch.stack(x), torch.from_numpy(returns)))
                    buffers[i].clear()
                if done[i]:
                    alive[i] = False
            if not alive.any():
                break
        return complete, {
            "steps": step + 1,
            "invalid_lanes": invalid,
            "censored_steps": sum(map(len, buffers)),
            "segments_per_scene": [len(x) for x in complete],
            "samples_per_scene": [sum(len(x) for x, _ in items) for items in complete],
        }
    finally:
        lane.close()


def calibrate_critic(args, original, learner, reward_config, bank_on, contact_labels):
    # Disjoint training layouts for fitting and validation. Never use the
    # development or reserved split to calibrate critic parameters.
    rows = balanced_layouts(args.clean, "train", 4, args.seed + 319)
    fit_ids = [i for i in range(len(rows)) if i % 4 != 3]
    validation_ids = [i for i in range(len(rows)) if i % 4 == 3]
    segments, audit = real_returns(
        args,
        original,
        learner.actor,
        learner.model,
        reward_config,
        bank_on,
        contact_labels,
        rows,
        args.output / "calibration_scene.xml",
    )

    def data(indices):
        pairs = [pair for i in indices for pair in segments[i]]
        if not pairs:
            raise RuntimeError("No complete valid real-return segments for critic calibration")
        return tuple(torch.cat(values).to(learner.device) for values in zip(*pairs, strict=True))

    x, y = data(fit_ids)
    vx, vy = data(validation_ids)
    critic, optimizer = learner.critic, learner.optimizers["critic"]
    upper = return_upper_bound(reward_config, GAMMA)

    @torch.no_grad()
    def validation():
        pred = critic(vx).squeeze(-1)
        return {
            "value_mean": float(pred.mean()),
            "return_mean": float(vy.mean()),
            "bias": float((pred - vy).mean()),
            "mae": float((pred - vy).abs().mean()),
            "rmse": float((pred - vy).square().mean().sqrt()),
            "above_upper": float((pred > upper + 1e-4).float().mean()),
        }

    initial_hash = sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in critic.parameters())
    ).hexdigest()
    initial_optimizer_states = len(optimizer.state)
    initial_target_matches = all(
        torch.equal(a, b)
        for a, b in zip(critic.parameters(), learner.target.parameters(), strict=True)
    )
    before = validation()
    history = []
    best_loss = before["rmse"]
    best = None
    updates = 0
    for epoch in range(30):
        for idx in torch.randperm(len(x), device=x.device).split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = (critic(x[idx]).squeeze(-1) - y[idx]).square().mean()
            loss.backward()
            optimizer_step(optimizer, critic.parameters())
            updates += 1
        metrics = validation()
        history.append({"epoch": epoch + 1, **metrics})
        if metrics["rmse"] < best_loss:
            best_loss = metrics["rmse"]
            best = (
                deepcopy(critic.state_dict()),
                deepcopy(optimizer.state_dict()),
                metrics,
                epoch + 1,
            )
    if best is None:
        raise RuntimeError(
            "Real-return critic calibration failed to improve independent validation"
        )
    critic.load_state_dict(best[0])
    optimizer.load_state_dict(best[1])
    learner.target.load_state_dict(critic.state_dict())
    return {
        "return_upper_bound": upper,
        "fresh_critic_sha256": initial_hash,
        "initial_optimizer_states": initial_optimizer_states,
        "initial_target_matches_critic": initial_target_matches,
        "fit_layouts": [rows[i]["episode_id"] for i in fit_ids],
        "validation_layouts": [rows[i]["episode_id"] for i in validation_ids],
        "real_segments": audit,
        "fit_samples": len(x),
        "validation_samples": len(vx),
        "before": before,
        "after": best[2],
        "selected_epoch": best[3],
        "optimizer_updates": updates,
        "history": history,
    }


def calibration_gradient_probe(learner, replay):
    """Measure the actual initial Actor objective before enabling learning."""
    seed, indices = replay.sample_actor(
        32, replay.actor_candidates(), torch.Generator().manual_seed(731), indices=True
    )
    seed = {key: value.to(learner.device) for key, value in seed.items()}
    learner.model.requires_grad_(False)
    parameters = tuple(learner.actor.parameters())
    try:
        details = []
        probe = copy(learner.imagination)
        probe.step_fn = probe.step
        probe.return_fn = lambda_returns
        process, terminal, _, targets, _ = probe.rollout(
            seed, learner.target, 32, GAMMA, 0.95, details=details
        )
        core_keys = (
            "base_xy_tracking",
            "base_height_tracking",
            "base_orientation",
            "leg_position",
            "arm_position",
        )
        core = sum(
            GAMMA**i
            * d["survival"]
            * torch.where(d["hard_active"], sum(d["terms"][k] for k in core_keys), 0.0)
            for i, d in enumerate(details)
        ).mean()

        def gradient(obj):
            gradients = torch.autograd.grad(
                obj, parameters, retain_graph=True, allow_unused=True
            )
            return torch.cat(
                [
                    (torch.zeros_like(parameter) if gradient is None else gradient).detach().flatten()
                    for parameter, gradient in zip(parameters, gradients, strict=True)
                ]
            ).double()

        p, b, c = (gradient(obj) for obj in (process, terminal, core))
        return {
            "indices": indices.tolist(),
            "process": float(process.detach()),
            "bootstrap": float(terminal.detach()),
            "process_gradient_norm": float(p.norm()),
            "bootstrap_gradient_norm": float(b.norm()),
            "core_gradient_norm": float(c.norm()),
            "process_core_cosine": float(torch.nn.functional.cosine_similarity(p, c, dim=0)),
            "full_core_cosine": float(torch.nn.functional.cosine_similarity(p + b, c, dim=0)),
            "td_target_mean": float(targets.mean()),
            "td_target_max": float(targets.max()),
        }
    finally:
        learner.model.requires_grad_(True)
