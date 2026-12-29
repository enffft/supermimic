"""Score retained trajectories and verify V9 phase tracking without optimizer updates."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

from reference_source import TOOL_DIR, aligned_source

HORIZON = 32
DT = .02
GAMMA = .99


def config(name):
    return json.loads((TOOL_DIR / f"reference_tracking{name}_config.json").read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, list(dict.fromkeys(key for row in rows for key in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def offline(args):
    from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows, WINDOW_LOSSES, body_losses, motion_features
    from go2w_supermimic.core.reference_tracking import (
        ReferenceBank, tracking_reward, reference_error_step, tracking_regularizers,
        REL_POSE,
    )

    old, huber, new = config(""), config("_huber"), config("_phase_invariant")
    v8, v9 = [torch.load(args.audit / f"{name}.pt", weights_only=True) for name in ("v8", "v9")]
    constants = v9["constants"]
    default = constants["default_q"].to(args.device)
    bank = ReferenceBank.load(args.bank, default, args.device)
    matcher = PhaseWindows(bank, new, DT)
    discount = GAMMA ** matcher.frames
    coefficients = discount.new_tensor([new["weights"][name] for name in WINDOW_LOSSES])
    rows, sensitivity = [], []

    def rates(state, target, error):
        body, _ = body_losses(state, target, error, new)
        return 1. - sum(new["weights"][key] * value for key, value in body.items())

    def score(state, ref, pose, origin, error, centers, contact, ids, anchors, valid, reg=0.):
        old_rate, _ = tracking_reward(state.flatten(0, 1), pose.flatten(0, 1),
                                      origin.expand_as(pose).flatten(0, 1), ref.flatten(0, 1), default,
                                      wheel_centers=centers.flatten(0, 1),
                                      contact_probability=contact.flatten(0, 1), config=old)
        old_rate = old_rate.reshape_as(valid)
        huber_rate, _ = tracking_reward(state, pose, origin, ref, default, wheel_centers=centers,
                                        contact_probability=contact, config=huber, reference_error=error)
        weights = discount * valid.cumprod(-1)
        costs, phase = matcher.loss(motion_features(state), ids, anchors, weights)
        total = weights.sum().clamp_min(1.)
        body = rates(state, ref, error)
        body_sum = ((body - reg) * weights).sum()
        return dict(exponential_rate=float((old_rate * weights).sum() / total),
                    huber_rate=float(((huber_rate - reg) * weights).sum() / total),
                    phase_invariant_rate=float((body_sum - (costs * coefficients).sum()) / total),
                    body_rate=float(body_sum / total),
                    valid_discounted_frames=float(total),
                    **{k: float(v / total) for k, v in zip(WINDOW_LOSSES, costs.sum(0))}), phase

    start, end = 60, 240
    anchors = torch.arange(start + 1, end - HORIZON + 2, device=args.device)

    def windows(x, starts):
        return x[starts[:, None] + matcher.frames]

    for label, raw in (("V8", v8), ("V9", v9), ("V9_real_stand", v9)):
        for i in range(0, 26, 2):
            cmd = raw["command"][i]
            if cmd[1:].abs().max() == 0 and cmd[0] != 0:
                continue
            columns = slice(0, 2) if label == "V9_real_stand" else slice(i, i + 2)
            data = raw["data"]
            idx = bank.lookup(cmd)
            sequence = bank.data[idx, :end + 1]
            delta = data["delta"][:end, columns].to(args.device)
            error = torch.zeros_like(delta[0])
            errors = []
            for t in range(end):
                error = reference_error_step(error, delta[t], sequence[t:t + 1], sequence[t + 1:t + 2], DT, new["reference_error_tau"])
                errors.append(error)
            errors = torch.stack(errors)
            batch_ids = torch.full_like(anchors, idx).repeat_interleave(2)
            batch_anchors = anchors.repeat_interleave(2)
            reference = windows(sequence, anchors).repeat_interleave(2, 0)

            def real_windows(series):
                # [windows, time, env, ...] -> [windows*env, time, ...]
                sampled = windows(series.to(args.device), anchors - 1)
                return sampled.transpose(1, 2).flatten(0, 1)

            state = real_windows(data["next_state"][:end, columns])
            pose = real_windows(data["next_pose"][:end, columns])
            valid = real_windows(data["valid"][:end, columns])
            centers = real_windows(data["centers"][:end, columns])
            contact = real_windows(data["contact"][:end, columns])
            origin = raw["origin"][columns].to(args.device).repeat(len(anchors), 1)[:, None]
            reg = tracking_regularizers(state, real_windows(data["action"][:end, columns]),
                                        real_windows(data["previous"][:end, columns]),
                                        default.to(args.device), constants["limits"].to(args.device))
            reg = sum(new["regularization"][k] * v for k, v in reg.items())
            values, phase = score(state, reference, pose, origin, real_windows(errors), centers, contact,
                                  batch_ids, batch_anchors, valid, reg)
            phase = phase.reshape(-1, 2)
            rows.append(dict(kind="physical", policy=label, vx=float(cmd[0]), vy=float(cmd[1]), wz=float(cmd[2]),
                             adjacent_phase_jump_fraction=float((phase.diff(dim=0).abs() > 2).float().mean()),
                             mean_abs_phase_shift_frames=float((phase - anchors[:, None]).abs().float().mean()),
                             **values))
    for axis, speeds in ((1, (.05, .10, .20)), (2, (.10, .20, .40))):
        for speed in (-s for s in speeds):
            sensitivity.extend(synthetic_phase(axis, speed, bank, matcher, score, args.device))
        for speed in speeds:
            sensitivity.extend(synthetic_phase(axis, speed, bank, matcher, score, args.device))

    # Velocity, joint amplitude, and joint direction vary independently from
    # the synthetic reference. SE(2) follows altered per-step body increments.
    for axis, speed in ((1, .01), (1, .02), (1, .05), (1, .20), (2, .01), (2, .05), (2, .10), (2, .40), (0, 0.)):
        cmd = torch.zeros(3, device=args.device)
        cmd[axis] = speed
        idx = bank.lookup(cmd)
        frame = torch.tensor([100], device=args.device)
        ids = torch.tensor([idx], device=args.device)
        target = bank.sequence(ids, frame, HORIZON)
        before = bank.sequence(ids, frame - 1, HORIZON)
        reference = synthetic_state(target)
        pose, origin = target[..., REL_POSE], torch.zeros_like(target[..., REL_POSE])
        center = reference[..., 10:22].mean(-2, keepdim=True)
        cases = []
        for ratio in (0., .25, .50, .75, 1.):
            cases.extend((kind, ratio, ratio if kind != "joint" else 1.,
                          ratio if kind != "velocity" else 1., 0.) for kind in ("joint", "velocity", "joint_and_velocity"))
        cases.extend([
            ("reverse_velocity", -1., -1., 1., 0.),
            ("reverse_joint_motion", -1., 1., -1., 0.),
            ("wrong_axis", 1., 1., 1., 1.), ("wrong_axis", 2., 1., 1., 2.),
            ("large_joint_offset", .6, 1., 1., 0.), ("large_joint_offset", 1.2, 1., 1., 0.),
            ("joint_jitter", .03, 1., 1., 0.), ("joint_jitter", .06, 1., 1., 0.),
            ("nominal_stand", 0., 0., 0., 0.),
        ])
        stand_ids = torch.tensor([bank.lookup(torch.zeros(3))], device=args.device)
        standing = synthetic_state(bank.sequence(stand_ids, frame, HORIZON))
        for kind, ratio, v_ratio, q_ratio, cross in cases:
            from go2w_supermimic.core.bridge import pose_delta

            state = reference.clone()
            state[..., (4, 5, 9)[axis]] *= v_ratio
            state[..., 4] += cross
            state[..., 10:22] = center + (reference[..., 10:22] - center) * q_ratio
            if kind == "nominal_stand":
                state = standing.clone()
            elif kind == "large_joint_offset":
                state[..., 10:22] += ratio
            elif kind == "joint_jitter":
                state[..., 10:22] += ratio * (-1.) ** matcher.frames[:, None]
            tracker = torch.zeros_like(pose[:, 0])
            errors = []
            for t in range(HORIZON):
                delta = pose_delta(before[:, t, REL_POSE], pose[:, t]) * v_ratio
                delta[:, 0] += cross * DT
                tracker = reference_error_step(tracker, delta, before[:, t], target[:, t], DT, new["reference_error_tau"])
                errors.append(tracker)
            # Perturbed synthetic labels carry only the new state losses. No
            # contact, wheel center or action is inferred from the perturbation.
            state.requires_grad_()
            se2 = torch.stack(errors, 1)
            body = rates(state, target, se2)
            costs, phase = matcher.loss(motion_features(state), ids, frame, discount[None])
            aggregate = ((body * discount).sum() - (costs * coefficients).sum()) / discount.sum()
            gradient = torch.autograd.grad(aggregate, state)[0]
            rows.append(dict(kind=kind, vx=float(cmd[0]), vy=float(cmd[1]), wz=float(cmd[2]),
                             ratio=ratio, phase_invariant_rate=float(aggregate.detach()),
                             velocity_gradient_l2=float(gradient[..., 4:10].norm()),
                             joint_gradient_l2=float(gradient[..., 10:22].norm()),
                             **{k: float(v.detach() / discount.sum()) for k, v in zip(WINDOW_LOSSES, costs[0])}))
    # Probe the start/stop envelope and the score for early failure using
    # isolated physical-unit velocity errors. No synthetic transition is replayed.
    from go2w_supermimic.core.reference_tracking import BASE_LIN, COMMAND, failure_cost

    for target_speed in (0., .001, .01, .02, .05, .20):
        ref = bank.data[bank.lookup(torch.zeros(3)), 0].clone().expand(4, -1).clone()
        ref[:, COMMAND][:, 1] = target_speed
        ref[:, BASE_LIN][:, 1] = target_speed
        state = synthetic_state(ref)
        state[:, 5] = state.new_tensor([0., -.05, -.20, -2.])
        state.requires_grad_()
        body = rates(state, ref, state.new_zeros((len(state), 3)))
        g = torch.autograd.grad(body.sum(), state)[0]
        discounted = discount.sum() * DT
        end_cost = failure_cost(new, torch.tensor([HORIZON - 1], device=args.device), GAMMA)[0] * DT
        for row, gx, actual in zip(body.detach(), g[:, 5], state[:, 5].detach()):
            rows.append(dict(kind="start_stop_and_failure_probe", vx=0., vy=target_speed, wz=0.,
                             ratio=float(actual), phase_invariant_rate=float(row),
                             velocity_gradient_l2=float(gx.abs()),
                             h32_constant_error_return=float(row * discounted),
                             h32_immediate_failure_return=float(-end_cost)))
    write_csv(args.output / "phase_invariant_reward_comparison.csv", rows)
    write_csv(args.output / "phase_invariant_sensitivity.csv", sensitivity)


def synthetic_state(reference):
    from go2w_supermimic.core.reference_tracking import BASE_ANG, BASE_LIN, HEIGHT, LEG_Q, LEG_QD, WHEEL_QD

    gravity = torch.zeros_like(reference[..., BASE_LIN])
    gravity[..., 2] = -1.
    return torch.cat((reference[..., HEIGHT:HEIGHT + 1], gravity, reference[..., BASE_LIN],
                      reference[..., BASE_ANG], reference[..., LEG_Q], reference[..., LEG_QD],
                      reference[..., WHEEL_QD]), -1)


def synthetic_phase(axis, speed, bank, matcher, score, device):
    from go2w_supermimic.core.reference_tracking import CONTACT, LEG_Q, LEG_QD, REL_POSE, WHEEL_CENTER, WHEEL_QD

    cmd = torch.zeros(3, device=device)
    cmd[axis] = speed
    ids = torch.tensor([bank.lookup(cmd)], device=device)
    anchors = torch.arange(75, 185, 3, device=device)
    ids = ids.expand_as(anchors)
    rows = []
    contacts = bank.data[ids[0], :, CONTACT]
    bits = (contacts * contacts.new_tensor([1, 2, 4, 8])).sum(-1)
    entries = ((bits[1:] != bits[:-1]) & ((bits[1:] == 6) | (bits[1:] == 9))).nonzero()[:, 0] + 1
    entries = entries[(entries >= 60) & (entries < 220)]
    paired = bits[entries[:-1]] != bits[entries[1:]]
    pairs = entries[:-1][paired]
    changes = entries.diff()[paired]
    for label, offset in [("sync", 0.)] + [("offset", s) for s in (-15., -10., -5., -2.5, 2.5, 5., 10., 15.)] + [("opposite_support", 0.)]:
        if label == "opposite_support":
            starts = pairs
            shift = changes.float()
        else:
            starts = anchors
            shift = torch.full_like(anchors, offset, dtype=torch.float32)
        ids = ids[0].expand_as(starts)
        target = bank.sequence(ids, starts, HORIZON)
        pose = target[..., REL_POSE]
        origin = torch.zeros_like(pose)
        valid = torch.ones_like(pose[..., 0], dtype=torch.bool)
        whole = shift.floor().long()
        early = bank.sequence(ids, starts + whole, HORIZON)
        late = bank.sequence(ids, starts + whole + 1, HORIZON)
        moved = early.lerp(late, (shift % 1.)[:, None, None])
        actual = target.clone()
        for feature in (LEG_Q, LEG_QD, WHEEL_QD, WHEEL_CENTER):
            actual[..., feature] = moved[..., feature]
        values, phase = score(synthetic_state(actual), target, pose, origin, origin,
                              actual[..., WHEEL_CENTER].unflatten(-1, (4, 3)), early[..., CONTACT],
                              ids, starts, valid)
        rows.append(dict(vy=float(cmd[1]), wz=float(cmd[2]), kind=label,
                         shift_seconds=float(shift.mean() * DT), maximum_shift_seconds=float(shift.max() * DT),
                         mean_phase_shift_frames=float((phase - starts).float().mean()), **values))
    return rows


def frozen_diagnostics(args):
    from go2w_supermimic.core.imagine import lambda_returns, make_imagined_step, rollout
    from go2w_supermimic.core.motion_estimator import actor_features
    from go2w_supermimic.core.phase_invariant_tracking import (
        PhaseWindows, PhysicalPhaseWindows, WINDOW_LOSSES, body_losses, motion_features,
    )
    from go2w_supermimic.core.policy import Network, StatefulActor
    from go2w_supermimic.core.precision_optimization import (
        load_config, motion_error_step, reset_motion_error_for_command, symmetry_samples,
    )
    from go2w_supermimic.core.reference_tracking import (
        ReferenceBank, BASE_LIN, failure_cost, tracking_reward, tracking_regularizers, dual_huber,
        reference_error_step,
    )
    from go2w_supermimic.core.terrain import TerrainField
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
    from go2w_supermimic.core.training_acceleration import compile_kernel, critic_loss, set_precision
    from go2w_supermimic.core.training_accumulation import observation_noise

    set_precision("fp32", args.device)
    torch.manual_seed(306)
    raw = torch.load(args.audit / "v9.pt", weights_only=True, map_location=args.device)
    data = raw["data"]
    ckpt = torch.load(raw["checkpoint"], weights_only=True, map_location=args.device)
    constants = raw["constants"]
    old = ckpt["reference_tracking_config"]
    expert = args.expert_config is not None
    new = json.loads(args.expert_config.read_text()) if expert else config("_phase_invariant")
    precision = load_config(TOOL_DIR / "precision_post_training_config.json")
    constants.update(reference_gamma=GAMMA, precision_optimization=precision)
    bank = ReferenceBank.load(args.bank, constants["default_q"], args.device)
    bank.configure_episodes(new, "C" if expert else "A", HORIZON, DT)
    matcher = PhaseWindows(bank, new, DT, compile_search=args.mode == "gpu")
    field = TerrainField(torch.zeros((2, 2), device=args.device), (-100., -100.), 200.)
    adapter = StatefulActor(ckpt, args.device)
    actor = adapter.policy.actor
    estimator = adapter.policy.estimator.eval().requires_grad_(False)
    model = TerrainWorldModel.from_checkpoint(ckpt["world_model"]).to(args.device).eval().requires_grad_(False)
    old_state = ckpt["target_critic"]
    old_width = old_state["net.0.weight"].shape[1]
    old_target = Network(old_width, 1, (256, 128, 64)).to(args.device)
    old_target.load_state_dict(old_state)
    old_target.eval().requires_grad_(False)
    new_target = Network(old_width - 2, 1, (256, 128, 64)).to(args.device).eval().requires_grad_(False)
    order = raw["order"]
    parameters = tuple(actor.parameters())
    original = tuple(p.detach().clone() for p in parameters)

    precision_error = []
    error = torch.zeros_like(data["pose"][0])
    last_command = torch.zeros_like(data["command"][0])
    for t, command in enumerate(data["command"]):
        error = reset_motion_error_for_command(error, command, last_command, precision)
        precision_error.append(error)
        error, _ = motion_error_step(error, data["pose"][t], data["delta"][t], command, DT, precision)
        last_command = command
    precision_error = torch.stack(precision_error)
    if expert:
        # The retained trajectory's IDs refer to a different bank. Restrict
        # the audit to exact nominal commands available in this bank.
        remapped = [bank.lookup_table.get(tuple(command.tolist()), -1) for command in raw["command"].cpu()]
        matched_ids = torch.tensor(remapped, device=args.device)
        safe_ids = matched_ids.clamp_min(0)
        frames = raw["starts"].clone()
        references = bank.sequence(safe_ids, frames, len(data["delta"]) + 1)
        expert_errors, fixed_errors = [], []
        error = torch.zeros_like(data["delta"][0])
        fixed_error = torch.zeros_like(error)
        for t in range(len(data["delta"])):
            expert_errors.append(error)
            fixed_errors.append(fixed_error)
            error = reference_error_step(error, data["delta"][t], references[:, t], references[:, t+1],
                                         DT, new["reference_error_tau"], ideal_command=True)
            fixed_error = reference_error_step(fixed_error, data["delta"][t], references[:, t], references[:, t+1],
                                               DT, old["reference_error_tau"])
        expert_errors = torch.stack(expert_errors)
        fixed_errors = torch.stack(fixed_errors)

    def make_seed(t, cols):
        ids = (matched_ids if expert else raw["ids"])[cols]
        frame = raw["starts"][cols] + t
        seed = {k: data[k][t, cols].clone() for k in
                ("state", "previous", "history", "context", "bias", "recurrent", "reference_error", "command")}
        seed.update(world_pose=data["pose"][t, cols], motion_error=precision_error[t, cols],
                    reference_origin_pose=raw["ref_origin"][cols], reference_id=ids[:, None],
                    reference_frame=frame[:, None], reference_nominal=bank.commands[ids],
                    reference=bank.sequence(ids, frame, HORIZON + 1),
                    reference_remaining=(bank.end_frame[ids] - frame + 1)[:, None])
        return seed

    def common(seed, cfg, critic, noise, step=None):
        return rollout(model, actor, critic, seed, cfg, {}, order, horizon=HORIZON, dt=DT,
                       gamma=GAMMA, field=field, step_fn=step, noise_draws=noise, estimator=estimator)

    def flat_grad(value):
        grad = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
        return torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                          for p, g in zip(parameters, grad)]).detach()

    phase_constants = dict(constants, reference_tracking=new, phase_windows=matcher)
    if args.mode == "gpu":
        if torch.device(args.device).type != "cuda":
            raise ValueError("The full-scale test requires CUDA")
        columns = torch.tensor([26, 27, 28, 29, 30, 31, 32, 33], device=args.device).repeat(512)
        times = torch.zeros_like(columns)
        seed = make_seed(times, columns)
        noise = observation_noise(seed["state"], HORIZON, wheel_noise=True)
        step = compile_kernel(make_imagined_step(model, actor, phase_constants, {}, order, dt=DT,
                                                 field=field, estimator=estimator),
                              preserve_eager_rounding=model.structured_dynamics)
        new_target._share_rollout_inputs = True
        new_target._lambda_returns = compile_kernel(lambda_returns)
        critic_kernel = compile_kernel(critic_loss)
        torch.cuda.reset_peak_memory_stats()
        compiled_start_mem = torch.cuda.memory_allocated()
        started = time.perf_counter()
        results, timings = [], []
        for offset in range(0, 4096, 1024):
            micro_start = time.perf_counter()
            part = slice(offset, offset + 1024)
            micro = {k: v[part] for k, v in seed.items()}
            with torch.enable_grad():
                loss, inputs, returns = common(micro, phase_constants, new_target,
                                                tuple(x[:, part] for x in noise), step)
                grad = torch.autograd.grad(loss, parameters)
            subset = torch.arange(1024, device=args.device)
            value_loss = critic_kernel(new_target, inputs.flatten(0, 1), returns.flatten(0, 1), subset)
            rss = torch.stack((loss.detach(), torch.linalg.vector_norm(torch.cat([g.flatten() for g in grad])),
                               value_loss.detach()))
            assert bool(rss.isfinite().all())
            results.append(rss.tolist())
            timings.append(time.perf_counter() - micro_start)
            if offset == 0:
                compiled_loss = loss.detach()
                compiled_gradient = torch.cat([g.flatten() for g in grad])
                compiled_returns = returns
            del grad, loss, inputs, returns, value_loss
        torch.cuda.synchronize()
        batch_seconds = time.perf_counter() - started
        compiled_peak = torch.cuda.max_memory_allocated() / 2**20
        compiled_reserved = torch.cuda.max_memory_reserved() / 2**20
        # The same saved real anchors, same 1024 shape, same RNG draws.
        eager_matcher = PhaseWindows(bank, new, DT)
        eager_cfg = dict(phase_constants, phase_windows=eager_matcher)
        part = slice(0, 1024)
        micro = {k: v[part] for k, v in seed.items()}
        eager_loss, _, eager_returns = common(micro, eager_cfg, new_target, tuple(x[:, part] for x in noise))
        eager_gradient = torch.cat([g.flatten() for g in torch.autograd.grad(eager_loss, parameters)])
        gradient_relative_l2 = float((eager_gradient - compiled_gradient).norm() / eager_gradient.norm())
        torch.testing.assert_close(compiled_loss, eager_loss, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(compiled_returns, eager_returns, atol=2e-5, rtol=1e-4)
        if gradient_relative_l2 > 2e-3:
            raise AssertionError(f"Compiled H32 gradient differs from Eager by {gradient_relative_l2:.4g}")
        eager_loss_absolute_difference = float((compiled_loss - eager_loss.detach()).abs())
        del eager_loss, eager_returns, eager_gradient
        # 2048 physical histories scored through the production GPU monitor.
        # Tile measured histories for a shape test, without changing the original data.
        env_cols = torch.tensor([2, 4, 10, 12, 14, 16, 22, 24], device=args.device).repeat(256)
        monitor = PhysicalPhaseWindows(matcher, len(env_cols), GAMMA, 1024)
        env_ids = raw["ids"][env_cols]
        for t in range(60, 60 + HORIZON):
            monitor.append(data["next_state"][t, env_cols], env_ids, raw["starts"][env_cols] + t, data["valid"][t, env_cols])
        real_score = monitor.report()
        assert real_score["physical_windows"] == 2048
        old_target._share_rollout_inputs = True
        old_target._lambda_returns = new_target._lambda_returns
        old_cfg = dict(constants, reference_tracking=old)
        old_step = compile_kernel(make_imagined_step(model, actor, old_cfg, {}, order, dt=DT, field=field,
                                                     estimator=estimator),
                                  preserve_eager_rounding=model.structured_dynamics)
        old_micro = {k: v for k, v in micro.items() if k != "reference_nominal"}
        baseline_times = []
        old_peak_growth = None
        for _ in range(2):
            torch.cuda.reset_peak_memory_stats()
            start_mem = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            old_loss, old_inputs, old_returns = common(old_micro, old_cfg, old_target,
                                                       tuple(x[:, part] for x in noise), old_step)
            old_grads = torch.autograd.grad(old_loss, parameters)
            value_loss = critic_kernel(old_target, old_inputs.flatten(0, 1), old_returns.flatten(0, 1), subset)
            torch.cuda.synchronize()
            old_peak_growth = (torch.cuda.max_memory_allocated() - start_mem) / 2**20
            baseline_times.append(time.perf_counter() - t0)
            assert bool(value_loss.isfinite())
            del old_loss, old_inputs, old_returns, old_grads, value_loss
        stats = dict(batch=4096, micro_batch=1024, horizon=HORIZON, fp32=True,
                     gpu=torch.cuda.get_device_name(), wall_seconds=batch_seconds, micro_batch_seconds=timings,
                     peak_memory_allocated_mib=compiled_peak, peak_memory_reserved_mib=compiled_reserved,
                     new_peak_growth_mib=compiled_peak - compiled_start_mem / 2**20,
                     huber_peak_growth_mib=old_peak_growth, huber_micro_batch_seconds=baseline_times,
                     eager_loss_absolute_difference=eager_loss_absolute_difference,
                     eager_gradient_relative_l2=gradient_relative_l2, physical_window_probe=real_score,
                     columns=["actor_loss", "gradient_norm", "critic_loss"], micro_batches=results)
        (args.output / "phase_gpu_validation.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(stats, flush=True)
    else:
        def cosine(a, b):
            return float(torch.nn.functional.cosine_similarity(a, b, dim=0))

        rows = []
        for axis, cols in (("vy", (26, 27)), ("wz", (28, 29))):
            cases = [("RSI", (0, 0), cols), ("ordinary_start", (0, 0), tuple(c + 4 for c in cols)),
                     ("closed_loop", (100, 100), tuple(c + 4 for c in cols))]
            low = (2, 4) if axis == "vy" else (14, 16)
            cases.extend([("low_speed_start", (0, 0), low), ("low_speed_closed_loop", (100, 100), low)])
            c = data["contact0"]
            measured = (c.sum(-1) == 2) & (c[..., 0] == c[..., 3]) & data["valid"]
            diagonal = []
            for sign in (-1, 1):
                present = measured[:195] & (raw["command"][:, 1 if axis == "vy" else 2] * sign > 0)
                present[:25] = False
                candidates = present.nonzero()
                if len(candidates):
                    diagonal.append(candidates[len(candidates) // 2])
            if diagonal:
                t, c = torch.stack(diagonal).T
                cases.append(("measured_diagonal", tuple(t.tolist()), tuple(c.tolist())))
            if expert:
                axis_index = 1 if axis == "vy" else 2
                starts = tuple(i for i in range(26) if remapped[i] >= 0 and raw["command"][i, axis_index] != 0)
                if not starts:
                    continue
                cases = [("ordinary_start", (0,) * len(starts), starts),
                         ("closed_loop", (100,) * len(starts), starts)]
            for case, ticks, indices in cases:
                times = torch.tensor(ticks, device=args.device)
                columns = torch.tensor(indices, device=args.device)
                seed = make_seed(times, columns)
                torch.manual_seed(306)
                noise = observation_noise(seed["state"], HORIZON, wheel_noise=True)
                sym, eligible = symmetry_samples(actor, actor_features(seed["history"], seed["recurrent"]),
                                                 seed["command"], None, precision)
                mirror = flat_grad(precision["symmetry"]["weight"] * (sym * eligible).sum() / eligible.sum().clamp_min(1))
                old_parts, old_bootstrap = None, None
                for kind, cfg, active in (("huber", old, False), ("phase_invariant", new, True)):
                    kin = dict(phase_constants) if active else dict(constants, reference_tracking=old)
                    current_seed = dict(seed) if active else {k: v for k, v in seed.items() if k != "reference_nominal"}
                    if expert:
                        current_seed["reference_error"] = (expert_errors if active else fixed_errors)[times, columns]
                    step = make_imagined_step(model, actor, kin, {}, order, DT, field=field, estimator=estimator)
                    states, terms, survivals, finals, masks = [], [], [], [], []
                    def traced(*a, **kw):
                        result = step(*a, **kw)
                        state, ref, ref_error = result[0], kw["reference_target"], result[-2]
                        left = kw["reference_remaining"]
                        if active:
                            local, axes = body_losses(state, ref, ref_error, cfg)
                        else:
                            prob = contacts[0]
                            _, local = tracking_reward(state, result[3], seed["reference_origin_pose"], ref,
                                                       constants["default_q"], contact_probability=prob,
                                                       config=cfg, reference_error=ref_error)
                            axes = dual_huber(state[:, 4:6] - ref[:, BASE_LIN][:, :2],
                                              cfg["huber_scales"]["horizontal_velocity"], cfg["fine_weight"]) * .5
                        if axis == "vy":
                            linear_weight = cfg["weights"]["base_linear_velocity"]
                            target_axis = linear_weight * axes[:, 1]
                            other = (linear_weight * local["base_linear_velocity"] - target_axis
                                     + cfg["weights"]["base_angular_velocity"] * local["base_angular_velocity"])
                        else:
                            target_axis = cfg["weights"]["base_angular_velocity"] * local["base_angular_velocity"]
                            other = cfg["weights"]["base_linear_velocity"] * local["base_linear_velocity"]
                        weighted = {k: v * cfg["weights"][k] for k, v in local.items()
                                    if k not in ("base_linear_velocity", "base_angular_velocity")}
                        regs = tracking_regularizers(state, result[1], a[1], constants["default_q"], constants["limits"])
                        weighted.update(target_axis=target_axis, non_target_axes=other,
                                        regularization=sum(cfg["regularization"][k] * v for k, v in regs.items()))
                        masks.append(left > 1)
                        states.append(state)
                        terms.append(weighted)
                        survivals.append(result[7])
                        weighted["failure"] = (1 - result[7]) * failure_cost(cfg, (left - 2).clamp_min(0), GAMMA)
                        expected = DT * torch.where(left > 1, 1. - sum(weighted.values()), 0.)
                        torch.testing.assert_close(result[6], expected, atol=3e-6, rtol=1e-5,
                                                   msg=lambda msg: f"{case} {kind}, remaining={left.tolist()}\n{msg}")
                        return result

                    contacts = []
                    def record(_model, _inputs, output):
                        contacts[:] = [output[:, :4].sigmoid()]

                    def value(inputs):
                        val = torch.zeros_like(inputs[..., :1]) if active else old_target(inputs)
                        if inputs.ndim == 2:
                            finals.append(val.squeeze(-1))
                        return val

                    hook = model.contact_head.register_forward_hook(record)
                    loss, _, _ = common(current_seed, kin, value, noise, traced)
                    hook.remove()
                    continuation = torch.stack(survivals).detach()
                    valid = torch.stack(masks)
                    alive = torch.cat((torch.ones_like(continuation[:1]), continuation.cumprod(0)))
                    discount = (GAMMA ** matcher.frames)[:, None]
                    weight = discount * alive[:-1] * valid
                    values = {k: DT * (torch.stack([x[k] for x in terms]) * weight).sum(0).mean()
                              for k in terms[0]}
                    if active:
                        window, matched = matcher.loss(motion_features(torch.stack(states, 1)), seed["reference_id"][:, 0],
                                                       seed["reference_frame"][:, 0] + 1, weight.T)
                        values.update({k: DT * cfg["weights"][k] * window[:, i].mean()
                                       for i, k in enumerate(WINDOW_LOSSES)})
                    else:
                        matched = seed["reference_frame"][:, 0] + 1
                        values["critic_bootstrap"] = -(GAMMA**HORIZON * alive[-1] * finals[0]).mean()
                    torch.testing.assert_close(sum(values.values()) - DT * weight.sum(0).mean(),
                                               loss, atol=3e-6, rtol=1e-5,
                                               msg=lambda msg: f"{case} {kind}\n{msg}")
                    gradients = {name: flat_grad(value) for name, value in values.items()}
                    if not active:
                        old_parts = gradients
                        old_bootstrap = gradients["critic_bootstrap"]
                    total = flat_grad(loss)
                    direct = total if active else total - old_bootstrap
                    rebuilt = sum(gradients.values())
                    torch.testing.assert_close(rebuilt, total, atol=8e-6, rtol=8e-4, msg=lambda message: f"{axis} {case} {kind}\n{message}")
                    gradients.update(direct_total=direct, mirror=mirror, total_with_mirror=total + mirror)
                    if active:
                        gradients.update(old_critic_bootstrap_probe=old_bootstrap,
                                         counterfactual_total_with_old_bootstrap=total + mirror + old_bootstrap)
                    for name, gradient in gradients.items():
                        src = old_parts.get(name)
                        rows.append(dict(axis=axis, case=case, objective=kind, term=name, weighted_norm=float(gradient.norm()),
                                         max_abs_parameter_gradient=float(gradient.abs().max()),
                                         fraction_above_element_clip=float((gradient.abs() > .1).float().mean()),
                                         cosine_to_direct_total=cosine(gradient, direct),
                                         cosine_to_target_axis=cosine(gradient, gradients["target_axis"]),
                                         cosine_to_old_term=cosine(gradient, src) if src is not None else None,
                                         audited_command_speeds=sorted(set(raw["command"][columns, 1 if axis == "vy" else 2].tolist())) if expert else None,
                                         mean_shift_frames=float((matched - seed["reference_frame"][:, 0] - 1).float().mean())))
        write_csv(args.output / "phase_invariant_gradient_analysis.csv", rows)
    for initial, current in zip(original, parameters):
        torch.testing.assert_close(initial, current, atol=0., rtol=0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "gradients", "gpu"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True, help="Directory containing retained v8.pt and v9.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expert-config", type=Path, help="Use this config and remap exact commands for the frozen gradient audit")
    args = parser.parse_args()
    if args.expert_config and args.mode != "gradients":
        parser.error("--expert-config is for the frozen gradient audit")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=True) as source:
        sys.path.insert(0, str(source))
        (offline if args.mode == "offline" else frozen_diagnostics)(args)
