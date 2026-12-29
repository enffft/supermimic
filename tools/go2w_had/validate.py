"""Check stock forward parity, causal reward and native SHAC gradients."""

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from .env import Environment, make_mjlab
from .physics import Go2WState, PhysicsState, RolloutPhysics
from .reference_tracking import CATEGORIES, ReferenceTracking
from .shac import SHAC, actor_objective, actor_returns, td_lambda
from .train import DEFAULT_CONFIG

FIELDS = [field.name for field in fields(PhysicsState)]
SPEEDS = (0, -5, 5, 40)


@torch.no_grad()
def stock(args):
    env, bridge, commands = make_mjlab(len(SPEEDS), 0, args.device, 20.0)
    try:
        env.reset(seed=17)
        decode = Go2WState(bridge)
        bank = ReferenceTracking(args.motion_bank, decode.default_q, env.step_dt, args.device)
        ids = torch.tensor([bank.id_from_tick[(0, i, 0)] for i in SPEEDS], device=args.device)
        commands.value[:] = bank.commands[ids]
        commands.value[0] = 0
        rng = torch.Generator(device=args.device).manual_seed(22)
        sample = bank.reset_sample(ids, rng)
        z, quat, leg, wheel, lin, ang, leg_v, wheel_v = sample.split((1, 4, 12, 4, 3, 3, 12, 4), -1)
        for _ in range(22):
            env.step(torch.zeros(4, 16, device=args.device))
        data = env.sim.data
        data.qpos[2:, decode.base_q[2:]] = torch.cat((z, quat), -1)[2:]
        data.qpos[2:, decode.leg_q] = leg[2:]
        data.qpos[2:, bridge.robot.indexing.joint_q_adr[bridge.wheels]] = wheel[2:]
        data.qvel[2:, decode.base_v] = torch.cat((lin, quat_apply_inverse(quat, ang)), -1)[2:]
        data.qvel[2:, decode.leg_v] = leg_v[2:]
        data.qvel[2:, decode.wheel_v] = wheel_v[2:]
        data.qacc_warmstart[2:] = 0.0
        snapshot = PhysicsState.capture(data)
        env.sim.forward()
        env.sim.sense()
        controls, forces = [], []
        original = env.sim.step

        def record_step():
            controls.append(data.ctrl.clone())
            original()
            forces.append(data.actuator_force.clone())

        env.sim.step = record_step
        q, v, actions = [], [], []
        for _ in range(32):
            action = torch.randn((4, 16), generator=rng, device=args.device) * 0.018
            action[:, 12:] += 0.035
            _, _, failed, truncated, _ = env.step(bridge.env_action(action))
            if (failed | truncated).any():
                raise AssertionError("A fixed-control parity case terminated early")
            q.append(data.qpos.clone())
            v.append(data.qvel.clone())
            actions.append(action)
        traces = {
            name: torch.stack(value).cpu().numpy()
            for name, value in zip(
                ("qpos", "qvel", "actions", "controls", "forces"),
                (q, v, actions, controls, forces),
                strict=True,
            )
        }
        traces.update({f"initial_{k}": v.cpu().numpy() for k, v in vars(snapshot).items()})
        np.savez_compressed(args.output / "stock.npz", **traces)
    finally:
        env.close()


@torch.no_grad()
def forward_parity(args):
    env, bridge, _ = make_mjlab(len(SPEEDS), 0, args.device, 20.0)
    try:
        physics = RolloutPhysics(env, bridge)
        with np.load(args.output / "stock.npz") as data:
            baseline = {key: torch.as_tensor(data[key], device=args.device) for key in data.files}
        start = PhysicsState(*(baseline[f"initial_{key}"] for key in FIELDS))

        def replay():
            state = start
            controls, forces, q, v = [], [], [], []
            for action in baseline["actions"]:
                ctrl = physics.control(action)
                for _ in range(physics.backend.decimation):
                    state = physics.backend.substep(state, ctrl)
                    controls.append(ctrl)
                    forces.append(physics.backend.last_force)
                q.append(state.qpos)
                v.append(state.qvel)
            return tuple(map(torch.stack, (q, v, controls, forces)))

        q, v, controls, forces = replay()
        duplicate = replay()
        control_error = (controls - baseline["controls"]).abs().max().item()
        repeat_error = max(
            (left - right).abs().max().item()
            for left, right in zip((q, v, controls, forces), duplicate, strict=True)
        )
        assert control_error < 1e-6 and repeat_error == 0.0
        legs = physics.decode.leg_q
        parity = {}
        for horizon in (1, 8, 16, 32):
            dq = q[:horizon] - baseline["qpos"][:horizon]
            dv = v[:horizon] - baseline["qvel"][:horizon]
            parity[horizon] = dict(
                root_position_m=dq[..., :3].abs().max().item(),
                leg_position_rad=dq[..., legs].abs().max().item(),
                qvel_max=dv.abs().max().item(),
                actuator_force_max=(forces[: 4 * horizon] - baseline["forces"][: 4 * horizon])
                .abs()
                .max()
                .item(),
            )
        assert parity[8]["root_position_m"] < 0.004 and parity[8]["leg_position_rad"] < 0.03
        # Compare the actuator law directly using the exact same initial state.
        assert (forces[0] - baseline["forces"][0]).abs().max() < 0.002
    finally:
        env.close()
    return dict(
        control_target_max=control_error, deterministic_repeat_max=repeat_error, forward=parity
    )


def substep_gradient(args):
    env, bridge, _ = make_mjlab(len(SPEEDS), 0, args.device, 20.0)
    try:
        physics = RolloutPhysics(env, bridge)
        with np.load(args.output / "stock.npz") as baseline:
            start = PhysicsState(
                *(torch.as_tensor(baseline[f"initial_{key}"], device=args.device) for key in FIELDS)
            )
            ctrl = torch.as_tensor(baseline["controls"][0], device=args.device)
        rng = torch.Generator(device=args.device).manual_seed(197)
        weights = torch.randn(start.qvel.shape, generator=rng, device=args.device)
        q, v, ctrl = (tensor.requires_grad_() for tensor in (start.qpos, start.qvel, ctrl))

        def objective(qpos, qvel, control):
            result = physics.backend.substep(replace(start, qpos=qpos, qvel=qvel), control)
            # Per-world cotangents keep contact-specific differences visible.
            return (result.qvel * weights).sum(-1)

        grads = torch.autograd.grad(objective(q, v, ctrl).sum(), (q, v, ctrl))
        comparisons = {}
        with torch.no_grad():
            args_in = [q, v, ctrl]
            for i, name in enumerate(("qpos_legs", "qvel", "control")):
                estimates, finite = [], []
                for _ in range(4):
                    direction = torch.randn(args_in[i].shape, generator=rng, device=args.device)
                    if i == 0:
                        # Keep the floating quaternion on its original manifold.
                        direction[:, :7] = 0.0
                    direction = torch.nn.functional.normalize(direction, dim=-1)
                    epsilon = 0.0003 if i == 0 else 0.001
                    up, down = args_in.copy(), args_in.copy()
                    up[i], down[i] = (
                        args_in[i] + epsilon * direction,
                        args_in[i] - epsilon * direction,
                    )
                    estimates.append((grads[i] * direction).sum(-1))
                    finite.append((objective(*up) - objective(*down)) / (2 * epsilon))
                a, b = torch.stack(estimates).flatten(), torch.stack(finite).flatten()
                cosine = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
                assert torch.isfinite(a).all() and cosine > 0.9
                comparisons[name] = dict(
                    cosine=cosine, relative_l2_error=((a - b).norm() / b.norm()).item()
                )
        return comparisons
    finally:
        env.close()


def returns_test(device):
    reward = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], device=device)
    values = torch.tensor(
        [[9.0, 9.0, 9.0], [10.0, 10.0, 10.0], [4.0, 4.0, 4.0]], device=device, requires_grad=True
    )
    end = torch.zeros_like(reward, dtype=torch.bool)
    timeout = end.clone()
    end[1, 0] = True
    timeout[1, 1] = True
    gamma = 0.9
    answer = torch.tensor([[2.8, 10.9, 8.146], [2.0, 11.0, 7.94], [6.6, 6.6, 6.6]], device=device)
    full_return = td_lambda(reward, values, end, timeout, gamma, 1.0)
    torch.testing.assert_close(full_return, answer)
    one_step = td_lambda(reward, values, end, timeout, gamma, 0.0)
    torch.testing.assert_close(one_step, reward + gamma * values.detach() * ~end)
    (value_grad,) = torch.autograd.grad(
        actor_objective(reward, values, end, timeout, gamma), values
    )
    assert value_grad[1, 0] == 0 and value_grad[1, 1] != 0 and value_grad[-1].abs().min() > 0
    assert not full_return.requires_grad
    return {
        "return_max_error": (full_return - answer).abs().max().item(),
        "actor_bootstrap_input_gradient": value_grad.tolist(),
    }


@torch.no_grad()
def phase_and_reset(env):
    bank = env.reference
    shape = env.reference.history
    phase = {}
    for tick in (-5, 5, -40, 40):
        index = bank.id_from_tick[(0, tick, 0)]
        ids = torch.full((3,), index, device=env.device)
        target = bank.target_windows(ids, torch.tensor([1, 15, 23], device=env.device))[..., :16]
        still = target[2, -1:].expand_as(target[2])
        target = torch.stack((target[0], target[1], still))
        cost, _, _ = bank.match(target, ids, torch.full_like(ids, shape))
        score = cost @ bank.weights[:3]
        assert score[:2].abs().max() < 1e-6 and score[2] > 0.01
        phase[tick] = score.tolist()
    saved = env.current
    rsi = saved.rsi
    assert rsi.any() and (~rsi).any()
    assert torch.equal(saved.physics.qvel[~rsi], env.stand.qvel[~rsi])
    assert saved.physics.qvel[rsi].abs().max() > 0.1
    env.current = saved._replace(age=torch.full_like(saved.age, env.settings["episode_steps"] - 1))
    trunc = env.transition(torch.zeros_like(saved.previous_action))
    assert trunc.truncated.all() and not trunc.failed.any()
    assert not env.current.age.any() and (env.current.motion_count == 1).all()
    assert (env.current.physics.time == 0).all()
    qpos = env.stand.qpos.clone()
    qpos[:, 3:7] = qpos.new_tensor((0.0, 1.0, 0.0, 0.0))
    env.current = saved._replace(physics=replace(env.stand, qpos=qpos))
    fall = env.transition(torch.zeros_like(saved.previous_action))
    assert fall.failed.all() and not fall.truncated.any() and (fall.reward < -19.0).all()
    assert not env.current.age.any()
    env.current = saved
    return {
        "phase_weighted_cost": phase,
        "initial_rsi_count": int(rsi.sum()),
        "initial_stand_count": int((~rsi).sum()),
        "timeout_count": int(trunc.truncated.sum()),
        "failure_count": int(fall.failed.sum()),
    }


def gradient_probe(learner, horizons, directions):
    env = learner.env
    start = env.current
    torch.manual_seed(408)
    bias = learner.actor.net[-1].bias
    original = bias.detach().clone()
    vectors = torch.nn.functional.normalize(
        torch.randn(directions, bias.numel(), device=env.device), dim=-1
    )
    summary = {}

    def objective(horizon):
        env.current = start
        return learner.collect(horizon, explore=False, reset=False)[0]

    for horizon in horizons:
        torch.cuda.synchronize()
        begin = perf_counter()
        scalar = objective(horizon)
        gradients = torch.autograd.grad(scalar, tuple(learner.actor.parameters()))
        estimates = vectors @ gradients[-1]
        torch.cuda.synchronize()
        duration = perf_counter() - begin
        rms = torch.cat([grad.flatten() for grad in gradients]).norm()
        assert torch.isfinite(rms) and rms > 0
        del scalar, gradients
        record = dict(
            actor_gradient_norm=rms.item(),
            backward_and_rollout_seconds=duration,
            directional_had=estimates.tolist(),
        )
        with torch.no_grad():
            for eps in (0.001, 0.004):
                diffs = []
                for vector in vectors:
                    bias.copy_(original + eps * vector)
                    plus = objective(horizon)
                    bias.copy_(original - eps * vector)
                    minus = objective(horizon)
                    diffs.append((plus - minus) / (2 * eps))
                bias.copy_(original)
                fd = torch.stack(diffs)
                record[str(eps)] = {
                    "finite_difference": fd.tolist(),
                    "cosine": torch.nn.functional.cosine_similarity(estimates, fd, dim=0).item(),
                    "relative_l2_error": (
                        (estimates - fd).norm() / fd.norm().clamp_min(1e-8)
                    ).item(),
                }
        env.current = start
        summary[horizon] = record
        print(json.dumps({horizon: record}), flush=True)
    return summary


def cohort_gradient(args):
    """Compare lane-wise Actor VJPs with paired closed-loop perturbations."""
    cfg = json.loads(DEFAULT_CONFIG.with_name(f"{args.task}.json").read_text())
    cfg["num_envs"] = args.num_envs
    torch.manual_seed(0)
    env = Environment(cfg, args.motion_bank, args.device)
    try:
        learner = SHAC(env, cfg)
        initial = env.current
        rng_state = env.rng.get_state()
        rng = torch.Generator(device=env.device).manual_seed(1009)
        with torch.no_grad():
            # Exercise a nonconstant, frozen critic bootstrap.
            learner.target.net[-1].weight.normal_(std=0.025, generator=rng)
        shift = torch.zeros(env.num_envs, 16, device=env.device, requires_grad=True)
        vectors = torch.nn.functional.normalize(
            torch.randn(args.directions, 16, generator=rng, device=env.device), dim=-1
        )
        command = env.reference.commands[initial.reference_id]
        dominant = command.abs().argmax(-1, keepdim=True)
        speed = command.gather(-1, dominant).squeeze(-1)
        cohorts = {
            f"{sign}_{kind}": mask & (initial.rsi == rsi)
            for sign, mask in (("negative", speed < 0), ("positive", speed > 0))
            for kind, rsi in (("stand", False), ("rsi", True))
        }
        cohorts["low_speed"] = speed.abs() <= 0.10
        cohorts["mid_high_speed"] = speed.abs() > 0.10
        if args.task == "omni":
            for index, name in enumerate(CATEGORIES):
                cohort = env.reference.categories[initial.reference_id] == index
                if cohort.any():
                    cohorts[name] = cohort
        backend = env.physics.backend
        model = env.env.sim.mj_model
        sensor = env.env.scene["wheel_ground_contact"]
        wheel_addresses = [
            int(model.sensor(slot.sensor_name).adr[0])
            for slot in sensor._slots
            if slot.field_name == "found"
        ]
        physics_trace, phase_trace = [], []
        original_substep = backend.substep
        original_search = env.reference.search

        def observe_substep(state, controls):
            state = original_substep(state, controls)
            output = backend.outputs
            wheel = backend.wp.to_torch(output.sensordata)[:, wheel_addresses] > 0
            nefc = backend.wp.to_torch(output.nefc).reshape(env.num_envs, -1)
            iters = backend.wp.to_torch(output.solver_niter).reshape(env.num_envs, -1)
            physics_trace.append(torch.cat((wheel, nefc, iters), dim=-1))
            return state

        def observe_phase(motion, ids, count):
            phase = original_search(motion, ids, count)
            phase_trace.append(phase)
            return phase

        backend.substep = observe_substep
        env.reference.search = observe_phase

        def evaluate(horizon, delta):
            physics_trace.clear()
            phase_trace.clear()
            env.current = initial
            env.rng.set_state(rng_state)
            steps = []
            for _ in range(horizon):
                action = learner.actor(env.current.actor_history, delta)
                steps.append(env.transition(action))
            reward, _, obs, failed, truncated, *_ = (
                torch.stack(items) for items in zip(*steps, strict=True)
            )
            values = learner.target(obs)
            returns = -actor_returns(reward, values, failed, truncated, cfg["gamma"]) / horizon
            physics = torch.stack(physics_trace)
            contact, solver = physics.split(
                (len(wheel_addresses) + 1, physics.shape[-1] - len(wheel_addresses) - 1), dim=-1
            )
            signatures = {
                "episode": failed | truncated,
                "phase": torch.stack(phase_trace),
                "contact": contact,
                "solver_iteration": solver,
            }
            return returns, {
                key: value.movedim(1, 0).flatten(1) for key, value in signatures.items()
            }

        def metrics(analytic, finite, mask):
            a, b = analytic[mask], finite[mask]
            if not a.numel():
                return None
            aggregated_a = (analytic * mask).sum(-1)
            aggregated_b = (finite * mask).sum(-1)
            errors = (a - b).abs()
            cosine = torch.nn.functional.cosine_similarity
            return dict(
                count=a.numel(),
                cosine=cosine(a, b, dim=0).item(),
                batch_gradient_cosine=cosine(aggregated_a, aggregated_b, dim=0).item(),
                relative_l2_error=((a - b).norm() / b.norm().clamp_min(1e-8)).item(),
                median_absolute_error=errors.median().item(),
                p95_absolute_error=torch.quantile(errors, 0.95).item(),
            )

        for horizon in args.horizons:
            nominal, signature = evaluate(horizon, shift)
            (grad,) = torch.autograd.grad(nominal.sum(), shift)
            analytic = vectors @ grad.detach().T
            if not torch.isfinite(analytic).all():
                raise FloatingPointError(f"Non-finite H{horizon} Actor gradient")
            env.current = initial
            del nominal, grad
            result = {
                "horizon": horizon,
                "num_envs": env.num_envs,
                "directions": args.directions,
                "initial_cohorts": {key: int(mask.sum()) for key, mask in cohorts.items()},
                "baseline_boundaries": int(signature["episode"].sum()),
                "scales": {},
            }
            with torch.no_grad():
                for epsilon in (0.0003, 0.001, 0.004):
                    fd, changes = [], {key: [] for key in signature}
                    for direction in vectors:
                        plus, sig_plus = evaluate(horizon, epsilon * direction)
                        minus, sig_minus = evaluate(horizon, -epsilon * direction)
                        fd.append((plus - minus) / (2 * epsilon))
                        for key, nominal_state in signature.items():
                            changes[key].append(
                                (
                                    (sig_plus[key] != nominal_state)
                                    | (sig_minus[key] != nominal_state)
                                ).any(-1)
                            )
                    fd = torch.stack(fd)
                    flags = {key: torch.stack(rows) for key, rows in changes.items()}
                    any_change = torch.stack(list(flags.values())).any(0)
                    quality = dict(
                        all=metrics(analytic, fd, torch.ones_like(any_change)),
                        same_signatures=metrics(analytic, fd, ~any_change),
                        changes={key: int(mask.sum()) for key, mask in flags.items()},
                        cohorts={
                            key: metrics(analytic, fd, mask[None].expand_as(any_change))
                            for key, mask in cohorts.items()
                        },
                    )
                    top = (analytic - fd).abs().flatten().topk(8).indices
                    quality["largest_errors"] = [
                        dict(
                            direction=int(i // env.num_envs),
                            lane=int(i % env.num_envs),
                            speed=float(speed[i % env.num_envs]),
                            rsi=bool(initial.rsi[i % env.num_envs]),
                            analytic=float(analytic.flatten()[i]),
                            finite_difference=float(fd.flatten()[i]),
                            changed=[key for key, mask in flags.items() if mask.flatten()[i]],
                        )
                        for i in top
                    ]
                    result["scales"][str(epsilon)] = quality
                    print(f"H{horizon} eps={epsilon}", quality, flush=True)
                env.current = initial
            (args.output / f"h{horizon:02d}_cohort_gradient.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
    finally:
        env.close()


def native(args):
    report = forward_parity(args)
    report["substep_gradient"] = substep_gradient(args)
    cfg = json.loads(DEFAULT_CONFIG.with_name("lateral.json").read_text())
    cfg.update(num_envs=args.num_envs, horizon=args.horizons[0])
    torch.manual_seed(0)
    env = Environment(cfg, args.motion_bank, args.device)
    learner = SHAC(env, cfg)
    try:
        report["reference_and_reset"] = phase_and_reset(env)
        report["discount"] = returns_test(args.device)
        report["actor_gradients"] = gradient_probe(learner, args.horizons, args.directions)
        before = [
            next(model.parameters()).detach().clone() for model in (learner.actor, learner.critic)
        ]
        memory, timed = [], []
        for step in range(6):
            start = perf_counter()
            stats = learner.update()
            assert (
                not env.current.physics.qpos.requires_grad
                and not env.current.motion_history.requires_grad
            )
            assert env.current.age.max() == (step + 1) * cfg["horizon"]
            assert torch.isfinite(env.current.physics.qpos).all()
            memory.append(torch.cuda.memory_allocated() / 2**20)
            timed.append(perf_counter() - start)
        changes = [
            (next(model.parameters()).detach() - initial).abs().max().item()
            for model, initial in zip((learner.actor, learner.critic), before, strict=True)
        ]
        assert min(changes) > 0 and max(memory[2:]) - min(memory[2:]) < 1.0
        report["optimizer"] = dict(
            actor_updates=learner.actor_updates,
            critic_updates=learner.critic_updates,
            physical_steps=learner.physical_steps,
            stats=stats,
            parameter_max_changes=changes,
            gpu_allocated_mib=memory,
            updates_seconds=timed,
        )
    finally:
        env.close()
    (args.output / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stock", "native", "actor-cohorts"))
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--directions", type=int, default=4)
    parser.add_argument("--task", choices=("lateral", "omni"), default="lateral")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "stock":
        stock(args)
    elif args.mode == "native":
        native(args)
    else:
        cohort_gradient(args)


if __name__ == "__main__":
    main()
