"""Physics snapshots and a HAD step for the existing V9 rollout objective."""

from dataclasses import fields, replace
from itertools import combinations
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from .bridge import pose_delta
from .had_physics import Go2WActuatorTargets, Go2WState, HADPhysics, PhysicsState, deterministic_constraints
from .imagine import frozen, make_imagined_step, rollout
from .training_accumulation import accumulated_actor, observation_noise


def preflight_actor_rollout(learner, seed, constants, weights, order, dt):
    """Exercise actual Actor accumulation and TD targets without an optimizer step."""
    args = learner.args
    device = torch.device(args.device)
    micro_batches, forward_seconds = [], []
    parameter_versions = [p._version for p in learner.actor.parameters()]
    original_steps = dict(learner.optimizer_steps)
    gradient_norm = None

    def measured_rollout(*rollout_args, **kwargs):
        micro_batches.append(len(rollout_args[3]["state"]))
        torch.cuda.synchronize(device)
        started = perf_counter()
        result = learner.had_rollout(*rollout_args, **kwargs)
        torch.cuda.synchronize(device)
        forward_seconds.append(perf_counter() - started)
        print(f"HAD preflight micro-batch {len(micro_batches)}: {micro_batches[-1]} windows, "
              f"forward {forward_seconds[-1]:.2f}s", flush=True)
        return result

    def verify_gradients(_optimizer, parameters, _clip):
        nonlocal gradient_norm
        gradients = [p.grad for p in parameters if p.grad is not None]
        if not gradients:
            return False
        gradient_norm = float(torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])))
        return math.isfinite(gradient_norm) and gradient_norm > 0.

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with frozen(learner.model, learner.target, learner.actor_estimator):
        result = accumulated_actor(measured_rollout, learner, seed, constants, weights, order,
                                   dt, verify_gradients)
    torch.cuda.synchronize(device)
    if result is None:
        raise RuntimeError("HAD preflight rejected the accumulated Actor gradient")
    loss, inputs, targets = result
    if not torch.isfinite(targets).all():
        raise RuntimeError("HAD preflight produced nonfinite Critic targets")
    if (sum(micro_batches) != args.imag_batch or
            [p._version for p in learner.actor.parameters()] != parameter_versions or
            learner.optimizer_steps != original_steps):
        raise RuntimeError("HAD preflight rollout count or parameter versions disagree")
    return dict(
        num_envs=args.num_envs, horizon=args.horizon, segment_length=args.had_bptt_segment, imag_batch=args.imag_batch,
        imag_micro_batch=args.imag_micro_batch, micro_batches=micro_batches,
        gamma=args.gamma, lam=args.lam, warmup=args.warmup, actor_loss=float(loss),
        gradient_norm=gradient_norm, elapsed_seconds=perf_counter() - started,
        forward_seconds=forward_seconds, critic_inputs_shape=list(inputs.shape),
        critic_targets_shape=list(targets.shape), optimizer_updates=0,
        torch_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        torch_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
    )


def audit_actor_gradients(learner, seed, constants, weights, order, dt):
    """Use sampled Replay lanes and the production loss to test gradient paths."""
    args = learner.args
    actor = learner.actor
    backend = learner.had_rollout
    support = (seed["physics_contacts"] * torch.tensor((1, 2, 4, 8), device=args.device)).sum(-1)
    vy = seed["reference_nominal"][:, 1]
    selected, labels = [], {}
    for sign in (-1, 1):
        for name, contact in (("four", support == 15), ("diagonal", (support == 6) | (support == 9)),
                              ("other", (support != 15) & (support != 6) & (support != 9))):
            indices = ((vy * sign >= .04 - 1e-6) & (vy * sign <= .10 + 1e-6) & contact).nonzero().flatten()[:4]
            if len(indices):
                labels[f"{sign:+d}_{name}"] = slice(sum(map(len, selected)), sum(map(len, selected)) + len(indices))
                selected.append(indices)
    if not selected:
        raise RuntimeError("Replay did not contain the requested low-speed starts")
    indices = torch.cat(selected)
    seed = {key: value[indices] for key, value in seed.items()}
    wheel_noise = learner.actor_estimator.cfg["wheel_velocity_noise_amplitude"] > 0
    noise = observation_noise(seed["state"], args.horizon, wheel_noise)
    params = tuple(actor.parameters())
    weight = actor.net[-1].weight
    original = weight.detach().clone()
    versions = dict(learner.optimizer_steps)
    rng = torch.Generator(device=args.device).manual_seed(2026)
    directions = [torch.randn(weight.shape, device=args.device, generator=rng) for _ in range(4)]
    directions = [direction / direction.norm() for direction in directions]

    def evaluate(**extra):
        return backend(learner.model, actor, learner.target, seed, constants, weights, order,
                       horizon=args.horizon, dt=dt, gamma=args.gamma, lam=args.lam,
                       field=learner.field, estimator=learner.actor_estimator, noise_draws=noise,
                       objective_diagnostics=True, **extra)

    def flatten(scalar):
        parts = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
        return torch.cat([torch.zeros_like(p).flatten() if value is None else value.flatten()
                          for p, value in zip(params, parts, strict=True)])

    result_path = Path(args.output) / "rollout_gradient_audit.json"
    results = {}
    metadata = dict(horizon=args.horizon, samples=len(indices),
                    groups={name: len(indices[rows]) for name, rows in labels.items()},
                    reference_vy=seed["reference_nominal"][:, 1].tolist(), contact_code=support[indices].tolist(),
                    iterations=results, optimizer_updates=0, passed=False)
    tolerances = dict(loss=2e-4, critic_inputs=.03, targets=.005, phase=0., joint_position=.001,
                      wheel_velocity=.04, action=.003, qpos=.001, qvel=.06)

    def forward_trace(result, actions, states):
        loss, inputs, targets, diagnostics = result
        prediction = diagnostics["prediction"]
        return {name: value.detach() for name, value in zip(tolerances, (
            loss, inputs, targets, diagnostics["phase"], prediction[..., :12], prediction[..., 12:],
            torch.stack(actions), torch.stack([state.qpos for state in states]),
            torch.stack([state.qvel for state in states])), strict=True)}

    def compare_forward(actual, expected):
        maxima = {name: float((actual[name] - expected[name]).abs().max()) for name in tolerances}
        qvel_delta = (actual["qvel"] - expected["qvel"]).abs().amax(dim=-1)
        first = torch.where(qvel_delta > 1e-6,
                            torch.arange(1, args.horizon + 1, device=args.device)[:, None], args.horizon + 1)
        return dict(maxima=maxima, first_qvel_change_control_step=first.amin(0).tolist(),
                    qvel_max_per_lane=qvel_delta.amax(0).tolist(),
                    exceeded={name: value for name, value in maxima.items() if not value <= tolerances[name]})

    original_segment = backend.segment_length
    try:
        with frozen(learner.model, learner.target, learner.actor_estimator):
            backend.segment_length = 32
            with torch.no_grad():
                actions, states = [], []
                nominal_forward = forward_trace(evaluate(action_observer=actions.append,
                                                         physics_observer=states.append), actions, states)
                actions, states = [], []
                repeated = forward_trace(evaluate(action_observer=actions.append,
                                                  physics_observer=states.append), actions, states)
                metadata["h32_repeat_forward"] = compare_forward(repeated, nominal_forward)
                metadata["forward_absolute_tolerances"] = tolerances
                if args.rollout_repeat_audit:
                    physics = backend.workspaces[len(indices)]
                    opt = physics.model.opt
                    mode = physics.mjw.DeterminismType
                    default = opt.deterministic
                    try:
                        for flag in (mode.CONTACTS, mode.CONTACTS | mode.CONSTRAINT, mode.ALL):
                            print(f"Warp repeat audit determinism bits {int(flag)}", flush=True)
                            opt.deterministic = flag
                            traces, timings = [], []
                            for _ in range(2):
                                actions, states = [], []
                                torch.cuda.synchronize(args.device)
                                start = perf_counter()
                                traces.append(forward_trace(evaluate(action_observer=actions.append,
                                                                     physics_observer=states.append), actions, states))
                                torch.cuda.synchronize(args.device)
                                timings.append(perf_counter() - start)
                            results[flag.name] = dict(repeat=compare_forward(traces[1], traces[0]),
                                                      versus_default=compare_forward(traces[0], nominal_forward),
                                                      forward_seconds=timings)
                            if flag == (mode.CONTACTS | mode.CONSTRAINT):
                                comparisons = {}
                                for segment in (16, 8, 4):
                                    backend.segment_length = segment
                                    actions, states = [], []
                                    with torch.enable_grad():
                                        comparison = forward_trace(evaluate(action_observer=actions.append,
                                                                            physics_observer=states.append), actions, states)
                                    comparisons[str(segment)] = compare_forward(comparison, traces[0])
                                backend.segment_length = 32
                                results[flag.name]["segmented_forward"] = comparisons
                            (Path(args.output) / "rollout_repeat_audit.json").write_text(
                                json.dumps(metadata, indent=2, allow_nan=False) + "\n")
                    finally:
                        opt.deterministic = default
                    metadata["default_determinism_bits"] = int(default)
                    return metadata
            for segment in (32, 16, 8, 4):
                backend.segment_length = segment
                torch.cuda.reset_peak_memory_stats(args.device)
                starts, actions, states = {}, [], []

                def capture(t, state, carry):
                    starts[t] = (state, carry)
                    return state, carry

                result = evaluate(boundary_override=capture, action_observer=actions.append,
                                  physics_observer=states.append)
                loss, _, _, diagnostics = result
                components = diagnostics["components"]
                torch.testing.assert_close(sum(components.values()).mean(), loss, atol=2e-6, rtol=1e-6)
                forward_delta = compare_forward(forward_trace(result, actions, states), nominal_forward)
                row = dict(actor_loss=float(loss.detach()), forward=forward_delta)
                results[str(segment)] = row
                result_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
                if forward_delta["exceeded"]:
                    print(f"H{segment} forward differences over tolerance: {forward_delta['exceeded']}", flush=True)
                groups = {}
                for label, rows in {"all": slice(None), **labels}.items():
                    grads = {name: flatten(value[rows].mean()) for name, value in components.items()}
                    norms = {name: float(g.norm()) for name, g in grads.items()}
                    cosines = {f"{a}/{b}": float(torch.nn.functional.cosine_similarity(grads[a], grads[b], dim=0))
                               if min(norms[a], norms[b]) > 1e-10 else None
                               for a, b in combinations(grads, 2)}
                    groups[label] = dict(norms=norms, cosines=cosines)
                late_terms = {"bootstrap": components["bootstrap"].mean(),
                              "motion": diagnostics["motion_step_loss"][:, -segment:].sum(-1).mean()}
                leaks = {}
                for name, scalar in late_terms.items():
                    tail_grad = torch.autograd.grad(scalar, actions, retain_graph=True, allow_unused=True)
                    leaks[name] = max((float(g.abs().max()) for g in tail_grad[:-segment] if g is not None), default=0.)
                    if leaks[name]:
                        raise AssertionError(f"H{segment} {name} gradient crossed its boundary: {leaks[name]}")
                action_grad = torch.autograd.grad(loss, actions, retain_graph=True, allow_unused=True)
                action_norms = [sum(float(g.square().sum()) for g in action_grad[i:i + segment] if g is not None)**.5
                                for i in range(0, len(actions), segment)]
                if min(action_norms) <= 0. or not all(map(math.isfinite, action_norms)):
                    raise AssertionError("A segment lost its direct contribution to the Actor")
                loss_gradient = torch.autograd.grad(loss, weight)[0]
                projected = torch.stack([(loss_gradient * direction).sum() for direction in directions])

                def restore(t, _state, _carry):
                    return starts[t]

                def score():
                    return evaluate(boundary_override=restore, phase_override=diagnostics["phase"],
                                    continuation_override=diagnostics["continuation"],
                                    motion_predecessor_override=diagnostics["prediction"])[0]

                finite_difference = []
                with torch.no_grad():
                    for eps in (.001, .003, .01):
                        values = []
                        for direction in directions:
                            weight.copy_(original + eps * direction)
                            plus = score()
                            weight.copy_(original - eps * direction)
                            values.append((plus - score()) / (2 * eps))
                        observed = torch.stack(values)
                        finite_difference.append(dict(epsilon=eps, cosine=float(torch.nn.functional.cosine_similarity(
                            projected, observed, dim=0)), directional_derivatives=observed.tolist()))
                    weight.copy_(original)
                row.update(groups=groups, cross_boundary_max=leaks, segment_action_gradient_norms=action_norms,
                           had_derivatives=projected.tolist(), finite_difference=finite_difference,
                           peak_torch_allocated_mib=torch.cuda.max_memory_allocated(args.device) / 2**20)
                result_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
                print(f"HAD gradient audit H{segment} complete", flush=True)
    finally:
        with torch.no_grad():
            weight.copy_(original)
        backend.segment_length = original_segment
    if learner.optimizer_steps != versions:
        raise RuntimeError("Frozen gradient audit changed the optimizer update counters")
    metadata["passed"] = not any([metadata["h32_repeat_forward"]["exceeded"],
                                  *(row["forward"]["exceeded"] for row in results.values())])
    return metadata


class PhysicsReplay:
    """Sidecar indexed by the real Replay cursor and environment IDs."""

    def __init__(self, replay, sim_data, audit_contacts=False):
        sample = PhysicsState.capture(sim_data)
        self.ring = {
            field.name: value.new_empty((replay.length, *value.shape))
            for field in fields(sample) for value in (getattr(sample, field.name),)
        }
        self.contacts = (torch.empty((*self.ring["time"].shape[:2], 4), dtype=torch.bool, device=sample.qpos.device)
                         if audit_contacts else None)

    def store(self, cursor, sim_data, contacts=None):
        for name, field in (
            ("qpos", "qpos"), ("qvel", "qvel"), ("warmstart", "qacc_warmstart"),
            ("time", "time"), ("qfrc_applied", "qfrc_applied"), ("xfrc_applied", "xfrc_applied"),
        ):
            self.ring[name][cursor].copy_(getattr(sim_data, field))
        if self.contacts is not None:
            self.contacts[cursor].copy_(contacts > .5)

    def sample(self, time, env):
        snapshot = {f"physics_{name}": value[time, env] for name, value in self.ring.items()}
        if self.contacts is not None:
            snapshot["physics_contacts"] = self.contacts[time, env]
        return snapshot


class Go2WSafety:
    """Match the 4-substep non-wheel force history and the fall cutoff."""

    def __init__(self, env):
        model = env.sim.mj_model
        sensor = env.scene["nonwheel_ground_contact"]
        force_addresses = []
        for slot in sensor._slots:
            if slot.field_name == "force":
                entry = model.sensor(slot.sensor_name)
                start = int(entry.adr[0])
                force_addresses.append(list(range(start, start + int(entry.dim[0]))))
        self.addresses = torch.tensor(force_addresses, device=env.device)
        cfg = env.cfg.terminations["illegal_nonwheel_contact"].params
        self.force_threshold = float(cfg.get("severe_force_threshold", 60.))
        if cfg.get("terminate_on_light", False) or not cfg.get("terminate_on_severe", True):
            raise ValueError("Unsupported nonwheel termination contract")
        self.upright_limit = math.cos(env.cfg.terminations["fell_over"].params["limit_angle"])

    def severe(self, physics):
        with torch.no_grad():
            sensed = physics.wp.to_torch(physics.outputs.sensordata)
            force = sensed[:, self.addresses]
            finite = force.isfinite().flatten(1).all(dim=-1)
            return finite & (force.norm(dim=-1).amax(dim=-1) >= self.force_threshold)


class HADRollout:
    """Route the physics transition through Warp and reuse the V9 return."""

    def __init__(self, env, bridge, segment_length=32, stable_order=False):
        self.env = env
        self.decode = Go2WState(bridge)
        self.actuators = Go2WActuatorTargets(env, bridge)
        self.safety = Go2WSafety(env)
        self.workspaces = {}
        self.segment_length = segment_length
        self.stable_order = stable_order

    def __call__(self, model, actor, target_critic, seed, constants, weights, env_action_order,
                 *, boundary_override=None, physics_observer=None, **kwargs):
        # Each microbatch completes backward before the next call reuses its workspace.
        env_ids = seed["physics_env_ids"]
        count = len(env_ids)
        if count not in self.workspaces:
            workspace = HADPhysics(self.env, batch=count)
            if self.stable_order:
                deterministic_constraints(workspace.model, workspace.mjw)
            self.workspaces[count] = workspace
        physics = self.workspaces[count]
        physics.select_worlds(env_ids)
        state = PhysicsState(*(seed[f"physics_{field.name}"] for field in fields(PhysicsState)))

        def step(action, previous_pose):
            nonlocal state
            control = self.actuators(action, env_ids)
            severe = torch.zeros_like(env_ids, dtype=torch.bool)
            for _ in range(physics.decimation):
                before = state
                state = physics.substep(state, control)
                severe = severe | self.safety.severe(physics)
            if physics_observer is not None:
                physics_observer(state)
            next_state, next_pose = self.decode(state.qpos, state.qvel)
            # MJLab evaluates tilt on the previous substep kinematics.
            with torch.no_grad():
                before_state, _ = self.decode(before.qpos, before.qvel)
                failure = severe | (-before_state[:, 3] < self.safety.upright_limit)
            return next_state, pose_delta(previous_pose, next_pose), None, failure.to(next_state.dtype)

        def segment_boundary(t, carry):
            nonlocal state
            if t and t % self.segment_length == 0:
                state = replace(state, qpos=state.qpos.detach(), qvel=state.qvel.detach())
                carry = tuple(None if item is None else item.detach() for item in carry)
                if boundary_override is not None:
                    state, carry = boundary_override(t, state, carry)
            return carry

        if self.segment_length < kwargs["horizon"]:
            kwargs["segment_boundary"] = segment_boundary
            kwargs["segment_length"] = self.segment_length
        kwargs["step_fn"] = make_imagined_step(
            model, actor, constants, weights, env_action_order, dt=kwargs["dt"],
            field=kwargs.get("field"), estimator=kwargs.get("estimator"), dynamics=step,
            noise=kwargs.get("noise", True),
            objective_diagnostics=kwargs.get("objective_diagnostics", False),
        )
        return rollout(model, actor, target_critic, seed, constants, weights, env_action_order, **kwargs)


def use_lateral_bank(bank):
    """Restrict the existing RSI episode sampler to signed lateral speed strata."""
    from types import MethodType

    vy = bank.commands[:, 1]
    pure = (bank.commands[:, 0] == 0) & (bank.commands[:, 2] == 0)
    tick = (vy.abs() * 100).round().long()
    pools = [(pure & (tick > lower) & (tick <= upper) & (vy * sign > 0)).nonzero().flatten()
             for lower, upper in ((0, 10), (10, 20), (20, 40)) for sign in (-1, 1)]
    if any(not len(pool) for pool in pools):
        raise ValueError("The admitted bank must cover both signs of each lateral stratum")
    lengths = torch.tensor([len(pool) for pool in pools], device=vy.device)
    table = torch.nn.utils.rnn.pad_sequence(pools, batch_first=True)
    weights = vy.new_tensor((.30, .30, .125, .125, .075, .075))

    def sample_ids(self, count):
        pool = torch.multinomial(weights, count, replacement=True)
        slot = (torch.rand(count, device=vy.device) * lengths[pool]).long()
        return table[pool, slot]

    bank.sample_ids = MethodType(sample_ids, bank)
