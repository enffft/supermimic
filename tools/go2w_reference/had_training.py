"""Physics snapshots and a HAD step for the existing V9 rollout objective."""

from dataclasses import fields
import math
from time import perf_counter

import torch

from .bridge import pose_delta
from .had_physics import Go2WActuatorTargets, Go2WState, HADPhysics, PhysicsState
from .imagine import frozen, make_imagined_step, rollout
from .training_accumulation import accumulated_actor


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
        num_envs=args.num_envs, horizon=args.horizon, imag_batch=args.imag_batch,
        imag_micro_batch=args.imag_micro_batch, micro_batches=micro_batches,
        gamma=args.gamma, lam=args.lam, warmup=args.warmup, actor_loss=float(loss),
        gradient_norm=gradient_norm, elapsed_seconds=perf_counter() - started,
        forward_seconds=forward_seconds, critic_inputs_shape=list(inputs.shape),
        critic_targets_shape=list(targets.shape), optimizer_updates=0,
        torch_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
        torch_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
    )


class PhysicsReplay:
    """Sidecar indexed by the real Replay cursor and environment IDs."""

    def __init__(self, replay, sim_data):
        sample = PhysicsState.capture(sim_data)
        self.ring = {
            field.name: value.new_empty((replay.length, *value.shape))
            for field in fields(sample) for value in (getattr(sample, field.name),)
        }

    def store(self, cursor, sim_data):
        for name, field in (
            ("qpos", "qpos"), ("qvel", "qvel"), ("warmstart", "qacc_warmstart"),
            ("time", "time"), ("qfrc_applied", "qfrc_applied"), ("xfrc_applied", "xfrc_applied"),
        ):
            self.ring[name][cursor].copy_(getattr(sim_data, field))

    def sample(self, time, env):
        return {f"physics_{name}": value[time, env] for name, value in self.ring.items()}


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

    def __init__(self, env, bridge):
        self.env = env
        self.decode = Go2WState(bridge)
        self.actuators = Go2WActuatorTargets(env, bridge)
        self.safety = Go2WSafety(env)
        self.workspaces = {}

    def __call__(self, model, actor, target_critic, seed, constants, weights, env_action_order, **kwargs):
        # Each microbatch completes backward before the next call reuses its workspace.
        env_ids = seed["physics_env_ids"]
        count = len(env_ids)
        if count not in self.workspaces:
            self.workspaces[count] = HADPhysics(self.env, batch=count)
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
            next_state, next_pose = self.decode(state.qpos, state.qvel)
            # MJLab evaluates tilt on the previous substep kinematics.
            with torch.no_grad():
                before_state, _ = self.decode(before.qpos, before.qvel)
                failure = severe | (-before_state[:, 3] < self.safety.upright_limit)
            return next_state, pose_delta(previous_pose, next_pose), None, failure.to(next_state.dtype)

        kwargs["step_fn"] = make_imagined_step(
            model, actor, constants, weights, env_action_order, dt=kwargs["dt"],
            field=kwargs.get("field"), estimator=kwargs.get("estimator"), dynamics=step,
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
