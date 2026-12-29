"""The existing HAD adjoint and MJLab action mapping used by the native rollout."""

import math

import torch

from tools.go2w_reference.had_physics import (
    Go2WActuatorTargets,
    Go2WState,
    HADPhysics,
    PhysicsState,
    deterministic_constraints,
)

COLLISION_FORCE = 60.0


def stock_collision(env):
    sensor = env.scene["nonwheel_ground_contact"].data
    force = sensor.force_history if sensor.force_history is not None else sensor.force
    return (force.norm(dim=-1).flatten(1).amax(-1) >= COLLISION_FORCE) & force.isfinite().flatten(
        1
    ).all(-1)


class RolloutPhysics:
    def __init__(self, env, bridge):
        self.backend = HADPhysics(env, batch=env.num_envs)
        deterministic_constraints(self.backend.model, self.backend.mjw)
        flags = self.backend.mjw.OverflowType
        self.iteration_flags = int(flags.ITERATIONS | flags.LS_ITERATIONS)
        self.hard_flags = int(flags.ALL | flags.BADQACC) & ~self.iteration_flags
        # Retain these flags as telemetry without a device printf on every substep.
        self.backend.model.opt.warn_overflow &= ~self.iteration_flags
        self.decode = Go2WState(bridge)
        self.control = Go2WActuatorTargets(env, bridge)
        self.fall_limit = math.cos(env.cfg.terminations["fell_over"].params["limit_angle"])
        model = env.sim.mj_model
        sensor = env.scene["nonwheel_ground_contact"]
        addresses = []
        for slot in sensor._slots:
            if slot.field_name == "force":
                entry = model.sensor(slot.sensor_name)
                start = int(entry.adr[0])
                addresses.append(range(start, start + int(entry.dim[0])))
        self.force_addresses = torch.tensor([list(row) for row in addresses], device=env.device)

    def step(self, state, action):
        backend = self.backend
        ctrl = self.control(action)
        collision = torch.zeros_like(state.time, dtype=torch.bool)
        overflow = torch.zeros_like(state.time, dtype=torch.int32)
        for _ in range(backend.decimation):
            before = state
            state = backend.substep(state, ctrl)
            with torch.no_grad():
                overflow |= backend.wp.to_torch(backend.outputs.overflow).to(torch.int32)
                force = backend.wp.to_torch(backend.outputs.sensordata)[:, self.force_addresses]
                collision |= (
                    force.norm(dim=-1).amax(-1) >= COLLISION_FORCE
                ) & force.isfinite().flatten(1).all(-1)
        with torch.no_grad():
            # Stock MJLab computes terminations before the extra forward/sense.
            gravity = self.decode(before.qpos, before.qvel)[0][:, 1:4]
            fall = -gravity[:, 2] < self.fall_limit
        return state, fall, collision, overflow
