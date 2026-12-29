"""Checkpointed PyTorch VJP for the pinned MuJoCo Warp adjoint."""

from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from inspect import signature

import torch
from torch.autograd.function import once_differentiable


def deterministic_constraints(model, mjw):
    """Set stable contact and constraint ordering on an isolated model copy."""
    model.opt = copy(model.opt)
    model.opt.deterministic = mjw.DeterminismType.CONTACTS | mjw.DeterminismType.CONSTRAINT


@dataclass(frozen=True)
class PhysicsState:
    qpos: torch.Tensor
    qvel: torch.Tensor
    warmstart: torch.Tensor
    time: torch.Tensor
    qfrc_applied: torch.Tensor
    xfrc_applied: torch.Tensor

    @classmethod
    def capture(cls, data):
        return cls(*(getattr(data, key).detach().clone() for key in (
            "qpos", "qvel", "qacc_warmstart", "time", "qfrc_applied", "xfrc_applied",
        )))


class Go2WActuatorTargets:
    """Apply MJLab's action terms and leave PD and limits in MuJoCo."""

    def __init__(self, env, bridge):
        from mjlab.actuator import BuiltinPositionActuator, XmlActuator

        joints_to_ctrl = {}
        for actuator in bridge.robot.actuators:
            if actuator.has_delay or not (isinstance(actuator, BuiltinPositionActuator) or
                                           isinstance(actuator, XmlActuator) and actuator.command_field == "velocity"):
                raise ValueError("Unsupported Go2W actuator or delay in the HAD path")
            joints_to_ctrl.update(zip(actuator.target_ids.tolist(), actuator.ctrl_ids.tolist(), strict=True))
        self.position = env.action_manager.get_term("joint_pos")
        self.velocity = env.action_manager.get_term("wheel_vel")
        self.to_env = bridge.to_env
        pos_ids = self.position.target_ids.tolist()
        vel_ids = self.velocity.target_ids.tolist()
        control_order = [joints_to_ctrl[j] for j in pos_ids + vel_ids]
        if sorted(control_order) != list(range(16)) or env.sim.mj_model.nu != 16:
            raise ValueError("Expected one MuJoCo control per Go2W joint")
        self.order = [control_order.index(i) for i in range(16)]
        self.bias = bridge.robot.data.encoder_bias[:, pos_ids]

    def __call__(self, canonical_action, env_ids=None):
        raw_pos, raw_vel = canonical_action[:, self.to_env].split((12, 4), dim=-1)
        processed = []
        for term, raw in ((self.position, raw_pos), (self.velocity, raw_vel)):
            scale, offset = term.scale, term.offset
            if env_ids is not None:
                scale = scale[env_ids] if isinstance(scale, torch.Tensor) else scale
                offset = offset[env_ids] if isinstance(offset, torch.Tensor) else offset
            target = raw * scale + offset
            if term.cfg.clip is not None:
                limit = term._clip if env_ids is None else term._clip[env_ids]
                target = target.clamp(min=limit[..., 0], max=limit[..., 1])
            processed.append(target)
        pos, vel = processed
        bias = self.bias if env_ids is None else self.bias[env_ids]
        return torch.cat((pos - bias, vel), dim=-1)[:, self.order]


class Go2WState:
    """Rebuild the canonical state and planar pose from the integration state."""

    def __init__(self, bridge):
        from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

        robot = bridge.robot
        indexing = robot.indexing
        self.base_q = indexing.free_joint_q_adr.long()
        self.base_v = indexing.free_joint_v_adr.long()
        self.leg_q = indexing.joint_q_adr[bridge.legs].long()
        self.leg_v = indexing.joint_v_adr[bridge.legs].long()
        self.wheel_v = indexing.joint_v_adr[bridge.wheels].long()
        self.default_q = robot.data.default_joint_pos[0, bridge.legs]
        self.field = getattr(bridge, "field", None)
        self.rotate = quat_apply
        self.inverse_rotate = quat_apply_inverse

    def __call__(self, qpos, qvel):
        position, quat = qpos[:, self.base_q].split((3, 4), dim=-1)
        linear_w, angular_b = qvel[:, self.base_v].split((3, 3), dim=-1)
        down_w = qpos.new_tensor((0., 0., -1.)).expand_as(position)
        forward_b = qpos.new_tensor((1., 0., 0.)).expand_as(position)
        gravity_b = self.inverse_rotate(quat, down_w)
        forward_w = self.rotate(quat, forward_b)
        xy = position[:, :2]
        yaw = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        height = position[:, 2]
        if self.field is not None and self.field.relative_state_height:
            height = height - self.field.sample(xy)
        state = torch.cat((height[:, None], gravity_b, self.inverse_rotate(quat, linear_w), angular_b,
                           qpos[:, self.leg_q] - self.default_q, qvel[:, self.leg_v],
                           qvel[:, self.wheel_v]), dim=-1)
        return state, torch.cat((xy, yaw[:, None]), dim=-1)


class _Substep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qpos, qvel, warmstart, time, qfrc_applied, xfrc_applied, ctrl, physics):
        ctx.physics = physics
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(qpos, qvel, warmstart, time, qfrc_applied, xfrc_applied, ctrl)
        with physics.stream():
            physics.load(PhysicsState(qpos, qvel, warmstart, time, qfrc_applied, xfrc_applied), ctrl)
            physics.mjw.step(physics.model, physics.inputs, physics.outputs)
            physics.last_force = physics.wp.to_torch(physics.outputs.actuator_force).clone()
            result = tuple(physics.wp.to_torch(getattr(physics.outputs, key)).clone()
                           for key in ("qpos", "qvel", "qacc_warmstart", "time"))
        ctx.mark_non_differentiable(*result[2:])
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, d_qpos, d_qvel, _d_warmstart, _d_time):
        physics = ctx.physics
        *state, ctrl = ctx.saved_tensors
        wp, mjw = physics.wp, physics.mjw
        with physics.stream(), wp.ScopedDevice(str(physics.device)):
            physics.load(PhysicsState(*state), ctrl)
            with physics.adjoint_context():
                tape = wp.Tape()
                with tape:
                    mjw.step(physics.model, physics.inputs, physics.outputs)
                tape.zero()
                for field in (physics.inputs.qpos, physics.inputs.qvel, physics.inputs.ctrl):
                    field.grad.zero_()
                for source, target in ((d_qpos, physics.outputs.qpos.grad),
                                       (d_qvel, physics.outputs.qvel.grad)):
                    if source is not None:
                        physics.copy(target, source)
                    else:
                        target.zero_()
                tape.backward()
            dq, dv, du = (wp.to_torch(getattr(physics.inputs, key).grad).clone()
                          for key in ("qpos", "qvel", "ctrl"))
        return dq, dv, None, None, None, None, du, None


class HADPhysics:
    """Reuse one pair of Warp Data buffers, replaying each substep for backward.

    Position, velocity and actuator targets carry gradients. The warmstart and
    simulation time carry their forward values. The implicit adjoint treats
    warmstart as a solver hint. External forces are fixed rollout inputs.
    """

    def __init__(self, env, batch=None):
        import mujoco_warp as mjw
        import warp as wp

        if "d_out" not in signature(mjw.step).parameters:
            raise RuntimeError("Use the pinned HAD-enabled MuJoCo Warp checkout")
        self.wp, self.mjw = wp, mjw
        self.device = torch.device(env.device)
        if self.device.type != "cuda":
            raise ValueError("The Go2W HAD probe uses CUDA")
        self.source_model = env.sim.wp_model
        self.model = self.source_model if batch is None else copy(self.source_model)
        cpu_model = env.sim.mj_model
        if cpu_model.na or cpu_model.nmocap or cpu_model.neq:
            raise ValueError("The snapshot contract requires stateless actuators and no mocap/equalities")
        self.decimation = env.cfg.decimation
        data = env.sim.wp_data
        # Match MJLab contact and constraint capacities, including the CCD pool.
        count = env.num_envs if batch is None else batch
        sizes = dict(nworld=count, njmax=data.efc.type.shape[1],
                     naconmax=count * data.contact.pos.shape[0] // env.num_envs,
                     naccdmax=count * int(data.naccdmax) // env.num_envs)
        self.expanded_fields = {}
        with self.stream(), wp.ScopedDevice(str(self.device)):
            if hasattr(mjw, "enable_grad"):
                mjw.enable_grad()
            self.inputs = mjw.make_data(cpu_model, **sizes)
            self.outputs = mjw.make_data(cpu_model, **sizes)
            if batch is not None:
                for name in env.sim.expanded_fields:
                    source = getattr(self.source_model, name)
                    if source.shape[0] != env.num_envs:
                        raise ValueError(f"Unexpected world axis in randomized model field {name}")
                    target = wp.empty((batch, *source.shape[1:]), dtype=source.dtype, device=source.device)
                    setattr(self.model, name, target)
                    self.expanded_fields[name] = wp.to_torch(source)
        self.backward_context = None
        self.last_force = None

    def stream(self):
        return self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(self.device)))

    def adjoint_context(self):
        if not hasattr(self.mjw, "create_backward_context"):
            # Current PR registers its step rule and replay workspace on the tape.
            return nullcontext()
        if self.backward_context is None:
            self.backward_context = self.mjw.create_backward_context(self.model, self.inputs)
        return self.mjw.backward_context(self.backward_context)

    def copy(self, target, source):
        self.wp.copy(target, self.wp.from_torch(source.contiguous(), dtype=target.dtype,
                                                requires_grad=False))

    def select_worlds(self, env_ids):
        """Stage per-world startup randomization for the sampled Replay lanes."""
        with self.stream():
            for name, values in self.expanded_fields.items():
                self.copy(getattr(self.model, name), values.index_select(0, env_ids))

    def load(self, state, ctrl):
        for field, source in (
            ("qpos", state.qpos), ("qvel", state.qvel),
            ("qacc_warmstart", state.warmstart), ("time", state.time),
            ("qfrc_applied", state.qfrc_applied), ("xfrc_applied", state.xfrc_applied),
            ("ctrl", ctrl),
        ):
            self.copy(getattr(self.inputs, field), source)

    def substep(self, state, ctrl):
        qpos, qvel, warmstart, time = _Substep.apply(
            state.qpos, state.qvel, state.warmstart, state.time, state.qfrc_applied,
            state.xfrc_applied, ctrl, self,
        )
        return PhysicsState(qpos, qvel, warmstart, time, state.qfrc_applied, state.xfrc_applied)

    def step(self, state, ctrl):
        for _ in range(self.decimation):
            state = self.substep(state, ctrl)
        return state
