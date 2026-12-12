"""Pure Torch execution mapping for the M1 dual-head Teacher.

The torque head is converted to equivalent position targets before the
existing 24-actuator MuJoCo adapter. This keeps collection, imagination and
evaluation on one differentiable command mapping without changing legacy v3.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from supermimic.kinematics.rotations import heading_yaw, projected_gravity, quat_apply_inverse, wrap_to_pi
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import ACTIONS, WHEELS
from supermimic.sugarv2.dynamic_dual_head import TORQUE_DIM
from supermimic.sugarv2.dynamic_reference import JOINTS, POSITION_JOINTS, Q, QD, REF_TCP, ROOT, VELOCITIES


ACTION_DIM = ACTIONS
EXEC_DIM = 41
MOTOR_DIM = 23
TORQUE_INDICES = tuple(POSITION_JOINTS)


@dataclass(frozen=True)
class ExecutionSpec:
    motor_center: torch.Tensor  # [22], logical M1 joint order
    motor_scale: torch.Tensor  # [22]
    motor_low: torch.Tensor  # [22], physical target limits
    motor_high: torch.Tensor  # [22]
    kp: torch.Tensor  # [18], TORQUE_INDICES order
    action_residual_scale: torch.Tensor  # [23], A23 order
    torque_bound: torch.Tensor  # [18], TORQUE_INDICES order

    @classmethod
    def from_action_definition(cls, meta, device=None):
        tensor = lambda key: torch.as_tensor(meta[key], dtype=torch.float32, device=device)
        center, scale = tensor("action_default_position"), tensor("action_scale")
        low, high = tensor("action_lower"), tensor("action_upper")
        if any(value.shape != (22,) for value in (center, scale, low, high)):
            raise ValueError("Dual execution requires 22-joint motor coordinates")
        if not torch.isfinite(torch.stack((center, scale, low, high))).all() or (scale <= 0).any() or (low > high).any():
            raise ValueError("Invalid dual execution motor coordinates")
        residual = torch.full((23,), 0.10, dtype=torch.float32, device=device)
        residual[list(WHEELS)] = 1.5
        residual[22] = 0.005
        bound = torch.cat((torch.full((12,), 66., dtype=center.dtype, device=device),
                           torch.full((6,), 8.448, dtype=center.dtype, device=device)))
        # Filled from the actual compiled model by ``with_gains``.
        return cls(center, scale, low, high, torch.empty(18, device=device), residual, bound)

    def with_gains(self, kp):
        kp = torch.as_tensor(kp, dtype=self.motor_center.dtype, device=self.motor_center.device)
        if kp.shape != (TORQUE_DIM,) or not torch.isfinite(kp).all() or (kp <= 0).any():
            raise ValueError("Dual execution requires 18 finite positive position gains")
        return ExecutionSpec(self.motor_center, self.motor_scale, self.motor_low, self.motor_high,
                             kp, self.action_residual_scale, self.torque_bound)


@dataclass(frozen=True)
class DualExec:
    exec41: torch.Tensor  # [position targets 22, jaw target 1, total FF 18]
    motor23: torch.Tensor  # normalized position commands consumed by Lane
    clip_flags: torch.Tensor  # [offset clip, torque tanh clip, target projection, invalid torque]
    base23: torch.Tensor
    residual23: torch.Tensor
    torque18: torch.Tensor


def nominal_control(state, ref_current, ref_command, frame, impact, *, basket_wait=None, grasp_wait=None):
    """Construct the fixed kinematic baseline and tested wheel/J1/jaw feedback.

    ``ref_current`` is used only for feedback geometry. ``ref_command`` is the
    separately selected actuator frame (normally ``f + 1``). The returned
    23D vector uses joint targets in the first 22 slots and jaw opening in m.
    """
    if state.shape[-1] != 79 or ref_current.shape[-1] < 75 or ref_command.shape[-1] < 75:
        raise ValueError("Nominal controller expects state[79] and two 75D reference frames")
    batch = len(state)
    basket_wait = torch.zeros(batch, dtype=torch.bool, device=state.device) if basket_wait is None else basket_wait.bool()
    grasp_wait = torch.zeros(batch, dtype=torch.bool, device=state.device) if grasp_wait is None else grasp_wait.bool()
    actual_root, reference_root = state[:, :13], ref_current[:, ROOT]
    yaw = heading_yaw(actual_root[:, 3:7])
    dx, dy = (reference_root[:, :2] - actual_root[:, :2]).unbind(-1)
    error_x = dx * yaw.cos() + dy * yaw.sin()
    error_y = -dx * yaw.sin() + dy * yaw.cos()
    yaw_error = wrap_to_pi(heading_yaw(reference_root[:, 3:7]) - yaw)
    steering = 1.5 * (yaw_error + error_y / 0.75)
    longitudinal = torch.where(basket_wait, torch.zeros_like(error_x), 3. * error_x)
    side = state.new_tensor((1., -1., 1., -1.))
    wheel_feedback = ((longitudinal[:, None] + side * steering[:, None]) / 0.0975).clamp(-3., 3.)

    command = ref_command[:, JOINTS][:, :22].clone()
    wheel_reference = ref_command[:, VELOCITIES][:, list(WHEELS)]
    wheel_reference = torch.where((basket_wait | grasp_wait)[:, None], torch.zeros_like(wheel_reference),
                                  wheel_reference)
    command[:, list(WHEELS)] = wheel_reference + wheel_feedback

    target_tcp = ref_current[:, REF_TCP][:, :3]

    def shoulder_bearing(root):
        local = quat_apply_inverse(root[:, 3:7], target_tcp - root[:, :3])
        x, y = local[:, 0] - 0.155, local[:, 1]
        singular = (x.square() + y.square()) < 1e-10
        bearing = torch.atan2(y, x)
        return torch.where(singular, torch.full_like(bearing, torch.pi / 2), bearing), singular

    beta_actual, singular_actual = shoulder_bearing(actual_root)
    beta_reference, singular_reference = shoulder_bearing(reference_root)
    blend = ((frame.to(state.dtype) - impact.to(state.dtype) + 100.) / 50.).clamp(0., 1.)
    arm_feedback = blend * wrap_to_pi(beta_actual - beta_reference).clamp(-0.35, 0.35)
    command[:, 16] += arm_feedback

    opening = ref_command[:, JOINTS.stop - 2:JOINTS.stop].mean(-1)
    preload = 0.005 * ((0.045 - opening) / 0.015).clamp(0., 1.)
    jaw = (opening - preload).clamp(0., JAW_TRAVEL)
    base = torch.cat((command, jaw[:, None]), dim=-1)
    feedback_diagnostics = torch.stack((error_x, error_y, yaw_error, arm_feedback,
                                        (singular_actual | singular_reference).to(state.dtype)), dim=-1)
    return base, feedback_diagnostics


def prior_features(state, reference, support_bits, q_center, q_scale):
    """Build the 46D same-command-frame feature vector; torque is never input."""
    if state.shape[-1] != 79 or reference.shape[-1] < 61:
        raise ValueError("Expected state[79] and reference frame[>=61]")
    center = torch.as_tensor(q_center, dtype=state.dtype, device=state.device)[list(TORQUE_INDICES)]
    scale = torch.as_tensor(q_scale, dtype=state.dtype, device=state.device)[list(TORQUE_INDICES)]
    if center.shape != (18,) or scale.shape != (18,) or (scale <= 0).any():
        raise ValueError("Prior feature position normalization must have 18 positive scales")
    joints = (reference[..., Q][:, list(TORQUE_INDICES)] - center) / scale
    speed_scale = state.new_tensor([5.] * 12 + [4.] * 6)
    velocity = reference[..., QD][:, list(TORQUE_INDICES)] / speed_scale
    gravity = projected_gravity(state[:, 3:7])
    omega_body = quat_apply_inverse(state[:, 3:7], state[:, 10:13]) / 2.
    support_bits = support_bits.to(device=state.device)
    if support_bits.ndim == 1:
        support = torch.stack(tuple(((support_bits.long() >> i) & 1) for i in range(4)), dim=-1)
    elif support_bits.shape[-1] == 4:
        support = support_bits
    else:
        raise ValueError("Support must be packed uint8 bits [B] or four explicit indicators [B, 4]")
    support = support.to(dtype=state.dtype)
    return torch.cat((joints, velocity, gravity, omega_body, support), dim=-1)


def map_control(base23, action_logits, torque_logits, spec: ExecutionSpec, *, table_torque=None,
                table_valid=None) -> DualExec:
    """Project two heads into safe, equivalent-position motor commands.

    ``base23`` is the fixed geometry controller plus the already-audited wheel,
    J1 and jaw feedback.  A supplied ``table_torque`` selects the frozen A
    comparison; otherwise the learned head produces the complete 18D term.
    """
    if base23.shape[-1] != ACTION_DIM or action_logits.shape != base23.shape:
        raise ValueError("Dual movement inputs must both be [..., 23]")
    if torque_logits.shape != (*base23.shape[:-1], TORQUE_DIM):
        raise ValueError("Dual torque logits must be [..., 18]")
    if spec.kp.shape != (TORQUE_DIM,) or not torch.isfinite(spec.kp).all():
        raise ValueError("ExecutionSpec must be initialized with compiled actuator gains")
    if not (torch.isfinite(base23).all() and torch.isfinite(action_logits).all()
            and torch.isfinite(torque_logits).all()):
        raise ValueError("Dual-head execution received non-finite inputs")

    residual = spec.action_residual_scale * action_logits.tanh()
    requested = base23 + residual
    if table_torque is None:
        torque = spec.torque_bound * torque_logits.tanh()
        torque_saturated = (torque_logits.abs() > 2.29756).any(-1)
        invalid_torque = torch.zeros_like(torque_saturated)
    else:
        if table_torque.shape != (*base23.shape[:-1], TORQUE_DIM):
            raise ValueError("Table torque must be [..., 18]")
        if table_valid is None:
            raise ValueError("A-prior execution requires explicit sidecar valid bits")
        torque = table_torque.to(dtype=base23.dtype, device=base23.device)
        if not torch.isfinite(torque).all():
            raise ValueError("A-prior execution received non-finite labels")
        table_valid = table_valid.to(device=base23.device)
        if table_valid.shape == torque.shape:
            valid_rows = table_valid.bool().all(-1)
        elif table_valid.shape == base23.shape[:-1]:
            valid_rows = (table_valid.long() & ((1 << TORQUE_DIM) - 1)) == ((1 << TORQUE_DIM) - 1)
        else:
            raise ValueError("A-prior valid mask must be [..., 18] or packed [...]")
        if not valid_rows.all():
            raise ValueError("A-prior sidecar contains invalid or unsupported supervision frames")
        invalid_torque = torch.zeros_like(valid_rows)
        torque_saturated = torch.zeros_like(invalid_torque)

    p = list(TORQUE_INDICES)
    center = spec.motor_center.to(dtype=base23.dtype, device=base23.device)
    scale = spec.motor_scale.to(dtype=base23.dtype, device=base23.device)
    low = spec.motor_low.to(dtype=base23.dtype, device=base23.device)
    high = spec.motor_high.to(dtype=base23.dtype, device=base23.device)
    kp = spec.kp.to(dtype=base23.dtype, device=base23.device)
    target_req = requested[..., p]
    total_req = target_req + torque / kp
    position_target = target_req.clamp(low[p], high[p])
    total_target = total_req.clamp(low[p], high[p])
    inside = ((target_req >= low[p]) & (target_req <= high[p])
              & (total_req >= low[p]) & (total_req <= high[p]))
    torque_exec = torch.where(inside, torque, kp * (total_target - position_target))

    motor_target = requested[..., :22].clone()
    motor_target[..., p] = total_target
    motor_target = torch.maximum(torch.minimum(motor_target, high), low)
    jaw_target = requested[..., 22].clamp(0., JAW_TRAVEL)
    motor_norm = ((motor_target - center) / scale).clamp(-1., 1.)
    jaw_norm = (jaw_target * (2. / JAW_TRAVEL) - 1.).clamp(-1., 1.)
    motor23 = torch.cat((motor_norm, jaw_norm[..., None]), dim=-1)
    exec41 = torch.cat((position_target.new_zeros((*position_target.shape[:-1], 22)), jaw_target[..., None]), dim=-1)
    exec41[..., :22] = torch.maximum(torch.minimum(requested[..., :22], high), low)
    exec41[..., p] = position_target
    exec41 = torch.cat((exec41, torque_exec), dim=-1)
    projected = ((target_req != position_target) | (total_req != total_target)).any(-1)
    action_saturated = action_logits.abs().gt(2.29756).any(-1)
    clip_flags = torch.stack((action_saturated,
                              torque_saturated, projected, invalid_torque), dim=-1)
    return DualExec(exec41, motor23, clip_flags, base23, residual, torque_exec)

