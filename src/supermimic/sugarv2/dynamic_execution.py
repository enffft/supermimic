"""Pure Torch execution mapping for the M1 dual-head Teacher.

The torque head is converted to equivalent position targets before the
existing 24-actuator MuJoCo adapter. This keeps collection, imagination and
evaluation on one differentiable command mapping without changing legacy v3.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from supermimic.kinematics.rotations import heading_yaw, projected_gravity, quat_apply_inverse, wrap_to_pi
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import ACTIONS, WHEELS
from supermimic.sugarv2.dynamic_dual_head import TORQUE_DIM
from supermimic.sugarv2.dynamic_reference import JOINTS, POSITION_JOINTS, REF_TCP, ROOT, VELOCITIES
from supermimic.sugarv2.dynamic_priors import OFFSET_LIMIT_RAD, calibrated_anchor, servo_parameters


ACTION_DIM = ACTIONS
EXEC_DIM = 41
MOTOR_DIM = 23
TORQUE_INDICES = tuple(POSITION_JOINTS)
TORQUE_JOINT_NAMES = tuple(M1_JOINTS[i] for i in TORQUE_INDICES)
ZERO_CENTERED_TORQUE = "zero_centered_v1"
STANDING_RESIDUAL_TORQUE = "standing_residual_v1"


def learned_torque(logits, bound, default=None, residual_scale=None):
    residual = logits.tanh()
    if default is None:
        return bound * residual
    return (default + residual_scale * residual).clamp(-bound, bound)



def _require(condition, message):
    condition = torch.as_tensor(condition).all()
    if condition.device.type == "cpu":
        if not bool(condition):
            raise ValueError(message)
    else:
        torch._assert_async(condition, message)


@dataclass(frozen=True)
class ExecutionSpec:
    motor_center: torch.Tensor  # [22], logical M1 joint order
    motor_scale: torch.Tensor  # [22]
    motor_low: torch.Tensor  # [22], physical target limits
    motor_high: torch.Tensor  # [22]
    kp: torch.Tensor  # [18], TORQUE_INDICES order
    action_residual_scale: torch.Tensor  # [23], A23 order
    torque_bound: torch.Tensor  # [18], TORQUE_INDICES order
    torque_bound_factor: float = 1.2
    torque_default: torch.Tensor | None = None
    torque_residual_scale: torch.Tensor | None = None

    def with_torque_calibration(self, calibration, control_signature):
        if (calibration.get("version") != STANDING_RESIDUAL_TORQUE
                or calibration.get("control") != control_signature
                or tuple(calibration.get("joint_names", ())) != TORQUE_JOINT_NAMES):
            raise ValueError("Standing torque calibration does not match the execution contract")
        default = self.kp.new_tensor(calibration["torque_default"])
        scale = self.kp.new_tensor(calibration["torque_residual_scale"])
        kp = self.kp.new_tensor(calibration["kp"])
        bound = self.kp.new_tensor(calibration["torque_bound"])
        if any(value.shape != self.kp.shape for value in (default, scale, kp, bound)):
            raise ValueError("Standing torque calibration requires 18 ordered joint values")
        if (not torch.equal(kp, self.kp) or not torch.allclose(bound, self.torque_bound, rtol=1e-6, atol=1e-6)
                or not (torch.isfinite(default) & torch.isfinite(scale) & (default.abs() <= bound) & (scale > 0)).all()):
            raise ValueError("Invalid standing torque gains, center, or residual scales")
        return replace(self, torque_default=default, torque_residual_scale=scale)

    @classmethod
    def from_action_definition(cls, meta, kp, device=None, action_config=None, torque_bound_factor=1.2):
        tensor = lambda key: torch.as_tensor(meta[key], dtype=torch.float32, device=device)
        center, scale = tensor("action_default_position"), tensor("action_scale")
        low, high = tensor("action_lower"), tensor("action_upper")
        if any(value.shape != (22,) for value in (center, scale, low, high)):
            raise ValueError("Dual execution requires 22-joint motor coordinates")
        if not torch.isfinite(torch.stack((center, scale, low, high))).all() or (scale <= 0).any() or (low > high).any():
            raise ValueError("Invalid dual execution motor coordinates")
        leg_scale = 0.10 if action_config is None else action_config.leg_residual_scale_rad
        wheel_scale = 1.5 if action_config is None else action_config.wheel_residual_scale_rad_s
        arm_scale = 0.10 if action_config is None else action_config.arm_residual_scale_rad
        jaw_scale = 0.005 if action_config is None else action_config.jaw_residual_scale_m
        residual = torch.full((23,), leg_scale, dtype=torch.float32, device=device)
        residual[list(WHEELS)] = wheel_scale
        residual[16:22] = arm_scale
        residual[22] = jaw_scale
        kp = torch.as_tensor(kp, dtype=center.dtype, device=device)
        bound = kp * (OFFSET_LIMIT_RAD * torque_bound_factor)
        if kp.shape != (TORQUE_DIM,) or not (torch.isfinite(bound) & (bound > 0) & (kp > 0)).all():
            raise ValueError("Dual execution requires 18 finite positive gains and torque bounds")
        if not (torch.isfinite(residual) & (residual > 0)).all():
            raise ValueError("Dual execution requires positive finite residual scales")
        # The decomposition must fit the normalization used by Lane.
        low = torch.maximum(low, center - scale)
        high = torch.minimum(high, center + scale)
        if (low > high).any():
            raise ValueError("Physical motor ranges and normalized action ranges must intersect")
        return cls(center, scale, low, high, kp, residual, bound, torque_bound_factor)

    @classmethod
    def from_model(cls, meta, model, device=None, action_config=None, torque_bound_factor=1.2):
        _, _, gains, _ = servo_parameters(model)
        return cls.from_action_definition(meta, gains[list(TORQUE_INDICES)], device, action_config,
                                          torque_bound_factor)


@dataclass(frozen=True)
class DualExec:
    exec41: torch.Tensor  # [position targets 22, jaw target 1, total FF 18]
    motor23: torch.Tensor  # normalized position commands consumed by Lane
    clip_flags: torch.Tensor  # [offset clip, torque tanh clip, target projection, invalid torque]
    base23: torch.Tensor
    residual23: torch.Tensor
    torque18: torch.Tensor
    torque_pre: torch.Tensor
    action_saturated: torch.Tensor
    torque_saturated: torch.Tensor
    projected: torch.Tensor


def nominal_control(state, ref_current, ref_command, frame, impact, spec, *, basket_wait=None):
    """Construct the fixed kinematic baseline and tested wheel/J1/jaw feedback.

    ``ref_current`` is used only for feedback geometry. ``ref_command`` is the
    separately selected actuator frame (normally ``f + 1``). The returned
    23D vector uses joint targets in the first 22 slots and jaw opening in m.
    """
    if state.shape[-1] != 79 or ref_current.shape[-1] < 75 or ref_command.shape[-1] < 75:
        raise ValueError("Nominal controller expects state[79] and two 75D reference frames")
    batch = len(state)
    basket_wait = torch.zeros(batch, dtype=torch.bool, device=state.device) if basket_wait is None else basket_wait.bool()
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

    motors = ref_command[:, JOINTS][:, :22].clone()
    motors[:, list(WHEELS)] = ref_command[:, VELOCITIES][:, list(WHEELS)]
    command = calibrated_anchor(motors, spec.motor_center, spec.motor_scale)
    wheel_reference = command[:, list(WHEELS)]
    command[:, list(WHEELS)] = torch.where(basket_wait[:, None], 0., wheel_reference) + wheel_feedback

    target_tcp = ref_current[:, REF_TCP][:, :3]

    def shoulder_bearing(root):
        local = quat_apply_inverse(root[:, 3:7], target_tcp - root[:, :3])
        x, y = local[:, 0] - 0.155, local[:, 1]
        singular = (x.square() + y.square()) < 1e-10
        bearing = torch.atan2(torch.where(singular, 0., y), torch.where(singular, 1., x))
        return bearing, singular

    beta_actual, singular_actual = shoulder_bearing(actual_root)
    beta_reference, singular_reference = shoulder_bearing(reference_root)
    blend = ((frame.to(state.dtype) - impact.to(state.dtype) + 100.) / 50.).clamp(0., 1.)
    arm_feedback = blend * wrap_to_pi(beta_actual - beta_reference).clamp(-0.35, 0.35)
    arm_feedback = arm_feedback.masked_fill(singular_actual | singular_reference, 0.)
    command[:, 16] += arm_feedback

    opening = ref_command[:, JOINTS.stop - 2:JOINTS.stop].mean(-1)
    preload = 0.005 * ((0.045 - opening) / 0.015).clamp(0., 1.)
    jaw = calibrated_anchor(opening - preload, JAW_TRAVEL / 2, JAW_TRAVEL / 2)
    base = torch.cat((command, jaw[:, None]), dim=-1)
    feedback_diagnostics = torch.stack((error_x, error_y, yaw_error, arm_feedback,
                                        (singular_actual | singular_reference).to(state.dtype)), dim=-1)
    return base, feedback_diagnostics


def prior_features(reference, support_bits, q_center, q_scale):
    """Build the 46D same-command-frame feature vector; torque is never input."""
    center = torch.as_tensor(q_center, dtype=reference.dtype, device=reference.device)[list(TORQUE_INDICES)]
    scale = torch.as_tensor(q_scale, dtype=reference.dtype, device=reference.device)[list(TORQUE_INDICES)]
    if center.shape != (18,) or scale.shape != (18,):
        raise ValueError("Prior feature position normalization must have 18 positive scales")
    _require(scale > 0, "Prior feature position normalization must have positive scales")
    joints = (reference[..., JOINTS][:, list(TORQUE_INDICES)] - center) / scale
    speed_scale = reference.new_tensor([5.] * 12 + [4.] * 6)
    velocity = reference[..., VELOCITIES][:, list(TORQUE_INDICES)] / speed_scale
    gravity = projected_gravity(reference[:, 3:7])
    omega_body = quat_apply_inverse(reference[:, 3:7], reference[:, 10:13]) / 2.
    support_bits = support_bits.to(device=reference.device)
    if support_bits.ndim == 1:
        support = torch.stack(tuple(((support_bits.long() >> i) & 1) for i in range(4)), dim=-1)
    elif support_bits.shape[-1] == 4:
        support = support_bits
    else:
        raise ValueError("Support must be packed uint8 bits [B] or four explicit indicators [B, 4]")
    support = support.to(dtype=reference.dtype)
    return torch.cat((joints, velocity, gravity, omega_body, support), dim=-1)


def map_control(base23, action_logits, torque_logits, spec: ExecutionSpec, *, table_torque=None,
                table_valid=None, movement_perturbation=None) -> DualExec:
    """Project two heads into safe, equivalent-position motor commands.

    ``base23`` is the fixed geometry controller plus the already-audited wheel,
    J1 and jaw feedback.  A supplied ``table_torque`` selects the fixed table
    comparison; otherwise the learned head produces the complete 18D term.
    """
    if base23.shape[-1] != ACTION_DIM or action_logits.shape != base23.shape:
        raise ValueError("Dual movement inputs must both be [..., 23]")
    if torque_logits is None and table_torque is None:
        raise ValueError("Expected learned torque logits or a fixed table")
    if torque_logits is not None and torque_logits.shape != (*base23.shape[:-1], TORQUE_DIM):
        raise ValueError("Dual torque logits must be [..., 18]")
    finite_rows = torch.isfinite(base23).all(-1) & torch.isfinite(action_logits).all(-1)
    if torque_logits is not None:
        finite_rows = finite_rows & torch.isfinite(torque_logits).all(-1)
    _require(finite_rows,
             "Dual-head execution received non-finite inputs")

    residual = spec.action_residual_scale * action_logits.tanh()
    requested = base23 + residual
    if movement_perturbation is not None:
        requested = requested + movement_perturbation
    if table_torque is None:
        torque = learned_torque(torque_logits, spec.torque_bound, spec.torque_default, spec.torque_residual_scale)
        torque_saturated = torque_logits.tanh().abs() > .98
        if spec.torque_default is not None:
            torque_saturated = torque_saturated | (torque.abs() >= spec.torque_bound)
        invalid_torque = torch.zeros_like(torque_saturated[..., 0])
    else:
        if table_torque.shape != (*base23.shape[:-1], TORQUE_DIM):
            raise ValueError("Table torque must be [..., 18]")
        if table_valid is None:
            raise ValueError("A-prior execution requires explicit sidecar valid bits")
        torque = table_torque.to(dtype=base23.dtype, device=base23.device)
        _require(torch.isfinite(torque), "A-prior execution received non-finite labels")
        table_valid = table_valid.to(device=base23.device)
        if table_valid.dtype == torch.bool and table_valid.shape == base23.shape[:-1]:
            valid_rows = table_valid
        elif table_valid.shape == torque.shape:
            valid_rows = table_valid.bool().all(-1)
        elif table_valid.shape == base23.shape[:-1]:
            valid_rows = (table_valid.long() & ((1 << TORQUE_DIM) - 1)) == ((1 << TORQUE_DIM) - 1)
        else:
            raise ValueError("A-prior valid mask must be [..., 18] or packed [...]")
        # Missing support/invalid labels are explicit zero-prior fallbacks. Keep
        # the row marked so collection and evaluation can report the fallback.
        torque = torch.where(valid_rows[..., None], torque, torch.zeros_like(torque))
        invalid_torque = ~valid_rows
        torque_saturated = torch.zeros_like(torque, dtype=torch.bool)

    exec41, projected = _project_motion(requested, torque, spec)
    motor23 = compose_motor23(exec41, spec)
    action_saturated = action_logits.tanh().abs() > .98
    clip_flags = torch.stack((action_saturated.any(-1), torque_saturated.any(-1),
                              projected.any(-1), invalid_torque), dim=-1)
    return DualExec(exec41, motor23, clip_flags, base23, residual, exec41[..., ACTION_DIM:],
                    torque, action_saturated, torque_saturated, projected)


def _project_motion(requested, torque, spec):
    p = list(TORQUE_INDICES)
    low = spec.motor_low.to(requested)
    high = spec.motor_high.to(requested)
    kp = spec.kp.to(requested)
    target_req = requested[..., p]
    total_req = target_req + torque / kp
    position_target = target_req.clamp(low[p], high[p])
    total_target = total_req.clamp(low[p], high[p])
    inside = ((target_req >= low[p]) & (target_req <= high[p])
              & (total_req >= low[p]) & (total_req <= high[p]))
    torque_exec = torch.where(inside, torque, kp * (total_target - position_target))

    motor_target = requested[..., :22].clamp(low, high)
    jaw_target = requested[..., 22:].clamp(0., JAW_TRAVEL)
    position = torch.cat((motor_target, jaw_target), dim=-1)
    position[..., p] = position_target
    exec41 = torch.cat((position, torque_exec), dim=-1)
    projected = requested != position
    projected[..., p] |= total_req != total_target
    return exec41, projected


def compose_motion(motion, torque, spec: ExecutionSpec):
    """Project a complete 23D motion target and compose its independent feedforward."""
    if motion.shape[-1] != ACTION_DIM or torque.shape != (*motion.shape[:-1], TORQUE_DIM):
        raise ValueError("Expected complete motion [..., 23] and feedforward [..., 18]")
    _require(torch.isfinite(motion), "Motion targets must be finite")
    _require(torch.isfinite(torque), "Feedforward torque must be finite")
    low = torch.cat((spec.motor_low, motion.new_zeros(1)))
    high = torch.cat((spec.motor_high, motion.new_full((1,), JAW_TRAVEL)))
    execution, _ = _project_motion(motion.clamp(low, high), torque, spec)
    return compose_motor23(execution, spec), execution


def compose_motor23(exec41, spec: ExecutionSpec):
    """Reconstruct normalized commands from the projected SI decomposition."""
    if exec41.shape[-1] != EXEC_DIM:
        raise ValueError("Dual execution commands must have 41 components")
    p = list(TORQUE_INDICES)
    motor = exec41[..., :22].clone()
    motor[..., p] = motor[..., p] + exec41[..., ACTION_DIM:] / spec.kp
    motor = motor.clamp(spec.motor_low, spec.motor_high)
    motor_norm = ((motor - spec.motor_center) / spec.motor_scale).clamp(-1., 1.)
    jaw_norm = (exec41[..., 22:23] * (2. / JAW_TRAVEL) - 1.).clamp(-1., 1.)
    return torch.cat((motor_norm, jaw_norm), dim=-1)


def motion_to_motor23(motion, spec: ExecutionSpec, *, validate=True):
    """Map SI motion to the existing normalized position/velocity servos."""
    if motion.shape[-1] != ACTION_DIM:
        raise ValueError("Expected a complete 23D motion target")
    if validate:
        _require(torch.isfinite(motion), "Motion targets must be finite")
    target = motion[..., :22].clamp(spec.motor_low, spec.motor_high)
    motor = ((target - spec.motor_center) / spec.motor_scale).clamp(-1., 1.)
    jaw = (motion[..., 22:].clamp(0., JAW_TRAVEL) * (2. / JAW_TRAVEL) - 1.).clamp(-1., 1.)
    return torch.cat((motor, jaw), dim=-1)
