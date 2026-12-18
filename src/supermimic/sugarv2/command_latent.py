"""M1 reference encoder and deployable Command–Latent motion decoder."""

import torch
from torch import nn

from supermimic.kinematics.rotations import (
    heading_quat,
    heading_yaw,
    projected_gravity,
    quat_apply_inverse,
)
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES, JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import BALL, TCP, WHEELS
from supermimic.sugarv2.dynamic_control import basket_heading_error
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, compose_motion
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    COMMAND,
    GRASP_END,
    HOLD,
    JOINTS,
    PLACE,
    RECOVER,
    REF_TCP,
    SETTLE,
    TASK,
    VELOCITIES,
)
from supermimic.sugarv2.learned_dynamics import (
    ARMS,
    LEGS,
    OBSERVATION_NAMES,
    PROPRIO_DIM,
    physical_proprioception,
)
from supermimic.world_model.dynamics import MLP

OBSERVATION_DIM = 78
HISTORY_FRAMES = 10
TASK_DIM = 4
COMMAND_DIM = 6
LATENT_DIM = 64
REFERENCE_OFFSETS = (0, 1, 2, 3, 5, 8, 12, 18, 25, 35)
REFERENCE_FRAME_DIM = 56
REFERENCE_DIM = len(REFERENCE_OFFSETS) * REFERENCE_FRAME_DIM
DECODER_DIM = HISTORY_FRAMES * OBSERVATION_DIM + TASK_DIM + COMMAND_DIM + LATENT_DIM
ACTION_GROUPS = {"leg": LEGS, "wheel": WHEELS, "arm": ARMS, "jaw": (22,)}
CONTRACT = "m1_command_latent_full_motion"
ENCODER_HIDDEN = (512, 256, 128)
DECODER_HIDDEN = (512, 256, 128)
INPUT_CLIP = 15.0
NETWORK_CONTRACT = {
    "version": 3,
    "encoder_hidden": list(ENCODER_HIDDEN),
    "decoder_hidden": list(DECODER_HIDDEN),
    "reference_normalization": "fixed_per_frame",
    "input_clip": INPUT_CLIP,
}
INPUT_CONTRACT = {
    "version": 2,
    "observation_fields": [
        *OBSERVATION_NAMES,
        *(f"last_motor23_{i}" for i in range(23)),
        "base_height_m",
        "tcp_body_x_m",
        "tcp_body_y_m",
        "tcp_body_z_m",
    ],
    "history_frames": HISTORY_FRAMES,
    "history_order": "oldest_to_current",
    "task_fields": ["target_body_x_m", "target_body_y_m", "target_body_z_m", "place_mode"],
    "command_fields": ["vx", "vy", "wz", "tcp_body_x_m", "tcp_body_y_m", "tcp_body_z_m"],
    "reference_offsets": list(REFERENCE_OFFSETS),
    "reference_fields": [
        ["leg_position", 12],
        ["leg_velocity", 12],
        ["wheel_speed", 4],
        ["arm_position", 6],
        ["arm_velocity", 6],
        ["jaw_slide", 1],
        ["jaw_speed", 1],
        ["projected_gravity", 3],
        ["heading_linear_velocity", 3],
        ["body_angular_velocity", 3],
        ["base_height", 1],
        ["actual_heading_xy_error", 2],
        ["relative_yaw_sin_cos", 2],
    ],
    "reference_dim": REFERENCE_DIM,
    "latent_dim": LATENT_DIM,
    "decoder_dim": DECODER_DIM,
}


def physical_observation(state, last, floor, *, proprio=None):
    """Deployment observation in SI units with the last normalized Motor23."""
    if proprio is None:
        proprio = physical_proprioception(state)
    return torch.cat(
        (
            proprio,
            last,
            state[:, 2:3] - floor,
            quat_apply_inverse(state[:, 3:7], state[:, TCP] - state[:, :3]),
        ),
        dim=-1,
    )


class ObservationHistory:
    """Pre-control samples through the most recent action in each lane."""

    def __init__(self, count):
        self.window = torch.zeros(count, HISTORY_FRAMES, OBSERVATION_DIM)
        self.ready = torch.zeros(count, dtype=torch.bool)

    def push(self, observation):
        shifted = torch.cat((self.window[:, 1:], observation[:, None]), dim=1)
        self.window = torch.where(self.ready[:, None, None], shifted, observation[:, None])
        self.ready.fill_(True)
        return self.window

    def reset(self, rows):
        self.ready[rows] = False

    def capture(self, rows):
        ready = self.ready[rows]
        window = self.window[rows].masked_fill(~ready[:, None, None], 0.0)
        return {"observation_history": window, "history_ready": ready}

    def restore(self, rows, snapshot):
        window, ready = snapshot["observation_history"], snapshot["history_ready"]
        if window.shape != self.window[rows].shape or ready.shape != self.ready[rows].shape:
            raise ValueError("Snapshot observation history has an incompatible shape")
        # Previously returned windows can still be held in a PPO rollout.
        self.window = self.window.clone()
        self.window[rows] = window
        self.ready[rows] = ready


def explicit_command(reference):
    tcp = reference[:, REF_TCP.start : REF_TCP.start + 3]
    return torch.cat(
        (
            reference[:, COMMAND],
            quat_apply_inverse(reference[:, 3:7], tcp - reference[:, :3]),
        ),
        dim=-1,
    )


def unified_task(bank, state, clip, gate):
    target, mode = bank.task_target(state, clip, gate)
    return torch.cat((quat_apply_inverse(state[:, 3:7], target - state[:, :3]), mode), dim=-1)


def future_reference(bank, state, clip, frame, gate, *, return_stopped=False):
    task = gate[:, TASK]
    place = gate[:, PLACE].bool()
    marks = bank.events[clip, task]
    end = bank.future_end(clip, gate)
    terminal = bank.length[clip] - 1
    frame = frame.clamp_min(0).minimum(terminal)
    waiting = bank.stationary(clip, frame, gate)
    if waiting is None:
        waiting = torch.zeros_like(place)
    # Predict only within the currently authorized part of the active target's motion.
    if bank.freeze_at_grasp_end:
        grasp_end = marks[:, GRASP_END]
        contact_ready = gate[:, HOLD] >= GRASP_HOLD_FRAMES
        if bank.reference_gripper:
            contact_ready = contact_ready | gate[:, ASSIST_ACTIVE].bool()
        needs_contact = ~place & (frame <= grasp_end) & ~contact_ready
        end = torch.where(needs_contact, end.minimum(grasp_end), end)
    if bank.basket_wait_steps:
        turn_end = bank.basket_turn_ends[clip, task]
        needs_heading = (
            place
            & (frame <= turn_end)
            & (basket_heading_error(state, bank.basket).abs() > bank.basket_tolerance)
        )
        end = torch.where(needs_heading, end.minimum(turn_end), end)
        waiting = waiting | (needs_heading & (frame == turn_end))
    # Match the placement gate's settled-ball and arm clearance conditions.
    tcp = state[:, TCP]
    outside = ((tcp[:, :2] - bank.basket[:2]).abs() >= bank.half + 0.04).any(-1)
    safe = (outside | (tcp[:, 2] > bank.rim + 0.12)) & ((tcp - state[:, BALL]).norm(dim=-1) > 0.12)
    ready = (gate[:, SETTLE] >= GRASP_HOLD_FRAMES) & safe
    recover = marks[:, RECOVER]
    needs_withdrawal = place & ~ready & (frame <= recover)
    end = torch.where(needs_withdrawal, end.minimum(recover), end)
    waiting = waiting | (~place & (frame >= end)) | (needs_withdrawal & (frame == recover))
    waiting = waiting | (frame == terminal)
    end = torch.where(waiting, frame, end.maximum(frame)).minimum(terminal)
    requested = frame[:, None] + frame.new_tensor(REFERENCE_OFFSETS)
    ref = bank.at(clip[:, None], requested.minimum(end[:, None]))
    stopped = waiting[:, None] | (requested > end[:, None])
    # Preserve poses while zeroing every velocity channel in the Teacher view.
    for fields in (slice(7, 13), VELOCITIES, COMMAND):
        ref[..., fields] = ref[..., fields].masked_fill(stopped[..., None], 0.0)
    return (ref, stopped) if return_stopped else ref


def reference_features(state, future, floor):
    q, qd = future[..., JOINTS], future[..., VELOCITIES]
    ref_quat = future[..., 3:7]
    heading = heading_quat(state[:, None, 3:7]).expand_as(ref_quat)
    displacement = quat_apply_inverse(heading, future[..., :3] - state[:, None, :3])
    yaw = heading_yaw(ref_quat) - heading_yaw(state[:, None, 3:7])
    return torch.cat(
        (
            q[..., list(LEGS)],
            qd[..., list(LEGS)],
            qd[..., list(WHEELS)],
            q[..., list(ARMS)],
            qd[..., list(ARMS)],
            q[..., -2:].mean(-1, keepdim=True),
            qd[..., -2:].mean(-1, keepdim=True),
            projected_gravity(ref_quat),
            quat_apply_inverse(heading_quat(ref_quat), future[..., 7:10]),
            quat_apply_inverse(ref_quat, future[..., 10:13]),
            future[..., 2:3] - floor,
            displacement[..., :2],
            yaw.sin()[..., None],
            yaw.cos()[..., None],
        ),
        dim=-1,
    )


def reference_conditions(bank, state, clip, frame, gate):
    future = future_reference(bank, state, clip, frame, gate)
    return (
        unified_task(bank, state, clip, gate),
        explicit_command(future[:, 0]),
        reference_features(state, future, bank.signature[1]).flatten(1),
    )


def conditions(bank, state, last, clip, frame, gate, *, proprio=None):
    observation = physical_observation(state, last, bank.signature[1], proprio=proprio)
    return observation, *reference_conditions(bank, state, clip, frame, gate)


def motor_coordinates(spec):
    return (
        torch.cat((spec.motor_center, spec.kp.new_tensor([JAW_TRAVEL / 2]))),
        torch.cat((spec.motor_scale, spec.kp.new_tensor([JAW_TRAVEL / 2]))),
    )


def motion_bounds(spec):
    return (
        torch.cat((spec.motor_low, spec.kp.new_zeros(1))),
        torch.cat((spec.motor_high, spec.kp.new_tensor([JAW_TRAVEL]))),
    )


def inverse_motion(motor, torque, spec):
    """Nearest legal motion to a requested normalized equivalent motor command."""
    center, scale = motor_coordinates(spec)
    target = center + scale * motor
    raw = target.clone()
    raw[..., list(TORQUE_INDICES)] -= torque / spec.kp
    low, high = motion_bounds(spec)
    return raw.clamp(low, high), raw, target


def normalize_inputs(values, center, scale):
    return ((values - center) / scale).clamp(-INPUT_CLIP, INPUT_CLIP)


class ActionDecoder(nn.Module):
    """Standalone physical observation, SI command and latent to complete motion target."""

    def __init__(self, spec, proprio_center, proprio_scale, *, policy_bounds=None):
        super().__init__()
        if proprio_center.numel() != PROPRIO_DIM:
            raise ValueError("Expected the M1 proprioceptive contract")
        tail_center = spec.kp.new_zeros(OBSERVATION_DIM - PROPRIO_DIM)
        tail_center[23] = 0.35
        tail_scale = spec.kp.new_tensor([1.0] * 23 + [0.15] + [0.5] * 3)
        cmd_scale = spec.kp.new_tensor([0.6, 0.4, 1.2, 0.5, 0.5, 0.5])
        action_center, motor_scale = motor_coordinates(spec)
        low, high = motion_bounds(spec)
        if policy_bounds is not None:
            action_center, low, high = policy_bounds
        buffers = {
            "obs_center": torch.cat((proprio_center.to(spec.kp), tail_center)),
            "obs_scale": torch.cat((proprio_scale.to(spec.kp), tail_scale)),
            "task_scale": spec.kp.new_tensor([1.0, 1.0, 0.5, 1.0]),
            "command_scale": cmd_scale,
            "action_center": action_center,
            "action_lower": low,
            "action_upper": high,
            "negative_scale": action_center - low,
            "positive_scale": high - action_center,
            "motor_scale": motor_scale,
        }
        for name, value in buffers.items():
            self.register_buffer(name, value)
        self.network = MLP(DECODER_DIM, DECODER_HIDDEN, 23, last_gain=0.035)
        if policy_bounds is not None:
            nn.init.uniform_(self.network.net[-1].weight, -0.01, 0.01)
            nn.init.zeros_(self.network.net[-1].bias)

    def logits(self, observation_history, task, command, latent):
        if observation_history.shape[-2:] != (HISTORY_FRAMES, OBSERVATION_DIM):
            raise ValueError("Expected ten ordered 78D observation frames")
        history = normalize_inputs(observation_history, self.obs_center, self.obs_scale)
        task = normalize_inputs(task, 0.0, self.task_scale)
        command = normalize_inputs(command, 0.0, self.command_scale)
        return self.network(torch.cat((history.flatten(-2), task, command, latent), dim=-1))

    def motion(self, logits):
        action = logits.tanh()
        scale = torch.where(logits >= 0, self.positive_scale, self.negative_scale)
        return (self.action_center + scale * action).clamp(self.action_lower, self.action_upper)

    def forward(self, observation_history, task, command, latent):
        return self.motion(self.logits(observation_history, task, command, latent))


class CommandLatentTeacher(nn.Module):
    def __init__(self, decoder, *, reference_birth=None):
        super().__init__()
        self.encoder = MLP(REFERENCE_DIM, ENCODER_HIDDEN, LATENT_DIM)
        self.decoder = decoder
        birth = decoder.action_center if reference_birth is None else reference_birth
        # The calibrated motor center for position joints is the audited birth pose.
        center = birth.new_zeros(REFERENCE_FRAME_DIM)
        center[:12] = birth[list(LEGS)]
        center[28:34] = birth[list(ARMS)]
        center[40] = JAW_TRAVEL / 2
        center[51] = 0.35
        # Match reference_features field order. Every velocity center is zero.
        scale = birth.new_tensor([
            *([1.0] * 12),  # leg position
            *([5.0] * 12),  # leg velocity
            *([9.0] * 4),   # wheel speed
            *([1.0] * 6),   # arm position
            *([4.0] * 6),   # arm velocity
            JAW_TRAVEL / 2, 0.3,  # jaw slide and speed
            1.0, 1.0, 1.0,  # projected gravity
            0.6, 0.6, 0.45,  # heading linear velocity
            2.0, 2.0, 2.0,  # body angular velocity
            0.15,  # base height
            0.5, 0.5,  # heading-plane position error
            1.0, 1.0,  # relative yaw
        ])
        self.register_buffer("reference_center", center)
        self.register_buffer("reference_scale", scale)

    def normalize_reference(self, reference_features):
        frames = reference_features.unflatten(-1, (len(REFERENCE_OFFSETS), REFERENCE_FRAME_DIM))
        return normalize_inputs(frames, self.reference_center, self.reference_scale).flatten(-2)

    def encode(self, command, reference_features):
        return command, self.encoder(self.normalize_reference(reference_features)).tanh()

    def forward(self, observation_history, task, command, reference_features):
        return self.decoder.logits(
            observation_history, task, *self.encode(command, reference_features)
        )


class TeacherControl:
    """Glue used only on the reference-controlled simulation path."""

    def __init__(self, actor, dynamics, spec, count):
        self.actor, self.dynamics, self.spec = actor, dynamics, spec
        self.history = ObservationHistory(count)

    def condition(self, bank, state, last, clip, frame, gate):
        observation, task, command, reference = conditions(bank, state, last, clip, frame, gate)
        return self.history.push(observation), task, command, reference

    @torch.no_grad()
    def feedforward(self, state):
        proprio = physical_proprioception(state).to(self.dynamics.kp.device)
        torque, _ = self.dynamics.limited(proprio[:, None])
        return torque.to(state.device)

    def execute(self, raw, state, *, torque=None):
        torque = self.feedforward(state) if torque is None else torque
        return compose_motion(self.actor.decoder.motion(raw), torque, self.spec)


def exploration_std(decoder, means):
    """Calibrate a frozen per-channel Gaussian using local tanh sensitivity."""
    physical = means.new_full((23,), 0.0085)
    physical[list(WHEELS)] = 0.165
    physical[list(ARMS)] = 0.009
    physical[-1] = 0.0007
    scale = torch.where(means >= 0, decoder.positive_scale, decoder.negative_scale)
    # Robust typical slope, with a floor for closed or fully open jaws and rare limits.
    slope = (scale * (1.0 - means.tanh().square())).median(dim=0).values
    floor = 0.05 * (decoder.positive_scale + decoder.negative_scale) / 2
    return (physical / slope.maximum(floor)).clamp(0.001, 0.25)
