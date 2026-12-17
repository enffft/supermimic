"""Packed shared ball collection references and command–latent conditioning."""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from supermimic.kinematics.rotations import (
    heading_quat,
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_integrate,
    quat_mul,
    quat_normalize,
    rot6d_from_quat,
)
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES, JAW_TRAVEL, reference_joints
from supermimic.sugarv2.ball_teacher import (
    ACTIONS,
    ASSIST_OPENING_M,
    BALL,
    BALL_VEL,
    CONTACT,
    FUTURE,
    GOAL_SIZE,
    QD,
    STATE_SIZE,
    TCP,
    WHEELS,
    Q,
    assisted_release,
    regularize,
)
from supermimic.sugarv2.dynamic_control import (
    ActionConfig,
    TaskConfig,
    FIXED_PRIOR_RESIDUAL,
    TABLE_CONTROL_MODES,
    basket_heading_error,
    execute_action,
    heading_velocity,
    jaw_slide,
    root_pose_errors,
)
from supermimic.sugarv2.dynamic_wheels import (
    LEG_INDICES,
    wheel_contact_kinematics,
    wheel_position_fk,
    wheel_soft_contact,
)
from supermimic.sugarv2.interaction_reference import DT
from supermimic.world_model.dynamics import MLP, DynamicsMLP

ROOT, JOINTS, VELOCITIES = slice(0, 13), slice(13, 37), slice(37, 61)
REF_TCP, REF_BALL, ATTACHED, COMMAND = slice(61, 68), slice(68, 71), slice(71, 72), slice(72, 75)
FRAME_SIZE = COMMAND.stop
TOOL = slice(STATE_SIZE, STATE_SIZE + 4)
TCP_VEL = slice(TOOL.stop, TOOL.stop + 3)
DYNAMIC_SIZE = TCP_VEL.stop
MIN_ROOT_HEIGHT, MAX_TILT_ERROR = .18, .293
# Upper bound of the fixed positive terms. The learner adds configurable weights.
IMAGINED_REWARD_MAX = .5 + 1.2 + .35 + 1.6 + 3. + 10.
LEGACY_ROOT_REWARD_MAX = 1. + .6


def fall_metrics(state, floor):
    height = state[..., 2] - (floor + MIN_ROOT_HEIGHT)
    tilt = 2. * state[..., 4:6].square().sum(-1) - MAX_TILT_ERROR
    return height, tilt


def soft_fall(state, floor, height_softness, tilt_softness):
    height, tilt = fall_metrics(state, floor)
    return torch.maximum(-height / height_softness, tilt / tilt_softness).sigmoid()

BALL_Z = BALL.stop - 1
POSITION_JOINTS = tuple(index for index in range(22) if index not in WHEELS)
OBS_SIZE = 10 + len(POSITION_JOINTS) + 1 + 22 + 1 + ACTIONS + 9 + 6 + 3
LATENT_SIZE = 64
CONDITION_SIZE = 4 + 3
CONTEXT_SIZE = OBS_SIZE + CONDITION_SIZE

# Per-environment bookkeeping, replicated in imagination.
PLACE, HOLD, WAIT, LOST, RELEASED, SETTLE, TASK, PLACED = range(8)
ASSIST_OPEN, ASSIST_ACTIVE = 8, 9
GATE_SIZE = 10
BASKET_WAIT = GATE_SIZE
GATE_WAIT_FRAMES = 50
MAX_BALLS = 4
PRIOR_STORAGE = ("prior_torque", "prior_valid", "prior_support", "prior_flags")
CRITIC_TASK_FEATURES = 11
IMPACT, GRASP_END, LIFT, RELEASE, SETTLED, RECOVER = range(6)
EVENT_NAMES = "grasp_start", "grasp_end", "safe_lift", "release", "settled", "retract_end"
INTERACTION_METRICS = ("reward_linear_velocity", "reward_yaw_rate", "reward_relative_position",
                       "reward_grasp_alignment", "reward_bilateral_contact", "tcp_ball_distance",
                       "relative_position_error", "vx_tracking_mae", "vy_tracking_mae", "yaw_rate_tracking_mae")
STABILITY_REWARD_METRICS = ("reward_root_xy", "reward_root_height", "reward_root_tilt", "reward_root_yaw",
                            "reward_wheel_lateral_slip", "reward_grasp_wait_penalty")


@dataclass
class Reference:
    path: Path
    record: dict
    frames: np.ndarray
    events: np.ndarray
    order: np.ndarray
    release_points: np.ndarray
    basket_turn_ends: np.ndarray | None = None
    lift_caps: np.ndarray | None = None

    @property
    def joints(self):
        return self.frames[:, JOINTS]

    @classmethod
    def load(cls, path):
        record = json.loads((path / "record.json").read_text())
        if not record["accepted"] or not record["quality"]["geometric_checks_passed"]:
            raise ValueError(f"Unaudited reference {path}")
        scene = record["scene"]
        count = len(scene["balls"])
        order = np.asarray(scene["task_order"], dtype=np.int64)
        if (not 1 <= count <= MAX_BALLS or sorted(order) != list(range(count))
                or [ball["id"] for ball in scene["balls"]] != list(range(count))
                or scene["basket_pose"][3:] != [1., 0., 0., 0.]):
            raise ValueError(f"Invalid ball order or basket frame at {path}")
        length = record["length"]
        groups = record["events"]
        if count == 1 and "grasp_start" in groups:
            groups = {"0": groups}
        events = np.array([[groups[str(ball)][key] for key in EVENT_NAMES] for ball in order])
        if not (np.all((events > 0) & (events < length)) and np.all(np.diff(events, axis=1) > 0)
                and np.all(events[1:, IMPACT] > events[:-1, RECOVER] + 1)):
            raise ValueError(f"Out-of-order task events at {path}")
        with np.load(path / "episode.npz", allow_pickle=False) as data:
            root = np.column_stack([data[key] for key in ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel")])
            joints, speeds = reference_joints(data, slice(None), length)
            speeds[:, -2:] = data["gripper_qd"]
            ball_trace = data["ball_reference_positions"]
            rows = np.arange(length)
            task = np.searchsorted(events[:-1, RECOVER], rows, side="left")
            links = order[task]
            frames = np.column_stack((root, joints, speeds, data["grasp_center_pose_actual_world"],
                                      ball_trace[rows, links], data["object_attached_reference"][rows, links],
                                      data["base_command_body"])).astype(np.float32)
            release_points = ball_trace[events[:, RELEASE], order]
            turn_ends, lift_caps = [], []
            phase = data["task_phase"] if "task_phase" in data else None
            for ball, marks in zip(order, events, strict=True):
                boundary = groups[str(ball)].get("basket_turn_end", -1)
                if boundary < 0 and phase is not None:
                    # The generator labels the loaded pivot ALIGN, then starts the forward TRANSPORT.
                    start, stop = marks[LIFT], marks[RELEASE]
                    segments = np.flatnonzero(phase[start:stop] == "TRANSPORT")
                    if segments.size:
                        boundary = int(start + segments[0] - 1)
                turn_ends.append(boundary)
                lift_end_value = groups[str(ball)].get("lift_end")
                lift_end = marks[RELEASE] - 1 if lift_end_value is None else lift_end_value
                if not isinstance(lift_end, (int, np.integer)) or not marks[LIFT] <= lift_end < marks[RELEASE]:
                    raise ValueError(f"{path}: invalid lift_end for ball {ball}: {lift_end}")
                lift_caps.append(min(int(marks[LIFT]) + 12, lift_end))
            if not np.allclose(np.diff(data["time"]), DT):
                raise ValueError(f"Expected a 50 Hz reference at {path}")
        if frames.shape != (length, FRAME_SIZE) or not np.isfinite(frames).all():
            raise ValueError(f"Invalid frame data at {path}")
        return cls(path, record, frames, events, order, release_points, np.asarray(turn_ends),
                   np.asarray(lift_caps, dtype=np.int64))


class MotionBank:
    """Unpadded frame storage. Handles change only at a replay-aware compaction boundary."""

    def __init__(self, refs, observation_center, observation_scale, device, probabilities=None, *, assist_hold=False,
                 action=ActionConfig(), task=TaskConfig(), prior_source="none", prior_cache_dir=None,
                 prior_torque_bound_factor=1.2):
        self.device = torch.device(device)
        self.assist_hold = assist_hold
        self.reference_gripper = False
        self.action_config = action
        self.prior_source = prior_source
        self.prior_cache_dir = None if prior_cache_dir is None else Path(prior_cache_dir)
        self.prior_torque_bound_factor = float(prior_torque_bound_factor)
        self.prior_torque = self.prior_valid = self.prior_support = self.prior_flags = None
        self.execution_spec = self.dynamics_tables = None
        self.final_velocity = task.velocity_command == "heading_trajectory"
        self.grasp_wait_steps = round(task.grasp_wait_seconds / DT)
        self.freeze_at_grasp_end = bool(self.grasp_wait_steps)
        self.basket_wait_steps = round(task.basket_heading_wait_seconds / DT) if task.basket_heading_gate else 0
        self.basket_tolerance = np.deg2rad(task.basket_heading_tolerance_deg)
        self.gate_size = GATE_SIZE + bool(self.basket_wait_steps)
        self.tread = None
        self.wheel_coefficients = None
        self.records, self.paths, self.ids = [], [], {}
        self.used = 0
        self.frames = torch.empty((sum(len(ref.frames) for ref in refs), FRAME_SIZE), device=device)
        self.offset = torch.empty(0, dtype=torch.long, device=device)
        self.length = self.offset.clone()
        self.events = torch.empty((0, MAX_BALLS, len(EVENT_NAMES)), dtype=torch.long, device=device)
        self.lift_caps = torch.empty((0, MAX_BALLS), dtype=torch.long, device=device)
        self.basket_turn_ends = torch.empty((0, MAX_BALLS), dtype=torch.long, device=device)
        self.scene = torch.empty((0, MAX_BALLS, 3), device=device)
        self.release_points = self.scene.clone()
        self.order = torch.empty((0, MAX_BALLS), dtype=torch.long, device=device)
        self.ball_count = self.offset.clone()
        self.classes = []
        self.probabilities = probabilities
        self.signature = self.geometry(refs[0].record)
        self.basket = torch.tensor(self.signature[0][:3], device=device)
        self.half = torch.tensor(self.signature[2], device=device) / 2
        self.radius, self.rim = self.signature[5], self.signature[3] + self.signature[0][2]
        self.positions = torch.tensor(POSITION_JOINTS, device=device)
        self.legs = torch.tensor(LEG_INDICES, device=device)
        self.wheels = torch.tensor(WHEELS, device=device)
        self.arms = torch.tensor(POSITION_JOINTS[12:], device=device)
        self.moving_features = torch.zeros(FRAME_SIZE, device=device, dtype=torch.bool)
        self.moving_features[7:13] = True
        self.moving_features[VELOCITIES.start + self.wheels] = True
        self.moving_features[COMMAND] = True
        self.future = torch.tensor(FUTURE, device=device)
        self.q_center = torch.tensor((*observation_center, .025, .025), device=device)
        self.q_scale = torch.tensor((*observation_scale, .025, .025), device=device)
        self.speed_scale = torch.tensor((5.,) * 16 + (4.,) * 6 + (.3, .3), device=device)
        self.state_origin = torch.zeros(DYNAMIC_SIZE, device=device)
        self.state_origin[Q] = self.q_center
        self.state_scale = torch.cat((self.q_center.new_tensor((1., 1., .4, 1., 1., 1., 1., .6, .6, .45, 2., 2., 2.)),
                                      self.q_scale, self.speed_scale,
                                      self.q_center.new_tensor((1., 1., .4, 1., 1., .4, .6, .6, .6, 1., 1., 1., 1., 1., 1., .6, .6, .6))))
        # The model and observation/reward coordinates remain independent of the motor envelope.
        self.model_state_scale = self.state_scale.clone()
        self.model_state_origin = self.state_origin.clone()
        self.action_low = self.frames.new_full((ACTIONS,), -1.)
        self.action_high = self.frames.new_ones(ACTIONS)
        self.motor_center = self.frames.new_zeros(22)
        self.motor_scale = self.frames.new_ones(22)
        self.motor_residual = self.frames.new_full((22,), action.leg_residual_scale_rad)
        self.motor_residual[self.wheels] = action.wheel_residual_scale_rad_s
        self.motor_residual[self.arms] = action.arm_residual_scale_rad
        self.retiring = set()
        self.add(refs)

    def set_action_bounds(self, meta):
        center = self.frames.new_tensor(meta["action_default_position"])
        scale = self.frames.new_tensor(meta["action_scale"])
        self.action_low[:-1] = ((self.frames.new_tensor(meta["action_lower"]) - center) / scale).clamp_min(-1.)
        self.action_high[:-1] = ((self.frames.new_tensor(meta["action_upper"]) - center) / scale).clamp_max(1.)
        self.motor_center, self.motor_scale = center, scale

    @staticmethod
    def geometry(record):
        scene = record["scene"]
        return (scene["basket_pose"], scene["floor_height"], scene["basket_inner_size"], scene["basket_height"],
                scene["basket_thickness"], scene["balls"][0]["radius"], scene["ball_mass"],
                record["grasp_center_tool_m"])

    def basket_incompatibility(self, ref):
        if not self.basket_wait_steps:
            return None
        boundary = ref.basket_turn_ends
        if boundary is None or np.any((boundary <= ref.events[:, LIFT]) | (boundary >= ref.events[:, RELEASE])):
            return "missing loaded turn boundary"
        root = torch.from_numpy(ref.frames[boundary, ROOT])
        error = basket_heading_error(root, root.new_tensor(self.signature[0][:3])).abs()
        if (error > self.basket_tolerance).any():
            return f"reference cannot satisfy basket heading gate ({error.rad2deg().tolist()})"
        return None

    def add(self, refs):
        unique = {ref.record["id"]: ref for ref in refs if ref.record["id"] not in self.ids}
        refs = list(unique.values())
        if not refs:
            return 0
        if self.execution_spec is not None and self.dynamics_tables is None:
            raise RuntimeError("Attach prior sidecars only after the reference set is finalized")
        if any(self.geometry(ref.record) != self.signature for ref in refs):
            raise ValueError("Every reference must share the canonical basket, sphere and tool geometry")
        offsets, lengths = [], []
        events, scenes, goals, orders, counts, turns, caps = [], [], [], [], [], [], []
        end = self.used
        for ref in refs:
            offsets.append(end)
            lengths.append(len(ref.frames))
            end += lengths[-1]
            count = len(ref.order)
            counts.append(count)
            events.append(np.pad(ref.events, ((0, MAX_BALLS - count), (0, 0))))
            boundary = ref.basket_turn_ends if ref.basket_turn_ends is not None else np.full(count, -1)
            if reason := self.basket_incompatibility(ref):
                raise ValueError(f"{ref.path}: {reason}")
            turns.append(np.pad(boundary, (0, MAX_BALLS - count), constant_values=-1))
            lift_cap = (ref.lift_caps if ref.lift_caps is not None else
                        np.minimum(ref.events[:, LIFT] + 12, ref.events[:, RELEASE] - 1))
            if self.action_config.mode == FIXED_PRIOR_RESIDUAL:
                self.validate_table_lift(ref.record, ref.frames, lift_cap, ref.order)
            caps.append(np.pad(lift_cap, (0, MAX_BALLS - count), constant_values=-1))
            initial = np.asarray([ball["position"] for ball in ref.record["scene"]["balls"]])
            scenes.append(np.pad(initial, ((0, MAX_BALLS - count), (0, 0))))
            goals.append(np.pad(ref.release_points, ((0, MAX_BALLS - count), (0, 0))))
            orders.append(np.pad(ref.order, (0, MAX_BALLS - count)))
        sidecars = None
        if self.dynamics_tables is not None:
            # Validate every incoming sidecar before exposing reference handles.
            sidecars, identities = self.pack_table_labels(refs, self.dynamics_tables)
        if end > len(self.frames):
            frames = self.frames.new_empty((max(end, len(self.frames) + len(self.frames) // 2), FRAME_SIZE))
            frames[:self.used].copy_(self.frames[:self.used])
            self.frames = frames
        incoming = self.frames[self.used:end]
        # Avoid a second full host copy during initialization of a large bank.
        for ref, slot in zip(refs, incoming.split(lengths), strict=True):
            slot.copy_(torch.from_numpy(ref.frames))
        if self.final_velocity:
            # Bound transient tensor storage when resuming a large reference library.
            for frames in incoming.split(65536):
                frames[:, COMMAND] = heading_velocity(frames[:, ROOT])
        self.offset = torch.cat((self.offset, self.offset.new_tensor(offsets)))
        self.length = torch.cat((self.length, self.length.new_tensor(lengths)))
        self.events = torch.cat((self.events, self.events.new_tensor(np.stack(events))))
        self.lift_caps = torch.cat((self.lift_caps, self.lift_caps.new_tensor(np.stack(caps))))
        self.basket_turn_ends = torch.cat((self.basket_turn_ends, self.basket_turn_ends.new_tensor(np.stack(turns))))
        self.scene = torch.cat((self.scene, self.scene.new_tensor(np.stack(scenes))))
        self.release_points = torch.cat((self.release_points, self.release_points.new_tensor(np.stack(goals))))
        self.order = torch.cat((self.order, self.order.new_tensor(np.stack(orders))))
        self.ball_count = torch.cat((self.ball_count, self.ball_count.new_tensor(counts)))
        if sidecars is not None:
            for key, new in zip(PRIOR_STORAGE, sidecars, strict=True):
                old = getattr(self, key)
                if len(old) < len(self.frames):
                    grown = old.new_empty((len(self.frames), *old.shape[1:]))
                    grown[:self.used].copy_(old[:self.used])
                    setattr(self, key, grown)
                    old = grown
                old[self.used:end].copy_(new)
            self.prior_identity["entries"].extend(identities)
        for ref in refs:
            self.ids[ref.record["id"]] = len(self.records)
            self.records.append(ref.record)
            self.paths.append(ref.path.resolve())
        self.used = end
        self.refresh_sampling()
        return len(refs)

    def refresh_sampling(self):
        active = torch.ones_like(self.ball_count, dtype=torch.bool)
        if self.retiring:
            active[[self.ids[key] for key in self.retiring]] = False
        self.classes = [(active & (self.ball_count == n)).nonzero(as_tuple=True)[0] for n in range(1, MAX_BALLS + 1)]
        probabilities = [1.] * MAX_BALLS if self.probabilities is None else self.probabilities
        weights = self.ball_count.new_tensor(probabilities, dtype=torch.float32)
        self.class_weights = weights * weights.new_tensor([len(group) > 0 for group in self.classes])
        if not self.class_weights.any():
            raise ValueError("No references match the configured ball-count distribution")

    def compact(self, keep):
        """Move only retained segments at a synchronization point, keeping peak scratch bounded."""
        if self.prior_torque is not None and self.dynamics_tables is None:
            raise RuntimeError("Dual-head sidecars require fixed reference handles")
        indices = keep.tolist()
        if indices != sorted(set(indices)):
            raise ValueError("Retained Motion Bank handles must be ordered and unique")
        packed = ((self.frames, *(getattr(self, name) for name in PRIOR_STORAGE))
                  if self.dynamics_tables is not None else (self.frames,))
        offsets, written = [], 0
        for source, length in zip(self.offset[keep].tolist(), self.length[keep].tolist(), strict=True):
            offsets.append(written)
            if source != written:
                for values in packed:
                    values[written:written + length].copy_(values[source:source + length].clone())
            written += length
        for key in ("length", "events", "lift_caps", "basket_turn_ends", "scene", "release_points", "order", "ball_count"):
            value = getattr(self, key)
            setattr(self, key, value[keep.to(value.device)])
        self.used = written
        self.offset = self.offset.new_tensor(offsets)
        self.records = [self.records[i] for i in indices]
        self.paths = [self.paths[i] for i in indices]
        self.ids = {record["id"]: index for index, record in enumerate(self.records)}
        if self.dynamics_tables is not None:
            entries = self.prior_identity["entries"]
            self.prior_identity["entries"] = [entries[i] for i in indices]
        self.retiring.intersection_update(self.ids)
        self.refresh_sampling()

    def sample(self, count, rng):
        category = torch.multinomial(self.class_weights, count, replacement=True, generator=rng)
        draws = torch.rand(count, device=self.device, generator=rng)
        sample = torch.empty_like(category)
        for n, group in enumerate(self.classes):
            if len(group):
                rows = category == n
                sample[rows] = group[(draws[rows] * len(group)).long()]
        return sample

    def get_scene(self, clip):
        return self.scene[clip]

    def target(self, clip, gate):
        return self.order[clip, gate[:, TASK]]

    def at(self, clip, frame, *, stationary=None):
        ref = self.frames[self.offset[clip] + frame]
        return ref if stationary is None else ref.masked_fill(stationary[..., None] & self.moving_features, 0.)

    def grasp_waiting(self, clip, frame, gate):
        if not self.freeze_at_grasp_end:
            return None
        end = self.events[clip, gate[:, TASK], GRASP_END]
        ready = gate[:, HOLD] >= GRASP_HOLD_FRAMES
        if self.reference_gripper:
            ready = ready | gate[:, ASSIST_ACTIVE].bool()
        return (frame == end) & ~gate[:, PLACE].bool() & ~ready

    def reference_jaw(self, clip, frame, gate):
        command = self.command_frame(clip, frame, gate)
        return self.at(clip, command)[..., JOINTS][..., -2:].mean(-1, keepdim=True)

    def stationary(self, clip, frame, gate):
        grasp = self.grasp_waiting(clip, frame, gate)
        if not self.basket_wait_steps:
            return grasp
        heading = gate[:, BASKET_WAIT] > 0
        return heading if grasp is None else grasp | heading

    def wheel_contact(self, state):
        return wheel_contact_kinematics(state[..., ROOT], state[..., Q].index_select(-1, self.legs),
                                        state[..., QD].index_select(-1, self.legs), self.tread, self.signature[1],
                                        coefficients=self.wheel_coefficients)

    def fixed_feedforward(self, clip, command_frame):
        """Return the table's pre-projection torque and execution-valid rows."""
        from supermimic.sugarv2.dynamic_priors import FLAG_INVALID

        index = self.offset[clip] + command_frame
        return self.prior_torque[index], self.prior_flags[index].bitwise_and(FLAG_INVALID) == 0

    def execute(self, logits, clip, frame, diagnostics=None, *, gate=None, state=None, motor_diagnostics=None,
                return_exec=False, movement_perturbation=None, feedforward=None):
        if feedforward is not None and self.action_config.mode != FIXED_PRIOR_RESIDUAL:
            raise ValueError("Explicit feedforward requires fixed-prior residual control")
        if self.action_config.mode in TABLE_CONTROL_MODES:
            if state is None or gate is None:
                raise ValueError("Dual-head execution requires current physical/model state and gate")
            if self.execution_spec is None:
                raise RuntimeError("Dual-head execution requires compiled gains")
            if self.action_config.mode == FIXED_PRIOR_RESIDUAL:
                movement, torque_logits = logits, None
            else:
                if not isinstance(logits, tuple) or len(logits) != 2:
                    raise ValueError("DualHeadTeacher must return movement and torque logits")
                movement, torque_logits = logits
            from supermimic.sugarv2.dynamic_execution import map_control, nominal_control

            command_frame = self.command_frame(clip, frame, gate)
            ref_command = self.at(clip, command_frame)
            impact = self.events[clip, gate[:, TASK], IMPACT]
            basket_wait = gate[:, BASKET_WAIT] > 0 if self.basket_wait_steps else None
            base, feedback = nominal_control(state, self.at(clip, frame), ref_command, frame, impact,
                                             self.execution_spec, basket_wait=basket_wait)
            index = self.offset[clip] + command_frame
            table_torque = table_valid = None
            if feedforward is not None:
                table_torque = feedforward
                table_valid = torch.ones_like(index, dtype=torch.bool)
            elif self.prior_source in ("table_a", "table_b"):
                table_torque, table_valid = self.fixed_feedforward(clip, command_frame)
            elif self.prior_source == "none":
                table_torque = base.new_zeros((*base.shape[:-1], len(POSITION_JOINTS)))
                table_valid = torch.ones_like(index, dtype=torch.bool)
            executed = map_control(base, movement, torque_logits, self.execution_spec,
                                   table_torque=table_torque, table_valid=table_valid,
                                   movement_perturbation=movement_perturbation)
            if diagnostics is not None:
                diagnostics.append(torch.stack((executed.base23[:, 22], executed.residual23[:, 22],
                                                executed.exec41[:, 22]), dim=-1))
            if motor_diagnostics is not None:
                motor_diagnostics.append(dict(
                    exec41=executed.exec41, residual23=executed.residual23, motor23=executed.motor23,
                    base23=executed.base23, torque_pre=executed.torque_pre, feedback=feedback,
                    action_saturated=executed.action_saturated, torque_saturated=executed.torque_saturated,
                    projected=executed.projected, invalid=executed.clip_flags[:, 3],
                    prior_flags=(self.prior_flags[index] if self.prior_flags is not None else torch.zeros_like(index)),
                    prior_valid_bits=(self.prior_valid[index] if self.prior_valid is not None else torch.zeros_like(index)),
                    jaw_raw_reference_m=ref_command[:, JOINTS.stop - 2:JOINTS.stop].mean(-1),
                    command_frame=command_frame, control_frame=frame.clone(), control_gate=gate.clone(),
                    lift_cap=self.lift_caps[clip, gate[:, TASK]]))
            return (executed.motor23, executed.exec41) if return_exec else executed.motor23
        if self.action_config.mode == "full_reference_residual":
            ref = self.at(clip, frame, stationary=self.stationary(clip, frame, gate))
            position = ref[..., JOINTS]
            wheel = ref[..., VELOCITIES].index_select(-1, self.wheels)
            target = position[..., :22].scatter(-1, self.wheels.expand_as(wheel), wheel)
            jaw = position[..., -2:].mean(-1)
            motor = (target + logits[..., :-1].tanh() * self.motor_residual - self.motor_center) / self.motor_scale
            executed = motor.clamp(self.action_low[:-1], self.action_high[:-1])
            jaw_action = execute_action(logits[..., -1:], jaw, self.action_config, diagnostics)
            result = torch.cat((executed, jaw_action), dim=-1)
            if motor_diagnostics is not None:
                reference = torch.cat((target, jaw[..., None]), dim=-1)
                residual = logits.tanh() * torch.cat((self.motor_residual, logits.new_tensor([self.action_config.jaw_residual_scale_m])))
                command = torch.cat((executed * self.motor_scale + self.motor_center, jaw_slide(jaw_action)), dim=-1)
                motor_diagnostics.append((reference, residual, command))
            return result
        jaw = None
        if self.action_config.jaw_mode == "reference_residual" or diagnostics is not None:
            jaw = self.frames[self.offset[clip] + frame, JOINTS.stop - 2:JOINTS.stop].mean(-1)
        return execute_action(logits, jaw, self.action_config, diagnostics)

    @property
    def storage_nbytes(self):
        arrays = (self.frames, self.events, self.lift_caps, self.basket_turn_ends,
                  self.prior_torque, self.prior_valid, self.prior_support, self.prior_flags)
        return sum(value.nbytes for value in arrays if value is not None)

    @staticmethod
    def validate_table_lift(record, frames, caps, order):
        initial = np.array([record["scene"]["balls"][i]["position"][2] for i in order])
        rise = frames[caps, REF_BALL.stop - 1] - initial
        if np.any((rise < .065) | (rise > .090)):
            raise ValueError(f"{record['id']}: delayed lift reference rise outside 65–90 mm: {rise.tolist()}")

    def pack_table_labels(self, refs, tables, *, capacity=None):
        sizes = [len(ref.frames) for ref in refs]
        size = sum(sizes) if capacity is None else capacity
        arrays = (self.frames.new_empty((size, 18)), torch.empty(size, dtype=torch.int32, device=self.device),
                  torch.empty(size, dtype=torch.uint8, device=self.device),
                  torch.empty(size, dtype=torch.uint8, device=self.device))
        offset = 0
        identities = []
        for ref, length in zip(refs, sizes, strict=True):
            labels, identity = tables.execution_labels(ref)
            for array, field in zip(arrays, ("tau_total_pre", "valid_bits", "support_bits", "flags"), strict=True):
                array[offset:offset + length].copy_(torch.from_numpy(getattr(labels, field)))
            identities.append(identity)
            offset += length
        return arrays, identities

    def attach_fixed_tables(self, model, definition, *, allow_compute=False):
        from types import SimpleNamespace

        from supermimic.sugarv2.dynamic_execution import ExecutionSpec
        from supermimic.sugarv2.dynamic_tables import DynamicsTables

        if self.action_config.mode != FIXED_PRIOR_RESIDUAL or self.execution_spec is not None:
            raise ValueError("Expected an uninitialized fixed-prior Motion Bank")
        spec = ExecutionSpec.from_model(definition, model, self.device, self.action_config,
                                        self.prior_torque_bound_factor)
        tables = DynamicsTables(model, definition, self.prior_source, self.prior_cache_dir,
                                allow_compute=allow_compute)
        refs = [SimpleNamespace(path=path, record=record, frames=self.frames[offset:offset + length].cpu().numpy())
                for record, path, offset, length in zip(self.records, self.paths, self.offset.tolist(),
                                                        self.length.tolist(), strict=True)]
        arrays, entries = self.pack_table_labels(refs, tables, capacity=len(self.frames))
        for name, array in zip(PRIOR_STORAGE, arrays, strict=True):
            setattr(self, name, array)
        self.prior_identity = dict(control=tables.control, entries=entries)
        self.dynamics_tables = tables
        self.execution_spec = spec

    def attach_prior_sidecars(self, model, action_definition, *, source_bank=None, baseline=False, geometry_only=False,
                              torque_calibration=None):
        """Validate the fixed CPU bank once and share its verified data with the learner."""
        if self.action_config.mode != "dual_head_total_ff_v1" or self.execution_spec is not None:
            raise ValueError("Expected an uninitialized dual-head MotionBank")
        from types import SimpleNamespace

        from supermimic.sugarv2.dynamic_execution import ExecutionSpec
        from supermimic.sugarv2.dynamic_priors import (
            SUPPORT_CLEARANCE_M, cache_location, control_fingerprint, load_prior_cache, model_fingerprint,
            prior_manifest,
        )

        spec = ExecutionSpec.from_model(action_definition, model, self.device, self.action_config,
                                        self.prior_torque_bound_factor)
        names = ("prior_torque", "prior_valid", "prior_support", "prior_flags")
        if source_bank is not None:
            if (list(source_bank.ids) != list(self.ids) or source_bank.offset.tolist() != self.offset.tolist()
                    or source_bank.length.tolist() != self.length.tolist()):
                raise ValueError("CPU and learner prior bank slots differ")
            for name in names:
                value = getattr(source_bank, name)
                setattr(self, name, None if value is None else value.to(self.device))
            self.prior_identity = source_bank.prior_identity
            if torque_calibration is not None:
                spec = spec.with_torque_calibration(torque_calibration, self.prior_identity["control"])
            self.execution_spec = spec
            return

        for clip, record in enumerate(self.records):
            count = len(record["scene"]["task_order"])
            caps = self.lift_caps[clip, :count]
            ball_ids = self.order[clip, :count]
            rise = (self.frames[self.offset[clip] + caps, REF_BALL.stop - 1] - self.scene[clip, ball_ids, 2])
            if ((rise < 0.065) | (rise > 0.090)).any():
                raise ValueError(f"{record['id']}: delayed lift reference rise outside 65–90 mm: {rise.tolist()}")
            if np.any(caps.cpu().numpy() < self.events[clip, :count, LIFT].cpu().numpy()):
                raise ValueError(f"{record['id']}: delayed lift precedes safe_lift")
            groups = record["events"]
            if any("lift_end" not in groups.get(str(ball), groups) for ball in record["scene"]["task_order"]):
                warnings.warn(f"{record['id']}: using release−1 as upper bound because lift_end is missing",
                              stacklevel=2)

        self.prior_identity = dict(control=control_fingerprint(model, action_definition), entries=[])
        if torque_calibration is not None:
            spec = spec.with_torque_calibration(torque_calibration, self.prior_identity["control"])
        if geometry_only or (baseline and self.prior_source == "none"):
            self.execution_spec = spec
            return
        fingerprint = model_fingerprint(model)
        packed = zip(self.records, self.paths, self.offset.tolist(), self.length.tolist(), strict=True)

        def manifests():
            for record, path, offset, length in packed:
                proxy = SimpleNamespace(path=path, record=record, frames=range(length))
                manifest = prior_manifest(proxy, model, action_definition, floor_height_m=self.signature[1],
                                          fingerprint=fingerprint)
                identity = dict(id=record["id"], episode=manifest["episode_sha256"], record=manifest["record_sha256"])
                yield manifest, identity, offset, length

        if self.prior_source != "table_a":
            from supermimic.sugarv2.dynamic_wheels import wheel_tread

            tread = wheel_tread(model).to(self.device)
            self.prior_support = torch.empty(self.used, dtype=torch.uint8, device=self.device)
            bit_weights = torch.tensor([1, 2, 4, 8], device=self.device)
            for offset in range(0, self.used, 65536):
                frames = self.frames[offset:min(offset + 65536, self.used)].double()
                _, clearance, _ = wheel_contact_kinematics(
                    frames[:, ROOT], frames[:, JOINTS][:, self.legs], frames[:, VELOCITIES][:, self.legs],
                    tread, self.signature[1])
                self.prior_support[offset:offset + len(frames)] = ((clearance < SUPPORT_CLEARANCE_M) * bit_weights).sum(-1)
            self.prior_identity["entries"] = [identity for _, identity, _, _ in manifests()]
            self.execution_spec = spec
            return
        if self.prior_cache_dir is None:
            raise ValueError("Table A requires a configured prior cache")
        arrays = (np.empty((self.used, 18), dtype=np.float32),
                  np.empty(self.used, dtype=np.int32), np.empty(self.used, dtype=np.uint8),
                  np.empty(self.used, dtype=np.uint8))
        kp = spec.kp.cpu().numpy()
        for manifest, identity, offset, length in manifests():
            entry = cache_location(self.prior_cache_dir, manifest)
            try:
                labels, digest = load_prior_cache(entry, manifest, kp)
            except (FileNotFoundError, ValueError) as exc:
                raise ValueError(f"{identity['id']}: expected prior at {entry}: {exc}") from exc
            self.prior_identity["entries"].append({**identity, "arrays": digest})
            fields = (labels.tau_total_pre, labels.valid_bits, labels.support_bits, labels.flags)
            for target, value in zip(arrays, fields, strict=True):
                if target is not None:
                    target[offset:offset + length] = value
        for name, value in zip(names, arrays, strict=True):
            setattr(self, name, None if value is None else torch.as_tensor(value, device=self.device))
        self.execution_spec = spec

    def future_end(self, clip, gate):
        marks = self.events[clip, gate[:, TASK]]
        last = gate[:, TASK] + 1 == self.ball_count[clip]
        recover = torch.where(last, self.length[clip] - 1, marks[:, RECOVER])
        lift = (self.lift_caps[clip, gate[:, TASK]] if self.action_config.mode in TABLE_CONTROL_MODES
                else marks[:, LIFT])
        return torch.where(gate[:, PLACE].bool(), recover, lift)

    def get_future(self, clip, frame, gate):
        end = self.future_end(clip, gate)
        waiting = self.stationary(clip, frame, gate)
        if waiting is not None:
            end = torch.where(waiting, frame, end)
        index = (frame[:, None] + self.future).minimum(end[:, None])
        return self.at(clip[:, None], index, stationary=None if waiting is None else waiting[:, None])

    def command_frame(self, clip, frame, gate):
        """Keep next-frame commands during grasp and lift waits, within the active segment."""
        task = gate[:, TASK]
        recover = self.events[clip, task, RECOVER]
        end = torch.where(task + 1 == self.ball_count[clip], self.length[clip] - 1, recover)
        index = (frame + 1).minimum(end)
        if self.basket_wait_steps:
            index = torch.where(gate[:, BASKET_WAIT] > 0, frame, index)
        return index

    def normalize(self, state):
        return (state - self.model_state_origin) / self.model_state_scale

    def reference_features(self, state, future):
        heading = heading_quat(state[:, 3:7])
        headings = heading[:, None].expand(-1, len(FUTURE), -1)
        root = future[..., ROOT]
        ref_heading = heading_quat(root[..., 3:7])
        front = root.new_tensor((1., 0., 0.)).expand_as(root[..., :3])
        up = root.new_tensor((0., 0., 1.)).expand_as(front)
        joints = (future[..., JOINTS] - self.q_center) / self.q_scale
        joints[..., self.wheels] = future[..., VELOCITIES][..., self.wheels] / 9.
        return torch.cat((
            quat_apply_inverse(headings, root[..., :3] - state[:, None, :3]),
            quat_apply_inverse(headings, quat_apply(ref_heading, front))[..., :2],
            quat_apply_inverse(headings, quat_apply(root[..., 3:7], up)),
            quat_apply_inverse(headings, root[..., 7:10]),
            joints,
            quat_apply_inverse(headings, future[..., REF_TCP][..., :3] - state[:, None, TCP]),
            quat_apply_inverse(headings, future[..., REF_BALL] - state[:, None, BALL]),
            future[..., ATTACHED],
        ), dim=-1).flatten(1)

    def task_target(self, state, clip, gate):
        mode = gate[:, PLACE:PLACE + 1].bool()
        target = torch.where(mode, self.release_points[clip, gate[:, TASK]], state[:, BALL])
        return target, mode.to(state.dtype)

    def actor_condition(self, state, last, clip, frame, gate):
        future = self.get_future(clip, frame, gate)
        features = self.reference_features(state, future)
        heading = heading_quat(state[:, 3:7])
        target, mode = self.task_target(state, clip, gate)
        goal = torch.cat((quat_apply_inverse(heading, target - state[:, :3]), mode), dim=1)
        condition = (self.observation(state, last, gate), goal, future[:, 0, COMMAND], features)
        if self.action_config.mode == "dual_head_total_ff_v1":
            if self.prior_support is None:
                raise RuntimeError("Dual-head condition requires validated prior support sidecars")
            command_frame = self.command_frame(clip, frame, gate)
            prior_ref = self.at(clip, command_frame)
            prior_index = self.offset[clip] + command_frame
            from supermimic.sugarv2.dynamic_execution import prior_features

            prior = prior_features(prior_ref, self.prior_support[prior_index], self.q_center, self.q_scale)
            return (*condition, prior)
        return condition

    condition = actor_condition

    def critic_condition(self, state, last, clip, frame, gate):
        # Counters and indices are simulator bookkeeping, including in imagination.
        marks = self.events[clip, gate[:, TASK]]
        grasp_limit = self.grasp_wait_steps or GATE_WAIT_FRAMES
        basket_wait = gate[:, BASKET_WAIT] if self.basket_wait_steps else torch.zeros_like(frame)
        task = torch.stack((
            gate[:, PLACE], gate[:, HOLD] / GRASP_HOLD_FRAMES, gate[:, WAIT] / grasp_limit,
            gate[:, LOST] / 3, gate[:, RELEASED], gate[:, SETTLE] / GRASP_HOLD_FRAMES,
            gate[:, TASK] / (MAX_BALLS - 1), gate[:, PLACED],
            basket_wait / max(self.basket_wait_steps, 1),
        ), dim=-1).clamp(0., 1.)
        phase = ((frame[:, None] - marks[:, [IMPACT, RELEASE]]) * DT / 5.).clamp(-1., 1.)
        return torch.cat((*self.actor_condition(state, last, clip, frame, gate), task, phase), dim=-1)

    def observation(self, state, last, gate):
        base = state[:, 3:7]
        joints = state[:, Q]
        speed = state[:, QD] / self.speed_scale
        return torch.cat((
            quat_apply_inverse(base, state[:, 7:10]), quat_apply_inverse(base, state[:, 10:13]),
            projected_gravity(base), state[:, 2:3] - self.signature[1],
            ((joints - self.q_center) / self.q_scale)[:, self.positions],
            joints[:, -2:].mean(-1, keepdim=True) / JAW_TRAVEL,
            speed[:, :22], speed[:, -2:].mean(-1, keepdim=True), last,
            quat_apply_inverse(base, state[:, TCP] - state[:, :3]),
            rot6d_from_quat(quat_mul(quat_conjugate(base), state[:, TOOL])),
            quat_apply_inverse(state[:, TOOL], state[:, BALL] - state[:, TCP]),
            quat_apply_inverse(state[:, TOOL], state[:, BALL_VEL] - state[:, TCP_VEL]),
            state[:, CONTACT].clamp(0., 1.),
            (gate[:, HOLD:HOLD + 1] >= GRASP_HOLD_FRAMES).float(),
        ), dim=-1)

    def inside_basket(self, position, velocity):
        opening = ((position[..., :2] - self.basket[:2]).abs() + self.radius <= self.half).all(-1)
        return (opening & (position[..., 2] + self.radius <= self.rim)
                & (position[..., 2] >= self.basket[2] + self.signature[4])
                & (velocity.norm(dim=-1) < .08))

    def assist_control(self, state, action, gate):
        """Resolve capture and the three-frame release before the physics step."""
        held = gate[:, ASSIST_ACTIVE].bool()
        jaw = jaw_slide(action[:, -1])
        ball = state[:, BALL]
        over_opening = ((ball[:, :2] - self.basket[:2]).abs() + self.radius <= self.half).all(-1)
        over_rim = over_opening & (ball[:, 2] - self.radius > self.rim)
        if self.reference_gripper:
            over_rim = over_rim & gate[:, PLACE].bool()
        opening, dropped, released = assisted_release(gate[:, ASSIST_OPEN], held, jaw, over_rim)
        if self.reference_gripper:
            offset = quat_apply_inverse(state[:, TOOL], ball - state[:, TCP])
            # The jaws slide in tool X. Compare the center to the physical
            # finger opening and use the existing TCP capture radius.
            half_opening = state[:, Q][:, -2:].mean(-1).maximum(jaw)
            capturable = (offset.square().sum(-1) <= .045**2) & (offset[:, 0].abs() <= half_opening)
            held = held | (
                capturable & (jaw < ASSIST_OPENING_M) & ~gate[:, PLACE].bool()
                & ~gate[:, RELEASED].bool() & ~gate[:, PLACED].bool()
            )
        updated = gate.clone()
        updated[:, ASSIST_OPEN] = opening
        updated[:, ASSIST_ACTIVE] = held & ~(released | dropped)
        updated[:, RELEASED] |= released.long()
        return updated, dropped, released

    def follow_assisted_ball(self, state, following, active):
        """Apply the known CONNECT kinematics while preserving the learned robot and contact state."""
        relative = state[:, BALL] - state[:, TCP]
        local = quat_apply_inverse(state[:, TOOL], relative)
        next_relative = quat_apply(following[:, TOOL], local)
        center = following[:, TCP] + next_relative
        velocity = following[:, TCP_VEL] + (next_relative - relative) / DT
        ball_state = torch.where(active[:, None], torch.cat((center, velocity), dim=-1),
                                 following[:, BALL.start:BALL_VEL.stop])
        return torch.cat((following[:, :BALL.start], ball_state, following[:, BALL_VEL.stop:]), dim=-1)

    def interaction(self, state, action, clip, frame, gate, support=None, *, physical=True, assist_drop=None):
        """Advance the current task, leaving target selection to the physical caller."""
        mode, hold, wait, lost, released, settle, task, scored, assist_open, assist_active = gate[:, :GATE_SIZE].unbind(-1)
        impact, grasp_end, lift, release, _, recover = self.events[clip, task].unbind(-1)
        if self.action_config.mode in TABLE_CONTROL_MODES:
            lift = self.lift_caps[clip, task]
        local = state[:, BALL] - state[:, TCP]
        contacts = state[:, CONTACT] > .5
        speed = (state[:, BALL_VEL] - state[:, TCP_VEL]).norm(dim=-1)
        raised = state[:, BALL_Z] - self.scene[clip, self.order[clip, task], 2]
        held = contacts.all(-1) & (local.norm(dim=-1) < .045) & (speed < .35)
        held = held | assist_active.bool()
        hold = torch.where(held & (frame >= impact), hold + 1, 0).clamp_max(GRASP_HOLD_FRAMES)
        contact_ready = hold >= GRASP_HOLD_FRAMES
        stable = contact_ready & (raised >= .035)
        if self.grasp_wait_steps:
            stable &= frame > grasp_end
        place = mode.bool() | stable
        grasp = place & ~mode.bool()
        over_opening = ((state[:, BALL][:, :2] - self.basket[:2]).abs() + self.radius <= self.half).all(-1)
        jaw = jaw_slide(action[:, -1])
        open_command = jaw > .018
        released = released.bool() | (place & ~assist_active.bool() & (frame >= release - 10) & open_command & over_opening
                                      & ~contacts.any(-1) & (state[:, BALL_Z] + self.radius >= self.rim))
        lost = torch.where(place & ~held & ~released, lost + 1, 0)
        inside = released & ~contacts.any(-1) & self.inside_basket(state[:, BALL], state[:, BALL_VEL])
        if support is not None:
            inside &= support
        settle = torch.where(inside, settle + 1, 0).clamp_max(GRASP_HOLD_FRAMES)
        settled = settle >= GRASP_HOLD_FRAMES
        tcp = state[:, TCP]
        outside = ((tcp[:, :2] - self.basket[:2]).abs() >= self.half + .04).any(-1)
        safe = (outside | (tcp[:, 2] > self.rim + .12)) & (local.norm(dim=-1) > .12)
        ready = settled & safe
        placed = settled & ~scored.bool()
        last = task + 1 == self.ball_count[clip]
        withdraw = torch.where(last & ready, self.length[clip] - 1, recover)
        limit = torch.where(place, withdraw, lift)
        following = (frame + 1).minimum(limit).maximum(frame)
        blocked = None
        if self.freeze_at_grasp_end:
            contact_qualified = contact_ready | ((frame == grasp_end) & (gate[:, HOLD] >= GRASP_HOLD_FRAMES))
            if self.reference_gripper:
                contact_qualified = contact_qualified | assist_active.bool()
            blocked = (frame <= grasp_end) & ~place & ~contact_qualified & (following >= grasp_end)
            following = torch.where(blocked, grasp_end, following)
        waiting = ((following >= lift) & ~place) | ((following >= recover) & place & ~ready)
        ordinary_wait = torch.where(waiting, wait + 1, 0)
        if blocked is not None:
            # Count real steps spent at grasp_end, and start the safe_lift
            # timeout independently if the two event frames are adjacent.
            from_grasp_wait = (frame == grasp_end) & ~mode.bool()
            ordinary_wait = torch.where(from_grasp_wait, waiting.long(), ordinary_wait)
            wait = torch.where(blocked, torch.where(from_grasp_wait, wait + 1, 0), ordinary_wait)
            timeout = torch.where(blocked, wait >= self.grasp_wait_steps, wait >= GATE_WAIT_FRAMES)
        else:
            wait = ordinary_wait
            timeout = wait >= GATE_WAIT_FRAMES
        if self.basket_wait_steps:
            boundary = self.basket_turn_ends[clip, task]
            outside_heading = basket_heading_error(state, self.basket).abs() > self.basket_tolerance
            heading_wait = place & (frame <= boundary) & (following >= boundary) & outside_heading
            heading_count = torch.where(heading_wait, gate[:, BASKET_WAIT] + 1, 0)
            following = torch.where(heading_wait, boundary, following)
            timeout = timeout | (heading_count > self.basket_wait_steps)
        height, tilt = fall_metrics(state, self.signature[1])
        fall = ((height < 0.) | (tilt > 0.)) & physical
        success = last & ready & (following >= self.length[clip] - 1)
        done = fall | (lost >= 3) | timeout | success
        if assist_drop is not None:
            done |= assist_drop
        switch = ~last & ready & (following >= recover) & ~done
        if self.assist_hold and not self.reference_gripper:
            assist_active = assist_active.bool() | (grasp & (jaw < ASSIST_OPENING_M) & ~done)
        gate = torch.stack((place.long(), hold, wait, lost, released.long(), settle, task,
                            (scored.bool() | placed).long(), assist_open, assist_active.long()), dim=-1)
        if self.basket_wait_steps:
            gate = torch.cat((gate, heading_count[:, None]), dim=-1)
        return following, gate, done, switch, (fall, grasp, stable, placed, success)

    def dense_reward(self, state, clip, frame, gate, action, last, events, *, fall_cost=None, jaw_weight=0.,
                     tcp_kernel="exponential", wheel_position_weight=0., wheel_position_sigma_m=.04,
                     linear_velocity_weight=.7, linear_velocity_sigma_m_s=.20,
                     yaw_rate_weight=0., yaw_rate_sigma_rad_s=.25,
                     relative_position_weight=0., relative_position_sigma_m=.10,
                     grasp_alignment_weight=1., grasp_alignment_sigma_m=.045, bilateral_contact_weight=1.4,
                     interaction_tracking=False, stationary=None, released=None, wheel_metrics=None, interaction_metrics=None,
                     root_tracking_split=False, root_xy_weight=1., root_xy_sigma_m=.24, root_height_weight=1.,
                     root_height_sigma_m=.05, root_tilt_weight=1., root_tilt_sigma=.15, root_yaw_weight=.6,
                     root_yaw_sigma_rad=.20, wheel_lateral_slip_weight=0., wheel_lateral_slip_scale_m_s=.15,
                     wheel_contact_height_m=.003, wheel_contact_softness_m=.003, grasp_wait_penalty_per_second=0.,
                     wait_count=None, grasp_stationary=None, stability_metrics=None):
        ref = self.at(clip, frame, stationary=stationary)
        root = ref[:, ROOT]
        if root_tracking_split:
            xy, z, tilt, yaw = root_pose_errors(state, root)
            root_xy = root_xy_weight * torch.exp(-xy / root_xy_sigma_m**2)
            root_height = root_height_weight * torch.exp(-z / root_height_sigma_m**2)
            root_tilt = root_tilt_weight * torch.exp(-tilt / root_tilt_sigma**2)
            root_yaw = root_yaw_weight * torch.exp(-yaw / root_yaw_sigma_rad**2)
            root_reward = root_xy + root_height + root_tilt + root_yaw
        else:
            position = state[:, :3] - root[:, :3]
            orientation = (state[:, 3:7] * root[:, 3:7]).sum(-1).square().clamp_max(1.)
            root_reward = torch.exp(-position.square().sum(-1) / .24**2) + .6 * torch.exp(-(1. - orientation) / .045)
        q = (state[:, Q][:, self.positions] - ref[:, JOINTS][:, self.positions]) / self.q_scale[self.positions]
        tcp = state[:, TCP] - ref[:, REF_TCP][:, :3]
        tcp_distance = tcp.square().sum(-1) / .09**2
        tcp_tracking = (1. + tcp_distance).reciprocal() if tcp_kernel == "cauchy" else (-tcp_distance).exp()
        twist = None
        if self.final_velocity or yaw_rate_weight or interaction_metrics is not None:
            twist = heading_velocity(state) - (ref[:, COMMAND] if self.final_velocity else heading_velocity(root))
        velocity = twist[:, :2] if self.final_velocity else state[:, 7:10] - root[:, 7:10]
        linear_reward = linear_velocity_weight * torch.exp(-velocity.square().sum(-1) / linear_velocity_sigma_m_s**2)
        wheel = state[:, QD][:, self.wheels] - ref[:, VELOCITIES][:, self.wheels]
        ball = state[:, BALL] - ref[:, REF_BALL]
        grip = state[:, CONTACT].clamp(0., 1.).prod(-1)
        if self.assist_hold:
            grip = torch.where(gate[:, ASSIST_ACTIVE].bool(), 1., grip)
        impact, grasp_end, _, release, _, _ = self.events[clip, gate[:, TASK]].unbind(-1)
        near = (frame >= impact - 50).float()
        before = (frame < release).float()
        close = state[:, BALL] - state[:, TCP]
        alignment = close if interaction_tracking else ball - tcp
        align_reward = grasp_alignment_weight * near * before * torch.exp(
            -alignment.square().sum(-1) / grasp_alignment_sigma_m**2)
        contact_label = ref[:, ATTACHED].squeeze(-1)
        if interaction_tracking:
            closing = (frame >= impact) & (frame <= grasp_end)
            released = gate[:, RELEASED].bool() if released is None else released
            contact_label = (contact_label.bool() | closing) & before.bool() & ~released
        contact_reward = bilateral_contact_weight * contact_label * grip
        fall, grasp, _, placed, _ = events
        fall_cost = fall if fall_cost is None else fall_cost
        jaw_error = (state[:, Q.stop - 2:Q.stop] - ref[:, JOINTS.stop - 2:JOINTS.stop]) / .025
        jaw_tracking = 1. / (1. + jaw_error.square().mean(-1))
        reward = (
            root_reward + .5 * torch.exp(-q.square().mean(-1) / .32**2) + 1.2 * tcp_tracking
            + linear_reward + .35 * torch.exp(-wheel.square().mean(-1) / 3.**2)
            + align_reward + contact_reward
            + 1.6 * near * (.7 + .3 * before) * torch.exp(-ball.square().sum(-1) / .09**2)
            + 3. * grasp + 10. * placed - 7. * fall_cost - regularize(action, last) + jaw_weight * jaw_tracking
        )
        if yaw_rate_weight or interaction_metrics is not None:
            yaw_reward = yaw_rate_weight * torch.exp(-twist[:, 2].square() / yaw_rate_sigma_rad_s**2)
            if yaw_rate_weight:
                reward = reward + yaw_reward
        if relative_position_weight or interaction_metrics is not None:
            local = quat_apply_inverse(state[:, TOOL], close)
            reference_local = quat_apply_inverse(ref[:, REF_TCP.start + 3:REF_TCP.stop],
                                                 ref[:, REF_BALL] - ref[:, REF_TCP.start:REF_TCP.start + 3])
            relative_sq = (local - reference_local).square().sum(-1)
            relative_reward = relative_position_weight * torch.exp(-relative_sq / relative_position_sigma_m**2)
            if relative_position_weight:
                reward = reward + relative_reward
        if interaction_metrics is not None:
            interaction_metrics.append(torch.column_stack((linear_reward, yaw_reward, relative_reward, align_reward,
                                                          contact_reward, close.norm(dim=-1), relative_sq.sqrt(),
                                                          twist.abs())))
        actual = None
        if wheel_lateral_slip_weight or stability_metrics is not None:
            actual, clearance, lateral = self.wheel_contact(state)
            contact = wheel_soft_contact(clearance, wheel_contact_height_m, wheel_contact_softness_m)
            slip = -wheel_lateral_slip_weight * (contact.detach() * (lateral / wheel_lateral_slip_scale_m_s).square()).mean(-1)
            reward = reward + slip
        if wheel_position_weight or wheel_metrics is not None:
            # The packed reference and successor state's legs use the same actuator order.
            if actual is None:
                actual = wheel_position_fk(state[:, Q].index_select(-1, self.legs))
            target = wheel_position_fk(ref[:, JOINTS].index_select(-1, self.legs))
            squared = (actual - target).square()
            wheel_position = wheel_position_weight * (-squared.sum(-1) / wheel_position_sigma_m**2).exp().mean(-1)
            if wheel_position_weight:
                reward = reward + wheel_position
            if wheel_metrics is not None:
                wheel_metrics.append((wheel_position, squared))
        wait_penalty = None
        mask = grasp_stationary if self.basket_wait_steps else stationary
        if grasp_wait_penalty_per_second and mask is not None:
            wait_penalty = -(grasp_wait_penalty_per_second * DT) * (wait_count * mask)
            reward = reward + wait_penalty
        if stability_metrics is not None:
            zero = torch.zeros_like(reward)
            root_parts = (root_xy, root_height, root_tilt, root_yaw) if root_tracking_split else (zero,) * 4
            stability_metrics.append((torch.stack((*root_parts, slip, zero if wait_penalty is None else wait_penalty)),
                                      lateral, contact))
        return reward


class CommandTeacher(nn.Module):
    def __init__(self, *, zero_residual=False):
        super().__init__()
        self.encoder = MLP(GOAL_SIZE, (192, 128), LATENT_SIZE)
        self.actor = MLP(CONTEXT_SIZE + LATENT_SIZE, (256, 192, 128), ACTIONS,
                         last_gain=.035, zero_last=zero_residual)

    def forward(self, observation, goal, command, future):
        latent = self.encoder(future).tanh()
        return self.actor(torch.cat((observation, goal, command, latent), dim=-1))


class SingleBallWorldModel(nn.Module):
    def __init__(self, hidden=(384, 384, 256), *, precision="fp32", canonical=False, structured_kinematics=False):
        super().__init__()
        self.prediction_start = 7 if canonical else 0
        self.structured_kinematics = structured_kinematics
        self.kinematics = None
        if structured_kinematics and not canonical:
            raise ValueError("Structured kinematics requires canonical root twist")
        channels = [*range(7, 13), *range(QD.start, QD.stop), *range(BALL.start, CONTACT.stop)]
        self.register_buffer("kinematic_channels", torch.tensor(channels), persistent=False)
        output_size = len(channels) if structured_kinematics else DYNAMIC_SIZE - self.prediction_start
        self.dynamics = DynamicsMLP(DYNAMIC_SIZE, ACTIONS, 0, hidden, output_size)
        self.precision = precision
        self.canonical = canonical
        mask = torch.ones(DYNAMIC_SIZE)
        mask[[Q.start + i for i in WHEELS]] = 0.
        self.register_buffer("output_mask", mask, persistent=False)

    def forward(self, task, state, action):
        normalized = task.normalize(state)
        if self.canonical:
            action = action.clamp(task.action_low, task.action_high)
            # Remove absolute planar pose from the dynamics input. Leave height
            # and tilt observable and predict translation in the heading frame.
            root = state[:, 3:7]
            heading = heading_quat(root)
            inverse = quat_conjugate(heading)
            origin = state[:, :3]
            expanded = quat_mul(inverse, root)
            orientation = torch.where(expanded[:, :1] < 0., -expanded, expanded)
            tool = quat_mul(inverse, state[:, TOOL])
            tool_orientation = torch.where(tool[:, :1] < 0., -tool, tool)
            normalized = torch.cat((
                torch.zeros_like(origin[:, :2]), normalized[:, 2:3], orientation,
                quat_apply(inverse, state[:, 7:10]) / task.model_state_scale[7:10],
                quat_apply(inverse, state[:, 10:13]) / task.model_state_scale[10:13],
                normalized[:, Q.start:TCP.start],
                quat_apply(inverse, state[:, TCP] - origin) / task.model_state_scale[TCP],
                quat_apply(inverse, state[:, BALL] - origin) / task.model_state_scale[BALL],
                quat_apply(inverse, state[:, BALL_VEL]) / task.model_state_scale[BALL_VEL], state[:, CONTACT],
                tool_orientation, quat_apply(inverse, state[:, TCP_VEL]) / task.model_state_scale[TCP_VEL],
            ), dim=-1)
        with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            prediction = self.dynamics(normalized, action, normalized[..., :0]).float()
        if self.structured_kinematics:
            delta = torch.zeros_like(state).index_copy(-1, self.kinematic_channels,
                                                        prediction * task.model_state_scale[self.kinematic_channels])
        else:
            delta = prediction * task.model_state_scale[self.prediction_start:]
        if self.canonical:
            # Integrate the root twist over one 50 Hz control step. A learned
            # pose increment could rotate an unstable body upright without
            # predicting any corresponding angular velocity.
            if not self.structured_kinematics:
                delta = torch.cat((torch.zeros_like(state[:, :7]), delta), dim=-1)
            linear_velocity = state[:, 7:10] + quat_apply(heading, delta[:, 7:10])
            angular_velocity = state[:, 10:13] + quat_apply(heading, delta[:, 10:13])
            root_pos = origin + (.5 * DT) * (state[:, 7:10] + linear_velocity)
            average_omega = .5 * (state[:, 10:13] + angular_velocity)
            root_quat = quat_integrate(root, DT * quat_apply_inverse(root, average_omega))

            joints_next = state[:, Q] + delta[:, Q]
            joint_velocity = state[:, QD] + delta[:, QD]
            tcp_next = state[:, TCP] + quat_apply(heading, delta[:, TCP])
            tcp_velocity = state[:, TCP_VEL] + quat_apply(heading, delta[:, TCP_VEL])
            if self.structured_kinematics:
                if self.kinematics is None:
                    raise RuntimeError("Structured M1 dynamics requires the scene TCP chain")
                joints_next = state[:, Q] + (.5 * DT) * (state[:, QD] + joint_velocity)
                tool_inputs = (root_pos, root_quat, linear_velocity, angular_velocity, joints_next, joint_velocity)
                tcp_next, tool_next, tcp_velocity = self.kinematics(*tool_inputs)
            else:
                tool_next = quat_mul(heading, quat_normalize(tool_orientation + delta[:, TOOL]))
            tool_next = torch.where((tool_next * state[:, TOOL]).sum(-1, keepdim=True) < 0., -tool_next, tool_next)
            next_state = torch.cat((
                root_pos, root_quat, linear_velocity, angular_velocity,
                joints_next, joint_velocity, tcp_next,
                state[:, BALL] + quat_apply(heading, delta[:, BALL]),
                state[:, BALL_VEL] + quat_apply(heading, delta[:, BALL_VEL]),
                state[:, CONTACT] + delta[:, CONTACT], tool_next,
                tcp_velocity,
            ), dim=-1) * self.output_mask
        else:
            next_state = state + delta
        return torch.cat((next_state[:, :3], quat_normalize(next_state[:, 3:7]),
                          next_state[:, 7:CONTACT.start], next_state[:, CONTACT].clamp(0., 1.),
                          quat_normalize(next_state[:, TOOL]), next_state[:, TCP_VEL]), dim=-1)
