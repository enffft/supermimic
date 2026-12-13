"""Replay scheduling, autoregressive dynamics and BPTT for the dynamic M1 Teacher."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite

import torch
from torch import nn

from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, CONTACT, QD, TCP, WHEELS, Q
from supermimic.sugarv2.dynamic_control import ActionConfig, TaskConfig, FIXED_PRIOR_RESIDUAL, TABLE_CONTROL_MODES
from supermimic.sugarv2.dynamic_execution import (
    STANDING_RESIDUAL_TORQUE, ZERO_CENTERED_TORQUE, compose_motor23, learned_torque,
)
from supermimic.sugarv2.dynamic_priors import PRIOR_VERSION
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    CONTEXT_SIZE,
    IMAGINED_REWARD_MAX,
    LEGACY_ROOT_REWARD_MAX,
    POSITION_JOINTS,
    RELEASED,
    TASK,
    TOOL,
    WAIT,
    fall_metrics,
    soft_fall,
)
from supermimic.sugarv2.interaction_reference import DT


@dataclass(frozen=True)
class WorldModelConfig:
    hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    horizon: int = 8
    num_batches: int = 10
    effective_batch_size: int = 2048
    micro_batch_size: int = 512
    learning_rate: float = .0002
    structured_kinematics: bool = False


@dataclass(frozen=True)
class ActorConfig:
    horizon: int = 32
    effective_batch_size: int = 4096
    micro_batch_size: int = 1024
    learning_rate: float = .0002
    beta2: float = .95
    clip_value: float = .1
    freeze_backbone: bool = False
    update_action: bool = True
    update_torque: bool = True


@dataclass(frozen=True)
class CriticConfig:
    training_mode: str = "imagined_gae"
    learning_rate: float = .0002
    epochs: int = 5
    batches: int = 4
    gradient_diagnostic_every: int = 0


@dataclass(frozen=True)
class LearningConfig:
    replay_ratio: float = 16.
    replay_frames: int = 192
    validation_envs: int = 16
    validation_every: int = 25
    validation_windows: int = 256
    warmup_cycles: int = 64
    warmup_max_tilt_rmse: float | None = None
    gamma: float = .99
    gae_lambda: float = .95
    height_softness_m: float = .025
    tilt_softness: float = .035
    precision: str = "fp32"
    replay_device: str = "learner"
    fixed_model_fraction: float = 0.
    fixed_model_frames: int = 768


@dataclass(frozen=True)
class RewardConfig:
    jaw_tracking_weight: float = .35
    tcp_kernel: str = "exponential"
    wheel_position_weight: float = 0.
    wheel_position_sigma_m: float = .04
    interaction_tracking: bool = False
    linear_velocity_weight: float = .7
    linear_velocity_sigma_m_s: float = .20
    yaw_rate_weight: float = 0.
    yaw_rate_sigma_rad_s: float = .25
    relative_position_weight: float = 0.
    relative_position_sigma_m: float = .10
    grasp_alignment_weight: float = 1.
    grasp_alignment_sigma_m: float = .045
    bilateral_contact_weight: float = 1.4
    root_tracking_split: bool = False
    root_xy_weight: float = 1.
    root_xy_sigma_m: float = .24
    root_height_weight: float = 1.
    root_height_sigma_m: float = .05
    root_tilt_weight: float = 1.
    root_tilt_sigma: float = .15
    root_yaw_weight: float = .6
    root_yaw_sigma_rad: float = .20
    wheel_lateral_slip_weight: float = 0.
    wheel_lateral_slip_scale_m_s: float = .15
    wheel_contact_height_m: float = .003
    wheel_contact_softness_m: float = .003
    grasp_wait_penalty_per_second: float = 0.

    def dense_kwargs(self):
        kwargs = dict(vars(self))
        kwargs["jaw_weight"] = kwargs.pop("jaw_tracking_weight")
        return kwargs


@dataclass(frozen=True)
class ExplorationConfig:
    mode: str = "ar1"
    std: float = .12
    rho: float = .95
    action_std: tuple[float, ...] = ()
    torque_std: float = 0.


@dataclass(frozen=True)
class MotionBankConfig:
    dynamic_replacement: bool = False


@dataclass(frozen=True)
class DynamicsPriorConfig:
    version: str = PRIOR_VERSION
    source: str = "none"
    cache_dir: str | None = None
    execution: str = "equivalent_position_v2"
    torque_bound_factor: float = 1.2
    torque_parameterization: str = ZERO_CENTERED_TORQUE


@dataclass(frozen=True)
class PriorRegularizationConfig:
    action_weight: float = 0.
    torque_weight: float = 0.


@dataclass(frozen=True)
class TrainingConfig:
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    motion_bank: MotionBankConfig = field(default_factory=MotionBankConfig)
    dynamics_prior: DynamicsPriorConfig = field(default_factory=DynamicsPriorConfig)
    prior_regularization: PriorRegularizationConfig = field(default_factory=PriorRegularizationConfig)

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, Mapping):
            raise ValueError("Learning configuration must be a mapping")
        sections = dict(world_model=WorldModelConfig, actor=ActorConfig, critic=CriticConfig,
                        learning=LearningConfig, reward=RewardConfig, exploration=ExplorationConfig,
                        action=ActionConfig, task=TaskConfig, motion_bank=MotionBankConfig,
                        dynamics_prior=DynamicsPriorConfig, prior_regularization=PriorRegularizationConfig)
        if extra := raw.keys() - sections.keys():
            raise ValueError(f"Unknown learning configuration sections: {sorted(extra)}")
        options = {key: section(**raw.get(key, {})) for key, section in sections.items()}
        exploration = options["exploration"]
        options["exploration"] = ExplorationConfig(exploration.mode, exploration.std, exploration.rho,
                                                   tuple(exploration.action_std), exploration.torque_std)
        wm = options["world_model"]
        options["world_model"] = WorldModelConfig(**{**vars(wm), "hidden_dims": tuple(wm.hidden_dims)})
        return cls(**options)

    def validate(self, envs, steps, device):
        w, a, c, learn = self.world_model, self.actor, self.critic, self.learning
        sizes = (w.horizon, w.num_batches, w.effective_batch_size, w.micro_batch_size, a.horizon,
                 a.effective_batch_size, a.micro_batch_size, c.epochs, c.batches, learn.validation_every,
                 learn.validation_windows, *w.hidden_dims)
        if not w.hidden_dims or any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Model sizes, batches, horizons and validation intervals must be positive integers")
        if type(learn.replay_frames) is not int or learn.replay_frames < max(steps, w.horizon):
            raise ValueError("Replay frame capacity must cover at least one collection block and WM horizon")
        if type(learn.validation_envs) is not int or not 0 <= learn.validation_envs < envs:
            raise ValueError("Validation requires fewer rows than the number of environments")
        if learn.validation_envs and learn.replay_frames < 32:
            raise ValueError("32-step validation requires at least 32 replay frames")
        if self.reward.tcp_kernel not in ("exponential", "cauchy"):
            raise ValueError("TCP reward kernel must be exponential or cauchy")
        if self.action.jaw_mode not in ("direct", "reference_residual") or not 0 < self.action.jaw_residual_scale_m <= .05:
            raise ValueError("Invalid jaw action mode or residual scale")
        if self.action.mode not in ("direct", "full_reference_residual", *TABLE_CONTROL_MODES) or (
            self.action.mode in ("full_reference_residual", *TABLE_CONTROL_MODES)
            and self.action.jaw_mode != "reference_residual"
        ):
            raise ValueError("Reference-based action modes require the residual jaw")
        scales = (self.action.leg_residual_scale_rad, self.action.wheel_residual_scale_rad_s,
                  self.action.arm_residual_scale_rad)
        if any(not isfinite(scale) or scale <= 0 for scale in scales):
            raise ValueError("Invalid full-body residual scales")
        if self.task.basket_heading_gate and (
            not 0 < self.task.basket_heading_tolerance_deg <= 180
            or not isfinite(self.task.basket_heading_wait_seconds) or self.task.basket_heading_wait_seconds < DT
        ):
            raise ValueError("Invalid basket heading tolerance or timeout")
        if self.task.velocity_command not in ("nominal", "heading_trajectory"):
            raise ValueError("Velocity command must be nominal or heading_trajectory")
        prior = self.dynamics_prior
        if prior.version != PRIOR_VERSION or prior.execution != "equivalent_position_v2":
            raise ValueError("Unsupported M1 dynamics-prior or execution contract")
        if prior.source not in ("none", "table_a", "table_b", "learned"):
            raise ValueError("Dynamics-prior source must be none, table_a, table_b or learned")
        if prior.torque_parameterization not in (ZERO_CENTERED_TORQUE, STANDING_RESIDUAL_TORQUE):
            raise ValueError("Unknown torque parameterization")
        if not isfinite(prior.torque_bound_factor) or prior.torque_bound_factor <= 0:
            raise ValueError("Dynamics torque bound factor must be finite and positive")
        if self.action.mode == "dual_head_total_ff_v1":
            if prior.source == "table_b" or (prior.source == "table_a" and not prior.cache_dir):
                raise ValueError("Dual-head learning supports the original A table or learned prior")
            if self.motion_bank.dynamic_replacement:
                raise ValueError("Dual-head sidecars currently require a fixed MotionBank")
            if not all(isinstance(value, bool) for value in
                       (self.actor.freeze_backbone, self.actor.update_action, self.actor.update_torque)):
                raise ValueError("Dual-head trainability controls must be boolean")
            if prior.source != "learned" and self.actor.update_torque:
                raise ValueError("A frozen table/zero torque source cannot train the torque head")
            if self.actor.freeze_backbone and not (self.actor.update_action or self.actor.update_torque):
                raise ValueError("Use a baseline evaluation for a fully frozen policy")
            if prior.source == "learned" and not self.actor.update_torque and not self.actor.freeze_backbone:
                raise ValueError("Freeze the backbone to retain the supervised torque output")
        elif self.action.mode == FIXED_PRIOR_RESIDUAL:
            if prior.source not in ("table_a", "table_b") or not prior.cache_dir:
                raise ValueError("Fixed-prior PPO requires table_a or table_b and its cache directory")
        elif prior.source != "none" or prior.cache_dir is not None:
            raise ValueError("Dynamics-prior configuration is only valid for dual-head mode")
        wait = self.task.grasp_wait_seconds
        if not isfinite(wait) or (wait != 0 and wait < DT):
            raise ValueError("Grasp wait must be zero (legacy clock) or at least one control step")
        noise = self.exploration
        if noise.mode not in ("ar1", "iid") or not 0 <= noise.rho < 1 or not isfinite(noise.std) or noise.std < 0:
            raise ValueError("Exploration requires ar1 or iid, 0 <= rho < 1 and a finite non-negative std")
        if noise.action_std and (self.action.mode != "dual_head_total_ff_v1" or noise.std != 0
                                 or len(noise.action_std) != 4
                                 or any(not isfinite(value) or value < 0 for value in noise.action_std)):
            raise ValueError("Grouped exploration requires four nonnegative std values and scalar std=0 in dual mode")
        if (not isfinite(noise.torque_std) or noise.torque_std < 0
                or (noise.torque_std and prior.source != "learned")):
            raise ValueError("Torque exploration requires finite nonnegative std and the learned torque source")
        if c.training_mode not in ("imagined_gae", "real_gae", "mixed_gae"):
            raise ValueError("Unknown Critic training_mode")
        if c.training_mode == "mixed_gae" and self.action.mode != "dual_head_total_ff_v1":
            raise ValueError("Mixed GAE requires the task-conditioned M1 dual-head Critic")
        if type(c.gradient_diagnostic_every) is not int or c.gradient_diagnostic_every < 0:
            raise ValueError("Critic gradient diagnostic interval must be a nonnegative integer")
        if learn.precision not in ("fp32", "bf16"):
            raise ValueError("Precision must be fp32 or bf16")
        if learn.replay_device not in ("learner", "cpu") or not 0 <= learn.fixed_model_fraction < 1:
            raise ValueError("Invalid Replay placement or fixed World Model fraction")
        if type(learn.fixed_model_frames) is not int or learn.fixed_model_frames < w.horizon:
            raise ValueError("Fixed Replay must be long enough for the World Model horizon")
        regularization = tuple(vars(self.prior_regularization).values())
        if any(not isfinite(weight) or weight < 0 for weight in regularization):
            raise ValueError("Prior weights must be finite and nonnegative")
        if (learn.fixed_model_fraction or any(regularization)) and c.training_mode != "mixed_gae":
            raise ValueError("Fixed Replay and supervised priors require the aligned dual-head learner")
        if any(regularization) and not learn.fixed_model_fraction:
            raise ValueError("Supervised prior requires the fixed physical Replay")
        if learn.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
            raise ValueError("BF16 requires a compatible CUDA device")
        if not 0 < learn.gamma < 1 or not 0 <= learn.gae_lambda <= 1 or not 0 <= a.beta2 < 1:
            raise ValueError("Invalid discount, GAE lambda or beta2")
        positive = (w.learning_rate, a.learning_rate, c.learning_rate, learn.height_softness_m, learn.tilt_softness,
                    self.reward.wheel_lateral_slip_scale_m_s, self.reward.wheel_contact_softness_m,
                    *(v for k, v in vars(self.reward).items() if "_sigma" in k))
        nonnegative = (learn.replay_ratio, a.clip_value, self.reward.wheel_contact_height_m,
                       self.reward.grasp_wait_penalty_per_second,
                       *(v for k, v in vars(self.reward).items() if k.endswith("_weight")))
        if any(not isfinite(x) or x <= 0 for x in positive) or any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("Invalid learning rate, softness, replay ratio, clipping or reward weight")
        if type(learn.warmup_cycles) is not int or learn.warmup_cycles < 0:
            raise ValueError("Warmup cycles must be a nonnegative integer")
        threshold = learn.warmup_max_tilt_rmse
        if threshold is not None and (not learn.validation_envs or not isfinite(threshold) or threshold <= 0):
            raise ValueError("A positive warmup tilt RMSE threshold requires held-out replay rows")


@dataclass
class ReplaySchedule:
    transitions_per_cycle: int
    ratio: float
    credit: float = 0.

    def add(self, transitions):
        self.credit += transitions * self.ratio / self.transitions_per_cycle

    def consume(self):
        self.credit = max(self.credit - 1., 0.)


class Replay:
    """Per-environment circular storage in control frames, with a held-out row split."""

    CONDITION = ("state", "last", "clip", "frame", "gate")
    FIELDS = (*CONDITION, "action", "next", "done", "model_valid", "target_switch", "ball_id", "mode")

    def __init__(self, capacity, validation_envs, device, *, assist_hold=False, dual_exec=False, sample_device=None):
        self.capacity, self.validation_envs, self.device = capacity, validation_envs, device
        self.fields = (*self.FIELDS, *(('exec41',) if dual_exec else ()), *(('assist_active',) if assist_hold else ()))
        self.sample_device = device if sample_device is None else sample_device
        self.length = self.cursor = 0
        self.storage = {}
        self._contact_buckets = {}

    @property
    def nbytes(self):
        return sum(value.nbytes for value in self.storage.values())

    def append(self, block):
        steps = len(block["state"])
        if not self.storage:
            self.storage = {key: torch.empty((self.capacity, *block[key].shape[1:]),
                                             device=self.device, dtype=block[key].dtype) for key in self.fields}
        first = min(steps, self.capacity - self.cursor)
        for key, value in self.storage.items():
            value[self.cursor:self.cursor + first].copy_(block[key][:first])
            value[:steps - first].copy_(block[key][first:])
        self.cursor = (self.cursor + steps) % self.capacity
        self.length = min(self.length + steps, self.capacity)
        self._contact_buckets.clear()

    def reference_handles(self):
        # Before wrap, valid rows occupy the prefix. After wrap all rows are valid.
        return None if not self.storage else self.storage["clip"][:self.length]

    def indices(self, size, horizon=1, *, validation=False):
        rows = self.storage["state"].shape[1]
        oldest = (self.cursor - self.length) % self.capacity
        times = (oldest + torch.randint(self.length - horizon + 1, (size,), device=self.device)) % self.capacity
        split = rows - self.validation_envs
        lo, hi = (split, rows) if validation else (0, split)
        return times, torch.randint(lo, hi, (size,), device=self.device)

    def starts(self, size, *, nominal_rows=False):
        time, row = self.indices(size)
        if nominal_rows:
            row = (row % ((self.storage["state"].shape[1] + 3) // 4)) * 4
        return tuple(self.storage[key][time, row].to(self.sample_device) for key in self.CONDITION)

    def contact_buckets(self, horizon, validation):
        key = (horizon, validation)
        if key in self._contact_buckets:
            return self._contact_buckets[key]
        rows = self.storage["next"].shape[1]
        split = rows - self.validation_envs
        lo, hi = (split, rows) if validation else (0, split)
        oldest = (self.cursor - self.length) % self.capacity
        endpoint = (oldest + torch.arange(horizon - 1, self.length, device=self.device)) % self.capacity
        start_slots = (endpoint - horizon + 1) % self.capacity
        previous = self.storage["state"][endpoint, lo:hi, CONTACT].gt(.5).all(-1)
        following = self.storage["next"]
        bilateral = following[endpoint, lo:hi, CONTACT].gt(.5).all(-1)
        near = (following[endpoint, lo:hi, BALL] - following[endpoint, lo:hi, TCP]).norm(dim=-1) < .10
        survives = self.storage["model_valid"][endpoint, lo:hi].clone()
        for shift in range(horizon - 1):
            slots = (start_slots + shift) % self.capacity
            survives &= self.storage["model_valid"][slots, lo:hi] & ~self.storage["done"][slots, lo:hi]
        outcomes = (~previous & bilateral, previous & bilateral, previous & ~bilateral,
                    ~previous & ~bilateral & near)
        buckets = [(survives & outcome).nonzero() for outcome in outcomes]
        self._contact_buckets[key] = (start_slots, lo, [bucket for bucket in buckets if len(bucket)])
        return self._contact_buckets[key]

    def windows(self, size, horizon, *, validation=False, contact_fraction=0.):
        start, row = self.indices(size, horizon, validation=validation)
        # Keep uniform coverage and sample the other windows by contact outcome.
        count = int(size * contact_fraction)
        if count:
            start_slots, lo, buckets = self.contact_buckets(horizon, validation)
            if buckets:
                quotas = [count // len(buckets) + (i < count % len(buckets)) for i in range(len(buckets))]
                picks = torch.cat([bucket[torch.randint(len(bucket), (quota,), device=self.device)]
                                   for bucket, quota in zip(buckets, quotas, strict=True)])
                start[:count] = start_slots[picks[:, 0]]
                row[:count] = picks[:, 1] + lo
        times = (start + torch.arange(horizon, device=self.device)[:, None]) % self.capacity
        valid = self.storage["model_valid"][times, row]
        ended = self.storage["done"][times, row]
        # Terminal transition is scored, without ever training a prediction through its reset.
        prefix = torch.cat((torch.ones_like(valid[:1]), (~ended & valid)[:-1])).cumprod(0).bool()
        data = (self.storage["state"][start, row], self.storage["action"][times, row],
                self.storage["next"][times, row], valid & prefix)
        if "exec41" in self.storage:
            data += (self.storage["exec41"][times, row],)
        if "assist_active" in self.storage:
            data += (self.storage["assist_active"][times, row],)
        return tuple(value.to(self.sample_device) for value in data)


def checked_replay_window(bank, sample):
    if bank.action_config.mode != "dual_head_total_ff_v1":
        return sample
    start, action, target, mask, exec41 = sample
    reconstructed = compose_motor23(exec41, bank.execution_spec)
    match = ((action - reconstructed).abs() <= 2e-6).all()
    if match.device.type == "cpu" and not match:
        raise ValueError("Replay motor23 disagrees with its executed decomposition")
    if match.device.type != "cpu":
        torch._assert_async(match, "Replay motor23 disagrees with its executed decomposition")
    return start, reconstructed, target, mask


# RMS physical errors relative to task-relevant tolerances, grouped equally.
# Quaternion errors in the differentiable loss use sign-invariant chord length
# scaled to radians near zero. Validation reports the actual rotation angle.
LEG = [Q.start + i for i in POSITION_JOINTS[:12]]
LEG_VEL = [QD.start + i for i in POSITION_JOINTS[:12]]
WHEEL_VEL = [QD.start + i for i in WHEELS]
GROUPS = (
    ("root_position", slice(0, 3), .04), ("root_orientation", slice(3, 7), .10),
    ("root_linear_velocity", slice(7, 10), .20), ("root_angular_velocity", slice(10, 13), .50),
    ("leg_position", LEG, .10), ("leg_velocity", LEG_VEL, 1.5), ("wheel_velocity", WHEEL_VEL, 2.),
    ("arm_position", slice(Q.start + 16, Q.start + 22), .15),
    ("arm_velocity", slice(QD.start + 16, QD.start + 22), 1.5),
    ("gripper_position", slice(Q.stop - 2, Q.stop), .008),
    ("gripper_velocity", slice(QD.stop - 2, QD.stop), .12),
    ("tcp_position", TCP, .05), ("tcp_orientation", TOOL, .20),
    ("ball_position", BALL, .05), ("ball_velocity", BALL_VEL, .25),
    ("contact", CONTACT, .5), ("tcp_velocity", slice(TOOL.stop, TOOL.stop + 3), .25),
)
QUATERNION_FIELDS = (slice(3, 7), TOOL)


def model_errors(predicted, target, *, angle=False):
    rows = []
    for _, index, _ in GROUPS:
        p, q = predicted[..., index], target[..., index]
        if index in QUATERNION_FIELDS:
            difference = torch.minimum((p - q).square().sum(-1), (p + q).square().sum(-1))
            rows.append((4. * (difference.sqrt() / 2.).clamp_max(1.).asin()).square() if angle else 4. * difference)
        else:
            rows.append((p - q).square().mean(-1))
    return torch.stack(rows, dim=-1)


def predict_model(bank, model, state, action, active):
    following = model(bank, state, action)
    return bank.follow_assisted_ball(state, following, active) if active is not None else following


def rollout_model(bank, model, state, actions, assisted=None):
    states = []
    for step, action in enumerate(actions):
        state = predict_model(bank, model, state, action, None if assisted is None else assisted[step])
        states.append(state)
    return torch.stack(states)


def model_update(bank, model, optimizer, batch, micro_size):
    start, action, target, mask, *assisted = batch
    active = assisted[0] if assisted and assisted[0].any() else None
    valid = int(mask.sum())
    if not valid:
        return {"world_model_valid_transitions": 0}
    weights = start.new_tensor([1. / nominal**2 for _, _, nominal in GROUPS])
    totals = torch.zeros_like(weights)
    optimizer.zero_grad(set_to_none=True)
    for offset in range(0, len(start), micro_size):
        rows = slice(offset, offset + micro_size)
        prediction = rollout_model(bank, model, start[rows], action[:, rows], None if active is None else active[:, rows])
        error = model_errors(prediction, target[:, rows])
        summed = (error * mask[:, rows, None]).sum((0, 1))
        (summed.mul(weights).mean() / valid).backward()
        totals += summed.detach()
    grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    mse = totals / valid
    return dict(model_loss=float((mse * weights).mean()), model_grad=float(grad),
                world_model_valid_transitions=valid, world_model_optimizer_steps=1,
                **{f"wm_{name}_rmse": float(value) for (name, _, _), value in zip(GROUPS, mse.sqrt().tolist(), strict=True)})


def value_limit(config):
    reward = config.reward
    weights = sum(value for key, value in vars(reward).items()
                  if key.endswith("_weight") and not key.startswith("root_") and key != "wheel_lateral_slip_weight")
    root = (reward.root_xy_weight + reward.root_height_weight + reward.root_tilt_weight + reward.root_yaw_weight
            if reward.root_tracking_split else LEGACY_ROOT_REWARD_MAX)
    return (IMAGINED_REWARD_MAX + root + weights) / (1. - config.learning.gamma)


def value_of(critic, features):
    return critic(features).squeeze(-1)


def features_at(bank, state, last, clip, frame, gate):
    return torch.cat(bank.condition(state, last, clip, frame, gate), dim=-1)


def critic_features(critic, bank, state, last, clip, frame, gate, *, bootstrap=False):
    if getattr(critic, "task_conditioned", False):
        return bank.critic_condition(state, last.detach() if bootstrap else last, clip, frame, gate)
    return features_at(bank, state, last, clip, frame, gate)


def gae(values, next_values, rewards, continuation, trace, gamma, lam):
    """Independent next values allow bootstrap at a normal, unmodelled ball handoff."""
    advantage, returns = 0., []
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * continuation[t] * next_values[t] - values[t]
        advantage = delta + gamma * lam * continuation[t] * trace[t] * advantage
        returns.append(values[t] + advantage)
    return torch.stack(returns[::-1])


def imagine_rollout(bank, actor, critic, model, starts, config, *, split_objective=False):
    state, last, clip, frame, gate = starts
    cfg = config.learning
    gamma, vmax = cfg.gamma, value_limit(config)
    survival = state.new_ones(len(state))
    alive = torch.ones_like(frame, dtype=torch.bool)
    reward_return = torch.zeros_like(survival)
    value_return = torch.zeros_like(survival)
    trace, valid, observations, rewards, continuation, successor = [], [], [], [], [], []
    boundary_value = torch.zeros_like(survival)
    reward_kwargs = config.reward.dense_kwargs()
    task_conditioned = getattr(critic, "task_conditioned", False)
    for t in range(config.actor.horizon):
        condition = bank.condition(state, last, clip, frame, gate)
        if t == 0 or not task_conditioned:
            current_features = (critic_features(critic, bank, state, last, clip, frame, gate)
                                if task_conditioned else torch.cat(condition, dim=-1))
        with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=cfg.precision == "bf16"):
            output = actor(*condition)
        logits = tuple(value.float() for value in output) if isinstance(output, tuple) else output.float()
        action = bank.execute(logits, clip, frame, gate=gate, state=state)
        active = assist_drop = None
        if bank.assist_hold:
            gate, assist_drop, _ = bank.assist_control(state, action, gate)
            active = gate[:, ASSIST_ACTIVE].bool()
        # Once a segment ends, preserve its last finite state while other batch rows continue.
        state = torch.where(alive[:, None], predict_model(bank, model, state, action, active), state)
        # Keep real geometric task rules. Fall risk is handled independently below.
        frame, following_gate, done, switch, events = bank.interaction(
            state, action, clip, frame, gate, physical=False, assist_drop=assist_drop)
        risk = soft_fall(state, bank.signature[1], cfg.height_softness_m, cfg.tilt_softness)
        reward = bank.dense_reward(state, clip, frame, gate, action, last, events, fall_cost=risk,
                                   stationary=bank.stationary(clip, frame, following_gate),
                                   grasp_stationary=bank.grasp_waiting(clip, frame, following_gate),
                                   wait_count=following_gate[:, WAIT],
                                   released=following_gate[:, RELEASED].bool(), **reward_kwargs)
        reward_return = reward_return + gamma**t * alive * survival * reward
        observations.append(current_features.detach())
        rewards.append(reward.detach())
        valid.append(alive)
        trace.append(~switch)
        persistence = (1. - risk) * ~done
        continuation.append(persistence.detach())
        survival = survival * persistence

        # End the current model segment on a switch. Bootstrap into the next
        # goal using the parked-in-scene ball prior and the predicted robot state.
        # Do not run a dynamics step with the old ball interpreted as the next one.
        switched_task = torch.where(switch, gate[:, TASK] + 1, gate[:, TASK])
        next_gate = torch.zeros_like(gate)
        next_gate[:, TASK] = switched_task
        next_ball = bank.scene[clip, bank.target(clip, next_gate)]
        # Score successors in one batched critic forward per imagined step.
        new_ball_state = torch.cat((state[:, :BALL.start], next_ball,
                                    torch.zeros_like(state[:, BALL_VEL.start:CONTACT.stop]),
                                    state[:, CONTACT.stop:]), dim=-1)
        successor_state = torch.where(switch[:, None], new_ball_state, state)
        successor_gate = torch.where(switch[:, None], next_gate, following_gate)
        next_features = critic_features(critic, bank, successor_state, action, clip, frame + switch.long(),
                                        successor_gate, bootstrap=True)
        boundary_value = value_of(critic, next_features)
        value_return = value_return + gamma**(t + 1) * (alive & switch) * survival * boundary_value.clamp(max=vmax)
        successor.append(boundary_value.detach())
        alive = alive & ~(done | switch)
        last, gate = action, following_gate
        current_features = next_features
    value_return = value_return + gamma**config.actor.horizon * alive * survival * boundary_value.clamp(max=vmax)
    data = tuple(torch.stack(x) for x in (observations, rewards, continuation, trace, valid, successor))
    return ((reward_return, value_return) if split_objective else reward_return + value_return), data


def objective_gradients(actor, reward, value):
    groups = {"action_head": tuple(actor.action_head.parameters()), "torque_head": tuple(actor.torque_head.parameters()),
              "trunk": tuple(actor.trunk.parameters())}
    parameters = [parameter for group in groups.values() for parameter in group if parameter.requires_grad]
    gradients = [dict(zip(parameters, torch.autograd.grad(part.mean(), parameters, retain_graph=True,
                                                         allow_unused=True), strict=True))
                 for part in (reward, value)]
    metrics = {}
    for name, group in groups.items():
        left, right = (torch.cat([(grads.get(p) if grads.get(p) is not None else torch.zeros_like(p)).flatten()
                                  for p in group]) for grads in gradients)
        rnorm, vnorm = left.norm(), right.norm()
        metrics.update({f"{name}_reward_gradient_norm": float(rnorm), f"{name}_value_gradient_norm": float(vnorm),
                        f"{name}_value_to_reward_gradient_ratio": float(vnorm / rnorm.clamp_min(1e-12)),
                        f"{name}_reward_value_gradient_cosine": float(torch.nn.functional.cosine_similarity(left, right, dim=0))})
    return metrics


def actor_update(bank, actor, critic, model, optimizer, starts, config, *, diagnose_gradients=False,
                 prior_actor=None, prior_starts=None):
    size = len(starts[0])
    vmax = value_limit(config)
    optimizer.zero_grad(set_to_none=True)
    total = starts[0].new_zeros(())
    components = starts[0].new_zeros(2)
    datasets = []
    gradient_metrics = {}
    prior_totals = starts[0].new_zeros(2)
    model.requires_grad_(False)
    critic.requires_grad_(False)
    try:
        for offset in range(0, size, config.actor.micro_batch_size):
            part = tuple(x[offset:offset + config.actor.micro_batch_size] for x in starts)
            if diagnose_gradients and offset == 0:
                diagnostic = tuple(value[:128] for value in part)
                (reward, value), _ = imagine_rollout(bank, actor, critic, model, diagnostic, config,
                                                    split_objective=True)
                gradient_metrics = objective_gradients(actor, reward, value)
            (reward, value), data = imagine_rollout(bank, actor, critic, model, part, config, split_objective=True)
            returns = reward + value
            components += torch.stack((reward.detach().sum(), value.detach().sum())) / size
            loss = -returns.sum() / size
            if prior_actor is not None:
                loss = loss / config.actor.horizon
                conditions = bank.actor_condition(*(value[offset:offset + len(part[0])] for value in prior_starts))
                action, torque = actor(*conditions)
                with torch.no_grad():
                    action_ref, torque_ref = prior_actor(*conditions)
                spec = bank.execution_spec
                torque_map = (spec.torque_bound, spec.torque_default, spec.torque_residual_scale)
                action_error = (action.tanh() - action_ref.tanh()).square().mean(-1)
                torque_error = ((learned_torque(torque, *torque_map) - learned_torque(torque_ref, *torque_map))
                                / spec.torque_residual_scale).square().mean(-1)
                errors = torch.stack((action_error.sum(), torque_error.sum())) / size
                prior_totals += errors.detach()
                weights = errors.new_tensor(tuple(vars(config.prior_regularization).values()))
                prior_loss = errors.dot(weights)
                if diagnose_gradients and offset == 0:
                    parameters = tuple(parameter for parameter in actor.parameters() if parameter.requires_grad)
                    grad = torch.autograd.grad(prior_loss, parameters, retain_graph=True, allow_unused=True)
                    gradient_metrics["weighted_prior_gradient_norm"] = float(torch.stack(
                        [value.detach().norm() for value in grad if value is not None]).norm() * size / len(part[0]))
                loss = loss + prior_loss
            loss.backward()
            total += returns.detach().sum() / size
            datasets.append(data)
        dual_gradients = ()
        if hasattr(actor, "action_head"):
            dual_gradients = (("encoder", actor.encoder.net[0].weight), ("action_head", actor.action_head.weight),
                              ("torque_head", actor.torque_head.weight), ("trunk", actor.trunk[0].weight))
        before_clip = {f"{name}_grad_before_clip": float(param.grad.norm()) if param.grad is not None else 0.
                       for name, param in dual_gradients}
        grad = nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        if dual_gradients:
            by_head = before_clip
        else:
            by_head = dict(encoder_grad=float(actor.encoder.net[0].weight.grad.norm()),
                           command_grad=float(actor.actor.net[0].weight.grad[:, CONTEXT_SIZE - 3:CONTEXT_SIZE].norm()),
                           gripper_grad=float(actor.actor.net[-1].weight.grad[-1].norm()))
        if config.actor.clip_value:
            nn.utils.clip_grad_value_(actor.parameters(), config.actor.clip_value)
        by_head.update({f"{name}_grad": float(param.grad.norm()) if param.grad is not None else 0.
                        for name, param in dual_gradients})
        previous_weights = [(name, param, param.detach().clone()) for name, param in dual_gradients]
        optimizer.step()
        by_head.update({f"{name}_weight_delta": float((param.detach() - before).norm())
                        for name, param, before in previous_weights})
    finally:
        model.requires_grad_(True)
        critic.requires_grad_(True)
    obs, reward, continuation, trace, valid, next_value = (torch.cat(group, dim=1) for group in zip(*datasets, strict=True))
    values = next_value[valid]
    info = dict(actor_loss=float(-total), actor_grad=float(grad), imagined_return=float(total),
                imagined_reward_return=float(components[0]), imagined_value_return=float(components[1]),
                actor_optimizer_steps=1, actor_imagination_start_states=size,
                actor_imagined_transitions=size * config.actor.horizon, actor_valid_imagined_transitions=len(values),
                critic_value_min=float(values.min()), critic_value_mean=float(values.mean()),
                critic_value_max=float(values.max()), critic_clamp_ratio=float((values > vmax).float().mean()),
                **by_head, **gradient_metrics)
    if prior_actor is not None:
        action_mse, torque_mse = prior_totals.tolist()
        p = config.prior_regularization
        info.update(prior_action_mse=action_mse, prior_torque_mse=torque_mse,
                    actor_loss=float(-total / config.actor.horizon) + p.action_weight * action_mse + p.torque_weight * torque_mse)
    if config.critic.training_mode == "real_gae":
        return info, None
    return info, imagined_critic_data(critic, (obs, reward, continuation, trace, valid, next_value), config)


@torch.no_grad()
def imagined_critic_data(critic, data, config):
    obs, reward, continuation, trace, valid, next_value = data
    values = value_of(critic, obs)
    if config.critic.training_mode == "mixed_gae":
        next_value = next_value.clamp(max=value_limit(config))
    targets = gae(values, next_value, reward, continuation, trace, config.learning.gamma, config.learning.gae_lambda)
    return obs[valid], targets[valid].clamp(max=value_limit(config))


def fit_critic(critic, optimizer, data, cfg, *, real=None):
    sources = (data,) if real is None else (data, real)
    losses, source_losses = [], []
    for _ in range(cfg.epochs):
        batches = [torch.randperm(len(target), device=target.device).tensor_split(cfg.batches)
                   for _, target in sources]
        for indices in zip(*batches, strict=True):
            optimizer.zero_grad(set_to_none=True)
            parts = torch.stack([(value_of(critic, features[idx]) - target[idx]).square().mean()
                                 for (features, target), idx in zip(sources, indices, strict=True)])
            loss = parts.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
            source_losses.append(parts.detach())
    metrics = dict(critic_loss=float(torch.stack(losses).mean()), critic_optimizer_steps=len(losses),
                   critic_target_mean=sum(float(target.mean()) for _, target in sources) / len(sources))
    if real is not None:
        imag_loss, real_loss = torch.stack(source_losses).mean(0).tolist()
        metrics.update(real_gae_target_mean=float(real[1].mean()), imagined_gae_target_mean=float(data[1].mean()),
                       real_critic_loss=real_loss, imagined_critic_loss=imag_loss)
    return metrics


@torch.no_grad()
def validate_model(bank, model, batch, horizons=(1, 5, 8, 16, 32), *, contacts=False, kinematics=None):
    start, actions, target, mask, *assisted = batch
    prediction = rollout_model(bank, model, start, actions, *assisted)
    errors = model_errors(prediction, target, angle=True)
    height, tilt = fall_metrics(prediction, bank.signature[1])
    true_height, true_tilt = fall_metrics(target, bank.signature[1])
    predicted = (height < 0.) | (tilt > 0.)
    actual = (true_height < 0.) | (true_tilt > 0.)
    still = (start[:, 7:10].norm(dim=-1) < .05)
    turning = start[:, 12].abs() > .25
    distressed = (true_tilt > -.12) | (true_height < .08)
    disturbed = (actions[..., list(POSITION_JOINTS[:12])].abs().amax(dim=-1) > .5)
    summary = {}
    for step in horizons:
        i = step - 1
        subset = mask[i]
        valid = int(subset.sum())
        if not valid:
            summary[str(step)] = {"samples": 0}
            continue
        truth, guess = actual[i, subset], predicted[i, subset]
        tp, fp, fn, tn = (int(condition.sum()) for condition in
                          (truth & guess, ~truth & guess, truth & ~guess, ~truth & ~guess))
        summary[str(step)] = dict(
            samples=valid, fall_tp=tp, fall_fp=fp, fall_fn=fn, fall_tn=tn,
            recall=tp / (tp + fn) if tp + fn else None,
            precision=tp / (tp + fp) if tp + fp else None,
            false_positive_rate=fp / (fp + tn) if fp + tn else None,
            miss_rate=fn / (tp + fn) if tp + fn else None,
            tilt_rmse=float((tilt[i, subset] - true_tilt[i, subset]).square().mean().sqrt()),
            group_rmse={key: value for (key, _, _), value in zip(
                GROUPS, errors[i, subset].mean(0).sqrt().tolist(), strict=True)},
            regimes={key: {"samples": int(rows.sum()),
                           "root_orientation_rmse_rad": float(errors[i, rows, 1].mean().sqrt()) if rows.any() else None}
                     for key, select in (("stationary", still), ("moving", ~still), ("turning", turning),
                                         ("leg_command_above_half_scale", disturbed[i]), ("near_fall", distressed[i]))
                     for rows in (subset & select,)},
        )
        if kinematics is not None:
            for name, states in (("predicted", prediction), ("physical", target)):
                following = states[i, subset]
                previous = start[subset] if i == 0 else states[i - 1, subset]
                index = list(POSITION_JOINTS) + [Q.stop - Q.start - 2, Q.stop - Q.start - 1]
                displacement = (following[:, Q] - previous[:, Q])[:, index]
                integral = (.5 * DT * (following[:, QD] + previous[:, QD]))[:, index]
                summary[str(step)][name + "_kinematics"] = dict(
                    tcp_fk_rmse_m=float((following[:, TCP] - kinematics.position(following)).square().sum(-1).mean().sqrt()),
                    joint_integration_rmse=float((displacement - integral).square().mean().sqrt()),
                )
        if contacts:
            truth = target[i, subset, CONTACT].gt(.5).all(-1)
            guess = prediction[i, subset, CONTACT].gt(.5).all(-1)
            positive = int(truth.sum())
            predicted_positive = int(guess.sum())
            true_positive = int((truth & guess).sum())
            previous_truth = start if i == 0 else target[i - 1]
            previous_guess = start if i == 0 else prediction[i - 1]
            previous_truth = previous_truth[subset, CONTACT].gt(.5).all(-1)
            previous_guess = previous_guess[subset, CONTACT].gt(.5).all(-1)
            touch, leave = ~previous_truth & truth, previous_truth & ~truth
            summary[str(step)]["bilateral_contact"] = dict(
                positives=positive, negatives=valid - positive,
                recall=true_positive / positive if positive else None,
                precision=true_positive / predicted_positive if predicted_positive else None,
                touch=int(touch.sum()), leave=int(leave.sum()),
                touch_hits=int((touch & ~previous_guess & guess).sum()),
                leave_hits=int((leave & previous_guess & ~guess).sum()),
                positive_tcp_rmse_m=float((prediction[i, subset][truth, TCP] - target[i, subset][truth, TCP])
                                          .square().sum(-1).mean().sqrt()) if positive else None,
                positive_ball_height_rmse_m=float((prediction[i, subset][truth, BALL.stop - 1]
                                                   - target[i, subset][truth, BALL.stop - 1])
                                                  .square().mean().sqrt()) if positive else None)
    return summary
