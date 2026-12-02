"""Go2W action prior and the shared physical/imagined control contract."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from unisupermimic.rl.algos.supermimic.geometry import matvec
from unisupermimic.tasks.velocity.go2.command_sampler import command_modes

from .apt_model import TorqueDecoder
from .contract import JOINTS, LAYOUT, MODEL, leg_position_target
from .curriculum import UnifiedSampler
from .env import Go2WVelocityEnv, make_go2w_env
from .manager_terms import Go2WMixedAction, Go2WMixedActionCfg, VelocityCommand, VelocityCommandCfg
from .mdp import Go2WVelocityMdp

APT_LAYOUT = replace(LAYOUT, action_dim=32, version="go2w_apt_control_v1")


class ActionPrior(nn.Module):
    def __init__(self, bundle, device):
        super().__init__()
        payload = torch.load(bundle, map_location="cpu", weights_only=True)
        if (
            tuple(payload["joint_names"]) != JOINTS
            or payload["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest()
            or payload["latent_dim"] != 16
        ):
            raise ValueError("The action prior must match the named Go2W MJCF")
        self.digest = hashlib.sha256(Path(bundle).read_bytes()).hexdigest()
        self.decoder = TorqueDecoder()
        self.decoder.load_state_dict(payload["torque_decoder"])
        for key in ("tau_mean", "tau_std", "stand_latent"):
            values = payload[key]
            if values.shape != (16,) or not values.isfinite().all():
                raise ValueError(f"Invalid prior field: {key}")
            self.register_buffer(key, values)
        self.radius = float(payload["latent_radius"])
        if not 0 < self.radius <= 4 or not (self.tau_std > 0).all():
            raise ValueError("Invalid action prior normalization")
        self.to(device).eval().requires_grad_(False)

    def latent(self, action):
        return (self.stand_latent + self.radius * action[..., :16]).clamp(-self.radius, self.radius)

    def forward(self, action, control, default, limits):
        ff = self.decoder(self.latent(action)) * self.tau_std + self.tau_mean
        leg_offset = leg_position_target(action[..., 16:28], control, default, limits) - default
        wheel_target = action[..., 28:].clamp(-1, 1) * control.wheel_velocity_scale
        return torch.cat((ff, leg_offset, wheel_target), -1)


def motor_effort(q, qd, effective, control, default, *, use_ff=True):
    ff = effective[..., :16]
    leg = control.leg_kp * (default + effective[..., 16:28] - q) - control.leg_kd * qd[..., :12]
    wheel = control.wheel_kd * (effective[..., 28:] - qd[..., 12:])
    feedback = torch.cat((leg, wheel), -1)
    raw = feedback + ff if use_ff else feedback
    bounds = raw.new_tensor(tuple(control.leg_effort_limits) + tuple(control.wheel_effort_limits))
    return raw.clamp(-bounds, bounds), feedback, raw.abs() >= bounds


@dataclass(kw_only=True)
class AptActionCfg(Go2WMixedActionCfg):
    bundle: str = ""

    def build(self, env):
        return AptAction(self, env)


class AptAction(Go2WMixedAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prior = ActionPrior(cfg.bundle, env.device)
        native_joints = tuple(env.backend.get_actuator_joint_names())
        if len(native_joints) != len(JOINTS) or set(native_joints) != set(JOINTS):
            raise ValueError("Expected one MuJoCo torque actuator per named Go2W joint")
        self.native_order = torch.tensor(
            [JOINTS.index(name) for name in native_joints], device=env.device
        )
        self._raw = self._raw.new_zeros((self.num_envs, 32))
        self.executed_raw = torch.zeros_like(self._raw)
        self.use_ff = True
        self.effort_stats = self._target.new_zeros((4, 2))
        self.effort_samples = 0

    @property
    def action_dim(self):
        return 32

    @torch.no_grad()
    def process_actions(self, actions):
        super().process_actions(actions)
        self._env.velocity_executed_action = self.prior(
            self.executed_raw, self.cfg.control, self.default, self.limits
        )
        if not self.use_ff:
            self._env.velocity_executed_action[..., :16] = 0

    def apply_actions(self):
        views = self._env.backend.get_state_views(("qpos", "qvel"), device=self._env.device)
        effective = self._env.velocity_executed_action
        torque, feedback, saturation = motor_effort(
            views["qpos"][:, self.q_indices],
            views["qvel"][:, self.v_indices],
            effective,
            self.cfg.control,
            self.default,
        )
        self._target.copy_(torque)
        # The backend consumes native actuator columns, while the controller
        # and the training bundle use the named logical leg-then-wheel order.
        self._entity.data.control_buffer.copy_(self._target.index_select(1, self.native_order))
        for i, value in enumerate(
            (effective[:, :16].square(), feedback.square(), torque.square(), saturation.float())
        ):
            self.effort_stats[i, 0] += value[:, :12].mean()
            self.effort_stats[i, 1] += value[:, 12:].mean()
        self.effort_samples += 1

    def report_effort(self):
        values = self.effort_stats / max(1, self.effort_samples)
        result = dict(
            zip(("tau_ff_rms", "tau_fb_rms", "tau_total_rms"), values[:3].sqrt().tolist())
        )
        result["torque_saturation_fraction"] = values[3].tolist()
        latent = self.prior.latent(self.executed_raw)
        result["latent_mean"] = latent.mean(0).tolist()
        result["latent_std"] = latent.std(0, unbiased=False).tolist()
        self.effort_stats.zero_()
        self.effort_samples = 0
        return result


class AptMdp(Go2WVelocityMdp):
    num_joints = 32
    state_layout = APT_LAYOUT
    apt_enabled = True
    replay_fields = {"tracking_error_ema": (3, torch.float32)}

    def __init__(self, device, terrain, control, reward, bundle):
        super().__init__(device, terrain, control, reward, terrain_modes=False, unified=True)
        self.policy_spec = replace(self.policy_spec, action_dim=32)
        self.bundle = bundle
        self.prior = ActionPrior(bundle, device)
        self.fine_sigma = torch.tensor([0.08, 0.08, 0.12], device=device)
        self.coarse_sigma = torch.tensor([0.20, 0.20, 0.30], device=device)
        self.ema_alpha = 2.0 / 11.0  # Equivalent mean age to a 10-control-step window.

    def to(self, device):
        copy = type(self)(
            device,
            None if self.terrain is None else self.terrain.to(device),
            self.control,
            self.reward_cfg,
            self.bundle,
        )
        copy.fine_sigma.copy_(self.fine_sigma)
        return copy

    def effective_action(self, action):
        return self.prior(action, self.control, self.default_q, self.limits)

    def auxiliary(self, effective):
        leg, wheel = effective[..., 16:28], effective[..., 28:]
        if self.control.full_leg_target_range:
            span = torch.where(
                leg >= 0, self.limits[:, 1] - self.default_q, self.default_q - self.limits[:, 0]
            )
        else:
            span = self.control.leg_position_scale
        return torch.cat((leg / span, wheel / self.control.wheel_velocity_scale), -1)

    def obs(self, state, previous_action, context, frames):
        return super().obs(state, self.auxiliary(previous_action), context, frames)

    @staticmethod
    def velocity(state):
        _, rotation, velocity, omega, *_ = state
        transpose = rotation.transpose(-1, -2)
        return torch.cat(
            (matvec(transpose, velocity)[..., :2], matvec(transpose, omega)[..., 2:3]), -1
        )

    def update_error(self, previous, state, goal):
        instantaneous = goal - self.velocity(state)
        return previous + self.ema_alpha * (instantaneous - previous)

    def imagination_reward_kwargs(self, start, horizon):
        return super().imagination_reward_kwargs(start, horizon) | {
            "tracking_error_ema": start["tracking_error_ema"]
        }

    def terms(self, previous, state, goal, action, previous_action, **measurements):
        error_ema = measurements.pop("tracking_error_ema")
        domain = measurements["command_domain"]
        horizon = measurements.get("rollout_horizon", 1)
        # Evaluate the motor law at the same endpoint in simulation and imagination.
        measurements["measured_torque"] = motor_effort(
            state[4],
            state[5],
            action,
            self.control,
            self.default_q,
        )[0]
        terms = super().terms(
            previous,
            state,
            goal,
            self.auxiliary(action),
            self.auxiliary(previous_action),
            **measurements,
        )
        error = goal - self.velocity(state)
        averaged = []
        for current in error.reshape(horizon, -1, 3).unbind(0):
            error_ema = error_ema + self.ema_alpha * (current - error_ema)
            averaged.append(error_ema)
        mean_error = torch.stack(averaged).reshape_as(error)
        reward = 0.3 * torch.exp(-0.5 * (error / self.coarse_sigma).square())
        reward = reward + 0.7 * torch.exp(-0.5 * (mean_error / self.fine_sigma).square())
        for i, axis in enumerate(("vx", "vy", "yaw")):
            key = f"track_{axis}"
            multiplier = torch.where(domain >= 4, self.reward_cfg.stair_axis_scale[i], 1.0)
            terms[key] = reward[..., i] * getattr(self.reward_cfg, key) * multiplier
        terms["stand_still"] *= (goal == 0).all(-1)
        return terms


class AptSampler(UnifiedSampler):
    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.expansion = 0.0

    def state_dict(self):
        return super().state_dict() | {"expansion": self.expansion}

    def load_state_dict(self, state, **kwargs):
        super().load_state_dict(state, **kwargs)
        self.expansion = float(state["expansion"])

    def sample(self, domain, level):
        goal, _, crossing, hold = super().sample(domain, level)
        n = len(goal)
        rand = torch.rand((n, 11), device=self.device, generator=self.rng)
        lo = goal.new_tensor([0.15, 0.10, 0.20]).lerp(
            goal.new_tensor([0.50, 0.50, 1.20]), self.expansion
        )
        hi = goal.new_tensor([0.25, 0.10, 0.20]).lerp(
            goal.new_tensor([1.0, 0.50, 1.20]), self.expansion
        )
        signs = torch.where(rand[:, :3] < 0.5, -1.0, 1.0)
        cap = torch.where(signs < 0, lo, hi)
        cap = torch.where(
            rand[:, 3:4] < 0.35, torch.minimum(cap, goal.new_tensor([0.15, 0.15, 0.30])), cap
        )
        values = signs * (0.01 + (cap - 0.01) * rand[:, 4:7])
        axes = (rand[:, 7] * 3).long()
        mask = torch.nn.functional.one_hot(axes, 3).bool()
        mixed = rand[:, 8] < 0.08 + self.expansion * 0.20
        mask[mixed] = True
        drops = mixed & (rand[:, 9] < 0.5)
        mask[drops, axes[drops]] = False
        mask[rand[:, 10] > 0.93] = False
        goal = torch.where((domain == 0)[:, None], values * mask, goal)
        goal[domain >= 4, 1:] = 0
        hold = torch.where(domain == 0, 3.0 + 3.0 * rand[:, 3], hold)
        hold = torch.where(domain >= 2, 18.02, hold)
        return goal, command_modes(goal), crossing, hold


@dataclass(kw_only=True)
class AptCommandCfg(VelocityCommandCfg):
    bundle: str = ""

    def build(self, env):
        return AptCommand(self, env)


class AptCommand(VelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mdp = AptMdp(
            env.device, None, env.cfg.actions["mixed"].control, cfg.reward, cfg.bundle
        )
        self.a_prev = self.a_prev.new_zeros((self.num_envs, 32))
        self.tracking_error_ema = self.g.new_zeros((self.num_envs, 3))
        self.sampler = AptSampler(cfg.curriculum, env.device)

    def _resample_command(self, mask, *, reset=False):
        super()._resample_command(mask, reset=reset)
        if not reset:
            ids = torch.arange(self.num_envs, device=self.g.device)
            targets = (self.command_counter + 1) * self.num_envs + ids
            self.target_id.copy_(torch.where(mask, targets, self.target_id))

    def reset(self, env_ids=None, **kwargs):
        result = super().reset(env_ids, **kwargs)
        self.tracking_error_ema[slice(None) if env_ids is None else env_ids] = 0.0
        return result


class AptEnv(Go2WVelocityEnv):
    @property
    def supermimic_contract(self):
        contract = super().supermimic_contract
        from dataclasses import asdict

        contract["schema"] = "go2w_apt_motion_prior"
        contract["state_layout"] = asdict(APT_LAYOUT)
        contract["actions"]["mixed"].pop("bundle")
        contract["commands"].pop("bundle")
        contract["control_protocol"] = (
            "bounded_latent_ff_and_joint_target_feedback_named_mujoco_actuators_final_effort_clip"
        )
        contract["wm_action"] = "ff_nm_16;leg_target_offset_rad_12;wheel_target_rad_s_4"
        contract["reward_protocol"] = "axis_gaussians_ema_10_step_equivalent"
        contract["prior_bundle_sha256"] = self.supermimic_mdp.prior.digest
        return contract


def make_apt_env(cfg, bundle, num_envs):
    cfg.actions["mixed"] = AptActionCfg(**vars(cfg.actions["mixed"]), bundle=str(bundle))
    command = vars(cfg.commands["velocity"]) | {"terrain_mode_conditioning": False}
    cfg.commands["velocity"] = AptCommandCfg(**command, bundle=str(bundle))
    cfg.commands["velocity"].reward.tracking_error_cost = (0.0, 0.0, 0.0)
    return make_go2w_env(cfg, num_envs, env_type=AptEnv)
