"""Task-owned proprioception, compact state semantics, and shared reward heads."""

from copy import deepcopy
from dataclasses import replace

import torch

from unisupermimic.rl.algos.supermimic.geometry import invariant_features, matvec
from unisupermimic.tasks.velocity.go2.mdp import Go2VelocityMdp

from .contract import DEFAULT_Q, LAYOUT, POLICY_SPEC, MixedControlCfg, soft_limits
from .reward_core import VelocityRewardCfg, velocity_reward_terms, velocity_reward_total
from .terrain_plane import terrain_plane_normal


class Go2WVelocityMdp(Go2VelocityMdp):
    # num_joints is the historical trainer's action width; StateLayout owns q/qd.
    num_joints = 16
    state_layout = LAYOUT
    policy_spec = POLICY_SPEC
    context_dim = 0  # Nominal v1 physics: no unimplemented randomization context.
    obs_dim = 50
    goal_frame_dim = 3

    def __init__(
        self,
        device="cpu",
        terrain=None,
        control=None,
        reward=None,
        terrain_modes=False,
        unified=False,
        grounding=None,
        reference_tracking=False,
    ):
        self.device = torch.device(device)
        if not isinstance(terrain_modes, bool):
            raise ValueError("terrain_modes must be a boolean")
        self.terrain_modes = terrain_modes
        self.unified = unified
        self.grounding = grounding if grounding is not None and grounding.enabled else None
        self.reference_tracking = bool(reference_tracking)
        self.reference_bank = None
        self.terrain_feature_dim = self.grounding.terrain_dim if self.grounding else 77
        self.auxiliary_dims = self.grounding.auxiliary_dims if self.grounding else {}
        self.goal_frame_dim = 7 if terrain_modes else 3
        self.policy_spec = replace(POLICY_SPEC, goal_dim=self.goal_frame_dim)
        self.terrain = terrain
        self.control = deepcopy(control) if control is not None else MixedControlCfg()
        self.reward_cfg = deepcopy(reward) if reward is not None else VelocityRewardCfg()
        self.control.validate()
        self.reward_cfg.validate()
        self.default_q = torch.tensor(DEFAULT_Q, device=device)
        self.limits = soft_limits(device, self.control.leg_limit_fraction)
        # Upper bound on positive rate terms, including zero-command restoration.
        c = self.reward_cfg
        self.max_step_reward = self.control.dt * sum(
            max(0, x)
            for x in (c.track_vx, c.track_vy, c.track_yaw, c.stand_still, c.terrain_alignment)
        )
        if self.reference_tracking:
            self.max_step_reward = 1.0
        if self.grounding:
            self.max_step_reward = self.control.dt * (
                self.grounding.track_xy + self.grounding.obstacle_progress
                + c.track_yaw + c.stand_still + c.terrain_alignment
            ) + c.stair_success

    def to(self, device):
        return type(self)(
            device,
            None if self.terrain is None else self.terrain.to(device),
            self.control,
            self.reward_cfg,
            self.terrain_modes,
            self.unified,
            self.grounding,
            self.reference_tracking,
        )

    def configure_reference_bank(self, bank):
        if not self.reference_tracking:
            raise ValueError("Reference Bank requires reference_tracking mode")
        self.reference_bank = bank

    def reference_targets(self, start, horizon):
        if self.reference_bank is None:
            raise RuntimeError("Reference tracking MDP has no Motion Bank")
        bank = self.reference_bank
        clip = start["reference_clip"].long().clamp_min(0)
        first = start["reference_frame"].long()
        last = bank.lengths[clip] - 1
        offsets = torch.arange(horizon, device=clip.device)
        frame = torch.minimum(first[:, None] + offsets, last[:, None])
        previous = (frame - 1).clamp_min(0)

        def gather(name, indices):
            return bank.data[name][clip[:, None], indices]

        names = (
            "base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "leg_q", "leg_qd",
            "wheel_qd", "wheel_rate_valid", "contact_mask", "wheel_center_fk",
        )
        result = {}
        for name in names:
            result[f"reference_{name}"] = gather(name, frame).flatten(0, 1)
            result[f"reference_previous_{name}"] = gather(name, previous).flatten(0, 1)
        return result

    @staticmethod
    def validate_learner_config(cfg):
        if getattr(cfg, "reference_tracking", False):
            if cfg.goal_mode != "direct" or cfg.hist != 5 or not cfg.wm_structured:
                raise ValueError("Reference tracking requires direct goals, hist=5, and structured WM")
            if cfg.terrain_training or cfg.terrain_conditioning or cfg.critic_terrain_conditioning:
                raise ValueError("Reference tracking is flat-only and cannot enable terrain inputs")
            if cfg.driver_enabled:
                raise ValueError("Reference tracking cannot use a collection driver")
            return
        required = dict(
            goal_mode="direct",
            hist=5,
            goal_frames=1,
            wm_structured=True,
            terrain_training=True,
            terrain_conditioning=True,
            terrain_sensor_grad=True,
            checkpoint_replay=True,
        )
        for name, expected in required.items():
            if getattr(cfg, name) != expected:
                raise ValueError(f"Go2W v2 requires algo.{name}={expected!r}")
        if cfg.driver_enabled:
            raise ValueError("Go2 collection drivers cannot control Go2W mixed actions")

    def obs(self, state, previous_action, context, frames):
        _, rotation, _, angular, q, qd = state
        return torch.cat(
            (
                q - self.default_q,
                qd[..., :12],
                qd[..., 12:],
                matvec(rotation.transpose(-1, -2), angular),
                -rotation[..., 2, :],
                previous_action,
            ),
            -1,
        )

    def terrain_features(self, state, sensor_grad=True):
        if self.grounding:
            from .tgi import terrain_query

            query_state = state if sensor_grad else tuple(value.detach() for value in state)
            return terrain_query(query_state, self.terrain, self.grounding, features_only=True)
        return self.terrain.local_scan(state[0], state[1], sensor_grad=sensor_grad)

    def terrain_normal(self, state):
        scan = (
            state[0].new_zeros((*state[0].shape[:-1], 77))
            if self.terrain is None
            else self.terrain.local_scan(state[0], state[1], sensor_grad=True)
        )
        return terrain_plane_normal(scan, state[1], self.reward_cfg.max_target_tilt_deg)

    def terms(self, previous, state, goal, action, previous_action, **measurements):
        if goal.shape[-1] != self.goal_frame_dim:
            raise ValueError("Go2W goal width differs from task mode protocol")
        normal = measurements.pop("terrain_normal", None)
        collision = measurements.pop("collision", torch.zeros_like(state[0][..., 0]))
        severe_collision = measurements.pop("severe_collision", torch.zeros_like(collision))
        diagnostics = measurements.pop("reward_diagnostics", None)
        measured_success = measurements.pop("measured_success", None)
        geometry = None
        if self.grounding:
            from .tgi import terrain_query

            geometry = terrain_query(state, self.terrain, self.grounding)
            normal = geometry[0]
        if normal is None:
            normal = self.terrain_normal(state)
        traversal = measurements.pop("traversal", None)
        peak = measurements.pop("success_peak", None)
        horizon = measurements.pop("rollout_horizon", 1)
        domain = measurements.get("command_domain")
        if self.unified and domain is not None:
            measurements["command_domain"] = domain.new_tensor([0, 1, 2, 3, 4, 5, 4, 5])[domain]
        terms = velocity_reward_terms(
            previous,
            state,
            goal[..., :3],
            action,
            previous_action,
            (self.reward_cfg, self.control, self.default_q, self.limits),
            base_height=self.local_height(state),
            terrain_normal=normal,
            **measurements,
        )
        if self.unified:
            from unisupermimic.rl.algos.supermimic.geometry import matvec

            from .traversal import reward_terms, wheel_centers

            if traversal is None or peak is None or domain is None:
                raise ValueError("Unified reward requires immutable traversal and domain metadata")
            cfg = self.reward_cfg
            stair = (domain >= 4).float()
            side = (goal[..., 1].abs() > 0.05) & (goal[..., 0].abs() < 0.08)
            for key, scale in zip(("track_vx", "track_vy", "track_yaw"), cfg.stair_axis_scale):
                terms[key] *= 1 - (1 - scale) * stair
            terms["leg_action_rate"] *= torch.where(side, 0.35, 1.0) * (1 - 0.6 * stair)
            terms["leg_joint_deviation"] *= torch.where(side, 0.35, 1.0) * (1 - 0.6 * stair)
            terms["terrain_alignment"] *= 1 - stair
            if cfg.side_drift:
                body = matvec(state[1].transpose(-1, -2), state[2])
                angular = matvec(state[1].transpose(-1, -2), state[3])
                terms["side_drift"] = (
                    -cfg.side_drift * side * (body[..., 0].square() + angular[..., 2].square())
                )
            else:
                terms["side_drift"] = torch.zeros_like(stair)
            if cfg.wheel_consistency:
                wheels = wheel_centers(state)
                ground = self.terrain.ground_height(wheels[..., :2])
                geometry_gate = torch.exp(
                    -((wheels[..., 2] - ground - cfg.wheel_radius) / 0.04).square()
                ).mean(-1)
                y = matvec(
                    state[1].transpose(-1, -2).unsqueeze(-3), wheels - state[0][..., None, :]
                )[..., 1]
                target = (goal[..., 0, None] - goal[..., 2, None] * y) / cfg.wheel_radius
                rolling = torch.exp(-((state[5][..., 12:] - target) / 3.0).square()).mean(-1)
                gate = (domain == 0) * (~side) * geometry_gate
                terms["wheel_drive_consistency"] = cfg.wheel_consistency * gate * rolling
            else:
                terms["wheel_drive_consistency"] = torch.zeros_like(stair)
            terms.update(
                reward_terms(
                    previous,
                    state,
                    traversal,
                    peak,
                    cfg.progress_gamma,
                    cfg.stair_progress,
                    cfg.stair_success,
                    self.control.dt,
                    horizon,
                )
            )
        if self.grounding:
            if measured_success is not None:
                terms["stair_success"] = (
                    self.reward_cfg.stair_success / self.control.dt * measured_success.float()
                )
            from .tgi import adaptive_reward

            updates, raw, rolling = adaptive_reward(
                state, goal, self.default_q, geometry, collision, self.grounding,
                self.reward_cfg.sigma_yaw, self.reward_cfg.track_yaw,
            )
            terms.pop("track_vx")
            terms.pop("track_vy")
            # Terrain geometry suppresses stand-up tilt over risers continuously.
            alignment_error = (1 - (state[1][..., :, 2] * normal).sum(-1)).clamp_min(0)
            terms["terrain_alignment"] = self.reward_cfg.terrain_alignment * torch.exp(
                -alignment_error / self.reward_cfg.terrain_alignment_sigma
            )
            terms.update(updates)
            # Single terminal event cost. The shared reward multiplies rates by dt.
            terms["severe_collision"] = (
                -self.grounding.severe_collision_event_cost / self.control.dt * severe_collision
            )
            if diagnostics is not None:
                raw.update(
                    rolling_gate=rolling, local_relief=geometry[1], severe_collision=severe_collision
                )
                for key, weight in (
                    ("leg_torque", self.reward_cfg.leg_torque),
                    ("wheel_torque", self.reward_cfg.wheel_torque),
                    ("leg_action_rate", self.reward_cfg.leg_action_rate),
                    ("wheel_action_rate", self.reward_cfg.wheel_action_rate),
                ):
                    if weight:
                        raw[key] = terms[key] / weight
                diagnostics.update(raw)
        return terms

    def reward_transition(self, previous, state, goal, action, previous_action, **measurements):
        if self.reference_tracking:
            from .reference_tracking import tracking_reward

            names = (
                "base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "leg_q", "leg_qd",
                "wheel_qd", "wheel_rate_valid", "contact_mask", "wheel_center_fk",
            )
            reference = {name: measurements.pop(f"reference_{name}") for name in names}
            reference_previous = {
                name: measurements.pop(f"reference_previous_{name}") for name in names
            }
            reward, _ = tracking_reward(
                previous, state, reference_previous, reference, self.reward_cfg.wheel_radius
            )
            return reward
        return self.control.dt * velocity_reward_total(
            self.terms(previous, state, goal, action, previous_action, **measurements)
        )

    def imagination_reward_kwargs(self, start, horizon):
        if self.reference_tracking:
            return self.reference_targets(start, horizon)
        # Learner flattens trajectories in time-major H,B order.
        values = {
            "command_domain": start["command_domain"].unsqueeze(0).expand(horizon, -1).flatten()
        }
        if "traversal" in start:
            for name in ("traversal", "success_peak"):
                value = start[name]
                values[name] = value.unsqueeze(0).expand(horizon, *value.shape).flatten(0, 1)
            values["rollout_horizon"] = horizon
        return values

    def imagination_boundary(self, position, start, horizon):
        from .tgi_atlas import last_riser_offset, terrain_domain_boundary

        domain = start["command_domain"]
        meta = start["traversal"]
        origin = torch.stack(
            (meta[:, 3] - last_riser_offset(domain, self.grounding.tread), meta[:, 4]), dim=-1
        )
        return terrain_domain_boundary(position, domain.repeat(horizon), origin.repeat(horizon, 1))

    @staticmethod
    def validate_resume_config(previous, cfg):
        for name in ("wm_only_iters", "wm_window", "horizon"):
            if previous.get(name) != getattr(cfg, name):
                raise ValueError(
                    f"Go2W resume cannot change the coverage/imagination schedule: {name}"
                )

    def normalize_context(self, context):
        return context

    def critic_features(self, state, frames, normalized_context):
        return torch.cat((invariant_features(state), normalized_context), -1)
