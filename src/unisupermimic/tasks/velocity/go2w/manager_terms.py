"""Independent mixed action and command terms; reuse Uni terrain sampling/math."""

from dataclasses import dataclass, field

import torch
from unilab.base.reset_selectors import resolve_reset_env_ids
from unilab.managers import ActionTerm, ActionTermCfg, CommandTerm, CommandTermCfg

from unisupermimic.rl.algos.supermimic.geometry import matvec, quat_to_mat
from unisupermimic.tasks.velocity.go2.command_sampler import (
    TerrainAwareVelocitySampler,
    VelocitySamplerCfg,
    fixed_domains,
)

from .contract import JOINTS, LEG_JOINTS, MixedControlCfg, mixed_torque
from .curriculum import UnifiedCurriculumCfg
from .mdp import Go2WVelocityMdp
from .reward_core import VelocityRewardCfg
from .tgi import TerrainGroundingCfg, ou_noise


@dataclass(kw_only=True)
class Go2WMixedActionCfg(ActionTermCfg):
    entity_name: str = "robot"
    control: MixedControlCfg = field(default_factory=MixedControlCfg)

    def build(self, env):
        return Go2WMixedAction(self, env)


class Go2WMixedAction(ActionTerm):
    requires_substep_state_feedback = True
    uses_tensor_state_packet = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        cfg.control.validate()
        if tuple(self._entity.joint_names) != JOINTS:
            raise ValueError("Go2W Entity must declare logical leg12 + wheel4 joint order")
        self.q_indices = torch.as_tensor(
            env.backend.get_joint_state_qpos_indices(LEG_JOINTS), device=env.device
        )
        self.v_indices = torch.as_tensor(
            env.backend.get_joint_state_qvel_indices(JOINTS), device=env.device
        )
        self._raw = torch.zeros(self.num_envs, 16, device=env.device)
        self.executed_raw = torch.zeros_like(self._raw)
        self._target = torch.zeros_like(self._raw)
        self.collection_noise_std = 0.0
        self.noise_multiplier = 1.0
        self.reference_mask = None
        grounding = env.cfg.commands["velocity"].grounding
        self.grounding = grounding if grounding.enabled else None
        if self.grounding:
            actuator_joints = tuple(env.backend.get_actuator_joint_names())
            if len(actuator_joints) != len(JOINTS) or set(actuator_joints) != set(JOINTS):
                raise ValueError("Go2W TGI requires exactly one backend actuator per logical joint")
            self._backend_control_order = torch.tensor(
                [JOINTS.index(joint) for joint in actuator_joints], device=env.device
            )
            self._backend_control = self._entity.data.control_buffer
            self.noise_state = torch.zeros_like(self._raw)
            self.noise_scale = self._raw.new_tensor(grounding.noise_by_joint)
            self.noisy_unclipped = torch.zeros_like(self._raw)
        from .contract import DEFAULT_Q, soft_limits

        self.default = self._raw.new_tensor(DEFAULT_Q)
        self.limits = soft_limits(env.device, cfg.control.leg_limit_fraction)

    @property
    def action_dim(self):
        return 16

    @property
    def raw_action(self):
        return self._raw

    @property
    def tensor_target(self):
        return self._target

    def process_actions(self, actions):
        self._raw.copy_(actions.clamp(-1, 1))
        noise = (
            torch.randn_like(actions) * self.collection_noise_std
            if self.collection_noise_std > 0 and self.grounding is None
            else 0.0
        )
        if self.grounding and self.collection_noise_std > 0:
            rho = self.grounding.rho if self.grounding.exploration == "ou" else 0.0
            self.noise_state.copy_(ou_noise(self.noise_state, torch.randn_like(actions), rho))
            noise = self.noise_state * self.noise_scale * (
                self.collection_noise_std * self.noise_multiplier
            )
        if self.reference_mask is not None and self.collection_noise_std > 0:
            noise = noise.masked_fill(self.reference_mask[:, None], 0.0)
        if self.grounding:
            self.noisy_unclipped.copy_(self._raw + noise)
            self.executed_raw.copy_(self.noisy_unclipped.clamp(-1, 1))
        else:
            self.executed_raw.copy_((self._raw + noise).clamp(-1, 1))
        self._env.velocity_executed_action = self.executed_raw.detach().clone()

    def apply_actions(self):
        views = self._env.backend.get_state_views(("qpos", "qvel"), device=self._env.device)
        torque = mixed_torque(
            views["qpos"][:, self.q_indices],
            views["qvel"][:, self.v_indices],
            self.executed_raw,
            self.cfg.control,
            self.default,
            self.limits,
        )
        self._target.copy_(torque)
        if self.grounding:
            # This robot owns the full control plane. UniLab's full-width effort
            # write can copy entity-local columns directly into backend order.
            torch.index_select(self._target, 1, self._backend_control_order, out=self._backend_control)
        else:
            self._entity.set_joint_effort_target(self._target)

    def reset(self, env_ids=None):
        ids = resolve_reset_env_ids(
            env_ids, num_envs=self.num_envs, device=self._env.device, owner="Go2WMixedAction"
        )
        self._raw[ids] = 0
        self.executed_raw[ids] = 0
        self._target[ids] = 0
        if self.grounding:
            self.noise_state[ids] = 0
            self.noisy_unclipped[ids] = 0


@dataclass(kw_only=True)
class VelocityCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = (5.0, 5.0)
    sampling_mode: str = "terrain_adaptive"
    sampler: VelocitySamplerCfg = field(
        default_factory=lambda: VelocitySamplerCfg(
            terrain_level_count=8, domain_weights=(0.25, 0.20, 0.10, 0.10, 0.175, 0.175)
        )
    )
    reward: VelocityRewardCfg = field(default_factory=VelocityRewardCfg)
    fixed_command: tuple[float, float, float] | None = None
    terrain_profile: str = "mixed"
    terrain_curriculum: bool = True
    terrain_fixed_level: int = 0
    terrain_max_level: int = 7
    terrain_phase: str = "wm"
    terrain_seed: int = 2026
    terrain_coverage_weights: tuple[float, ...] = (0.20, 0.25, 0.20, 0.15, 0.10, 0.06, 0.03, 0.01)
    terrain_min_episodes: int = 3
    terrain_recycle_probability: float = 0.15
    terrain_target_progress: float = 1.2
    automatic_wm_skill_transition: bool = True
    persistent_wm_coverage: bool = False
    reference_tracking: bool = False
    reference_bank: str = ""
    rsi_fraction: float = 0.40
    actor_level_lookahead: int = 0
    terrain_mode_conditioning: bool = False
    unified_curriculum: bool = False
    curriculum: UnifiedCurriculumCfg = field(default_factory=UnifiedCurriculumCfg)
    grounding: TerrainGroundingCfg = field(default_factory=TerrainGroundingCfg)
    spawn_height: float = 0.42
    spawn_heading: float = 0.0

    def build(self, env):
        return VelocityCommand(self, env)


class VelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0 <= cfg.rsi_fraction < 1:
            raise ValueError("Go2W RSI fraction must lie in [0, 1)")
        if (
            cfg.sampling_mode != "terrain_adaptive"
            or cfg.sampler.stairs_omni
            or cfg.spawn_heading != 0
        ):
            raise ValueError("Go2W v1 uses the conservative six-domain sampler and heading zero")
        self.robot = env.scene[cfg.entity_name]
        if tuple(self.robot.joint_names) != JOINTS:
            raise ValueError("Go2W named joint order mismatch")
        self.mdp = Go2WVelocityMdp(
            env.device,
            control=env.cfg.actions["mixed"].control,
            reward=cfg.reward,
            terrain_modes=cfg.terrain_mode_conditioning,
            unified=cfg.unified_curriculum,
            grounding=cfg.grounding,
            reference_tracking=cfg.reference_tracking,
        )
        self.g = torch.zeros(self.num_envs, self.mdp.goal_frame_dim, device=env.device)
        self.xi = torch.zeros(self.num_envs, self.mdp.context_dim, device=env.device)
        self.a_prev = torch.zeros(self.num_envs, 16, device=env.device)
        self.ep_step = torch.zeros(self.num_envs, dtype=torch.int32, device=env.device)
        self.f = torch.zeros(self.num_envs, dtype=torch.long, device=env.device)
        self._origins = env.scene.env_origins(env.device).clone()
        self.curriculum = None
        self.reference_collection = None
        if cfg.unified_curriculum:
            from .curriculum import UnifiedSampler

            if cfg.grounding.enabled:
                from .tgi_curriculum import GroundedSampler

                self.sampler = GroundedSampler(cfg, env.device)
            else:
                self.sampler = UnifiedSampler(cfg.curriculum, env.device)
            self.command_domain = torch.zeros(self.num_envs, dtype=torch.long, device=env.device)
        else:
            self.sampler = TerrainAwareVelocitySampler(cfg.sampler, env.device)
            self.command_domain = fixed_domains(
                self.num_envs, cfg.sampler.domain_weights, env.device
            )
        self.traversal = self.g.new_zeros(self.num_envs, 10)
        self.target_id = torch.zeros(self.num_envs, dtype=torch.long, device=env.device)
        self.success_peak = self.g.new_zeros(self.num_envs)
        self.success_hold = torch.zeros_like(self.target_id)
        self.success_event = torch.zeros(self.num_envs, dtype=torch.bool, device=env.device)
        self.command_mode = torch.zeros_like(self.f)
        self.crossing_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=env.device)
        self.q_indices = torch.as_tensor(
            env.backend.get_joint_state_qpos_indices(LEG_JOINTS), device=env.device
        )
        self.v_indices = torch.as_tensor(
            env.backend.get_joint_state_qvel_indices(JOINTS), device=env.device
        )
        layout = env.backend.get_root_state_layout("robot/base")
        self.root_q = torch.as_tensor(layout.qpos_indices, device=env.device)
        self.root_v = torch.as_tensor(layout.qvel_indices, device=env.device)

    @property
    def tensor_sensor_names(self):
        torque = tuple(joint + "_torque" for joint in JOINTS)
        if self.mdp.grounding:
            from .tgi_contacts import CONTACT_NAMES

            return torque + CONTACT_NAMES
        return torque

    @property
    def command(self):
        return self.g

    def bind_read_phase(self):
        self._env.scene.read_plan.refresh()

    def state(self):
        plan = self._env.scene.read_plan
        if plan is None or not plan.ready:
            p = self.g.new_zeros(self.num_envs, 3)
            p[:, 2] = self.cfg.spawn_height
            return (
                p,
                torch.eye(3, device=self._device).expand(self.num_envs, 3, 3),
                torch.zeros_like(p),
                torch.zeros_like(p),
                self.mdp.default_q.expand(self.num_envs, 12),
                torch.zeros_like(self.a_prev),
            )
        views = self._env.backend.get_state_views(("qpos", "qvel"), device=self._device)
        root, velocity = views["qpos"][:, self.root_q], views["qvel"][:, self.root_v]
        rotation = quat_to_mat(root[:, 3:7])
        return (
            root[:, :3],
            rotation,
            velocity[:, :3],
            matvec(rotation, velocity[:, 3:6]),
            views["qpos"][:, self.q_indices],
            views["qvel"][:, self.v_indices],
        )

    def _resample_command(self, mask, *, reset=False):
        collection = getattr(self, "reference_collection", None)
        level = (
            self.curriculum.terrain_level
            if self.curriculum is not None
            else torch.zeros_like(self.f)
        )
        if collection is not None:
            goal, mode, crossing, hold = collection.commands(self, mask, reset=reset)
            if not reset:
                ids = torch.arange(self.num_envs, device=self._device)
                self.target_id.copy_(
                    torch.where(
                        mask, (self.command_counter + 1) * self.num_envs + ids, self.target_id
                    )
                )
        elif self.mdp.grounding:
            speed_levels = self.curriculum.flat_levels
            goal, mode, crossing, hold = self.sampler.sample(self.command_domain, speed_levels)
        else:
            goal, mode, crossing, hold = self.sampler.sample(self.command_domain, level)
        if (
            collection is None
            and not self.mdp.grounding
            and getattr(self.cfg, "unified_curriculum", False)
            and self.curriculum is not None
        ):
            # Each signed flat skill uses its own command difficulty, including mixtures.
            axes = torch.arange(3, device=goal.device)[None]
            skills = 1 + axes * 2 + (goal < 0).long()
            env_ids = torch.arange(len(goal), device=goal.device)[:, None]
            ceilings = self.curriculum.flat_levels[env_ids, skills]
            ceilings = torch.where(goal.abs() > 0.05, ceilings, 9).amin(-1)
            ceilings = torch.where(
                goal.norm(dim=-1) < 0.05, self.curriculum.flat_levels[:, 0], ceilings
            )
            flat = (self.command_domain == 0) & mask & (self.curriculum.coverage_level < 0)
            if self.curriculum.enabled:
                review = (
                    torch.rand(len(goal), device=goal.device, generator=self.sampler.rng)
                    < self.cfg.curriculum.review_fraction
                )
                lower = (
                    torch.rand(len(goal), device=goal.device, generator=self.sampler.rng)
                    * (ceilings + 1)
                ).long()
                selected_level = torch.where(review, lower, ceilings)
                self.curriculum.terrain_level[flat] = selected_level[flat]
                goal[flat] *= 1 + 0.12 * selected_level[flat, None]
                from unisupermimic.tasks.velocity.go2.command_sampler import command_modes

                mode = command_modes(goal)
        if self.cfg.fixed_command is not None:
            from unisupermimic.tasks.velocity.go2.command_sampler import command_modes

            goal = goal.new_tensor(self.cfg.fixed_command).expand_as(goal)
            mode = command_modes(goal)
            crossing = (self.command_domain != 0) & (mode == 1)
        self.g[:, :3].copy_(torch.where(mask[:, None], goal, self.g[:, :3]))
        if self.cfg.terrain_mode_conditioning:
            # Task manager supplies this label. No terrain sensor, target, level,
            # contact or future information is used to infer the Actor's mode.
            mapping = (
                (0, 1, 2, 2, 3, 3, 3, 3)
                if getattr(self.cfg, "unified_curriculum", False)
                else (0, 1, 2, 2, 3, 3)
            )
            modes = self.command_domain.new_tensor(mapping)[self.command_domain]
            onehot = torch.nn.functional.one_hot(modes, num_classes=4).to(self.g)
            self.g[:, 3:].copy_(torch.where(mask[:, None], onehot, self.g[:, 3:]))
        self.command_mode.copy_(torch.where(mask, mode, self.command_mode))
        self.crossing_episode.copy_(torch.where(mask, crossing, self.crossing_episode))
        self.time_left.copy_(torch.where(mask, hold, self.time_left))
        if self.curriculum is not None:
            self.curriculum.crossing_episode.copy_(self.crossing_episode)

    def reset(self, env_ids=None, *, publish_metrics=True):
        ids = resolve_reset_env_ids(
            env_ids, num_envs=self.num_envs, device=self._device, owner="Go2WVelocity"
        )
        mask = self._reset_mask_buffer.resolve(ids, owner="Go2WVelocity")
        if ids.numel() == 0:
            return {}
        if self.reference_collection is not None and not self.cfg.reference_tracking:
            self.reference_collection.finish_curriculum(self, ids)
        if self.curriculum is not None:
            self._origins[ids] = (
                self.curriculum.reset(ids, self._rng)
                if self.reference_collection is None or self.cfg.reference_tracking
                else self.curriculum.reset(ids, self._rng, track_flat=False)
            )
        root = self.g.new_zeros(self.num_envs, 13)
        root[:, :3] = self._origins
        if self.mdp.terrain is not None:
            root[:, 2] = self.mdp.terrain.ground_height(root[:, :2])
        root[:, 2] += self.cfg.spawn_height
        root[:, 3] = 1.0
        # Full simulator state retains wheel qpos. Only the MDP projection omits it.
        position = torch.cat(
            (self.mdp.default_q.expand(self.num_envs, 12), self.g.new_zeros(self.num_envs, 4)), -1
        )
        velocity = torch.zeros_like(self.a_prev)
        if self.reference_collection is not None:
            self._resample_command(mask, reset=True)
            self.reference_collection.reset_pose(self, ids, root, position, velocity)
        self.robot.write_motion_state_tensor_to_sim(
            root_state=root,
            position=position,
            velocity=velocity,
            reset_mask=mask,
        )
        self.a_prev[ids] = 0
        self.ep_step[ids] = 0
        self.f[ids] = 0
        if self.reference_collection is None:
            self._resample_command(mask)
        if self.cfg.unified_curriculum:
            from .traversal import reset_targets

            reset_targets(self, ids)
        self.command_counter[ids] += 1
        return {}

    def _update_metrics(self):
        pass

    def refresh_reset(self, reset_mask):
        pass

    def post_compute_reset(self):
        pass

    def _update_command(self):
        # Executed, clipped/noisy action, not the ActionManager clean proposal.
        live = ~self._env.reset_buf
        self.a_prev.copy_(torch.where(live[:, None], self._env.velocity_executed_action, 0.0))
        self.ep_step.add_(live.to(self.ep_step.dtype))
        self.f.add_(live.to(self.f.dtype))
        if self.reference_collection is not None:
            self.reference_collection.advance_command(self, live)


def observation(env):
    c = env.command_manager.get_term("velocity")
    return c.mdp.obs(c.state(), c.a_prev, c.xi, c.f)


def reward(env):
    c = env.command_manager.get_term("velocity")
    pre = env.velocity_pre_action
    env.velocity_next_state = tuple(t.detach().clone() for t in c.state())
    if c.curriculum is not None:
        c.curriculum.observe(
            env.velocity_next_state,
            pre["goal"],
            fallen(env),
            0.0,
            **(
                {"traversal": env.velocity_terrain_tags["traversal"]}
                if c.cfg.unified_curriculum
                else {}
            ),
        )
    collection = c.reference_collection
    if collection is not None:
        tags = env.velocity_terrain_tags
        flat = tags["command_domain"] == 0
        collection.record_tracking(pre["goal"][:, :3], env.velocity_next_state, flat)
        tags["actor_skill_success"] = (
            flat
            & (tags["collection_source"] == 0)
            & env.termination_manager.get_term("time_out")
            & ~env.termination_manager.get_term("flat_domain_boundary")
            & ~c.curriculum.episode_fall
            & collection.skill_quality(pre["goal"][:, :3])
        )
    if c.cfg.reference_tracking:
        if collection is None:
            raise RuntimeError("reference_tracking requires a Motion Bank collection")
        from .reference_tracking import tracking_reward

        values = collection.reference_transition(c, pre["ep_step"])
        names = (
            "base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "leg_q", "leg_qd",
            "wheel_qd", "wheel_rate_valid", "contact_mask", "wheel_center_fk",
        )
        reference = {name: values[name] for name in names}
        reference_previous = {name: values[f"previous_{name}"] for name in names}
        reward, terms = tracking_reward(
            pre["state"], env.velocity_next_state, reference_previous, reference,
            c.mdp.reward_cfg.wheel_radius,
        )
        env.reference_tracking_terms = terms
        return reward
    views = env.scene.read_plan.sensor_tensor_views(c.robot, c.tensor_sensor_names)
    torque = torch.cat([views.values[joint + "_torque"] for joint in JOINTS], -1)
    env.velocity_measured_torque = torque.detach().clone()
    grounded = c.mdp.grounding is not None
    normal = None if grounded else c.mdp.terrain_normal(env.velocity_next_state)
    raw = {}
    terms = c.mdp.terms(
        pre["state"],
        env.velocity_next_state,
        pre["goal"],
        env.velocity_executed_action,
        pre["previous_action"],
        measured_torque=None if c.cfg.unified_curriculum else torque,
        command_domain=env.velocity_terrain_tags["command_domain"],
        terrain_normal=normal,
        **(
            {
                "collision": env.velocity_terrain_tags["nonwheel_collision"][:, 0].float(),
                "severe_collision": env.velocity_terrain_tags["nonwheel_collision"][:, 1].float(),
                "reward_diagnostics": raw if getattr(env, "tgi_log", None) is not None else None,
                "measured_success": env.velocity_terrain_tags["traversal_success"],
            }
            if grounded else {}
        ),
        **(
            {
                "traversal": env.velocity_terrain_tags["traversal"],
                "success_peak": env.velocity_terrain_tags["success_peak"],
            }
            if c.cfg.unified_curriculum
            else {}
        ),
    )
    from .diagnostics import record_transition
    from .reward_core import velocity_reward_total

    if grounded:
        from .tgi_logging import record_real
        from .traversal import success_proxy

        c.success_peak.copy_(torch.maximum(c.success_peak, success_proxy(env.velocity_next_state, c.traversal)))
        record_real(env, terms, raw)
    else:
        record_transition(env, terms, env.velocity_next_state, pre["goal"], normal)
    if c.cfg.unified_curriculum and not grounded:
        from .traversal import observe_success

        observe_success(c, env.velocity_next_state)
    return c.mdp.control.dt * velocity_reward_total(terms)


def fallen(env):
    c = env.command_manager.get_term("velocity")
    state = c.state()
    result = c.mdp.hard_termination(state)
    if c.mdp.grounding:
        from .tgi_atlas import flat_atlas_boundary

        # Spatial exits use the timeout carrier, including a jump past the atlas margin.
        result &= ~((c.command_domain == 0) & flat_atlas_boundary(state[0]))
    return result


def traversal_finished(env):
    return env.command_manager.get_term("velocity").success_event


def motion_prior_timeout(env):
    """Allow the longest stair traversals 18 s and retain 10 s for flat/rough."""
    term = env.command_manager.get_term("velocity")
    domain = term.command_domain
    steps = torch.where(domain >= 2, env.max_episode_length, round(10.0 / env.cfg.ctrl_dt))
    expired = env.episode_length_buf >= steps
    collection = term.reference_collection
    if collection is None:
        return expired
    finished = collection.finished(term)
    env.velocity_terrain_tags["reference_finished"] = finished
    return expired | finished


def reference_tracking_timeout(env):
    """End a pure-reference episode at its clip end or flat time limit."""
    term = env.command_manager.get_term("velocity")
    expired = env.episode_length_buf >= env.max_episode_length
    finished = term.reference_collection is not None and term.reference_collection.finished(term)
    if isinstance(finished, bool):
        finished = torch.zeros_like(expired, dtype=torch.bool)
    env.velocity_terrain_tags["reference_finished"] = finished
    return expired | finished


def reference_tracking_traversal_finished(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def tgi_illegal_collision(env):
    return env.velocity_terrain_tags["nonwheel_collision"][:, 1]


def tgi_timeout(env):
    command = env.command_manager.get_term("velocity")
    flat_steps = round(command.cfg.grounding.flat_seconds / env.cfg.ctrl_dt)
    limit = torch.where(command.command_domain == 0, flat_steps, env.max_episode_length)
    return env.episode_length_buf >= limit


def tgi_terrain_boundary(env):
    from .tgi_atlas import terrain_domain_boundary

    command = env.command_manager.get_term("velocity")
    return terrain_domain_boundary(
        command.state()[0], command.command_domain, command._origins[:, :2]
    )
