"""Flat Go2W model and persistent, batched physical SHAC episodes."""

from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import torch
from go2w_supermimic.core.bridge import Go2WBridge
from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.spec_config import CollisionCfg
from mujoco import mjtGeom

from .physics import PhysicsState, RolloutPhysics, stock_collision
from .policy import HISTORY, actor_frame, append
from .reference_tracking import ReferenceTracking, motion_features


@dataclass(kw_only=True)
class FixedCommand:
    value: torch.Tensor

    def config(self):
        from mjlab.tasks.velocity.mdp.velocity_command import (
            UniformVelocityCommand,
            UniformVelocityCommandCfg,
        )

        control = self

        class Command(UniformVelocityCommand):
            def _resample_command(self, env_ids):
                self.vel_command_b[env_ids] = control.value[env_ids]

            def _update_command(self, env_ids=None):
                if env_ids is None:
                    self.vel_command_b.copy_(control.value)
                else:
                    self.vel_command_b[env_ids] = control.value[env_ids]

        class CommandCfg(UniformVelocityCommandCfg):
            def build(self, env):
                return Command(self, env)

        return CommandCfg(
            entity_name="robot",
            resampling_time_range=(1.0e9, 1.0e9),
            heading_command=False,
            debug_vis=False,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0), lin_vel_y=(-0.4, 0.4), ang_vel_z=(0.0, 0.0)
            ),
        )


def make_mjlab(num_envs, seed, device, seconds):
    # Revision 7 already has the verified wheel/leg actions and contact sensors.
    # The later precision task disabled the following two front covers.
    cfg = go2w_velocity_terrain_env_cfg(
        play=True, history=HISTORY, seed=seed, revision=7, actor_wheel_vel=True
    )
    robot = cfg.scene.entities["robot"]
    original_spec = robot.spec_fn

    def spec():
        model = original_spec()
        for geom in model.geoms:
            pos = tuple(round(float(x), 3) for x in geom.pos)
            if pos == (0.285, 0.0, 0.01) and geom.type == mjtGeom.mjGEOM_CYLINDER:
                geom.name = "front_sensor_cylinder_collision"
            elif pos == (0.293, 0.0, -0.06) and geom.type == mjtGeom.mjGEOM_SPHERE:
                geom.name = "front_sensor_sphere_collision"
        return model

    robot.spec_fn = spec
    robot.collisions = (
        CollisionCfg(
            geom_names_expr=(".*_collision",),
            contype={"front_sensor_.*_collision": 0, ".*": 1},
            conaffinity={"front_sensor_.*_collision": 0, ".*": 1},
            condim={
                ".*_wheel_collision": 3,
                "body_.*_collision": 1,
                "front_sensor_.*_collision": 1,
            },
            priority={
                ".*_wheel_collision": 1,
                "body_.*_collision": 0,
                "front_sensor_.*_collision": 0,
            },
        ),
    )
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = seconds
    cfg.rewards = {}
    cfg.curriculum = {}
    cfg.auto_reset = False
    cfg.observations = {}
    cfg.terminations.pop("course_exit")
    cfg.terminations["illegal_nonwheel_contact"].func = stock_collision
    cfg.terminations["illegal_nonwheel_contact"].params = {}
    control = FixedCommand(value=torch.zeros(num_envs, 3, device=device))
    cfg.commands["twist"] = control.config()
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    if env.cfg.decimation != 4 or abs(env.sim.mj_model.opt.timestep - 0.005) > 1e-8:
        raise ValueError("Expected four 5 ms Go2W substeps per action")
    return env, Go2WBridge(env), control


class Episode(NamedTuple):
    physics: PhysicsState
    actor_history: torch.Tensor
    motion_history: torch.Tensor
    motion_count: torch.Tensor
    previous_action: torch.Tensor
    reference_id: torch.Tensor
    age: torch.Tensor
    rsi: torch.Tensor


class Transition(NamedTuple):
    reward: torch.Tensor
    cost: torch.Tensor
    next_value_input: torch.Tensor
    failed: torch.Tensor
    truncated: torch.Tensor
    fall: torch.Tensor
    collision: torch.Tensor
    overflow: torch.Tensor


def lanes(mask, fresh, old):
    return torch.where(mask.reshape((-1,) + (1,) * (old.ndim - 1)), fresh, old)


class Environment:
    def __init__(self, settings, motion_bank, device, compile_search=True):
        self.device = device
        self.settings = settings
        self.num_envs = settings["num_envs"]
        self.rng = torch.Generator(device=device).manual_seed(settings["seed"] + 1)
        self.env, self.bridge, _ = make_mjlab(
            self.num_envs, settings["seed"], device, settings["episode_steps"] * 0.02
        )
        self.env.reset(seed=settings["seed"])
        robot = self.bridge.robot.data
        self.bias = robot.encoder_bias[:, self.bridge.legs]
        self.default_q = robot.default_joint_pos[0, self.bridge.legs]
        self.limits = robot.soft_joint_pos_limits[0, self.bridge.legs]
        self.physics = RolloutPhysics(self.env, self.bridge)
        self.reference = ReferenceTracking(
            motion_bank, self.default_q, self.env.step_dt, device, compile_search=compile_search
        )
        self.stand = PhysicsState.capture(self.env.sim.data)
        self.stand.qpos[:, :2] = self.env.scene.env_origins[:, :2]
        self.stand.qpos[:, 3:7] = self.stand.qpos.new_tensor((1.0, 0.0, 0.0, 0.0))
        self.stand.qvel.zero_()
        self.stand.warmstart.zero_()
        self.stand.time.zero_()
        self.stand.qfrc_applied.zero_()
        self.stand.xfrc_applied.zero_()
        self.stand.qpos[:, self.physics.decode.leg_q] = self.default_q
        self.stand.qpos[:, self.bridge.robot.indexing.joint_q_adr[self.bridge.wheels]] = 0.0
        self.stop_at = settings["episode_steps"] - settings["stop_steps"]
        if not settings["stop_steps"]:
            self.stop_at += 1
        self.current = self.reset(self.num_envs)

    @torch.no_grad()
    def reset(self, count, env_ids=None):
        ids = self.reference.sample(count, self.rng)
        use_rsi = (
            torch.rand(count, device=self.device, generator=self.rng)
            < self.settings["rsi_fraction"]
        )
        sample = self.reference.reset_sample(ids, self.rng)
        z, quat, leg, wheel, lin_w, ang_w, leg_v, wheel_v = sample.split(
            (1, 4, 12, 4, 3, 3, 12, 4), -1
        )
        stand = (
            self.stand
            if env_ids is None
            else PhysicsState(*(x[env_ids] for x in vars(self.stand).values()))
        )
        qpos, qvel = stand.qpos.clone(), stand.qvel.clone()
        decode = self.physics.decode
        base_q = decode.base_q
        qpos[:, base_q[2:]] = lanes(use_rsi, torch.cat((z, quat), -1), qpos[:, base_q[2:]])
        qpos[:, decode.leg_q] = lanes(use_rsi, leg, qpos[:, decode.leg_q])
        wheel_q = self.bridge.robot.indexing.joint_q_adr[self.bridge.wheels]
        qpos[:, wheel_q] = lanes(use_rsi, wheel, qpos[:, wheel_q])
        qvel[:, decode.base_v] = lanes(
            use_rsi, torch.cat((lin_w, quat_apply_inverse(quat, ang_w)), -1), qvel[:, decode.base_v]
        )
        qvel[:, decode.leg_v] = lanes(use_rsi, leg_v, qvel[:, decode.leg_v])
        qvel[:, decode.wheel_v] = lanes(use_rsi, wheel_v, qvel[:, decode.wheel_v])
        state = replace(stand, qpos=qpos, qvel=qvel)
        proprio = decode(qpos, qvel)[0]
        previous = torch.zeros(count, 16, device=self.device)
        bias = self.bias if env_ids is None else self.bias[env_ids]
        actor = actor_frame(proprio, previous, self.reference.commands[ids], bias)
        motion = motion_features(proprio)
        age = torch.zeros_like(ids)
        return Episode(
            state,
            actor[:, None].expand(-1, HISTORY, -1),
            motion[:, None].expand(-1, self.reference.history, -1),
            torch.ones_like(age),
            previous,
            ids,
            age,
            use_rsi,
        )

    def active_reference(self, episode):
        return torch.where(
            episode.age >= self.stop_at, self.reference.stand_id, episode.reference_id
        )

    def critic_input(self, episode, state=None):
        if state is None:
            state = self.physics.decode(episode.physics.qpos, episode.physics.qvel)[0]
        scale = state.new_tensor([1.0] * 22 + [0.05] * 16)
        reference = self.active_reference(episode)
        count = torch.minimum(episode.motion_count, self.reference.lengths[reference])
        valid = self.reference.lag < count[:, None]
        scale_motion = state.new_tensor([1.0] * 12 + [0.05] * 4)
        motion = episode.motion_history * scale_motion * valid[..., None]
        remaining = (self.stop_at - episode.age).clamp_min(0) / self.stop_at
        return torch.cat(
            (
                episode.actor_history.flatten(1),
                state * scale,
                motion.flatten(1),
                (count / self.reference.history)[:, None],
                remaining[:, None],
            ),
            -1,
        )

    def transition(self, action, reset=True):
        current = self.current
        physics, fall, collision, overflow = self.physics.step(current.physics, action)
        state = self.physics.decode(physics.qpos, physics.qvel)[0]
        failed = fall | collision
        age = current.age + 1
        truncated = (age >= self.settings["episode_steps"]) & ~failed
        current_id = self.active_reference(current)
        motion = append(current.motion_history, motion_features(state))
        count = (current.motion_count + 1).clamp_max(self.reference.history)
        reward, costs = self.reference.reward(
            state,
            motion,
            current_id,
            count,
            action,
            current.previous_action,
            self.default_q,
            self.limits,
            failed,
        )
        next_id = torch.where(age >= self.stop_at, self.reference.stand_id, current.reference_id)
        actor = append(
            current.actor_history,
            actor_frame(state, action, self.reference.commands[next_id], self.bias),
        )
        next_episode = Episode(
            physics,
            actor,
            motion,
            torch.where(current_id == next_id, count, 1),
            action,
            current.reference_id,
            age,
            current.rsi,
        )
        next_value_input = self.critic_input(next_episode, state)
        self.current = next_episode
        if reset:
            self.reset_done(failed | truncated)
        return Transition(
            reward, costs, next_value_input, failed, truncated, fall, collision, overflow
        )

    def reset_done(self, done):
        ids = done.nonzero().flatten()
        if len(ids):
            current = self.current
            fresh = self.reset(len(ids), ids)
            state = PhysicsState(
                *(
                    getattr(current.physics, f.name).index_copy(
                        0, ids, getattr(fresh.physics, f.name)
                    )
                    for f in fields(PhysicsState)
                )
            )
            self.current = Episode(
                state,
                *(
                    old.index_copy(0, ids, new)
                    for old, new in zip(current[1:], fresh[1:], strict=True)
                ),
            )

    def detach(self):
        self.current = Episode(
            PhysicsState(*(x.detach() for x in vars(self.current.physics).values())),
            *(x.detach() for x in self.current[1:]),
        )

    def close(self):
        self.env.close()
