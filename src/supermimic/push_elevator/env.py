"""CPU Go2 Loco-Mani environment and RSL-RL vector interface."""

from __future__ import annotations

from enum import IntEnum

import mujoco as mj
import numpy as np
import torch
from rsl_rl.env import VecEnv
from scipy.spatial.transform import Rotation
from tensordict import TensorDict

from supermimic.tasks.action_contract import clamp_executed_action, position_setpoint
from supermimic.tasks.velocity_reward import (
    VelocityRewardCfg,
    VelocityRobotParams,
    velocity_reward_terms,
)

from .configuration_bank import scene_for, scenes_match
from .kinematics import LegIK
from .observations import GoalMemory, task_observation
from .physics import ButtonEvents, attitude_error
from .rewards import gait_reward_terms, manipulation_terms
from .scene import GROUND, LEGS, SPEC, WALL, Scene


class TaskMode(IntEnum):
    LOCOMOTION = 0
    MANIPULATION = 1


def foot_velocity(scene):
    jac = np.empty((3, scene.model.nv))
    velocity = np.empty((4, 3))
    for i, geom in enumerate(scene.foot):
        mj.mj_jac(
            scene.model,
            scene.data,
            jac,
            None,
            scene.data.geom_xpos[geom],
            scene.model.geom_bodyid[geom],
        )
        velocity[i] = jac @ scene.data.qvel
    return velocity


class LocoManiEnv:
    def __init__(self, config, source, bank=None, *, seed=0):
        self.config, self.source, self.bank = config, source, bank
        self.cfg = config["training"]
        self.random = np.random.default_rng(seed)
        self.goal_memory = GoalMemory()
        self.loco_scene = Scene(config, source, locomotion=True)
        self.scene = self.loco_scene
        self.default = np.asarray(SPEC.default_joint_pos)
        self.action_scale = torch.tensor(SPEC.action_scales)
        center = self.loco_scene.limit.mean(axis=1, keepdims=True)
        self.loco_joint_limits = center + 0.9 * (self.loco_scene.limit - center)
        self.history = np.zeros((self.cfg["history"], SPEC.obs_dim), dtype=np.float32)
        self.failed_tasks = {}
        self.velocity_params = VelocityRobotParams(
            torch.tensor(SPEC.default_joint_pos),
            torch.tensor(self.loco_joint_limits, dtype=torch.float32),
            self.action_scale,
            torch.tensor(SPEC.kp),
            torch.tensor(SPEC.kd),
            torch.tensor(SPEC.effort_limits),
            self.cfg["control_dt"],
            VelocityRewardCfg(**self.cfg["locomotion_reward"]),
        )
        self.manipulation_scenes = {}
        # Cache instances for this environment, so repeated resets avoid MJCF compilation.
        self.reset()

    def _standing(self, distance, lateral=0.0, yaw=0.0):
        scene = self.scene
        orientation = Rotation.from_euler("z", yaw, degrees=True)
        position = np.array([-distance, lateral, 0.33])
        scene.set_state(np.r_[position, orientation.as_quat(scalar_first=True), self.default])
        feet = scene.data.geom_xpos[scene.foot].copy()
        feet[:, 2] = scene.radius
        qpos, mask = LegIK(scene).qpos(position, orientation, feet)
        if not mask.all():
            raise RuntimeError("Nominal Go2 stance is outside the loaded joint limits")
        return qpos

    def _resample_velocity(self):
        bounds = np.asarray(self.cfg["velocity_command"])
        self.command = self.random.uniform(bounds[:, 0], bounds[:, 1])

    def reset(
        self,
        mode=TaskMode.LOCOMOTION,
        *,
        key=None,
        reset_type="standing",
        distance=None,
        yaw=None,
        velocity_command=None,
        scene_overrides=None,
        trigger_goal=True,
    ):
        mode = TaskMode(mode)
        if mode == TaskMode.MANIPULATION:
            if key is None or self.bank is None:
                raise ValueError("Manipulation reset needs an exact configuration bank key")
            goal = self.bank.query(key)
            if goal is None:
                self.failed_tasks[key] = self.failed_tasks.get(key, 0) + 1
                raise ValueError(f"No valid support configuration for {key}")
            active_params = {**self.config["scene"], **(scene_overrides or {})}
            expected = {
                **self.bank.scene_settings,
                "slope": key.slope,
                "button_surface_distance": key.distance,
                "button_lateral": key.lateral,
            }
            active_params.update(
                slope=key.slope, button_surface_distance=key.distance, button_lateral=key.lateral
            )
            if not scenes_match(active_params, expected):
                self.failed_tasks[key] = self.failed_tasks.get(key, 0) + 1
                raise ValueError("Randomized contact geometry needs a matching offline bank entry")
            reset_types = "brace_reset_types" if goal.brace_only else "manipulation_reset_types"
            if reset_type not in self.cfg[reset_types]:
                raise ValueError(f"Unknown manipulation reset {reset_type}")
            if key not in self.manipulation_scenes:
                self.manipulation_scenes[key] = scene_for(
                    self.config, self.source, key, overrides=scene_overrides
                )
            self.scene = self.manipulation_scenes[key]
            self.goal, self.leg = goal, LEGS.index(key.leg)
            self.command = np.zeros(3)
        else:
            if reset_type != "standing":
                raise ValueError("Locomotion uses standing reset")
            self.scene, self.goal, self.leg = self.loco_scene, None, 0
            self._resample_velocity()
            if velocity_command is not None:
                self.command = np.asarray(velocity_command, dtype=float)
                if self.command.shape != (3,) or not np.isfinite(self.command).all():
                    raise ValueError("Velocity command is exactly three finite values")
        self.fixed_velocity = velocity_command is not None
        self.mode = mode
        self.reset_goal_memory()
        self.completed, self.elapsed_steps = False, 0
        self.brace_hold_seconds = 0.0
        self.previous_action = np.zeros(12)
        self.previous_normal_force = np.zeros(4)
        scene = self.scene
        self.events = ButtonEvents(len(scene.button))
        mj.mj_resetData(scene.model, scene.data)
        pose_indices = {"brace": 0, "single": 1, "prepress": 1}
        if reset_type in pose_indices:
            qpos = self.goal.qpos[pose_indices[reset_type]].copy()
        else:
            distance = (
                (
                    0.0
                    if mode == TaskMode.LOCOMOTION
                    else 0.55
                    if reset_type == "wall_front"
                    else 0.90
                )
                if distance is None
                else distance
            )
            yaw = 0.0 if yaw is None else yaw
            lateral = key.lateral if key else 0.0
            qpos = self._standing(distance, lateral, yaw)
        scene.set_state(qpos)
        scene.colors(self.events.triggered)
        self.contact = scene.sample_contacts()
        self._update_history(reset=True)
        if mode == TaskMode.MANIPULATION and trigger_goal:
            self.on_task_trigger()
        return self.get_teacher_observation()

    def _update_history(self, reset=False):
        d = self.scene.data
        root_rot = d.xmat[self.scene.root].reshape(3, 3)
        current = np.r_[
            d.qpos[7:19] - self.default,
            d.qvel[6:18],
            d.qvel[3:6],
            -root_rot[2],
            self.previous_action,
        ]
        if reset:
            self.history[:] = current
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = current

    def _proprio(self):
        terms = np.split(self.history, (12, 24, 27, 30), axis=1)
        return np.concatenate([term.ravel() for term in terms])

    def _current_geometry(self):
        if self.mode == TaskMode.LOCOMOTION:
            return np.zeros(7, dtype=np.float32)
        scene = self.scene
        base = scene.data.qpos[:3]
        rotation = scene.data.xmat[scene.root].reshape(3, 3)
        return np.r_[
            (scene.button_center[0] - base) @ rotation,
            scene.surface.normal_world @ rotation,
            scene.surface.signed_distance(base),
        ]

    def on_task_trigger(self, observed_goal=None):
        if self.mode != TaskMode.MANIPULATION:
            raise ValueError("Goal memory can only be triggered in manipulation mode")
        self.goal_memory.on_task_trigger(
            self._current_geometry() if observed_goal is None else observed_goal
        )
        self.completed = False
        self.brace_hold_seconds = 0.0
        self.events.reset()
        self.scene.colors(self.events.triggered)

    def reset_goal_memory(self):
        self.goal_memory.reset_goal_memory()

    def get_teacher_observation(self):
        scene = self.scene
        rotation = scene.data.xmat[scene.root].reshape(3, 3)
        forces = self.contact.forces[:, GROUND] + self.contact.forces[:, WALL]
        active = self.contact.active[:, GROUND] | self.contact.active[:, WALL]
        privileged = np.r_[scene.data.qvel[:3] @ rotation, (forces @ rotation).ravel(), active]
        task = task_observation(self.mode, self.command, self._current_geometry(), self.leg)
        return {
            "proprio": self._proprio(),
            "task": task,
            "privileged": privileged.astype(np.float32),
        }

    def get_student_observation(self):
        task = task_observation(self.mode, self.command, self.goal_memory.initial_goal, self.leg)
        return {"proprio": self._proprio(), "task": task}

    def action_targets(self, action):
        executed = clamp_executed_action(torch.as_tensor(action, dtype=torch.float32))
        if self.mode == TaskMode.LOCOMOTION:
            target = position_setpoint(
                executed, self.velocity_params.default_joint_pos, self.action_scale
            ).numpy()
        else:
            fraction = self.cfg["manipulation_joint_range_fraction"]
            limits = self.scene.limit
            a = executed.numpy()
            span = np.where(a >= 0, limits[:, 1] - self.default, self.default - limits[:, 0])
            target = self.default + fraction * a * span
        limits = self.loco_joint_limits if self.mode == TaskMode.LOCOMOTION else self.scene.limit
        return np.clip(target, limits[:, 0], limits[:, 1]), executed.numpy()

    def _state(self):
        return torch.tensor(
            np.r_[self.scene.data.qpos[:19], self.scene.data.qvel[:18]], dtype=torch.float32
        )

    def step(self, action):
        scene = self.scene
        m, d = scene.model, scene.data
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("Go2 requires 12 finite actions")
        target, executed = self.action_targets(action)
        rate = self.cfg["control_dt"]
        substeps = round(rate / m.opt.timestep)
        if substeps < 1 or not np.isclose(substeps * m.opt.timestep, rate):
            raise ValueError("Control period must be an integer multiple of the physics step")
        previous = self._state()
        event = np.zeros(len(scene.button), dtype=bool)
        for _ in range(substeps):
            scene.apply_torque(
                np.asarray(SPEC.kp) * (target - d.qpos[7:19]) - np.asarray(SPEC.kd) * d.qvel[6:18]
            )
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            self.contact = scene.sample_contacts()
            if self.mode == TaskMode.MANIPULATION:
                event |= self.events.update(
                    d.qpos[scene.button_qadr], self.contact, scene.button_geometry.trigger, self.leg
                )
        current = self._state()
        displacement = d.qpos[scene.button_qadr].copy()
        if self.mode == TaskMode.LOCOMOTION:
            terms = velocity_reward_terms(
                previous,
                current,
                torch.tensor(self.command, dtype=torch.float32),
                torch.from_numpy(action),
                torch.tensor(self.previous_action, dtype=torch.float32),
                self.velocity_params,
                executed_action=torch.from_numpy(executed),
                measured_torque=torch.tensor(d.qfrc_actuator[6:18], dtype=torch.float32),
                measured_joint_acceleration=torch.tensor(d.qacc[6:18], dtype=torch.float32),
            )
            terms.update(
                gait_reward_terms(
                    torch.tensor(d.geom_xpos[scene.foot]),
                    torch.tensor(foot_velocity(scene)),
                    torch.tensor(scene.radius),
                    torch.tensor(self.command),
                    self.cfg["gait_reward"],
                )
            )
            terms = {f"loco/{k}": float(v) * rate for k, v in terms.items()}
            terminated = d.qpos[2] < 0.17 or attitude_error(
                d.qpos[3:7], np.array([1.0, 0.0, 0.0, 0.0])
            ) > np.deg2rad(70.0)
        else:
            velocity = foot_velocity(scene)
            if self.goal.brace_only:
                wall_normals = self.contact.forces[:2, WALL] @ scene.surface.normal_world
                braced = (
                    min(wall_normals) >= 0.5 * self.goal.support_normal_threshold
                    and self.contact.active[2:, GROUND].all()
                    and np.linalg.norm(velocity, axis=1).max() < 0.08
                    and not self.contact.unexpected_count
                    and not self.contact.button_forces.any()
                )
                self.brace_hold_seconds = self.brace_hold_seconds + rate if braced else 0.0
                condition = (
                    self.completed
                    or self.brace_hold_seconds >= self.cfg["brace_success_hold_seconds"]
                )
            else:
                condition = self.completed or bool(event[0])
            terms, self.previous_normal_force = manipulation_terms(
                scene,
                self.goal,
                self.leg,
                velocity,
                self.contact,
                displacement,
                event,
                condition,
                action,
                self.previous_action,
                self.cfg["manipulation_reward"],
                self.previous_normal_force,
            )
            terms = {
                f"mani/{k}": v if k in ("mani_button_success", "wrong_button") else v * rate
                for k, v in terms.items()
            }
            self.completed = condition
            terminated = d.qpos[2] < 0.17 or self.contact.nonfoot_terrain_contact
            scene.colors(self.events.triggered)

        for name in ("action_rate", "joint_torque"):
            active_task = "loco" if self.mode == TaskMode.LOCOMOTION else "mani"
            terms[f"common/{name}"] = terms.pop(f"{active_task}/{name}")
        self.elapsed_steps += 1
        if (
            self.mode == TaskMode.LOCOMOTION
            and not self.fixed_velocity
            and (self.elapsed_steps % round(self.cfg["velocity_resample_seconds"] / rate) == 0)
        ):
            self._resample_velocity()
        self.previous_action = executed
        self._update_history()
        info = {
            "reward_terms": terms,
            "task_mode": int(self.mode),
            "joint_target": target,
            "button_displacement": displacement,
            "button_velocity": d.qvel[scene.button_vadr].copy(),
            "button_force": self.contact.button_forces.copy(),
            "button_event": event,
            "task_completed": self.completed,
            "brace_hold_seconds": self.brace_hold_seconds,
        }
        cutoff = self.elapsed_steps * rate >= self.cfg["episode_seconds"]
        return (
            self.get_teacher_observation(),
            sum(terms.values()),
            bool(terminated),
            bool(cutoff),
            info,
        )


class LocoManiVecEnv(VecEnv):
    """Batched CPU MuJoCo instances using the upstream RSL-RL VecEnv contract."""

    device = "cpu"
    num_actions = 12

    def __init__(self, config, source, bank, keys, num_envs, seed=2026):
        self.cfg = config["training"]
        self.random = np.random.default_rng(seed)
        self.num_envs = num_envs
        self.max_episode_length = round(self.cfg["episode_seconds"] / self.cfg["control_dt"])
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.rejected_tasks = []
        self.environments = [
            LocoManiEnv(config, source, bank, seed=seed + i) for i in range(num_envs)
        ]
        self.keys = []
        for key in keys:
            if bank.query(key) is None:
                self.rejected_tasks.append(key)
            else:
                self.keys.append(key)
        if self.cfg["locomotion_fraction"] < 1.0 and not self.keys:
            raise ValueError("No valid, exact manipulation goals in the requested curriculum stage")
        for i in range(num_envs):
            self._reset(i)

    def _reset(self, i):
        env = self.environments[i]
        self.episode_length_buf[i] = 0
        if self.random.random() < self.cfg["locomotion_fraction"]:
            env.reset()
        else:
            key = self.keys[self.random.integers(len(self.keys))]
            reset_types = "brace_reset_types" if env.bank.brace_only else "manipulation_reset_types"
            typ = self.random.choice(self.cfg[reset_types])
            curriculum = env.config["curriculum"]
            distance = (
                self.random.uniform(*curriculum["start_distance"]) if typ == "standing" else None
            )
            yaw = (
                self.random.uniform(*curriculum["start_yaw_degrees"]) if typ == "standing" else None
            )
            env.reset(TaskMode.MANIPULATION, key=key, reset_type=typ, distance=distance, yaw=yaw)

    def get_observations(self):
        observations = [env.get_teacher_observation() for env in self.environments]
        return TensorDict(
            {
                key: torch.from_numpy(np.stack([o[key] for o in observations]))
                for key in observations[0]
            },
            batch_size=[self.num_envs],
        )

    def step(self, actions):
        rewards = torch.empty(self.num_envs)
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        timeouts = torch.zeros_like(dones)
        metrics = {}
        for i, (env, action) in enumerate(
            zip(self.environments, actions.detach().cpu().numpy(), strict=True)
        ):
            _, reward, done, cutoff, info = env.step(action)
            rewards[i], dones[i], timeouts[i] = reward, done or cutoff, cutoff and not done
            self.episode_length_buf[i] += 1
            for key, value in info["reward_terms"].items():
                metrics[key] = metrics.get(key, 0.0) + value
            if dones[i]:
                self._reset(i)
        return (
            self.get_observations(),
            rewards,
            dones,
            {
                "time_outs": timeouts,
                "log": {key: value / self.num_envs for key, value in metrics.items()},
            },
        )
