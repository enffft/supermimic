"""Native MuJoCo playback of the exact model compiled by the public MJLab task."""

import math

import mujoco
import numpy as np
import torch
from evaluate import FLAT_SECONDS, HEIGHTS, TERRAIN_SECONDS, shared_yaw, summarize


class NativeEnvironment:
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def __init__(self, env, bridge, render, shared_flat=False):
        from go2w_supermimic.robot.config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES

        self.env = env
        self.model = env.sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.step_dt = env.step_dt
        self.decimation = env.cfg.decimation
        self.to_env = bridge.to_env
        names = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES
        joint_ids = np.array([self.model.joint(f"robot/{name}").id for name in names])
        self.qpos_ids = self.model.jnt_qposadr[joint_ids]
        self.dof_ids = self.model.jnt_dofadr[joint_ids]
        self.actuators = np.array([np.flatnonzero(self.model.actuator_trnid[:, 0] == i).item()
                                   for i in joint_ids])
        self.base = self.model.body("robot/base_link").id
        root_joint = self.model.body_jntadr[self.base]
        self.root_dof = self.model.jnt_dofadr[root_joint]
        self.root_qpos = self.model.jnt_qposadr[root_joint]
        self.nominal = bridge.robot.data.default_joint_pos[0, bridge.legs].numpy().copy()
        self.shared_flat = shared_flat
        self.wheel_noise_amplitude = 0.
        self.wheel_noise_rng = np.random.default_rng(0)
        scales = env.cfg.actions["joint_pos"].scale
        self.leg_scale = np.tile([scales[f".*_{name}_joint"] for name in ("hip", "thigh", "calf")], 4)
        self.wheel_scale = env.cfg.actions["wheel_vel"].scale
        self.robot_geoms = set(bridge.robot.indexing.geom_ids.tolist())
        self.wheel_geoms = set(bridge.geoms.tolist())
        self.force = np.zeros(6)
        self.fall_cos = math.cos(env.cfg.terminations["fell_over"].params["limit_angle"])
        self.collision_threshold = env.cfg.terminations["illegal_nonwheel_contact"].params["force_threshold"]
        self.renderer = mujoco.Renderer(self.model, height=480, width=640) if render else None

    def reset(self, **kwargs):
        output = self.env.reset(**kwargs)
        self.wheel_noise_rng = np.random.default_rng(kwargs.get("seed", 0))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.env.sim.data.qpos[0].numpy()
        self.data.qvel[:] = self.env.sim.data.qvel[0].numpy()
        mujoco.mj_forward(self.model, self.data)
        self.origin = self.env.scene.env_origins[0].numpy().copy()
        return output

    def close(self):
        if self.renderer:
            self.renderer.close()
        self.env.close()

    def integration(self):
        state = np.empty(mujoco.mj_stateSize(self.model, self.state_spec))
        mujoco.mj_getState(self.model, self.data, state, self.state_spec)
        return state

    def restore(self, state):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_setState(self.model, self.data, state, self.state_spec)
        mujoco.mj_forward(self.model, self.data)

    def contacts(self):
        forces = np.zeros((self.model.nbody, 3))
        wheels = set()
        for i, contact in enumerate(self.data.contact):
            g1, g2 = map(int, contact.geom)
            first, second = g1 in self.robot_geoms, g2 in self.robot_geoms
            if first == second or contact.efc_address < 0:
                continue
            geom = g1 if first else g2
            mujoco.mj_contactForce(self.model, self.data, i, self.force)
            if geom in self.wheel_geoms:
                wheels.add(geom)
            else:
                sign = -1 if first else 1
                forces[self.model.geom_bodyid[geom]] += sign * (contact.frame.reshape(3, 3).T @ self.force[:3])
        return float(np.linalg.norm(forces, axis=1).max()), len(wheels)

    def step(self, action):
        data = self.data
        data.ctrl[self.actuators[:12]] = self.nominal + action[:12] * self.leg_scale
        data.ctrl[self.actuators[12:]] = np.clip(action[12:] * self.wheel_scale, -35., 35.)
        peak = 0.
        wheels = 0
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, data)
            force, wheels = self.contacts()
            peak = max(peak, force)
        mujoco.mj_forward(self.model, data)
        return peak, wheels

    def state(self):
        data = self.data
        rotation = data.xmat[self.base].reshape(3, 3)
        velocity = data.qvel[self.root_dof:self.root_dof + 6]
        body_velocity = rotation.T @ velocity[:3]
        gravity = -rotation[2]
        q = data.qpos[self.qpos_ids]
        qd = data.qvel[self.dof_ids]
        return data.xpos[self.base] - self.origin, gravity, body_velocity, velocity[3:], q, qd

    def actor_frame(self, actor, action, command, measured=None):
        from go2w_supermimic.core.policy import frame

        pos, gravity, linear, angular, q, qd = self.state() if measured is None else measured
        state = torch.tensor(np.r_[pos[2], gravity, linear, angular, q[:12] - self.nominal, qd],
                             dtype=torch.float64)[None]
        if actor.actor_wheel_vel and self.wheel_noise_amplitude:
            state[:, 34:38] += state.new_tensor(self.wheel_noise_rng.uniform(-self.wheel_noise_amplitude, self.wheel_noise_amplitude, 4))
        previous = state.new_tensor(action[self.to_env])[None]
        options = {"actor_wheel_vel": True} if actor.actor_wheel_vel else {}
        return frame(state, previous, state.new_tensor([command]), state.new_zeros(1, 12), **options).float()

    def actor_initial_history(self, actor, command):
        from go2w_supermimic.core.policy import TERMS

        widths = TERMS
        if actor.actor_wheel_vel:
            from go2w_supermimic.core.policy import actor_terms
            widths = tuple(width for _, width in actor_terms(True))
        first = self.actor_frame(actor, np.zeros(16), command)
        return torch.cat([term.repeat(1, actor.history) for term in first.split(widths, dim=1)], dim=1)

    @staticmethod
    def actor_push_history(actor, history, latest):
        from go2w_supermimic.core.policy import push_history

        options = {"actor_wheel_vel": True} if actor.actor_wheel_vel else {}
        return push_history(history, latest, actor.history, **options)

    def native_rollout(self, obs, actor, controls, case, seed, video):
        from go2w_supermimic.core.stair_curriculum import stair_pass

        start = self.data.xpos[self.base] - self.origin
        history = obs["actor"]
        if self.shared_flat and case.terrain == "flat":
            angle = shared_yaw(seed)
            self.data.qpos[self.root_qpos:self.root_qpos + 2] = self.origin[:2]
            self.data.qpos[self.root_qpos + 2] = self.origin[2] + .4
            self.data.qpos[self.root_qpos + 3:self.root_qpos + 7] = (
                math.cos(angle / 2), 0., 0., math.sin(angle / 2),
            )
            self.data.qpos[self.qpos_ids] = np.concatenate((self.nominal, np.zeros(4)))
            self.data.qvel[:] = 0.
            mujoco.mj_forward(self.model, self.data)
            start = self.data.xpos[self.base] - self.origin
            history = self.actor_initial_history(actor, case.commands[0])
        if self.wheel_noise_amplitude and not (self.shared_flat and case.terrain == "flat"):
            from go2w_supermimic.core.policy import actor_terms
            # Keep the initial observed history and perturb the measured wheel block.
            offset = sum(width * actor.history for name, width in actor_terms(True) if name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"))
            perturbation = self.wheel_noise_rng.uniform(-self.wheel_noise_amplitude, self.wheel_noise_amplitude, 4) * .05
            history = history.clone()
            history[:, offset:offset+4*actor.history] += history.new_tensor(perturbation).repeat(actor.history)
        n_steps = round((FLAT_SECONDS if case.terrain == "flat" else TERRAIN_SECONDS) / self.step_dt)
        trace = []
        passed = reaches = leaves = fall = collision = timeout = False
        success_time = None
        with torch.no_grad():
            for i in range(n_steps):
                phase = i * len(case.commands) // n_steps
                next_phase = min((i + 1) * len(case.commands) // n_steps, len(case.commands) - 1)
                command = case.commands[phase]
                next_command = case.commands[next_phase]
                action = actor(history)[0].numpy()
                peak, wheels = self.step(action)
                measured = self.state()
                position, gravity, linear, angular, q, qd = measured
                latest = self.actor_frame(actor, action, next_command, measured)
                history = self.actor_push_history(actor, history, latest)
                velocity = (*linear[:2], angular[2])
                direction = -1. if case.terrain == "slope_down" else 1.
                trace.append({
                    "time_s": (i + 1) * self.step_dt, "phase": phase, "command": command,
                    "velocity": list(velocity), "position": position.tolist(),
                    "distance": direction * float(position[0] - start[0]),
                    "gravity": gravity.tolist(), "quaternion": self.data.xquat[self.base].tolist(),
                    "leg_positions": q[:12].tolist(), "leg_velocities": qd[:12].tolist(),
                    "wheel_velocities": qd[12:].tolist(), "action": action.tolist(),
                    "nonwheel_peak_n": peak,
                })
                landed = wheels >= 2
                x, y, z = position
                if case.terrain in ("up", "down") and landed:
                    passed |= bool(stair_pass(history.new_tensor([position.tolist()]),
                                              history.new_tensor([gravity.tolist()]),
                                              case.level, torch.tensor([case.terrain == "up"]))[0])
                elif case.terrain == "platform" and landed:
                    h = HEIGHTS[case.level]
                    reaches |= 1.35 < x < 1.85 and h + .20 < z < h + .55
                    leaves |= reaches and 2.28 < x < 3.05 and .20 < z < .52
                    passed |= leaves
                elif case.terrain == "slope_down" and landed:
                    passed |= x < .9 and z < .60
                elif case.terrain in ("rubble", "slope") and landed:
                    passed |= x > 5.4 and abs(y) < 2.5
                fall = -gravity[2] < self.fall_cos
                collision = peak > self.collision_threshold
                timeout = max(abs(x), abs(y)) > 6.5
                if passed:
                    success_time = trace[-1]["time_s"]
                if video and i % 2 == 0:
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = self.data.xpos[self.base]
                    camera.azimuth, camera.elevation, camera.distance = 125., -20., 2.3
                    self.renderer.update_scene(self.data, camera=camera)
                    video.add_image(self.renderer.render())
                if fall or collision or timeout or passed:
                    break
        metrics = summarize(case, seed, self.step_dt, trace, n_steps, passed, reaches, leaves,
                            bool(fall), bool(collision), bool(timeout), success_time)
        return metrics, trace
