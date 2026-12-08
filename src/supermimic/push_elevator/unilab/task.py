"""Batched Go2 task state, event gates and reward rates."""

from __future__ import annotations

import math

import torch
from unilab.utils.math import quat_apply_inverse

from supermimic.tasks.velocity_reward import (
    VelocityRewardCfg,
    VelocityRobotParams,
    velocity_reward_terms,
)

from ..rewards import gait_reward_terms
from ..scene import SPEC
from .curriculum import COMMAND_TYPES, STANDING, advance_terrain
from .feet import GO2_FOOT_RADIUS, go2_feet_world
from .model import FREE_FLOOR_X


def rotate_inverse(quat, vectors):
    return quat_apply_inverse(quat[..., None, :].expand(*vectors.shape[:-1], 4), vectors)


class TaskState:
    def __init__(
        self,
        env,
        model,
        terrains,
        settings,
        config,
        velocity,
        slopes,
        slope_level,
        bank,
        fixture_rows,
        fixed_command,
        reset_kind,
        full_start,
        force_mani,
    ):
        self.env = env
        self.cfg, self.config = settings, config
        self.velocity, self.bank, self.fixture_rows = velocity, bank, fixture_rows
        self.slopes = tuple(slopes)
        self.fixed_command = fixed_command
        self.fixed_reset = reset_kind
        self.full_start = full_start
        self.phase = env.phase
        self.device = env.device
        self.n = env.num_envs
        self.dt = env.step_dt
        self.generator = torch.Generator(device=self.device).manual_seed(env.cfg.seed)
        self.rows = torch.arange(self.n, device=self.device)

        def zeros(*dims, dtype=torch.float32):
            return torch.zeros((self.n, *dims), dtype=dtype, device=self.device)

        self.mode = zeros(dtype=torch.bool)
        if bank is not None:
            mani_cfg = settings["mani"]
            if not (
                0 <= mani_cfg["locomotion_fraction"] <= 1
                and math.isclose(
                    mani_cfg["locomotion_fraction"] + mani_cfg["manipulation_fraction"], 1
                )
                and mani_cfg["successes_per_level"] > 0
            ):
                raise ValueError("Invalid Loco/Mani split or terrain success threshold")
            n_loco = 0 if force_mani else round(self.n * mani_cfg["locomotion_fraction"])
            self.mode.fill_(True)
            self.mode[
                torch.randperm(self.n, generator=self.generator, device=self.device)[:n_loco]
            ] = False
        self.terrain_level = zeros(dtype=torch.long).masked_fill_(self.mode, slope_level)
        self.success_count = zeros(dtype=torch.long)
        self.promotion_count = self.terrain_level.new_zeros(())
        self.episode_settled = zeros(dtype=torch.bool)
        self.key_index = zeros(dtype=torch.long)
        self.reset_kind = zeros(dtype=torch.long)
        self.command_type = zeros(dtype=torch.long).fill_(STANDING)
        self.command = zeros(3)
        self.timer = zeros(dtype=torch.long)
        self.history = zeros(5, 42)
        self.initial_goal = zeros(7)
        self.previous_action = zeros(12)
        self.action = zeros(12)
        self.executed_action = zeros(12)
        self.previous_target = zeros(12)
        self.prev_state = zeros(37)
        self.current_state = zeros(37)
        self.default = torch.tensor(SPEC.default_joint_pos, device=self.device)
        self.limits = torch.as_tensor(
            model.jnt_range[1:13].copy(), dtype=torch.float32, device=self.device
        )
        center = self.limits.mean(dim=-1, keepdim=True)
        self.soft = center + 0.9 * (self.limits - center)
        self.velocity_params = VelocityRobotParams(
            self.default,
            self.soft,
            self.default.new_tensor(SPEC.action_scales),
            self.default.new_tensor(SPEC.kp),
            self.default.new_tensor(SPEC.kd),
            self.default.new_tensor(SPEC.effort_limits),
            self.dt,
            VelocityRewardCfg(**config["training"]["locomotion_reward"]),
        )
        standing = zeros(37)[:1]
        standing[:, 3] = 1
        standing[:, 7:19] = self.default
        pos, _ = go2_feet_world(standing)
        self.standing_z = float(GO2_FOOT_RADIUS - pos[..., 2].min())
        self.up = self.default.new_tensor((0.0, 0.0, 1.0))
        self.torque = zeros(12)
        self.slip = zeros()
        self.contact_force = zeros(len(terrains), 4, 3)
        self.contact_count = zeros(len(terrains), 4)
        self.terrain_contact_count = zeros(len(terrains))
        self.prev_load = zeros(4)
        self.preferred_support_force = zeros(2)
        self.collision = zeros(dtype=torch.bool)
        self.collision_latched = zeros(dtype=torch.bool)
        self.hold = zeros(dtype=torch.long)
        self.braced = zeros(dtype=torch.bool)
        self.time_to_brace = zeros()
        self.braced_age = zeros()
        self.displacement = zeros(max(0, len(terrains) - 2))
        self.button_force = torch.zeros_like(self.displacement)
        self.pressed = zeros(dtype=torch.bool)
        self.target_triggered = zeros(dtype=torch.bool)
        self.wrong = zeros(dtype=torch.bool)
        self.press_candidate = zeros(dtype=torch.bool)
        self.bad_press_candidate = zeros(dtype=torch.bool)
        self.supported_press = zeros(dtype=torch.bool)
        self.threshold_observed = zeros(dtype=torch.bool)
        self.substep_collision = zeros(dtype=torch.bool)
        self.recover_hold = zeros(dtype=torch.long)
        self.recovered = zeros(dtype=torch.bool)
        self.episode_fall = zeros(dtype=torch.bool)
        self.loco_totals = torch.zeros(len(COMMAND_TYPES), 4, device=self.device)
        self.mani_totals = torch.zeros(len(self.slopes), 5, device=self.device)
        self.mani_metrics = zeros(2)
        self.metrics = {}
        self.last_terms = {}
        self.last_stats = {}
        self.fall = zeros(dtype=torch.bool)
        self.window_steps = round(settings["loco"]["resample_seconds"] / self.dt)
        self.hold_steps = round(settings["mani"]["hold_seconds"] / self.dt)
        self.recover_steps = round(settings["mani"]["recovery_seconds"] / self.dt)

        def sensor_offset(name):
            return int(model.sensor(name).adr[0])

        self.torque_columns = self._index(
            [sensor_offset("robot/" + joint + "_torque") for joint in SPEC.joint_names]
        )
        self.contact_columns = self._index(
            [
                sensor_offset(f"pair_{i}_{leg}") + k
                for i in range(len(terrains))
                for leg in range(4)
                for k in range(4)
            ]
        )
        self.total_columns = (
            self._index([sensor_offset(f"all_{i}") for i in range(len(terrains))]) if bank else None
        )
        self.self_contact = sensor_offset("self_contact") if bank else None
        self.actuator_order = self._index(
            [
                list(SPEC.joint_names).index(model.actuator(i).name.removeprefix("robot/"))
                for i in range(model.nu)
            ]
        )
        self.views = env.backend.get_state_views(("qpos", "qvel"), device=self.device)
        self.cpu_sensors = (
            env.backend.bind_sensor_data([model.sensor(i).name for i in range(model.nsensor)])
            if self.device.type == "cpu"
            else None
        )

    def _index(self, values):
        return torch.tensor(values, dtype=torch.long, device=self.device)

    def _rand(self, *shape):
        return torch.rand(shape, device=self.device, generator=self.generator)

    def qstate(self):
        if self.device.type == "cpu":
            self.views = self.env.backend.get_state_views(("qpos", "qvel"), device=self.device)
        return self.views["qpos"], self.views["qvel"]

    def pose_state(self):
        p, v = self.qstate()
        return torch.cat((p[:, :19], v[:, :18]), dim=-1)

    def measure(self, *, interval_events=False):
        data = (
            torch.from_numpy(self.cpu_sensors.read())
            if self.cpu_sensors is not None
            else self.env.backend.get_state_views("sensordata", device=self.device)["sensordata"]
        )
        pair = data.index_select(1, self.contact_columns).view(self.n, -1, 4, 4)
        # Net force acts on geom2 (the foot) in the world frame.
        if not interval_events:
            self.contact_count.copy_(pair[..., 0])
            self.contact_force.copy_(pair[..., 1:])
            self.torque.copy_(data.index_select(1, self.torque_columns))
        if self.bank is None:
            return
        contact_count = pair[..., 0]
        terrain_count = data.index_select(1, self.total_columns)
        unexpected = (
            ((terrain_count - contact_count.sum(-1)) > 0.5).any(-1)
            | (contact_count[:, 1, 2:] > 0.5).any(-1)
            | (data[:, self.self_contact] > 0.5)
        )
        displacement = self.qstate()[0][:, 19:]
        normal = self.bank.normals[self.key_index]
        load = (pair[:, 1:, :, 1:] * normal[:, None, None, :]).sum(-1).clamp_min(0)
        if not interval_events:
            self.terrain_contact_count.copy_(terrain_count)
            self.collision.copy_(unexpected)
            self.displacement.copy_(displacement)
            self.preferred_support_force.copy_(load[:, 0, :2])
            self.button_force.copy_(load[:, 1:].sum(-1))
        # Read displacement and the force on the designated foot together,
        # from this actual substep. Geometry never generates a trigger.
        target_leg = self.bank.legs[self.key_index]
        cap_contacts = contact_count[:, 2]
        designated_count = cap_contacts[self.rows, target_leg]
        designated = load[self.rows, 1, target_leg] > 0.10
        crossed = displacement[:, 0] >= self.config["scene"]["trigger"]
        target_wrong = crossed & (terrain_count[:, 2] > designated_count)
        self.threshold_observed |= crossed & self.mode
        genuine = crossed & designated & ~target_wrong & self.mode
        self.press_candidate |= genuine
        support = load[self.rows, 0, 1 - target_leg] >= self.cfg["mani"]["minimum_normal_force"]
        self.supported_press |= genuine & support & (pair[:, 0, 2:, 3] > 0.1).all(-1)
        wrong = target_wrong
        if displacement.shape[1] == 2:
            wrong = wrong | (displacement[:, 1] >= self.config["scene"]["trigger"])
        self.bad_press_candidate |= wrong & self.mode
        self.substep_collision |= unexpected & self.mode

    def prepare_action(self, actions):
        self.prev_state.copy_(self.pose_state())
        self.action.copy_(actions)
        self.executed_action.copy_(actions.clamp(-1, 1))
        self.press_candidate.zero_()
        self.threshold_observed.zero_()
        self.bad_press_candidate.zero_()
        self.supported_press.zero_()
        self.substep_collision.zero_()
        loco = (self.default + self.velocity_params.action_scales * self.executed_action).clamp(
            self.soft[:, 0], self.soft[:, 1]
        )
        if self.bank is None:
            self.previous_target.copy_(loco)
        else:
            span = torch.where(
                self.executed_action >= 0,
                self.limits[:, 1] - self.default,
                self.default - self.limits[:, 0],
            )
            target = self.default + self.executed_action * span
            slew = self.cfg["mani"]["target_slew_rad_per_control_step"]
            target = self.previous_target + (target - self.previous_target).clamp(-slew, slew)
            self.previous_target.copy_(torch.where(self.mode[:, None], target, loco))

    def _sample_velocity(self, rows):
        if rows.numel() == 0:
            return
        if self.fixed_command is not None:
            self.command[rows] = self.default.new_tensor(self.fixed_command)
        else:
            command, category, _ = self.velocity.sample(rows.numel(), self.generator)
            self.command[rows] = command
            self.command_type[rows] = category
        self.command[rows] *= (~self.mode[rows])[:, None]
        self.timer[rows] = 0

    def finish_mani(self, rows):
        if self.bank is None or rows.numel() == 0:
            return
        level = self.terrain_level[rows]
        valid = (
            self.mode[rows]
            & (self.reset_kind[rows] != 2)
            & (self.mani_metrics[rows, 1] > 0)
            & ~self.episode_settled[rows]
        )
        self.episode_settled[rows] = True
        clean = ~self.episode_fall[rows] & ~self.wrong[rows] & ~self.collision_latched[rows]
        braced = valid & clean & self.braced[rows]
        pressed = braced & self.pressed[rows]
        recovered = pressed & self.recovered[rows]
        self.mani_totals.index_add_(
            0,
            level,
            torch.stack((valid, braced, pressed, recovered, recovered & pressed), dim=-1).float(),
        )
        if self.phase == "button" and self.bank.fixed_key is None:
            new_level, new_count, promoted = advance_terrain(
                level,
                self.success_count[rows],
                pressed,
                max_level=len(self.slopes) - 1,
                required=self.cfg["mani"]["successes_per_level"],
            )
            self.terrain_level[rows] = new_level
            self.success_count[rows] = new_count
            self.promotion_count.add_(promoted.sum())

    def collect_metrics(self):
        level_counts = self.mani_totals.new_zeros(len(self.slopes))
        level_counts.index_add_(0, self.terrain_level, self.mode.float())
        flat = (
            torch.cat(
                (
                    self.loco_totals.flatten(),
                    self.mani_totals.flatten(),
                    level_counts,
                    self.promotion_count.reshape(1),
                )
            )
            .cpu()
            .tolist()
        )
        metrics = {}
        offset = 0
        saturation, samples = 0.0, 0.0
        for kind in COMMAND_TYPES:
            xy, yaw, clipped, count = flat[offset : offset + 4]
            offset += 4
            saturation += clipped
            samples += count
            if count:
                if kind == "turning":
                    metrics["loco/yaw_rmse"] = math.sqrt(yaw / count)
                else:
                    metrics[f"loco/{kind}_rmse"] = math.sqrt(xy / count)
                    if kind == "mixed":
                        metrics["loco/mixed_yaw_rmse"] = math.sqrt(yaw / count)
        if samples:
            metrics["loco/action_saturation"] = saturation / samples
        self.loco_totals.zero_()
        fields = (
            "brace_success_rate",
            "button_press_success_rate",
            "recovery_success_rate",
            "full_task_success_rate",
        )
        sum_counts = [0.0] * 5
        for slope in self.slopes:
            counts = flat[offset : offset + 5]
            offset += 5
            if counts[0]:
                for name, val in zip(fields, counts[1:], strict=True):
                    metrics[f"mani/{slope}deg/{name}"] = val / counts[0]
            metrics[f"mani/{slope}deg/episodes"] = counts[0]
            sum_counts = [left + right for left, right in zip(sum_counts, counts, strict=True)]
        if sum_counts[0]:
            for name, val in zip(fields, sum_counts[1:], strict=True):
                metrics[f"mani/{name}"] = val / sum_counts[0]
        counts = flat[offset:-1]
        if self.bank is not None:
            metrics.update(
                {
                    f"curriculum/envs_{k}deg": int(n)
                    for k, n in zip(self.slopes, counts, strict=True)
                }
            )
            metrics["curriculum/promotion_count"] = int(flat[-1])
            if sum(counts):
                metrics["curriculum/mean_slope"] = sum(
                    k * n for k, n in zip(self.slopes, counts, strict=True)
                ) / sum(counts)
                metrics["curriculum/max_slope"] = max(
                    k for k, n in zip(self.slopes, counts, strict=True) if n
                )
        self.metrics = metrics
        return metrics

    def curriculum_state(self):
        keys = ("mode", "terrain_level", "success_count", "promotion_count", "mani_totals")
        return {key: getattr(self, key).detach().cpu() for key in keys}

    def restore_curriculum(self, state):
        for key, expected in self.curriculum_state().items():
            value = state[key]
            if value.shape != expected.shape or value.dtype != expected.dtype:
                raise ValueError(f"Checkpoint tensor contract mismatch for {key}")
        if (
            state["mode"].sum() != self.mode.sum().cpu()
            or not (
                (state["terrain_level"] >= 0) & (state["terrain_level"] < len(self.slopes))
            ).all()
            or not (
                (state["success_count"] >= 0)
                & (state["success_count"] < self.cfg["mani"]["successes_per_level"])
            ).all()
            or not (state["terrain_level"][~state["mode"]] == 0).all()
            or not (state["success_count"][~state["mode"]] == 0).all()
        ):
            raise ValueError("Invalid terrain progress or mode assignment in checkpoint")
        for key, value in state.items():
            getattr(self, key).copy_(value)

    def reset(self, rows):
        if self.env._autoreset_reset_active:
            self.finish_mani(rows)
        root = torch.zeros(self.n, 13, device=self.device)
        root[:, 3] = 1
        root[:, 2] = SPEC.default_base_height
        joints = self.default.expand(self.n, 12).clone()
        if self.bank is not None:
            mani_cfg = self.cfg["mani"]
            kind = self._rand(rows.numel(), 5)
            level = self.terrain_level[rows]
            self.key_index[rows] = self.bank.sample_indices(level, kind[:, 0])
            idx, is_mani = self.key_index[rows], self.mode[rows]
            if self.fixture_rows is not None:
                self.fixture_rows.write(rows, self.bank, idx, is_mani)
            else:
                root[rows, 0] = torch.where(is_mani, 0.0, FREE_FLOOR_X)

            probs = mani_cfg["reset_probabilities"]
            reset_kind = (kind[:, 1] >= probs[0]).long() + (kind[:, 1] >= sum(probs[:2])).long()
            if self.full_start:
                reset_kind.zero_()
            if self.fixed_reset is not None:
                reset_kind.fill_(self.fixed_reset)
            reset_kind[(reset_kind == 2) & ~self.bank.warm_start[idx]] = 1
            if self.fixed_reset == 2:
                # Explicit diagnostic requests may inspect analytically valid poses.
                reset_kind.fill_(2)
            self.reset_kind[rows] = reset_kind.masked_fill(~is_mani, 0)
            start = self.config["curriculum"]["start_distance"]
            yaw = self.config["curriculum"]["start_yaw_degrees"]
            distance = start[0] + kind[:, 2] * (start[1] - start[0])
            angle = torch.deg2rad(yaw[0] + kind[:, 3] * (yaw[1] - yaw[0])) / 2
            progress = level.float() / max(len(self.slopes) - 1, 1)
            initial = self.default.new_tensor(mani_cfg["initial_relative_lateral_range"])
            final = self.default.new_tensor(mani_cfg["final_relative_lateral_range"])
            lateral_bounds = torch.lerp(initial, final, progress[:, None])
            offset = torch.lerp(lateral_bounds[:, 0], lateral_bounds[:, 1], kind[:, 4])
            stand = torch.stack(
                (
                    -torch.where(reset_kind == 1, 0.55, distance),
                    self.bank.lateral[idx] + offset,
                    torch.full_like(distance, self.standing_z),
                    angle.cos(),
                    torch.zeros_like(angle),
                    torch.zeros_like(angle),
                    angle.sin(),
                ),
                -1,
            )
            full = torch.cat((stand, joints[rows]), -1)
            full = torch.where((reset_kind == 2)[:, None], self.bank.qpos[idx], full)
            root[rows, :7] = torch.where(is_mani[:, None], full[:, :7], root[rows, :7])
            joints[rows] = torch.where(is_mani[:, None], full[:, 7:19], joints[rows])

        mask = torch.zeros_like(self.mode)
        mask[rows] = True
        self.env.scene["robot"].write_motion_state_tensor_to_sim(
            root_state=root,
            position=joints.contiguous(),
            velocity=torch.zeros_like(joints),
            reset_mask=mask,
        )
        self._sample_velocity(rows)
        self.previous_target[rows] = joints[rows]
        for name in (
            "action",
            "executed_action",
            "previous_action",
            "initial_goal",
            "hold",
            "braced",
            "braced_age",
            "time_to_brace",
            "pressed",
            "target_triggered",
            "wrong",
            "recover_hold",
            "recovered",
            "episode_fall",
            "episode_settled",
            "mani_metrics",
            "prev_load",
            "collision_latched",
            "preferred_support_force",
            "button_force",
            "displacement",
            "collision",
            "fall",
            "slip",
            "torque",
            "press_candidate",
            "bad_press_candidate",
            "threshold_observed",
            "substep_collision",
            "supported_press",
            "contact_force",
            "contact_count",
            "terrain_contact_count",
        ):
            getattr(self, name)[rows] = 0
        q = root[rows, 3:7]
        frame = torch.cat(
            (
                joints[rows] - self.default,
                joints[rows] * 0,
                root[rows, 10:13],
                quat_apply_inverse(q, -self.up.expand(rows.numel(), 3)),
                joints[rows] * 0,
            ),
            -1,
        )
        self.history[rows] = frame[:, None, :]
        self.on_task_trigger(rows, self.geometry(root)[rows])

    def on_task_trigger(self, rows, observed_goal):
        self.initial_goal[rows] = observed_goal

    def reset_goal_memory(self, rows):
        self.initial_goal[rows] = 0

    def geometry(self, state):
        if self.bank is None:
            return torch.zeros_like(self.initial_goal)
        normal = self.bank.normals[self.key_index]
        button = self.bank.caps[self.key_index, 0]
        quat, pos = state[:, 3:7], state[:, :3]
        relative = quat_apply_inverse(quat, button - pos)
        normal_body = quat_apply_inverse(quat, normal)
        return torch.cat((relative, normal_body, (pos * normal).sum(-1, keepdim=True)), -1)

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        mani = self.mode[:, None]
        geom = self.initial_goal if student else self.geometry(state)
        leg = (
            self.bank.legs[self.key_index, None]
            if self.bank is not None
            else torch.zeros_like(mani, dtype=state.dtype)
        )
        task = torch.cat((self.command * ~mani, mani, geom * mani, leg * mani), -1)
        proprio = torch.cat(
            [terms.flatten(1) for terms in self.history.split((12, 12, 3, 3, 12), -1)], -1
        )
        if student:
            return proprio, task
        quat = state[:, 3:7]
        forces = self.contact_force[:, :2].sum(1)
        active = (self.contact_force[:, :2].norm(dim=-1) > 0.1).any(1)
        privileged = torch.cat(
            (
                quat_apply_inverse(quat, state[:, 19:22]),
                rotate_inverse(quat, forces).flatten(1),
                active,
            ),
            -1,
        )
        return proprio, task, privileged

    def fallen(self):
        state = self.pose_state()
        q = state[:, 3:7]
        upright = 1 - 2 * (q[:, 1].square() + q[:, 2].square())
        minimum_upright = torch.where(
            self.mode, math.cos(math.radians(105)), math.cos(math.radians(70))
        )
        self.fall.copy_((state[:, 2] < 0.17) | (upright < minimum_upright))
        return self.fall

    def compute_reward(self):
        self.measure()
        state = self.pose_state()
        self.current_state.copy_(state)
        quat = state[:, 3:7]
        linear_world, ang = state[:, 19:22], state[:, 22:25]
        linear = quat_apply_inverse(quat, linear_world)
        gravity = quat_apply_inverse(quat, -self.up.expand(self.n, 3))
        feet, foot_velocity = go2_feet_world(state)
        loco = velocity_reward_terms(
            self.prev_state,
            state,
            self.command,
            self.action,
            self.previous_action,
            self.velocity_params,
            executed_action=self.executed_action,
            measured_torque=self.torque,
        )
        loco.update(
            gait_reward_terms(
                feet,
                foot_velocity,
                GO2_FOOT_RADIUS,
                self.command,
                self.config["training"]["gait_reward"],
            )
        )
        self.last_terms = {
            "loco/" + name: value * ~self.mode * self.dt for name, value in loco.items()
        }
        self._accumulate_loco(linear, ang, foot_velocity)
        self.episode_fall |= self.fall
        if self.bank is not None:
            self.last_terms.update(self._manipulation(state, gravity, feet, foot_velocity))
        self.previous_action.copy_(self.action)
        frame = torch.cat(
            (state[:, 7:19] - self.default, state[:, 25:], ang, gravity, self.action), -1
        )
        self.history.copy_(torch.cat((self.history[:, 1:], frame[:, None]), dim=1))
        return torch.stack(tuple(self.last_terms.values())).sum(0)

    def _accumulate_loco(self, linear, ang, velocity):
        active = ~self.mode
        xy_error = (linear[:, :2] - self.command[:, :2]).square().sum(-1)
        yaw_error = (ang[:, 2] - self.command[:, 2]).square()
        saturation = (self.executed_action.abs() >= 0.98).float().mean(-1)
        self.loco_totals.index_add_(
            0,
            self.command_type,
            torch.stack((xy_error, yaw_error, saturation, active), -1) * active[:, None],
        )
        ground = self.contact_force[:, 0, :, 2] > 0.1
        self.slip.copy_(
            (velocity[..., :2].norm(dim=-1) * ground).sum(-1) / ground.sum(-1).clamp_min(1)
        )
        self.last_stats = {
            "velocity_xy_sq": xy_error,
            "yaw_sq": yaw_error,
            "speed": linear[:, :2].norm(dim=-1),
            "fall": self.fall.clone(),
            "slip": self.slip.clone(),
            "saturation": saturation,
            "torque_abs": self.torque.abs().mean(-1),
            "torque_peak": self.torque.abs().amax(-1),
        }

    def _manipulation(self, state, gravity, feet, velocity):
        cfg = self.cfg["mani"]
        idx, active = self.key_index, self.mode
        n = self.bank.normals[idx]
        leg = self.bank.legs[idx]
        ground = self.contact_force[:, 0, :, 2] > 0.1
        wall_force = (self.contact_force[:, 1] * n[:, None]).sum(-1).clamp_min(0)
        wall = wall_force > 0.1
        speed = state[:, 19:22].norm(dim=-1)
        angular = state[:, 22:25].norm(dim=-1)
        foot_normals = torch.where(wall[..., None], n[:, None], self.up)
        tangent_vel = velocity - (velocity * foot_normals).sum(-1, keepdim=True) * foot_normals
        tangent_speed = tangent_vel.norm(dim=-1) * (wall | ground)
        slip = tangent_speed.amax(-1)
        apex = feet[:, :2] - GO2_FOOT_RADIUS * n[:, None]
        target = self.bank.qpos[idx]
        base_error = (state[:, :3] - target[:, :3]).square().sum(-1)
        orientation = 2 * (state[:, 3:7] * target[:, 3:7]).sum(-1).abs().clamp(0, 1).acos()
        foot_error = (apex - self.bank.support[idx]).square().sum(-1)
        near = (foot_error.amax(-1) < 0.18**2) & (base_error < 0.32**2)
        stable = (
            active
            & ~self.substep_collision
            & ~self.fall
            & ~self.wrong
            & near
            & ~self.threshold_observed
            & (wall_force[:, :2].amin(-1) >= cfg["minimum_normal_force"])
            & ground[:, 2:].all(-1)
            & (slip < cfg["maximum_slip_speed"])
            & (speed < cfg["maximum_base_speed"])
            & (angular < cfg["maximum_angular_speed"])
        )
        # Brace must be established before pressing, including if both events
        # otherwise appear within the same control period.
        established = self.braced.clone()
        self.target_triggered |= self.threshold_observed
        wrong_event = self.bad_press_candidate & ~self.wrong
        if self.phase == "brace":
            wrong_event |= self.threshold_observed & ~self.wrong
        self.wrong |= wrong_event
        self.collision_latched |= self.substep_collision & active
        self.hold.copy_(torch.where(stable & ~self.wrong, self.hold + 1, 0))
        first_brace = (self.hold >= self.hold_steps) & ~self.braced
        self.braced |= first_brace
        self.time_to_brace.copy_(
            torch.where(first_brace, (self.mani_metrics[:, 1] + 1) * self.dt, self.time_to_brace)
        )
        self.braced_age += established * self.dt
        partner_load = wall_force[self.rows, 1 - leg]
        press_event = (
            self.supported_press
            & established
            & ~self.pressed
            & ~self.wrong
            & ~self.collision_latched
            & ~self.fall
            & (self.phase == "button")
            & (partner_load >= cfg["minimum_normal_force"])
            & ground[:, 2:].all(-1)
        )
        self.pressed |= press_event
        stand = (
            ground.all(-1)
            & ~wall.any(-1)
            & ~self.collision
            & ~self.fall
            & (speed < 0.15)
            & (angular < 0.5)
            & (gravity[:, 2] < -0.90)
        )
        self.recover_hold.copy_(
            torch.where(self.pressed & stand & ~self.wrong, self.recover_hold + 1, 0)
        )
        self.recovered |= self.recover_hold >= self.recover_steps

        # Gradually release the manipulation foot and base objective. Latch
        # established across intentional release and retain support-foot shaping.
        handover = (self.braced_age / 0.25).clamp(0, 1) if self.phase == "button" else 0.0
        shaping = (1 - (1 - cfg["post_brace_support_scale"]) * handover) * ~self.pressed
        base_weight = (1 - 0.75 * handover) * shaping
        front = (-foot_error / 0.13**2).exp()
        both_shape = front.mean(-1)
        support_shape = front[self.rows, 1 - leg]
        support_pos = (1 - handover) * both_shape + handover * support_shape
        min_force = wall_force[:, :2].amin(-1)
        effective = (1 - handover) * min_force + handover * partner_load
        support = (effective / 5.0).clamp(0, 1)
        rear = ground[:, 2:].float().mean(-1)

        delta = apex[self.rows, leg] - self.bank.caps[idx, 0]
        normal = (delta * n).sum(-1)
        tangent_sq = (delta - normal[:, None] * n).square().sum(-1)
        align = (-tangent_sq / 0.060**2).exp()
        approach = (-(normal.clamp_min(0) / 0.065).square()).exp()
        gate = (1 - self.pressed.float()) * (
            0.05 + 0.95 * handover * rear * support * support_shape
        )
        gate *= self.phase == "button"
        loading = self.contact_force.norm(dim=-1).sum(1)
        recovery = (-((state[:, 2] - self.standing_z) / 0.09).square()).exp()
        recovery *= (-gravity[:, :2].square().sum(-1) / 0.16).exp() * ground.float().mean(-1)
        load_foot = self.contact_force[self.rows, 2, leg].norm(dim=-1) > 0.1
        rate = {
            "mani_base_position": base_weight * (-base_error / 0.22**2).exp(),
            "mani_base_orientation": base_weight
            * (-base_error / 0.22**2 - (orientation / 0.6).square()).exp(),
            "mani_support_foot_position": support_pos * shaping,
            "mani_support_contact": support * support_pos * rear * shaping,
            "mani_button_tangent_alignment": gate * align,
            "mani_button_normal_approach": gate * align * approach,
            "mani_button_displacement": gate
            * load_foot
            * established
            * (self.displacement[:, 0] / self.config["scene"]["trigger"]).clamp(0, 1),
            "mani_button_success": press_event,
            "mani_recovery": recovery * self.pressed,
            "action_rate": (self.action - self.previous_action).square().sum(-1),
            "joint_velocity": state[:, 25:].square().sum(-1),
            "joint_torque": self.torque.square().sum(-1),
            "contact_impact": (loading - self.prev_load - 12.0).clamp_min(0).square().sum(-1),
            "support_slip": tangent_speed.square().sum(-1),
            "unwanted_collision": self.substep_collision,
            "wrong_button": wrong_event,
        }
        self.prev_load.copy_(loading)
        self.mani_metrics += torch.stack((stable * self.dt, active), -1)
        self.last_stats.update(
            braced=self.braced.clone(),
            pressed=self.pressed.clone(),
            recovered=self.recovered.clone(),
            wrong=self.wrong.clone(),
            collision=self.collision_latched.clone(),
            support_force=min_force,
            mani_slip=slip,
            time_to_brace=self.time_to_brace.clone(),
            brace_duration=self.mani_metrics[:, 0].clone(),
            button_displacement=self.displacement[:, 0].clone(),
            button_force=self.button_force[:, 0].clone(),
            button_triggered=self.target_triggered.clone(),
        )
        weights = self.config["training"]["manipulation_reward"]
        return {
            "mani/" + key: value
            * active
            * weights[key]
            * (1.0 if key in ("mani_button_success", "wrong_button") else self.dt)
            for key, value in rate.items()
        }
