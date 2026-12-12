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

from ..rewards import (
    batched_manipulation_terms,
    blend_approach_brace,
    brace_errors,
    climbing_terms,
    contact_slip,
    gait_reward_terms,
)
from ..scene import SPEC
from ..teacher import (
    approach_guidance,
    dual_front_support,
    flatten_history,
    joint_targets,
    proprio_frame,
)
from .curriculum import COMMAND_TYPES, STANDING, advance_terrain
from .feet import GO2_FOOT_RADIUS, go2_feet_world
from .model import FREE_FLOOR_X


def rotate_inverse(quat, vectors):
    return quat_apply_inverse(quat[..., None, :].expand(*vectors.shape[:-1], 4), vectors)


class TaskState:
    allow_foot_cap_contact = True
    GUIDE_EVENTS = (
        "episodes", "approach_success", "fall_before_approach", "fall_during_bracing",
        "lift_success", "dual_front_contact", "brace_success", "time_to_approach",
        "no_approach", "no_lift", "no_dual_support", "unstable_support",
        "climb_episodes", "climb_falls",
    )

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
        self.successes_per_level = config["curriculum"]["successes_per_level"]
        self.fixed_command = fixed_command
        self.fixed_reset = reset_kind
        self.full_start = full_start
        self.phase = env.phase
        self.guided = self.phase == "approach_brace"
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
                and self.successes_per_level > 0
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
        self.mani_action_alpha = 1.0
        self.collector = None
        if self.guided:
            self.approach_memory = zeros()
            self.initial_distance = zeros()
            self.approached = zeros(dtype=torch.bool)
            self.climb_entered = zeros(dtype=torch.bool)
            self.climb_attempted = zeros(dtype=torch.bool)
            self.approach_time = zeros()
            self.lifted = zeros(dtype=torch.bool)
            self.dual = zeros(dtype=torch.bool)
            self.hold_peak = zeros()
            self.guide_totals = torch.zeros(3, len(self.GUIDE_EVENTS), device=self.device)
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

    def measure(self, *, interval_events=False, record_events=True):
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
        if interval_events and self.collector is not None:
            self.collector.accumulate_substep(data, pair)
        if self.bank is None:
            return
        contact_count = pair[..., 0]
        terrain_count = data.index_select(1, self.total_columns)
        unexpected = (
            ((terrain_count - contact_count.sum(-1)) > 0.5).any(-1)
            | (contact_count[:, 1, 2:] > 0.5).any(-1)
            | (data[:, self.self_contact] > 0.5)
        )
        if not self.allow_foot_cap_contact:
            unexpected |= (contact_count[:, 2:] > 0.5).any(dim=(1, 2))
        displacement = self.qstate()[0][:, 19:]
        normal = self.bank.normals[self.key_index]
        load = (pair[:, 1:, :, 1:] * normal[:, None, None, :]).sum(-1).clamp_min(0)
        if not interval_events:
            self.terrain_contact_count.copy_(terrain_count)
            self.collision.copy_(unexpected)
            self.displacement.copy_(displacement)
            self.preferred_support_force.copy_(load[:, 0, :2])
            self.button_force.copy_(load[:, 1:].sum(-1))
        if not record_events:
            return
        # Read displacement and the force on the designated foot together,
        # from this actual substep. Geometry never generates a trigger.
        target_leg = self.bank.legs[self.key_index]
        cap_contacts = contact_count[:, 2]
        designated_count = cap_contacts[self.rows, target_leg]
        designated = load[self.rows, 1, target_leg] > 0.10
        crossed = displacement[:, 0] >= self.config["scene"]["trigger"]
        target_wrong = crossed & (terrain_count[:, 2] > designated_count)
        if getattr(self, "button_sequence", False):
            # Never permit a different foot, an adjacent cap or a premature touch.
            forbidden = (terrain_count[:, 2] > designated_count) | (terrain_count[:, 3:] > 0).any(
                -1
            )
            forbidden |= (designated_count > 0) & ~self.attempt
            unexpected |= forbidden
        self.threshold_observed |= crossed & self.mode
        genuine = crossed & designated & ~target_wrong & self.mode
        self.press_candidate |= genuine
        support = load[self.rows, 0, 1 - target_leg] >= self.cfg["mani"]["minimum_normal_force"]
        support &= (pair[:, 0, 2:, 3] > 0.1).all(-1)
        self.supported_press |= genuine & self.qualify_press_support(support, target_leg)
        wrong = target_wrong
        if displacement.shape[1] == 2:
            wrong = wrong | (displacement[:, 1] >= self.config["scene"]["trigger"])
        self.bad_press_candidate |= wrong & self.mode
        self.substep_collision |= unexpected & self.mode

    def qualify_press_support(self, support, target_leg):
        return support

    def guidance(self, state):
        return approach_guidance(
            state, self.approach_goals[self.key_index], self.approach_memory, self.cfg["approach"],
            base_goal=self.bank.qpos[self.key_index, :3],
            dual_support=dual_front_support(
                self.preferred_support_force, self.cfg["mani"]["minimum_normal_force"]
            ),
        )

    def prepare_action(self, actions):
        self.prev_state.copy_(self.pose_state())
        self.step_guide = self.guidance(self.prev_state) if self.guided else None
        self.action.copy_(actions)
        executed = self.collector.explore(actions) if self.collector is not None else actions
        self.executed_action.copy_(executed.clamp(-1, 1))
        self.press_candidate.zero_()
        self.threshold_observed.zero_()
        self.bad_press_candidate.zero_()
        self.supported_press.zero_()
        self.substep_collision.zero_()
        self._update_targets()

    def _update_targets(self):
        self.previous_target.copy_(joint_targets(
            self.executed_action, self.previous_target, self.mode, self.mani_action_alpha,
            self.velocity_params, self.limits, self.cfg["mani"]["target_slew_rad_per_control_step"],
            self.step_guide.gate if self.guided else None,
        ))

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

    def promotion_success(self, rows, success):
        return success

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
        if self.guided:
            episode = self.mode[rows] & (self.mani_metrics[rows, 1] > 0) & ~self.episode_settled[rows]
            approach, fall = self.approached[rows], self.episode_fall[rows]
            lift, dual = self.lifted[rows], self.dual[rows]
            success = self.braced[rows] & ~fall & ~self.wrong[rows] & ~self.collision_latched[rows]
            outcomes = torch.stack((
                episode, approach, fall & ~approach, fall & approach, lift, dual, success,
                self.approach_time[rows] * approach,
                ~approach & ~success, approach & ~lift & ~success,
                approach & lift & ~dual & ~success, approach & lift & dual & ~success,
                self.climb_attempted[rows] | (self.climb_entered[rows] & fall),
                self.climb_entered[rows] & fall,
            ), -1)
            self.guide_totals.index_add_(0, self.reset_kind[rows], outcomes * episode[:, None])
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
        if self.bank.fixed_key is None and (self.phase == "button" or (
            self.guided and self.cfg["approach"]["slope_promotion"]
        )):
            promotion_success = braced & self.approached[rows] if self.guided else pressed
            if getattr(self, "button_sequence", False):
                # Retain practice on every starting level as the remainder advances.
                promotion_success = recovered & (rows % 4 != 0)
            if self.guided:
                promotion_success = self.promotion_success(rows, promotion_success)
            new_level, new_count, promoted = advance_terrain(
                level,
                self.success_count[rows],
                promotion_success,
                max_level=len(self.slopes) - 1,
                required=self.successes_per_level,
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
        if self.guided:
            totals = self.guide_totals.detach().cpu()
            for label, sums in (
                ("", totals[:2].sum(0)),
                ("standing/", totals[0]),
                ("wall_front/", totals[1]),
                ("prebraced/", totals[2]),
            ):
                count = float(sums[0])
                for key, value in zip(self.GUIDE_EVENTS, sums.tolist(), strict=True):
                    metrics[f"mani/{label}{key}_count"] = value
                    if count and key != "episodes":
                        name = key if key == "time_to_approach" else key + "_rate"
                        denom = max(float(sums[1]), 1.) if key == "time_to_approach" else count
                        metrics[f"mani/{label}{name}"] = value / denom
            if "approach_distance_current" in self.last_stats:
                for name in (
                    "approach_distance_initial", "approach_distance_current", "approach_progress",
                    "approach_yaw_error", "base_position_error", "base_orientation_error",
                    "base_height", "brace_hold_duration",
                ):
                    metrics["mani/" + name] = float(
                        (self.last_stats[name] * self.mode).sum() / self.mode.sum().clamp_min(1)
                    )
                metrics["training/effective_action_alpha"] = float(
                    (self.last_stats["approach_gate"] * self.mode).sum() / self.mode.sum().clamp_min(1)
                ) * self.mani_action_alpha
        self.metrics = metrics
        return metrics

    def curriculum_state(self):
        keys = ("mode", "terrain_level", "success_count", "promotion_count", "mani_totals")
        if self.guided:
            keys += ("guide_totals",)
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
                & (state["success_count"] < self.successes_per_level)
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
        velocity = torch.zeros_like(joints)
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

            reset_kind = self._choose_reset_kind(rows, idx, kind)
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
            if self.guided:
                goal = self.approach_goals[idx]
                yaw_half = goal[:, 2] / 2
                lateral_axis = torch.stack((-goal[:, 2].sin(), goal[:, 2].cos()), -1)
                stand[:, :2] = torch.where(
                    (reset_kind == 1)[:, None],
                    goal[:, :2] + offset[:, None] * lateral_axis,
                    stand[:, :2],
                )
                angle = angle + yaw_half
                stand[:, 3], stand[:, 6] = angle.cos(), angle.sin()
            stand = self._adjust_standing_spawn(stand, idx, reset_kind, kind)
            full = torch.cat((stand, joints[rows]), -1)
            full, root_velocity, joint_velocity = self._reset_motion(rows, idx, full)
            root[rows, :7] = torch.where(is_mani[:, None], full[:, :7], root[rows, :7])
            root[rows, 7:] = root_velocity * is_mani[:, None]
            joints[rows] = torch.where(is_mani[:, None], full[:, 7:19], joints[rows])
            velocity[rows] = joint_velocity * is_mani[:, None]

        mask = torch.zeros_like(self.mode)
        mask[rows] = True
        self.env.scene["robot"].write_motion_state_tensor_to_sim(
            root_state=root,
            position=joints.contiguous(),
            velocity=velocity,
            reset_mask=mask,
        )
        self._sample_velocity(rows)
        self.previous_target[rows] = joints[rows]
        if self.collector is not None:
            self.collector.reset_rows(rows)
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
        if self.guided:
            self.approach_memory[rows] = (self.reset_kind[rows] == 2).float()
            self.initial_distance[rows] = (
                root[rows, :2] - self.approach_goals[self.key_index[rows], :2]
            ).norm(dim=-1)
            for name in (
                "approached",
                "climb_entered",
                "climb_attempted",
                "approach_time",
                "lifted",
                "dual",
                "hold_peak",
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
        if self.collector is not None:
            frame[:, :12] += self.collector.physical[rows, 1:13]
        self.history[rows] = frame[:, None, :]
        self.on_task_trigger(rows, self.geometry(root)[rows])
        self._reset_control(rows, root, joints)

    def _choose_reset_kind(self, rows, idx, kind):
        probs = (self.cfg["approach"] if self.guided else self.cfg["mani"])["reset_probabilities"]
        reset_kind = (kind[:, 1] >= probs[0]).long() + (kind[:, 1] >= sum(probs[:2])).long()
        if self.full_start:
            reset_kind.zero_()
        if self.fixed_reset is not None:
            reset_kind.fill_(self.fixed_reset)
        reset_kind[(reset_kind == 2) & ~self.bank.warm_start[idx]] = 1
        if self.fixed_reset == 2:
            # Explicit diagnostic requests may inspect analytically valid poses.
            reset_kind.fill_(2)
        return reset_kind

    def _reset_motion(self, rows, idx, full):
        pose = torch.where((self.reset_kind[rows] == 2)[:, None], self.bank.qpos[idx], full)
        return pose, pose.new_zeros(len(rows), 6), pose.new_zeros(len(rows), 12)

    def _reset_control(self, rows, root, joints):
        pass

    def _adjust_standing_spawn(self, stand, key, reset_kind, sample):
        return stand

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

    def actor_observation(self, state, *, student=False):
        mani = self.mode[:, None]
        geom = self.initial_goal if student else self.geometry(state)
        leg = (
            self.bank.legs[self.key_index, None]
            if self.bank is not None
            else torch.zeros_like(mani, dtype=state.dtype)
        )
        command = self.command * ~mani
        if self.guided and not student:
            command = torch.where(mani, self.guidance(state).velocity, command)
        task = torch.cat((command, mani, geom * mani, leg * mani), -1)
        return flatten_history(self.history), task

    def observation_parts(self, *, student=False):
        state = self.pose_state()
        proprio, task = self.actor_observation(state, student=student)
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
        guide = self.step_guide
        command = self.command if guide is None else torch.where(self.mode[:, None], guide.velocity, self.command)
        reward_action, reward_previous = self._reward_actions()
        loco = velocity_reward_terms(
            self.prev_state,
            state,
            command,
            reward_action,
            reward_previous,
            self.velocity_params,
            executed_action=self.executed_action,
            measured_torque=self.torque,
        )
        loco.update(
            gait_reward_terms(
                feet,
                foot_velocity,
                GO2_FOOT_RADIUS,
                command,
                self.config["training"]["gait_reward"],
            )
        )
        locomotion = self._locomotion_reward_mask()
        self.last_terms = {
            "loco/" + name: value * locomotion * self.dt for name, value in loco.items()
        }
        self._accumulate_loco(linear, ang, foot_velocity)
        self.episode_fall |= self.fall
        if self.bank is not None:
            self.last_terms.update(self._manipulation(state, gravity, feet, foot_velocity, guide, loco))
        self.previous_action.copy_(self.action)
        frame = torch.cat(
            (state[:, 7:19] - self.default, state[:, 25:], ang, gravity,
             self._history_action(reward_action)), -1
        )
        if self.collector is not None:
            frame = proprio_frame(state, self.default, self.action, self.collector.physical[:, 1:13])
        self.history.copy_(torch.cat((self.history[:, 1:], frame[:, None]), dim=1))
        return torch.stack(tuple(self.last_terms.values())).sum(0)

    def _reward_actions(self):
        return self.action, self.previous_action

    def _locomotion_reward_mask(self):
        return ~self.mode

    def _history_action(self, reward_action):
        return reward_action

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
            "body_vx": linear[:, 0],
            "body_vy": linear[:, 1],
            "body_yaw_rate": ang[:, 2],
            "fall": self.fall.clone(),
            "slip": self.slip.clone(),
            "saturation": saturation,
            "torque_abs": self.torque.abs().mean(-1),
            "torque_peak": self.torque.abs().amax(-1),
        }

    def _manipulation(self, state, gravity, feet, velocity, guide=None, loco=None):
        cfg = self.cfg["mani"]
        idx, active = self.key_index, self.mode
        n = self.bank.normals[idx]
        leg = self.bank.legs[idx]
        ground = self.contact_force[:, 0, :, 2] > 0.1
        wall_force = (self.contact_force[:, 1] * n[:, None]).sum(-1).clamp_min(0)
        wall = wall_force > 0.1
        speed = state[:, 19:22].norm(dim=-1)
        angular = state[:, 22:25].norm(dim=-1)
        tangent_speed = contact_slip(velocity, n, ground.float(), wall.float())
        slip = tangent_speed.amax(-1)
        target = self.bank.qpos[idx, :7]
        apex, base_error, foot_error = brace_errors(
            state, feet, n, target, self.bank.support[idx], GO2_FOOT_RADIUS,
        )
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
        if self.phase in ("brace", "approach_brace"):
            wrong_event |= self.threshold_observed & ~self.wrong
        self.wrong |= wrong_event
        self.collision_latched |= self.substep_collision & active
        if guide is not None:
            next_guide = approach_guidance(
                state, self.approach_goals[idx], guide.memory, self.cfg["approach"],
                base_goal=target,
                dual_support=dual_front_support(wall_force[:, :2], cfg["minimum_normal_force"]),
            )
            self.climb_entered |= (next_guide.gate >= 0.5) & active
            self.approach_memory.copy_(torch.where(active, next_guide.memory, 0.))
            reached = (
                (next_guide.distance <= self.cfg["approach"]["transition_end_distance"])
                & (next_guide.yaw_error.abs() <= math.radians(self.cfg["approach"]["yaw_tolerance_deg"]))
                & (gravity[:, 2] < -.9) & ~self.fall & ~self.collision_latched & active
            )
            self.approach_time.copy_(torch.where(
                reached & ~self.approached, (self.mani_metrics[:, 1] + 1) * self.dt, self.approach_time,
            ))
            self.approached |= reached
            reach = self.config["training"]["approach_brace_reward"]["front_reach_sigma"]
            lifting = (
                (feet[:, :2, 2] > GO2_FOOT_RADIUS + 0.05)
                & (velocity[:, :2, 2] > 0.06)
                & (foot_error < reach**2)
            ).any(-1)
            self.lifted |= self.climb_entered & lifting & ~self.fall
            goal = self.approach_goals[idx]
            axis = torch.stack((goal[:, 2].cos(), goal[:, 2].sin()), -1)
            advance = ((state[:, :2] - goal[:, :2]) * axis).sum(-1)
            transferred = (wall_force[:, :2] >= cfg["minimum_normal_force"]).any(-1)
            self.climb_attempted |= self.climb_entered & (
                (advance >= self.cfg["approach"]["transition_end_distance"]) | lifting | transferred
            )
            self.dual |= (wall_force[:, :2].amin(-1) >= cfg["minimum_normal_force"]) & active
        previous_hold = self.hold * self.dt if guide is not None else None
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

        min_force = wall_force[:, :2].amin(-1)
        loading = self.contact_force.norm(dim=-1).sum(1)
        load_foot = self.contact_force[self.rows, 2, leg].norm(dim=-1) > 0.1
        terms = batched_manipulation_terms(
            state, gravity, n, leg, apex, target, base_error, foot_error, wall_force,
            ground.float(), tangent_speed, self.bank.caps[idx, 0], self.displacement[:, 0],
            self.config["scene"]["trigger"], load_foot, established, self.braced_age,
            self.pressed.float(), press_event, wrong_event, self.substep_collision,
            self.action, self.previous_action, self.torque, loading, self.prev_load,
            cfg["post_brace_support_scale"], self.standing_z, self.phase == "button",
            active, self.config["training"]["manipulation_reward"], self.dt,
        )
        if guide is not None:
            terms = blend_approach_brace(
                loco, terms, guide, next_guide, active, self.fall, first_brace, previous_hold,
                state, self.cfg, self.velocity_params,
            )
            terms.update(climbing_terms(
                state, target, base_error, apex, self.bank.support[idx], foot_error, velocity,
                wall_force, ground.float(), tangent_speed, next_guide, active, cfg,
                self.config["training"], self.dt,
            ))
            self.hold_peak.copy_(torch.maximum(self.hold_peak, self.hold * self.dt))
            qdot = (state[:, 3:7] * target[:, 3:7]).sum(-1).abs().clamp(0, 1)
            self.last_stats.update(
                approached=self.approached.clone(), lifted=self.lifted.clone(), dual_front=self.dual.clone(),
                approach_time=self.approach_time.clone(), approach_distance_initial=self.initial_distance.clone(),
                approach_distance_current=next_guide.distance, approach_progress=self.initial_distance-next_guide.distance,
                approach_yaw_error=next_guide.yaw_error.abs(), approach_gate=guide.gate,
                base_position_error=base_error.sqrt(), base_orientation_error=2 * qdot.acos(),
                base_height=state[:, 2], brace_hold_duration=self.hold_peak.clone(),
            )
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
        return terms
