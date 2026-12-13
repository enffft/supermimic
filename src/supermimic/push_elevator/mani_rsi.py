"""Full Mani task with validated auxiliary resets and contact-qualified press rewards."""

import json
import math
from typing import ClassVar

import mujoco
import torch
from unilab.utils.math import quat_apply

from .climbing import button_region_distance
from .rewards import contact_slip
from .scene import ROOT
from .unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from .unilab.task import rotate_inverse
from .wall_brace import WallBraceTask

RESET_NAMES = ("standing", "pre_contact", "braced")
# Order is part of the policy contract.
GEOMETRY_WIDTHS = {
    "toe_horizontal": 1,
    "plane_signed": 1,
    "normal_body": 3,
    "nominal_button_body": 3,
    "leg": 1,
    "feet_body": 12,
    "support_centers_body": 6,
    "front_region_distance": 2,
    "foot_contacts": 4,
    "foot_tangential_speed": 4,
    "head_clearance": 1,
    "head_closing_speed": 1,
    "calf_clearance": 2,
    "brace_ready": 1,
    "body_linear_velocity": 3,
}
GEOMETRY_DIM = sum(GEOMETRY_WIDTHS.values())


BRACE_REWARD_DEFAULTS = {
    "near_tracking_scale": 1.0,
    "progress_mode": "worst-foot",
    "reach_mode": "worst-foot",
    "reach_sigma": 0.32,
    "progress_weight": 5.0,
}


def tracking_multiplier(setback, minimum):
    t = ((setback - 0.42) / 0.08).clamp(0, 1)
    return minimum + (1 - minimum) * t.square() * (3 - 2 * t)


def foot_progress(distance, best, valid, sigma, independent):
    error = distance if independent else distance.amax(-1)
    reach = (-error / sigma).exp()
    if independent:
        valid = valid[:, None]
    improvement = (reach - best).clamp_min(0) * valid
    best.add_(improvement)
    return improvement.mean(-1) if independent else improvement


class ManiRSITask(WallBraceTask):
    OBS_WIDTHS: ClassVar = {
        **{
            k: v
            for k, v in WallBraceTask.OBS_WIDTHS.items()
            if k not in ("task_mode", "active_head")
        },
        "mani_geometry": GEOMETRY_DIM,
        "task_mode": 1,
        "active_head": 1,
    }
    OUTCOMES = (
        *WallBraceTask.OUTCOMES,
        "brace_ready",
        "unloaded",
        "attempt",
        "press",
        "standing_press",
        "first_front_contact",
        "all_feet_lost",
        "peak_target_delta",
        "mean_contact_slip",
    )

    def __init__(self, env, model, *args, **kwargs):
        super().__init__(env, model, *args, **kwargs)
        self.rsi = self.climbing["mani_rsi"]
        self.brace_reward = {**BRACE_REWARD_DEFAULTS, **self.rsi.get("brace_reward", {})}
        self.independent_progress = self.brace_reward["progress_mode"] == "independent-mean"
        if self.independent_progress:
            self.best_reach = self.slip.new_zeros(self.n, 2)
        self.approach_progress_weight = self.rsi.get("approach_progress_weight", 0.0)
        self.button_sequence = self.allow_foot_cap_contact = self.rsi["stage"] == "press"
        self.attempt = torch.zeros_like(self.mode)  # permission for the designated cap
        self.press_attempt = torch.zeros_like(self.mode)
        self.unloaded = torch.zeros_like(self.mode)
        self.first_front_contact = torch.zeros_like(self.mode)
        self.all_feet_lost = torch.zeros_like(self.mode)
        self.best_press = torch.zeros_like(self.slip)
        self.best_button = torch.zeros_like(self.slip)
        self.peak_target_delta = torch.zeros_like(self.slip)
        self.slip_sum = torch.zeros_like(self.slip)
        self.rsi_tier = torch.zeros((), device=self.device, dtype=torch.long)
        self.standing_trials = self.slip.new_zeros(2)  # count, success
        self.reset_window = self.slip.new_zeros((len(self.slopes), 3, len(self.OUTCOMES)))
        self.weights = self.slip.new_tensor(self.rsi["reset_weights"])
        self.snapshot = None
        self.initial_reach = torch.zeros_like(self.best_reach)
        if self.guided:
            collision_geoms = [
                geom
                for geom in range(model.ngeom)
                if model.geom(geom).name.startswith("robot/") and model.geom_contype[geom]
            ]
            pose = mujoco.MjData(model)
            pose.qpos[3] = 1
            pose.qpos[7:19] = self.default.cpu().numpy()
            mujoco.mj_kinematics(model, pose)
            # Any yaw is safe if the whole robot is on the approach side of
            # the toe. The bounds include the full robot collision geometry.
            radial_extent = max(
                math.hypot(*pose.geom_xpos[geom, :2]) + model.geom_rbound[geom]
                for geom in collision_geoms
            )
            if self.rsi["standing_distance"][0] <= radial_extent:
                raise ValueError("Standing spawn range overlaps the conservative robot footprint")

    def init_regions(self):
        super().init_regions()
        if not self.guided:
            return
        data = json.loads((ROOT / self.rsi["state_bank"]).read_text())
        if data["schema"] != 1:
            raise ValueError("Unsupported Mani RSI state bank")
        records = data["snapshots"]
        by_key = {}
        poses = {}
        for record in records:
            key = tuple(record["key"])
            by_key.setdefault((key, record["kind"]), []).append(record)
            if record["kind"] == 2:
                poses.setdefault(key, record["state"][7:19])
        matches = [(k.slope, k.distance, k.lateral, k.leg) for k in self.bank.keys]
        self.ref_mask = torch.tensor([key in poses for key in matches], device=self.device)
        self.ref_pose = self.slip.new_tensor([poses.get(key, [0.0] * 12) for key in matches])
        choices = [by_key.get((key, kind), []) for key in matches for kind in (1, 2)]
        count = [len(items) for items in choices]
        self.snapshot_count = torch.tensor(count, device=self.device).reshape(-1, 2)
        width = max([1, *count])
        dummy = {
            "state": [0.0] * 37,
            "target": [0.0] * 12,
            "history": [[0.0] * 42] * 5,
            "memory": 0.0,
        }
        fields = ("state", "target", "history", "memory")
        padded = [items + [dummy] * (width - len(items)) for items in choices]
        self.snapshot = {
            field: self.slip.new_tensor([[r[field] for r in group] for group in padded])
            for field in fields
        }
        if any(not tensor.isfinite().all() for tensor in self.snapshot.values()):
            raise ValueError("Non-finite RSI snapshot")
        if self.fixed_reset in (1, 2) and not self.snapshot_count[:, self.fixed_reset - 1].all():
            raise ValueError(f"No validated {RESET_NAMES[self.fixed_reset]} snapshot for this key")

    def _choose_reset_kind(self, rows, idx, kind):
        if self.fixed_reset is not None:
            return torch.full_like(idx, self.fixed_reset)
        if not self.rsi["use_rsi"] or self.snapshot is None:
            return torch.zeros_like(idx)
        weights = self.weights[self.rsi_tier]
        p = kind[:, 1]
        selected = (p >= weights[0]).long() + (p >= weights[:2].sum()).long()
        available = self.snapshot_count[idx, (selected - 1).clamp_min(0)] > 0
        return selected * available

    def _adjust_standing_spawn(self, stand, key, reset_kind, sample):
        yaw = self.approach_goals[key, 2]
        axis = torch.stack((yaw.cos(), yaw.sin()), -1)
        side = torch.stack((-yaw.sin(), yaw.cos()), -1)
        bounds = self.rsi["standing_distance"]
        distance = bounds[0] + sample[:, 2] * (bounds[1] - bounds[0])
        offset = (2 * sample[:, 4] - 1) * self.rsi["lateral_limit"]
        stand[:, :2] = (
            self.region.origin[key, :2] - distance[:, None] * axis + offset[:, None] * side
        )
        angle = (yaw + (2 * sample[:, 3] - 1) * math.radians(self.rsi["yaw_limit_deg"])) / 2
        stand[:, 3], stand[:, 6] = angle.cos(), angle.sin()
        return stand

    def _reset_motion(self, rows, idx, full):
        if self.snapshot is None:
            return super()._reset_motion(rows, idx, full)
        kind = self.reset_kind[rows]
        count = self.snapshot_count[idx, (kind - 1).clamp_min(0)]
        item = (count * self._rand(len(rows))).long()
        group = 2 * idx + (kind - 1).clamp_min(0)
        self.restored = {name: value[group, item] for name, value in self.snapshot.items()}
        state = self.restored["state"]
        auxiliary = (kind > 0)[:, None]
        pose = torch.where(auxiliary, state[:, :19], full)
        angular_world = quat_apply(pose[:, 3:7], state[:, 22:25])
        return (
            pose,
            torch.cat((state[:, 19:22], angular_world), -1) * auxiliary,
            state[:, 25:] * auxiliary,
        )

    def _reset_control(self, rows, root, joints):
        super()._reset_control(rows, root, joints)
        if not self.guided:
            return
        if self.snapshot is not None:
            aux = self.reset_kind[rows] > 0
            selected = rows[aux]
            self.previous_target[selected] = self.restored["target"][aux]
            self.history[selected] = self.restored["history"][aux]
            self.previous_action[selected] = self.history[selected, -1, -12:]
            self.approach_memory[selected] = self.restored["memory"][aux]
        state = torch.cat((root[rows, :7], joints[rows], root.new_zeros(len(rows), 18)), -1)
        feet, _ = go2_feet_world(state)
        idx = self.key_index[rows]
        sole = feet[:, :2] - GO2_FOOT_RADIUS * self.bank.normals[idx, None]
        distance = self.region.rows(idx).distance(sole)
        if not self.independent_progress:
            distance = distance.amax(-1)
        self.initial_reach[rows] = (-distance / self.brace_reward["reach_sigma"]).exp()

    def reset(self, rows):
        super().reset(rows)
        self.best_reach[rows] = self.initial_reach[rows]
        for value in (
            self.attempt,
            self.press_attempt,
            self.unloaded,
            self.best_press,
            self.best_button,
            self.first_front_contact,
            self.all_feet_lost,
            self.peak_target_delta,
            self.slip_sum,
        ):
            value[rows] = 0

    def refresh_contacts_on_reset(self):
        self.measure(record_events=False)

    def clearance(self, state, feet, velocity):
        # Collision sphere centre for the head and circumscribed sphere for each
        # lower calf cylinder (robot/*_calflower1_collision).
        quat = state[:, 3:7]
        offset = quat_apply(quat, self.head_offset)
        head = state[:, :3] + offset
        omega = quat_apply(quat, state[:, 22:25])
        head_v = state[:, 19:22] + torch.cross(omega, offset, dim=-1)
        hip, thigh, calf = state[:, 7:13].reshape(-1, 2, 3).unbind(-1)
        angle = thigh + calf
        x = 0.012 * angle.cos() + 0.025 * angle.sin()
        z = -0.012 * angle.sin() + 0.025 * angle.cos()
        calf_offset = torch.stack((x, -hip.sin() * z, hip.cos() * z), -1)
        calf_center = feet[:, :2] + quat_apply(quat[:, None].expand(-1, 2, -1), calf_offset)
        a, b, c = state[:, 25:31].reshape(-1, 2, 3).unbind(-1)
        calf_omega = quat_apply(
            quat[:, None].expand(-1, 2, -1),
            state[:, None, 22:25] + torch.stack((a, (b + c) * hip.cos(), (b + c) * hip.sin()), -1),
        )
        calf_v = velocity[:, :2] + torch.cross(calf_omega, calf_center - feet[:, :2], dim=-1)
        points = torch.cat((head[:, None], calf_center), 1)
        speeds = torch.cat((head_v[:, None], calf_v), 1)
        region = self.region.rows(self.key_index)
        half = self.fixture_half_size[self.key_index]
        # Signed distance to the actual finite wall box and the ground plane.
        local = region.local(points)
        center = torch.stack((half[:, 0], half[:, 1] * 0, -half[:, 2]), -1)
        centered = local - center[:, None]
        d = centered.abs() - half[:, None]
        outside = d.clamp_min(0)
        length = outside.norm(dim=-1)
        closest_axis = torch.nn.functional.one_hot(d.argmax(-1), 3)
        direction = torch.where(
            length[..., None] > 1e-7, outside / length[..., None].clamp_min(1e-7), closest_axis
        )
        normal = (direction * centered.sign()) @ region.frame.transpose(1, 2)
        wall_gap = length + d.amax(-1).clamp_max(0)
        ground_closer = points[..., 2] < wall_gap
        gap = torch.minimum(wall_gap, points[..., 2]) - state.new_tensor([0.047, 0.022, 0.022])
        closing = -torch.where(ground_closer, speeds[..., 2], (speeds * normal).sum(-1))
        return gap, closing

    def observation_parts(self, *, student=False):
        parts = super().observation_parts(student=student)
        if student:
            return parts
        proprio, command, teacher, privileged, regions, mode, head = parts
        privileged = torch.cat((torch.zeros_like(privileged[:, :24]), privileged[:, 24:]), -1)
        geometry = proprio.new_zeros(self.n, GEOMETRY_DIM)
        if self.guided:
            state = self.pose_state()
            feet, velocity = go2_feet_world(state)
            q, pos = state[:, 3:7], state[:, :3]
            idx = self.key_index
            normal = self.bank.normals[idx]
            ground = self.contact_count[:, 0] > 0
            wall = (self.contact_count[:, 1:] > 0).any(1)
            contact = ground | wall
            slip = contact_slip(velocity, normal, ground.float(), wall.float())
            gap, closing = self.clearance(state, feet, velocity)
            geo = self.switch_geometry(state, feet)
            sole = feet[:, :2] - GO2_FOOT_RADIUS * normal[:, None]
            geometry = (
                torch.cat(
                    (
                        geo.toe_setback[:, None],
                        command[:, 10:11],
                        command[:, 7:10],
                        quat_apply(q * q.new_tensor([1, -1, -1, -1]), self.bank.caps[idx, 0] - pos),
                        self.bank.legs[idx, None],
                        rotate_inverse(q, feet - pos[:, None]).flatten(1),
                        regions,
                        self.region.rows(idx).distance(sole),
                        contact.float() - 0.5,
                        slip,
                        gap[:, :1],
                        closing[:, :1],
                        gap[:, 1:],
                        self.attempt[:, None],
                        teacher[:, :3],
                    ),
                    -1,
                ).clamp(-3, 3)
                * mode
            )
        return proprio, command, teacher, privileged, regions, geometry, mode, head

    def qualify_press_support(self, support, target_leg):
        if not self.button_sequence:
            return support
        feet, _ = go2_feet_world(self.pose_state())
        idx = self.key_index
        sole = feet[:, :2] - GO2_FOOT_RADIUS * self.bank.normals[idx, None]
        inside = self.region.rows(idx).within(sole, self.climbing["normal_tolerance"])
        return support & inside[self.rows, 1 - target_leg] & self.attempt

    def fallen(self):
        # Compute termination from the same physics interval as the reward.
        physical = super(WallBraceTask, self).fallen()
        invalid = self.substep_collision | self.bad_press_candidate
        valid_press = self.attempt & self.supported_press & ~invalid
        return physical | (self.mode & (invalid | self.threshold_observed | valid_press))

    def _front_progress(self, valid):
        sigma = self.brace_reward["reach_sigma"]
        improvement = foot_progress(
            self.front_distance, self.best_reach, valid, sigma, self.independent_progress
        )
        reach = (-self.front_distance / sigma).exp()
        worst = reach.amin(-1)
        dense = reach.mean(-1) if self.brace_reward["reach_mode"] == "independent-mean" else worst
        return self.brace_reward["progress_weight"] * improvement, dense, worst

    def _toe_setback(self, state):
        indices = self.key_index
        yaw = self.approach_goals[indices, 2]
        forward = torch.stack((yaw.cos(), yaw.sin()), -1)
        return ((self.region.origin[indices, :2] - state[:, :2]) * forward).sum(-1)

    def _standing_approach_reward(self, state, clean):
        # Signed reduction in projected toe setback. Standing still earns zero,
        # retreat cancels any earlier advance, and there is no bonus for pushing
        # past the end of the approach.
        before = self._toe_setback(self.prev_state)
        after = self._toe_setback(state)
        approach_end = 0.42
        remaining_before = (before - approach_end).clamp_min(0)
        remaining_after = (after - approach_end).clamp_min(0)
        progress = (remaining_before - remaining_after).clamp(-0.5 * self.dt, 0.5 * self.dt)
        eligible = clean & (self.reset_kind == 0) & ~self.dual_region_support
        return self.approach_progress_weight * progress * eligible

    def _manipulation(self, state, gravity, feet, velocity, guide=None, loco=None):
        gate = self.attempt.clone()
        old_press = self.pressed.clone()
        terms = super()._manipulation(state, gravity, feet, velocity, guide, loco)
        clean = self.mode & ~self.fall & ~self.wrong & ~self.collision_latched
        self.attempt |= clean & (self.hold >= self.finish_steps) & self.button_sequence
        leg = self.bank.legs[self.key_index]
        partner = self.region_loaded[self.rows, 1 - leg]
        minimum = self.cfg["mani"]["minimum_normal_force"]
        support = (partner >= minimum) & self.rear_ground.all(-1)
        front_load = self.region_loaded.amin(-1)
        brace = (front_load / (2 * minimum)).clamp(0, 1) * self.rear_ground.all(-1)
        gate_terms = (
            "linear",
            "yaw",
            "region",
            "single_support",
            "dual_support",
            "stability",
            "root_regularization",
            "feet_air",
        )
        for name in gate_terms:
            terms["climb/" + name] *= ~gate & clean
        for name in ("progress", "reach", "hold"):
            terms["wall/" + name] *= ~gate & clean
        terms["climb/linear"] *= 1 - brace
        self.unscaled_tracking = torch.stack((terms["climb/linear"], terms["climb/yaw"]), -1)
        tracking = tracking_multiplier(
            self._toe_setback(state), self.brace_reward["near_tracking_scale"]
        )
        terms["climb/linear"] *= tracking
        terms["climb/yaw"] *= tracking
        if self.approach_progress_weight:
            terms["wall/approach_progress"] = self._standing_approach_reward(state, clean & ~gate)
        gap, closing = self.clearance(state, feet, velocity)
        margin = state.new_tensor([0.10, 0.025, 0.025])
        nearness = ((margin - gap) / margin).clamp(0, 1)
        terms["wall/clearance"] = (
            -self.dt * clean * (nearness * (1.5 + closing.clamp(0, 2).square())).sum(-1)
        )
        joint_error = (
            (state[:, 7:19] - self.ref_pose[self.key_index]) / self.targets.scale
        ).square()
        keep = ~(gate[:, None] & (torch.arange(4, device=self.device) == leg[:, None]))
        terms["mani/pose"] = (
            -self.dt
            * self.rsi["pose_weight"]
            * self.ref_mask[self.key_index]
            * clean
            * ((joint_error.reshape(-1, 4, 3).mean(-1) * keep).mean(-1))
            * torch.where(gate, support.float(), brace)
        )
        idx = self.key_index
        normal = self.bank.normals[idx]
        foot = feet[self.rows, leg] - GO2_FOOT_RADIUS * normal
        error = button_region_distance(
            foot, self.bank.caps[idx, 0], normal, self.config["scene"]["button_diameter"] / 2
        )
        eligible = clean & gate & support
        closeness = (-error / 0.12).exp()
        # Establish the initial potential when the gate opens.
        self.best_button.copy_(torch.where(self.attempt & ~gate, closeness, self.best_button))
        inc = (closeness - self.best_button).clamp_min(0) * eligible
        self.best_button.add_(inc)
        cap = self.contact_count[self.rows, 2, leg] > 0
        progress = (self.displacement[:, 0] / self.config["scene"]["trigger"]).clamp(0, 1)
        dp = (progress - self.best_press).clamp_min(0) * eligible * cap
        self.best_press.add_(dp)
        terms["mani/button_approach"] = 2 * inc + self.dt * eligible * closeness
        terms["mani/button_displacement"] = 3 * dp
        terms["mani/button_support"] = (
            self.dt * eligible * (1 + (-state[:, 22:25].square().sum(-1)).exp())
        )
        terms["mani/button_trigger"] = 12 * (self.pressed & ~old_press & clean)
        self.unloaded |= gate & clean & (self.region_loaded[self.rows, leg] < minimum)
        self.press_attempt |= gate & (cap | self.press_candidate)
        contacts = self.contact_count[:, :2] > 0
        self.first_front_contact |= contacts[:, 1, :2].any(-1)
        self.all_feet_lost |= ~contacts.any(dim=(1, 2))
        slip = contact_slip(velocity, normal, contacts[:, 0].float(), contacts[:, 1].float()).amax(
            -1
        )
        self.slip.copy_(slip)
        self.slip_sum.add_(slip)
        self.peak_target_delta.copy_(
            self.peak_target_delta.maximum((self.previous_target - self.rate_target).abs().amax(-1))
        )
        return terms

    def episode_outcomes(self, rows=slice(None)):
        base = super().episode_outcomes(rows)
        clean = base[:, self.OUTCOMES.index("brace_success")].bool()
        press = self.pressed[rows] & clean
        extra = torch.stack(
            (
                self.attempt[rows],
                self.unloaded[rows],
                self.press_attempt[rows],
                press,
                press & (self.reset_kind[rows] == 0),
                self.first_front_contact[rows],
                self.all_feet_lost[rows],
                self.peak_target_delta[rows],
                self.slip_sum[rows] / self.mani_metrics[rows, 1].clamp_min(1),
            ),
            -1,
        )
        return torch.cat((base, extra), -1)

    @classmethod
    def outcome_metrics(cls, row):
        from .dual_head_task import DualHeadTask

        width = len(DualHeadTask.OUTCOMES)
        result = DualHeadTask.outcome_metrics(row[:width])
        for name, value in zip(cls.OUTCOMES[width:], row[width:], strict=True):
            result[name] = value / max(row[0], 1)
        return result

    def promotion_success(self, rows, braced):
        solved = (
            self.pressed[rows]
            if self.button_sequence
            else braced & (self.hold[rows] >= self.finish_steps)
        )
        clean = ~(self.wrong[rows] | self.collision_latched[rows] | self.episode_fall[rows])
        return solved & clean & ~self.practice[rows] & (self.reset_kind[rows] == 0)

    def finish_mani(self, rows):
        if self.guided:
            valid = self.mode[rows] & self.episode_stepped[rows] & ~self.episode_settled[rows]
            result = self.episode_outcomes(rows)
            kind = self.reset_kind[rows]
            level = self.terrain_level[rows]
            self.reset_window.flatten(0, 1).index_add_(0, 3 * level + kind, result * valid[:, None])
            standing = valid & (kind == 0) & ~self.practice[rows]
            score = result[
                :, self.OUTCOMES.index("press" if self.button_sequence else "finish_stable")
            ]
            self.standing_trials.add_(torch.stack((standing.sum(), (score * standing).sum())))
            threshold = self.slip.new_tensor([*self.rsi["standing_success_thresholds"], 2])[
                self.rsi_tier
            ]
            count, success = self.standing_trials.unbind()
            advance = (count >= self.rsi["minimum_standing_trials"]) & (
                success >= threshold * count
            )
            self.rsi_tier.add_(advance)
            self.standing_trials.mul_(~advance)
        super().finish_mani(rows)

    def curriculum_state(self):
        return {
            **super().curriculum_state(),
            "rsi_tier": self.rsi_tier.detach().cpu(),
            "standing_trials": self.standing_trials.detach().cpu(),
        }

    def restore_curriculum(self, state):
        tier = torch.as_tensor(state["rsi_tier"], dtype=torch.long)
        trials = torch.as_tensor(state["standing_trials"], dtype=self.standing_trials.dtype)
        if (
            tier.shape
            or not 0 <= tier.item() < len(self.weights)
            or trials.shape != (2,)
            or not torch.isfinite(trials).all()
            or not 0 <= trials[1] <= trials[0]
        ):
            raise ValueError("Invalid Mani RSI curriculum counters")
        super().restore_curriculum({**state, "rsi_tier": tier, "standing_trials": trials})

    def climbing_metrics(self):
        result = super().climbing_metrics()
        result["rsi/tier"] = int(self.rsi_tier)
        result["rsi/promotion_count"] = int(self.promotion_count)
        for slope, table in zip(self.slopes, self.reset_window.tolist(), strict=True):
            for name, row in zip(RESET_NAMES, table, strict=True):
                prefix = f"rsi/{slope}deg/{name}"
                result[f"{prefix}/episodes"] = row[0]
                for key, value in self.outcome_metrics(row).items():
                    result[f"{prefix}/{key}"] = value
        self.reset_window.zero_()
        return result
