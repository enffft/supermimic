"""Joint-space PD with contact-aware inverse dynamics on the free MuJoCo plant."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ..brace_plant import longest
from ..scene import GROUND, WALL
from .configuration import rotation
from .plant import UP


class Controller:
    def __init__(
        self,
        plant,
        *,
        feedback=True,
        torque_mode="explicit",
        stance_tracking=0.0,
        clearance_guard=0.0,
    ):
        self.plant = plant
        self.feedback = feedback
        self.stance_tracking = stance_tracking
        self.clearance_guard = clearance_guard
        self.torque_mode = torque_mode
        self.previous_torque = np.zeros(12)
        self.previous_reference = None
        self.mass = np.zeros((plant.model.nv, plant.model.nv))
        self.qp_residual = np.zeros(6)
        self.collision_latched = False
        self.ik_invalid_steps = 0

    def reset(self, pose):
        self.plant.model.actuator_biasprm[:, 0] = 0
        self.plant.place(pose)
        self.previous_torque[:] = 0
        self.previous_reference = pose[7:].copy()
        self.collision_latched = False
        self.ik_invalid_steps = 0

    def inverse_dynamics(self, pose, kinds, scales, fallback, measured):
        p = self.plant
        d, model = p.data, p.model
        # Use an exact kinematic Jacobian at the observed state. Express orientation error
        # in the free hinge's local angular-velocity coordinates.
        r = rotation(d.qpos)
        error = (r.inv() * rotation(pose)).as_rotvec()
        acceleration = np.r_[
            ((pose[:3] - d.qpos[:3]) * [60, 60, 90] - [12, 12, 16] * d.qvel[:3]).clip(-8, 8),
            (70 * error - 12 * d.qvel[3:6]).clip(-30, 30),
            np.zeros(12),
        ]
        mj.mj_fullM(model, d, self.mass)
        load = d.qfrc_bias[:18] - d.qfrc_passive[:18] + self.mass[:18, :18] @ acceleration
        wall_gap = (d.geom_xpos[p.foot] - p.origin) @ p.normal - p.radius
        acquiring_wall = (kinds == WALL) & (wall_gap < 0.016)
        available = np.where((measured > 0.15) | acquiring_wall, kinds, 0)
        if not available.any():
            self.qp_residual = load[:6].copy()
            return fallback
        maximum = scales * np.where(available == WALL, 100.0, 170.0)
        minimum = scales * np.where(available == WALL, 7.0, 0.1)
        result = p.forces.evaluate(
            available,
            p.physics["minimum_normal_force"],
            load=load,
            soft_balance=True,
            normal_bounds=np.column_stack((minimum, maximum)),
        )
        self.qp_residual = result.residual
        return result.torque if result.valid else fallback

    def step(self, pose, centers, kinds, scales, fallback, *, use_ik=True, live_leg=-1):
        p = self.plant
        p.data.xfrc_applied[:] = 0  # Ignore viewer mouse perturbations in physical execution.
        p.data.qfrc_applied[:] = 0
        before = p.data.geom_xpos[p.foot].copy()
        head_gap = p.head_wall_gap()
        if use_ik and head_gap < self.clearance_guard and (kinds == WALL).any():
            pose = pose.copy()
            gap_deficit = min(0.05, self.clearance_guard - head_gap)
            pose[:3] += 0.95 * gap_deficit * p.normal
            # Increase pitch clearance when the wall approaches the head.
            nose_up = rotation(pose) * Rotation.from_euler("y", -4.5 * gap_deficit)
            pose[3:7] = nose_up.as_quat(scalar_first=True)
        ground, wall, _ = p.contacts()
        measured = np.where(kinds == GROUND, ground, wall)
        reference = pose[7:]
        if use_ik:
            # Keep world targets fixed. Use the planned body pose for the nominal IK,
            # with measured-pose compensation on unloaded/swing limbs.
            d = p.data
            swing = scales < 0.01
            if live_leg >= 0:
                swing[live_leg] = True
            joints, ok = p.ik.solve(
                pose[:3], rotation(pose).as_matrix(), centers, self.previous_reference
            )
            if swing.any() or self.stance_tracking:
                weight = np.where(swing, 1.0, self.stance_tracking)
                correction = weight[:, None] * (
                    (centers - d.qpos[:3]) @ rotation(d.qpos).as_matrix()
                    - (centers - pose[:3]) @ rotation(pose).as_matrix()
                )
                corrected = centers + correction @ rotation(pose).as_matrix().T
                live, live_ok = p.ik.solve(
                    pose[:3], rotation(pose).as_matrix(), corrected, self.previous_reference
                )
                use_live = (weight > 0) & live_ok
                joints[use_live] = live[use_live]
                ok[use_live] = True
            self.ik_invalid_steps += int(not ok.all())
            reference = np.where(ok.repeat(3), joints.ravel(), self.previous_reference)
        reference = reference.clip(*p.command_limits.T)
        slew = p.physics["target_slew_rad_per_control_step"]
        reference = self.previous_reference + (reference - self.previous_reference).clip(
            -slew, slew
        )
        desired_velocity = ((reference - self.previous_reference) / p.dt).clip(-8, 8)
        ff = fallback
        if self.feedback:
            ff = self.inverse_dynamics(pose, kinds, scales, fallback, measured)
            ff = self.previous_torque + (ff - self.previous_torque).clip(-4, 4)
        self.previous_torque = ff.copy()
        self.previous_reference = reference.copy()
        total_ff = ff + p.kd * desired_velocity
        equivalent = reference + total_ff / p.kp
        command = (
            equivalent.clip(*p.command_limits.T) if self.torque_mode == "offset" else reference
        )
        pairs = p.step(command, total_ff if self.torque_mode == "explicit" else np.zeros(12))
        row = p.observe(before, pairs, command)
        forces = p.contact_forces()
        row["contact_force_world_by_surface"] = forces.tolist()
        row["contact_force_world"] = forces.sum(axis=0).tolist()
        row["contact_actual"] = ((forces[0] @ UP > 0.1) | (forces[1] @ p.normal > 0.1)).tolist()
        self.collision_latched |= bool(row["pairs"])
        row["collision_latched"] = self.collision_latched
        orientation = rotation(row["pose"])
        row["fallen"] = bool(
            row["pose"][2] < 0.17 or orientation.apply(UP)[2] < np.cos(np.deg2rad(105))
        )
        row["stable"] = not (self.collision_latched or row["fallen"]) and p.stable(row)
        row["time_s"] = float(p.data.time)
        row["joint_reference_rad"] = reference.tolist()
        row["joint_velocity_reference_rad_s"] = desired_velocity.tolist()
        row["feedforward_torques_nm"] = ff.tolist()
        row["total_actuator_bias_nm"] = (
            total_ff if self.torque_mode == "explicit" else np.zeros(12)
        ).tolist()
        row["equivalent_target_clip_rad"] = (
            equivalent - equivalent.clip(*p.command_limits.T)
        ).tolist()
        row["qp_base_residual"] = self.qp_residual.tolist()
        row["torque_saturated"] = (np.abs(row["torque"]) >= p.torque_bounds[:, 1] - 1e-3).tolist()
        row["clearance_m"] = p.clearance()
        row["head_wall_gap_m"] = p.head_wall_gap()
        return row


def validate_hold(plant, configuration, seconds, *, mode="explicit", feedback=False):
    control = Controller(plant, feedback=feedback, torque_mode=mode)
    control.reset(configuration.pose)
    kinds = plant.kinds(configuration.contact_normals, configuration.contact_mask)
    centers = (
        configuration.contact_positions + plant.radius[:, None] * configuration.contact_normals
    )
    trace = []
    for _ in range(round(seconds / plant.dt)):
        row = control.step(
            configuration.pose,
            centers,
            kinds,
            configuration.contact_mask,
            configuration.feedforward_torques,
            use_ik=False,
        )
        actual_soles = (
            np.asarray(row["feet"]) - plant.radius[:, None] * configuration.contact_normals
        )
        row["sole_target_error_m"] = np.linalg.norm(
            actual_soles - configuration.contact_positions, axis=1
        ).tolist()
        trace.append(row)
        if row["pairs"] or row["fallen"]:
            break
    return trace


def hold_metrics(trace, dt):
    flags = [row["stable"] for row in trace]
    tail_count = next((i for i, good in enumerate(reversed(flags)) if not good), len(flags))
    errors = [row["sole_target_error_m"] for row in trace if "sole_target_error_m" in row]
    stable_errors = [error for error, stable in zip(errors, flags) if stable] if errors else []
    return {
        "elapsed_s": len(trace) * dt,
        "longest_stable_s": longest(flags) * dt,
        "terminal_stable_s": tail_count * dt,
        "final_collision_pairs": trace[-1]["pairs"],
        "fallen": trace[-1]["fallen"],
        "terminal_sole_target_error_m": trace[-1].get("sole_target_error_m"),
        "largest_stable_sole_target_error_m": np.max(stable_errors, axis=0).tolist()
        if stable_errors
        else None,
        "max_slip_m_s": float(np.max([row["slip"] for row in trace])),
        "peak_torque_nm": float(np.abs([row["torque"] for row in trace]).max()),
        "torque_saturation_fraction": float(np.mean([row["torque_saturated"] for row in trace])),
        "peak_equivalent_target_clip_rad": float(
            np.abs([row["equivalent_target_clip_rad"] for row in trace]).max()
        ),
    }


class Execution:
    """Advance an already planned contact path from one actual environment Reset."""

    def __init__(
        self,
        plant,
        edges,
        *,
        feedback=True,
        time_scale=1.0,
        hold_s=5.0,
        landing_tolerance=0.045,
        stance_tracking=0.0,
        clearance_guard=0.0,
    ):
        if not edges:
            raise ValueError("Execution needs at least one transition")
        self.plant = plant
        self.edges = edges
        self.feedback = feedback
        self.time_scale = time_scale
        self.hold_s = hold_s
        self.landing_tolerance = landing_tolerance
        self.stance_tracking = stance_tracking
        self.clearance_guard = clearance_guard
        self.restart()

    def restart(self):
        self.control = Controller(
            self.plant,
            feedback=self.feedback,
            stance_tracking=self.stance_tracking,
            clearance_guard=self.clearance_guard,
        )
        self.control.reset(self.plant.start)
        self.index = 0
        self.phase = 0
        self.time = 0.0
        self.contact_run = 0
        self.stable_run = 0
        self.hold_steps = 0
        self.status = "running"
        self.rows = []
        self.completed = []

    def current(self):
        return self.edges[min(self.index, len(self.edges) - 1)]

    def targets(self):
        edge = self.current()
        if self.index == len(self.edges):
            return edge.end, edge.end, edge.end.contact_mask
        current = edge.end if self.phase == 2 else edge.start
        mask = current.contact_mask.copy()
        if self.phase == 1 and edge.swing_leg >= 0:
            mask[edge.swing_leg] = False
        return current, edge.end, mask

    def step(self):
        if self.status != "running":
            return None
        p = self.plant
        edge = self.current()
        is_hold = self.index == len(self.edges)
        self.time += p.dt
        if is_hold:
            target = edge.end
            ref = target.pose
            feet = target.contact_positions + p.radius[:, None] * target.contact_normals
            kinds = p.kinds(target.contact_normals, target.contact_mask)
            scale, tau = target.contact_mask, target.feedforward_torques
            remainder = max(0.0, self.hold_s - self.stable_run * p.dt)
        else:
            duration = edge.seconds[self.phase] * self.time_scale
            ref, feet, kinds, scale, tau = edge.reference(p, self.phase, self.time / duration)
            remainder = max(0.0, duration - self.time)
        live_leg = -1
        if not is_hold and edge.swing_leg >= 0 and self.phase in (1, 2):
            leg = edge.swing_leg
            live_leg = leg
            ground, wall, _ = p.contacts()
            normal = edge.end.contact_normals[leg]
            force = wall[leg] if normal @ p.normal > 0.9 else ground[leg]
            wallward = normal @ p.normal > 0.9
            if self.phase == 1:
                # Allow true contact to emerge despite compliant surfaces and tracking lag.
                late = np.clip((self.time / duration - 0.78) / 0.22, 0, 1)
                feet[leg] -= late * (0.018 if wallward else 0.008) * normal
            else:
                feet[leg] -= (0.014 if wallward else 0.004) * normal
                if force < 0.5:
                    feet[leg] -= (0.010 if wallward else 0.004) * normal
        row = self.control.step(ref, feet, kinds, scale, tau, use_ik=not is_hold, live_leg=live_leg)
        current, following, mask = self.targets()
        countdown = None
        if not is_hold and self.phase < 2 and edge.swing_leg >= 0:
            countdown = remainder + (edge.seconds[1] * self.time_scale if self.phase == 0 else 0)
        row.update(
            time_until_planned_contact_s=countdown,
            next_contact_leg=edge.swing_leg if countdown is not None else None,
            edge_index=self.index,
            phase_index=self.phase if not is_hold else None,
            stage_elapsed_s=self.time,
            estimated_stage_remaining_s=remainder,
            target_position_world=current.contact_positions.tolist(),
            target_normal_world=current.contact_normals.tolist(),
            target_valid=mask.tolist(),
            next_target_position_world=following.contact_positions.tolist(),
            next_target_normal_world=following.contact_normals.tolist(),
            next_target_valid=following.contact_mask.tolist(),
            swing_leg=edge.swing_leg,
            foot_reference_world=feet.tolist(),
            stance_load_scale=scale.tolist(),
        )
        self.rows.append(row)
        if row["pairs"]:
            self.status = "forbidden_collision"
        elif row["fallen"] or not np.isfinite(row["pose"]).all():
            self.status = "fallen"
        elif is_hold:
            self.hold_steps += 1
            self.stable_run = self.stable_run + 1 if row["stable"] else 0
            if self.stable_run * p.dt + 1e-9 >= self.hold_s:
                self.status = "success"
            elif self.hold_steps * p.dt > self.hold_s + 3.0:
                self.status = "hold_timeout"
        elif self.time + 1e-9 >= duration:
            leg = edge.swing_leg
            configured = self.contact_gate(row, edge, self.phase)
            self.contact_run = self.contact_run + 1 if configured else 0
            if self.contact_run >= (1 if leg < 0 else 3):
                self.time = 0.0
                self.contact_run = 0
                self.phase += 1
                if self.phase == 3:
                    self.completed.append({"edge_index": self.index, "time_s": row["time_s"]})
                    self.phase = 0
                    self.index += 1
            elif self.time > duration + 0.9:
                self.status = ("unload_timeout", "touchdown_timeout", "load_timeout")[self.phase]
        row["status"] = self.status
        return row

    def contact_gate(self, row, edge, phase):
        if edge.swing_leg < 0:
            return True
        p = self.plant
        leg = edge.swing_leg
        final = edge.start if phase == 0 else edge.end
        kinds = p.kinds(final.contact_normals, final.contact_mask)
        measured = np.where(kinds == GROUND, row["force_ground"], row["force_wall"])
        min_force = np.where(kinds == WALL, p.physics["minimum_normal_force"], 0.5)
        support = measured >= min_force
        if not np.delete(support, leg).all():
            return False
        if phase == 0:
            return bool(measured[leg] < 12)
        sole = np.asarray(row["feet"])[leg] - p.radius[leg] * final.contact_normals[leg]
        close = np.linalg.norm(sole - final.contact_positions[leg]) <= self.landing_tolerance
        return bool(close and support[leg])

    def run(self):
        while self.status == "running":
            self.step()
        return self.rows
