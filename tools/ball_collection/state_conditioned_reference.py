"""Build a measured-state bridge into a compatible task-reference suffix."""

from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import ArmIK, LegIK, URDFModel
from .navigation import clear_path
from .quality_check import CollisionAudit
from .scene import Robot
from .synthesis import synthesize
from .task_planner import Timeline, route_waypoints
from .trajectories import derivative, quintic_hermite, unwrap_near


def rotation(quaternion):
    return Rotation.from_quat(quaternion[..., [1, 2, 3, 0]])


@dataclass
class PlanningStart:
    root: np.ndarray
    joints: np.ndarray
    joint_velocity: np.ndarray
    tcp: np.ndarray
    tcp_velocity: np.ndarray
    contacts: np.ndarray
    balls: np.ndarray
    ball_velocities: np.ndarray
    task: int
    ball: int
    holding: bool
    place: bool
    released: bool


class BridgePlanner:
    """Reuse Timeline, rolling contacts and whole-body IK for a local splice."""

    def __init__(self, scene, config, joint_groups):
        self.scene, self.config, self.groups = scene, config, joint_groups
        self.robot = Robot(scene, audit_model=True)
        self.leg = LegIK(URDFModel())
        motion = config["motion"]
        self.arm = ArmIK(self.robot, grasp_center=motion["grasp_center"],
                         grasp_center_offset_tool_m=motion["grasp_center_offset_tool_m"])
        self.collision = CollisionAudit(self.robot)

    def build(self, start, end, scene, obstacles, *, speed_factor=1.):
        started = perf_counter()
        if (start.contacts.sum() < 2 or start.root[2] < scene["floor_height"] + .24
                or abs(start.root[4:6] @ start.root[4:6]) > .09):
            raise ValueError("unsafe_physical_start")
        if start.holding and not start.place:
            raise ValueError("grasp_in_progress")
        if start.place and not (start.holding or start.released):
            raise ValueError("lost_payload")
        leg, wheel, arm = (self.groups[name] for name in ("leg", "wheel", "arm"))
        dt = self.config["motion"]["dt"]
        r0 = rotation(start.root[3:7])
        r1 = rotation(end["root"][3:7])
        yaw0, pitch0, roll0 = r0.as_euler("ZYX")
        yaw1, pitch1, roll1 = r1.as_euler("ZYX")
        local_tcp = (r0.inv().apply(start.tcp[:3]-start.root[:3]),
                     r0.inv().as_matrix() @ rotation(start.tcp[3:7]).as_matrix(), True)
        end_tcp = (r1.inv().apply(end["tcp"][:3]-end["root"][:3]),
                   r1.inv().as_matrix() @ rotation(end["tcp"][3:7]).as_matrix(), True)
        cfg = self.config["motion"].copy()
        cfg["travel_speed"] *= speed_factor
        cfg["turn_rate"] *= speed_factor
        plan = Timeline(scene, cfg, local_tcp, self.config["navigation"])
        plan.base = np.r_[start.root[:3], pitch0, yaw0]
        plan.velocity = np.r_[start.root[7:10], start.root[11:13]]
        plan.ball = start.ball
        plan.jaws = start.joints[-2:].mean()
        span = max(.48, np.linalg.norm(start.root[7:10]) * 1.25,
                   abs(start.root[12]) / .55)
        brake = plan.base + .45 * span * plan.velocity
        brake[2] = np.clip(start.root[2], .36 + scene["floor_height"], .435 + scene["floor_height"])
        brake[3] = 0.
        plan.add("RECOVERY_BRAKE", span, base=brake)
        settle_at = plan.frame

        goal = end["root"][:2]
        if np.linalg.norm(goal-plan.base[:2]) <= .18 and clear_path(np.stack((plan.base[:2],goal)),obstacles):
            # Small pose corrections can stay inside the rolling gait footprint.
            # Two full forward pivots here can exceed the task horizon.
            target = plan.base.copy()
            target[:2] = goal
            target[-1] = unwrap_near(yaw1, target[-1])
            seconds = max(.9, 1.875*abs(target[-1]-plan.base[-1])/cfg["turn_rate"])
            plan.add("RECOVERY_ALIGN", seconds, base=target)
        else:
            for waypoint in route_waypoints(plan.base[:2], goal, obstacles):
                plan.move(waypoint, "RECOVERY_APPROACH")
            plan.turn(yaw1, "RECOVERY_ALIGN")
        target = np.r_[end["root"][:3], pitch1, unwrap_near(yaw1, plan.base[-1])]
        plan.add("RECOVERY_JOIN", .75, base=target, arm=end_tcp, jaws=end["joints"][-2:].mean())
        manip_at = plan.frame - round(.75/dt)
        if plan.frame > 850:
            raise ValueError("local_reference_budget")
        track = plan.serialize()
        if not clear_path(track["base_pos"][:, :2], obstacles):
            raise ValueError("obstructed_base_path")

        # Preserve the actual roll and measured root twist during braking.
        angles = track["base_rpy"]
        t = np.linspace(0., 1., settle_at+1)
        duration = settle_at * dt
        angles[:settle_at+1, 0] = quintic_hermite(
            np.array(roll0), np.array(0.), start.root[10], 0, 0, 0, duration, t)
        angles[manip_at:,0] = quintic_hermite(np.array(0.), np.array(roll1), 0, end["root"][10],
                                              0, 0, (plan.frame-manip_at)*dt,
                                              np.linspace(0.,1.,plan.frame-manip_at+1))
        track["base_rotation"] = Rotation.from_euler("xyz", angles).as_matrix()
        track["base_rotation"][0] = r0.as_matrix()
        track["base_rotation"][-1] = r1.as_matrix()
        # Stabilize the current grasp transform and move toward a valid original phase entry.
        track["gripper_q"][:settle_at+1] = quintic_hermite(
            start.joints[-2:], start.joints[-2:], start.joint_velocity[-2:], np.zeros(2), 0, 0,
            duration, t)
        positions = track["base_pos"]
        # Correct the last segment's derivative to match the outgoing, usually moving, runway.
        tail = plan.frame-manip_at
        positions[manip_at:] += quintic_hermite(np.zeros(3), np.zeros(3), np.zeros(3),
            end["root"][7:10], 0, 0, tail*dt, np.linspace(0.,1.,tail+1))
        rot = track["base_rotation"]
        points = positions + np.einsum("nij,j->ni", rot, local_tcp[0])
        axes = rot @ local_tcp[1]
        blend = np.linspace(0.,1.,tail+1)
        from .task_planner import arm_samples
        points[manip_at:], axes[manip_at:], _, _ = arm_samples(
            blend, positions[manip_at:], rot[manip_at:], local_tcp, end_tcp)
        correction = start.tcp_velocity - derivative(points[:settle_at+1], dt)[0]
        points[:settle_at+1] += quintic_hermite(np.zeros(3), np.zeros(3), correction,
                                                  np.zeros(3), 0, 0, duration, t)
        track["ee_position"], track["ee_rotation"] = points, axes
        track["contact_locked"] = np.zeros(len(positions), bool)
        track["contact_locked"][:settle_at+1] = True
        track["contact_locked"][manip_at:] = True

        for i, ball in enumerate(scene["balls"]):
            self.robot.data.mocap_pos[self.robot.balls[i]] = ball["position"]
        for i in range(len(scene["balls"]), len(self.robot.balls)):
            self.robot.data.mocap_pos[self.robot.balls[i]] = [40+i, -40, .04]
        self.robot.set_pose(start.root[:7], start.joints[leg], start.joints[wheel],
                            start.joints[arm], start.joints[-2:])
        centers = self.robot.data.xpos[self.robot.wheel_bodies].copy()
        axis = self.leg.axis(r0.as_matrix(), start.joints[leg].reshape(4, 3))
        clearance = centers[:, 2] - scene["floor_height"] - self.leg.depth(axis)
        clearance[start.contacts] = 0.
        initial = {"leg_q": start.joints[leg], "arm_q": start.joints[arm],
                   "contact": (centers[:, :2], np.maximum(clearance, 0.), start.contacts)}
        held_offset = rotation(start.tcp[3:7]).inv().apply(start.balls[start.ball] - start.tcp[:3])

        def objects(clip, _events, _scene, _dt):
            balls = np.broadcast_to(start.balls[:len(scene["balls"])], (len(clip["time"]),len(scene["balls"]),3)).copy()
            attached = np.zeros(balls.shape[:2], dtype=bool)
            if start.holding:
                pose = clip.get("grasp_center_pose_actual_world", clip["ee_pose_actual_world"])
                balls[:,start.ball] = pose[:,:3] + rotation(pose[:,3:]).apply(np.broadcast_to(held_offset,pose[:,:3].shape))
                attached[:,start.ball] = True
            return {"ball_reference_positions": balls, "object_attached_reference": attached}

        timing_plan = perf_counter()-started
        contact_obstacles = (np.asarray([p for p,_ in obstacles]),np.asarray([r for _,r in obstacles])) if obstacles else ()
        clip, timing = synthesize(self.robot, self.leg, self.arm, track, [], scene, dt,
                                  self.config["contact"] | {"scheduler": "causal"}, objects=objects,
                                  obstacles=contact_obstacles, initial=initial)
        timing["timeline_s"] = timing_plan
        geometry_started = perf_counter()
        for name, ids in (("leg", leg), ("arm", arm)):
            q = clip[f"{name}_q"]
            width = min(30, len(q)//3)
            u = np.linspace(0.,1.,width+1)
            generated = derivative(q, dt)
            q[:width+1] += quintic_hermite(start.joints[ids]-q[0], np.zeros(len(ids)),
                start.joint_velocity[ids]-generated[0], np.zeros(len(ids)), 0, 0, width*dt, u)
            q[-width-1:] += quintic_hermite(np.zeros(len(ids)), end["joints"][ids]-q[-1], np.zeros(len(ids)),
                end["velocities"][ids]-generated[-1], 0, 0, width*dt, u)
            clip[f"{name}_qd"] = derivative(q, dt)
            clip[f"{name}_qd"][0], clip[f"{name}_qd"][-1] = start.joint_velocity[ids], end["velocities"][ids]
        clip["gripper_q"][[0,-1]] = np.stack((start.joints[-2:],end["joints"][-2:]))
        clip["gripper_qd"] = derivative(clip["gripper_q"],dt)
        clip["gripper_qd"][[0,-1]] = np.stack((start.joint_velocity[-2:],end["velocities"][-2:]))
        clip["wheel_qd"][[0,-1]] = np.stack((start.joint_velocity[wheel],end["velocities"][wheel]))
        clip["base_lin_vel"][[0,-1]] = np.stack((start.root[7:10],end["root"][7:10]))
        clip["base_ang_vel"][[0,-1]] = np.stack((start.root[10:13],end["root"][10:13]))
        clip["base_command_body"][[0,-1]] = np.stack((
            np.r_[r0.inv().apply(start.root[7:10])[:2], start.root[12]],end["command"]))
        limits = self.leg.limits.reshape(12, 2)
        if np.any((clip["leg_q"] < limits[:,0]-1e-5) | (clip["leg_q"] > limits[:,1]+1e-5)):
            raise ValueError("joint_limit_in_continuity_bridge")
        support = clip["contact_mask"]
        support[0] = start.contacts
        if np.any(support.sum(-1)<2):
            raise ValueError("insufficient_reference_support")
        poses = []
        for i in range(len(positions)):
            self.robot.set_pose(np.r_[clip["base_pos"][i],clip["base_quat"][i]],clip["leg_q"][i],
                                clip["wheel_q"][i], clip["arm_q"][i],clip["gripper_q"][i])
            point, axes = self.arm.pose(self.robot.data)
            poses.append(np.r_[point, Rotation.from_matrix(axes).as_quat()[[3,0,1,2]]])
            if start.holding:
                carried = point + axes @ held_offset
                self.robot.data.mocap_pos[self.robot.balls[start.ball]] = carried
                clip["ball_reference_positions"][i,start.ball] = carried
                mujoco.mj_fwdPosition(self.robot.model, self.robot.data)
            collisions = self.collision.contacts(start.ball if start.holding else None, start.holding)
            if collisions:
                raise ValueError(f"collision:{collisions[0][0]}")
        clip["grasp_center_pose_actual_world"] = np.stack(poses)
        clip["grasp_center_pose_actual_world"][0] = start.tcp
        clip["grasp_center_pose_actual_world"][-1] = end["tcp"]
        timing["geometry_s"] = perf_counter()-geometry_started
        return clip, timing
