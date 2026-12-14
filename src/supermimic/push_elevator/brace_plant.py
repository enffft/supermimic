"""Native Go2 MuJoCo plant and shared bracing diagnostics."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .dynamics import ForceSolver
from .kinematics import LegIK
from .scene import LEGS, SPEC, WALL


class Plant:
    def __init__(self, env):
        self.task = task = env.task
        self.model = m = env.render_model
        self.data = mj.MjData(m)
        self.foot = np.array([m.geom(f"robot/{leg}_foot_collision").id for leg in LEGS])
        self.radius = m.geom_size[self.foot, 0].copy()
        self.limit = m.jnt_range[1:13].copy()
        self.wall = m.geom("support_surface").id
        self.ground = m.geom("terrain").id
        self.origin = task.region.origin[0].numpy()
        self.frame = task.region.frame[0].numpy()
        self.lower = task.region.lower[0].numpy()
        self.upper = task.region.upper[0].numpy()
        self.normal = self.frame[:, 2]
        self.root = int(m.jnt_bodyid[0])
        self.friction = [0, m.geom_friction[self.ground, 0], m.geom_friction[self.wall, 0]]
        limits = np.asarray(SPEC.effort_limits)
        self.torque_bounds = np.column_stack((-limits, limits))
        self.config = task.config
        self.surface = SimpleNamespace(frame=self.frame)
        geom_pos_in_calf = m.geom_pos.copy()
        for leg, geom in zip(LEGS, self.foot, strict=True):
            body = m.body(f"robot/{leg}_foot")
            orientation = Rotation.from_quat(body.quat, scalar_first=True)
            geom_pos_in_calf[geom] = body.pos + orientation.apply(m.geom_pos[geom])
        self.ik = LegIK(
            SimpleNamespace(
                model=SimpleNamespace(
                    body=lambda name: m.body("robot/" + name), geom_pos=geom_pos_in_calf
                ),
                foot=self.foot,
                limit=self.limit,
            )
        )
        self.forces = ForceSolver(self)
        self.order = task.actuator_order.numpy()
        self.kp = np.asarray(SPEC.kp)
        self.offset = np.asarray(SPEC.default_joint_pos)
        self.nsub = round(task.dt / m.opt.timestep)

    def place(self, pose):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:19] = pose
        self.data.ctrl[:] = pose[7:][self.order]
        mj.mj_forward(self.model, self.data)

    def surface_point(self, u, v, n):
        return self.origin + np.array([u, v, n]) @ self.frame.T

    def contacts(self):
        ground, wall = np.zeros((2, 4))
        bad = set()
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            a, b = sorted(map(int, contact.geom))
            if a == self.ground and b in self.foot:
                mj.mj_contactForce(self.model, self.data, index, force)
                ground[np.where(self.foot == b)[0][0]] += force[0]
            elif a == self.wall and b in self.foot[:2]:
                mj.mj_contactForce(self.model, self.data, index, force)
                world_force = contact.frame.reshape(3, 3).T @ force[:3]
                if int(contact.geom[1]) != b:
                    world_force = -world_force
                wall[np.where(self.foot == b)[0][0]] += max(0, world_force @ self.normal)
            elif contact.dist <= 0:
                bad.add((self.model.geom(a).name, self.model.geom(b).name))
        return ground, wall, sorted(bad)

    def check(self, pose, goals):
        self.place(pose)
        m, d = self.model, self.data
        error = np.linalg.norm(d.geom_xpos[self.foot] - goals, axis=1)
        margin = np.minimum(pose[7:] - self.limit[:, 0], self.limit[:, 1] - pose[7:])
        gaps = {
            m.geom(i).name: mj.mj_geomDistance(m, d, i, self.wall, 1.0, None)
            for i in range(m.ngeom)
            if "Head" in m.geom(i).name
            and "collision" in m.geom(i).name
            or "calflower" in m.geom(i).name
            and "collision" in m.geom(i).name
        }
        return {
            "foot_error_m": error.tolist(),
            "joint_margin_rad": float(margin.min()),
            "clearance_m": gaps,
            "forbidden": self.contacts()[2],
        }

    def inside(self, feet):
        local = (feet[:2] - self.origin) @ self.frame
        return ((local[:, :2] >= self.lower) & (local[:, :2] <= self.upper)).all(1) & (
            np.abs(local[:, 2] - self.radius[:2]) <= self.task.climbing["normal_tolerance"]
        )

    def step(self, target, feedforward=None):
        d, m = self.data, self.model
        d.ctrl[:] = target[self.order]
        if feedforward is not None:
            # Native affine actuator bias adds torque before the existing force clip.
            m.actuator_biasprm[:, 0] = feedforward[self.order]
        bad = set()
        for _ in range(self.nsub):
            mj.mj_step(m, d)
            bad.update(self.contacts()[2])
        mj.mj_forward(m, d)
        return sorted(bad)

    def observe(self, previous, invalid, target):
        d = self.data
        feet = d.geom_xpos[self.foot].copy()
        ground, wall, pairs = self.contacts()
        region = self.inside(feet)
        loaded = region & (wall[:2] >= 2.5)
        velocity = (feet - previous) / self.task.dt
        normal = np.where((wall[:2] > 0.1)[:, None], self.normal, [0, 0, 1])
        normal = np.concatenate((normal, [[0, 0, 1], [0, 0, 1]]))
        slip = np.linalg.norm(velocity - (velocity * normal).sum(1)[:, None] * normal, axis=1)
        speed = np.linalg.norm(d.qvel[:3])
        angular = np.linalg.norm(d.qvel[3:6])
        return {
            "pose": d.qpos[:19].tolist(),
            "velocity": d.qvel[:18].tolist(),
            "feet": feet.tolist(),
            "target": target.tolist(),
            "base_speed": speed,
            "angular_speed": angular,
            "force_ground": ground.tolist(),
            "force_wall": wall.tolist(),
            "loaded": loaded.tolist(),
            "pairs": sorted(set(invalid).union(pairs)),
            "slip": (slip * ((ground > 0.1) | (wall > 0.1))).tolist(),
            "torque": d.qfrc_actuator[6:18].tolist(),
        }


def target_angles(plant, pose, force):
    # Gravity compensation as a constant target offset sent through the existing PD actuators.
    return (pose[7:] + force / plant.kp).clip(plant.limit[:, 0], plant.limit[:, 1])


def longest(values):
    best = run = 0
    for good in values:
        run = run + 1 if good else 0
        best = max(best, run)
    return best


def good(row, kinds):
    contact = np.where(
        kinds == WALL, np.r_[row["loaded"], False, False], np.array(row["force_ground"]) >= 0.1
    )
    return bool(
        contact[kinds > 0].all()
        and not row["pairs"]
        and max(row["slip"]) < 0.08
        and row["base_speed"] < 0.1
        and row["angular_speed"] < 0.45
    )


def hold(plant, pose, target, kinds, seconds, feedforward=None):
    plant.place(pose)
    trace = []
    previous = plant.data.geom_xpos[plant.foot].copy()
    for _ in range(round(seconds / plant.task.dt)):
        invalid = plant.step(target, feedforward)
        trace.append(plant.observe(previous, invalid, target))
        previous = np.asarray(trace[-1]["feet"])
        if invalid:
            break
    return longest(good(row, kinds) for row in trace) * plant.task.dt, trace
