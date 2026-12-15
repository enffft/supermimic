"""Reuse the PPO scene and standing reset, with a separate physical rollout state."""

import mujoco as mj
import numpy as np

from .. import ppo_dual_head as ppo
from ..brace_plant import Plant
from ..configuration_bank import TaskKey
from ..scene import GROUND, WALL

UP = np.array([0.0, 0.0, 1.0])


class ContactPlant(Plant):
    def __init__(self, env):
        super().__init__(env)
        self.dt = self.task.dt
        self.physics = self.task.cfg["mani"]
        self.command_limits = np.stack((self.task.targets.lower, self.task.targets.upper), axis=1)
        # The native PD arrays use actuator order, while IK and QP use joint order.
        m = self.model
        if not (
            np.array_equal(self.order, m.actuator_trnid[:, 0] - 1)
            and m.actuator_forcelimited.all()
            and (m.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE).all()
            and (m.actuator_biasprm[:, 0] == 0).all()
            and (m.actuator_gear[:, 0] == 1).all()
        ):
            raise ValueError("Expected native affine Go2 PD actuators")
        self.kd = -m.actuator_biasprm[np.argsort(self.order), 2].copy()
        self.clearance_geoms = [
            i
            for i in range(m.ngeom)
            if (m.geom_contype[i] or m.geom_conaffinity[i])
            and "collision" in m.geom(i).name
            and ("Head" in m.geom(i).name or "calf" in m.geom(i).name)
        ]
        for index in range(m.npair):
            a, b = m.pair_geom1[index], m.pair_geom2[index]
            if self.wall in (a, b) and (a in self.foot[:2] or b in self.foot[:2]):
                self.friction[WALL] = min(m.pair_friction[index, :2])
        reset = self.task.pose_state()[0].cpu().numpy().astype(float)
        self.start = reset[:19]
        if np.any(reset[19:]):
            raise ValueError("Contact planning starts from the stationary Mani standing Reset")
        self.bank_pose = self.task.bank.qpos[0].cpu().numpy().astype(float)
        self.foot_index = {geom: i for i, geom in enumerate(self.foot)}

    def kinds(self, normals, mask):
        wall = np.isclose(normals @ self.normal, 1.0)
        ground = np.isclose(normals @ UP, 1.0)
        if np.any(mask & ~(wall | ground)):
            raise ValueError("Normal does not match a surface in this scene")
        return np.where(mask, np.where(wall, WALL, GROUND), 0)

    def clearance(self):
        return min(
            mj.mj_geomDistance(self.model, self.data, geom, surface, 1.0, None)
            for geom in self.clearance_geoms
            for surface in (self.ground, self.wall)
        )

    def head_wall_gap(self):
        return min(
            mj.mj_geomDistance(self.model, self.data, geom, self.wall, 1.0, None)
            for geom in self.clearance_geoms
            if "Head" in self.model.geom(geom).name
        )

    def contact_forces(self):
        forces = np.zeros((2, 4, 3))
        local = np.zeros(6)
        surfaces = {self.ground: 0, self.wall: 1}
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if a in self.foot_index:
                a, b = b, a
                sign = -1
            else:
                sign = 1
            if a in surfaces and b in self.foot_index:
                mj.mj_contactForce(self.model, self.data, index, local)
                forces[surfaces[a], self.foot_index[b]] += (
                    sign * contact.frame.reshape(3, 3).T @ local[:3]
                )
        return forces

    def stable(self, row):
        return bool(
            all(row["loaded"])
            and min(row["force_ground"][2:]) > 0.1
            and not row["pairs"]
            and max(row["slip"]) < self.physics["maximum_slip_speed"]
            and row["base_speed"] < self.physics["maximum_base_speed"]
            and row["angular_speed"] < self.physics["maximum_angular_speed"]
        )


def build_plant(*, seed=2026, visual=False):
    cfg = ppo.settings()
    ppo.configure_independent_mani(cfg, "full")
    cfg["seed"] = seed
    env = ppo.build_env(
        cfg,
        backend="mujoco",
        num_envs=1,
        visual=visual,
        reset=0,
        key=TaskKey(90, 0.75, 0.0, "FL"),
    )
    return env, ContactPlant(env)
