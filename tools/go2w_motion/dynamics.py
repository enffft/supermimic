"""Rigid-body and armature dynamics from the authoritative Go2W MJCF."""

from importlib.metadata import version
from time import perf_counter

import mujoco
import numpy as np

from . import MODEL
from .kinematics import Robot


class MujocoDynamics:
    name = "mujoco"
    version = mujoco.__version__

    def __init__(self, robot):
        self.robot = robot
        self.model, self.data = robot.model, robot.data
        m = self.model
        self.order = np.r_[np.arange(m.nv)[robot.root_qvel], robot.qvel]
        if m.nv != 22 or len(set(self.order)) != m.nv:
            raise ValueError("Expected one free joint and sixteen named actuated hinges")
        self.armature = m.dof_armature.copy()
        self.force = np.empty(m.nv)
        self.jacobian = np.empty((3, m.nv))

    def frame(
        self, pos, quat, q, linear, angular, qd, linear_acc, angular_acc, qdd, points, active
    ):
        r, d = self.robot, self.data
        r.set_pose(pos, quat, q[:12], q[12:])
        rotation = d.xmat[r.base].reshape(3, 3)
        d.qvel[r.root_qvel] = np.r_[linear, rotation.T @ angular]
        d.qvel[r.qvel] = qd
        d.qacc[r.root_qvel] = np.r_[linear_acc, rotation.T @ angular_acc]
        d.qacc[r.qvel] = qdd
        mujoco.mj_comVel(self.model, d)
        # mj_rne evaluates the rigid-body demand and excludes dof_armature.
        mujoco.mj_rne(self.model, d, 1, self.force)
        result = (self.force + self.armature * d.qacc)[self.order]
        result[3:6] = rotation @ result[3:6]
        rnea_seconds = perf_counter()
        jac = np.zeros((4, 3, 22))
        for wheel in np.flatnonzero(active):
            mujoco.mj_jac(
                self.model, d, self.jacobian, None, points[wheel], int(r.wheel_bodies[wheel])
            )
            jac[wheel] = self.jacobian[:, self.order]
        jac[:, :, 3:6] = jac[:, :, 3:6] @ rotation.T
        return result, jac, rnea_seconds


class PinocchioDynamics:
    name = "pinocchio"

    def __init__(self, robot):
        import pinocchio as pin

        self.pin = pin
        self.version = version("pin")
        self.robot = robot
        self.model = m = pin.buildModelFromMJCF(str(MODEL))
        self.data = m.createData()
        root_joint = robot.model.body_jntadr[robot.base]
        self.root = m.getJointId(robot.model.joint(root_joint).name)
        ids = [m.getJointId(name) for name in robot.joint_names]
        if m.nv != 22 or self.root == m.njoints or m.joints[self.root].nq != 7:
            raise ValueError("Pinocchio model has an unexpected free joint")
        if any(index == m.njoints or m.joints[index].nv != 1 for index in ids):
            raise ValueError("Pinocchio joint mapping differs from the MJCF")
        root = m.joints[self.root]
        self.root_q = slice(root.idx_q, root.idx_q + root.nq)
        self.root_v = slice(root.idx_v, root.idx_v + root.nv)
        self.q_index = [(m.joints[index].idx_q, m.joints[index].nq) for index in ids]
        self.v_index = np.array([m.joints[index].idx_v for index in ids])
        self.order = np.r_[np.arange(m.nv)[self.root_v], self.v_index]
        self.wheels = [
            m.getFrameId(robot.model.body(body).name, pin.FrameType.BODY)
            for body in robot.wheel_bodies
        ]
        if any(frame == m.nframes for frame in self.wheels):
            raise ValueError("Pinocchio mesh carrier frames differ from the MJCF")
        expected_armature = np.r_[
            robot.model.dof_armature[robot.root_qvel], robot.model.dof_armature[robot.qvel]
        ]
        if not np.allclose(m.armature[self.order], expected_armature, atol=1e-12):
            raise ValueError("Pinocchio MJCF armature differs")
        if not np.isclose(pin.computeTotalMass(m), robot.model.body_mass.sum(), atol=1e-10):
            raise ValueError("Pinocchio MJCF total mass differs")
        self.q = pin.neutral(m)
        self.v = np.zeros(m.nv)
        self.a = np.zeros(m.nv)
        self.rotation = np.empty((3, 3))

    def frame(
        self, pos, quat, q, linear, angular, qd, linear_acc, angular_acc, qdd, points, active
    ):
        p, m, d = self.pin, self.model, self.data
        self.q[self.root_q] = np.r_[pos, quat[1:], quat[0]]
        for angle, (index, size) in zip(q, self.q_index):
            if size == 1:
                self.q[index] = angle
            elif size == 2:
                self.q[index : index + 2] = np.cos(angle), np.sin(angle)
            else:
                raise ValueError("Unsupported Pinocchio hinge representation")
        mujoco.mju_quat2Mat(self.rotation.ravel(), quat)
        r = self.rotation
        local_v, local_w = r.T @ linear, r.T @ angular
        self.v[self.root_v] = np.r_[local_v, local_w]
        self.a[self.root_v] = np.r_[
            r.T @ linear_acc - np.cross(local_w, local_v), r.T @ angular_acc
        ]
        self.v[self.v_index], self.a[self.v_index] = qd, qdd
        # The Pinocchio RNEA already includes the loaded armature.
        result = p.rnea(m, d, self.q, self.v, self.a)[self.order]
        result[:3] = r @ result[:3]
        result[3:6] = r @ result[3:6]
        rnea_seconds = perf_counter()
        jac = np.zeros((4, 3, 22))
        if active.any():
            p.computeJointJacobians(m, d, self.q)
            for wheel in np.flatnonzero(active):
                fid = self.wheels[wheel]
                placement = p.updateFramePlacement(m, d, fid)
                body_jac = p.getFrameJacobian(m, d, fid, p.LOCAL_WORLD_ALIGNED)[:, self.order]
                offset = points[wheel] - placement.translation
                jac[wheel] = body_jac[:3] + np.cross(body_jac[3:].T, offset).T
            jac[:, :, :3] = jac[:, :, :3] @ r.T
            jac[:, :, 3:6] = jac[:, :, 3:6] @ r.T
        return result, jac, rnea_seconds


def backend(name, robot=None):
    # Auto follows the single-core benchmark documented with the offline tools.
    robot = Robot() if robot is None else robot
    return {"auto": MujocoDynamics, "mujoco": MujocoDynamics, "pinocchio": PinocchioDynamics}[name](
        robot
    )
