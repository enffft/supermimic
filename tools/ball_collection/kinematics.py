"""Analytical wheel-leg IK and warm-started Jacobian IK for Piper tools."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from tools.motion_generation.m1_kinematics import URDFModel

from .robot_description import robot_description
from .scene import UP, load_mesh, mesh_path, origin


def leg_chain_offsets(urdf, spec):
    joints = [[urdf.joints[name] for name in spec.leg_joints[i:i + 3]] + [urdf.joints[wheel]]
              for i, wheel in zip(range(0, 12, 3), spec.wheel_joints, strict=True)]
    offsets = np.array([[j.origin_xyz for j in chain] for chain in joints])
    axes = np.array([[j.axis for j in chain] for chain in joints])
    rotations = np.array([[j.origin_rotation for j in chain] for chain in joints])
    direct = all([joint.parent for joint in chain] == [spec.base_link, *(j.child for j in chain[:-1])]
                 and chain[-1].child == link for chain, link in zip(joints, spec.wheel_links, strict=True))
    if not (direct and np.allclose(axes, [[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
            and np.allclose(rotations, np.eye(3))
            and np.allclose(offsets[:, 1, 2], 0) and np.allclose(offsets[:, 2:, 0], 0)):
        raise ValueError(f"{spec.name} URDF does not match the analytical leg chain")
    return offsets


class LegIK:
    """Wheel-leg X/Y/Y chain with an optional hip-x offset and signed knee branch."""

    def __init__(self, urdf, spec=None):
        spec = self.spec = spec or robot_description()
        offsets = leg_chain_offsets(urdf, spec)
        self.abad_origin = offsets[:, 0]
        self.hip_x = offsets[:, 1, 0]
        self.lateral = offsets[:, 1:, 1].sum(axis=1)
        self.upper, self.lower = -offsets[:, 2:, 2].T
        self.knee_sign = np.sign(np.asarray(spec.home_leg).reshape(4, 3)[:, 2])
        self.limits = np.stack(urdf.joint_limits(spec.leg_joints), axis=-1).reshape(4, 3, 2)
        home = dict(zip(spec.leg_joints, spec.home_leg))
        self.stand_xy = np.array([urdf.link_position(link, home)[:2] for link in spec.wheel_links])
        xml = ET.parse(spec.urdf).getroot()
        cylinders = [xml.find(f"./link[@name='{name}']/collision") for name in spec.wheel_links]
        self.radius = np.array([float(c.find("geometry/cylinder").get("radius")) for c in cylinders])
        self.halfwidth = np.array([float(c.find("geometry/cylinder").get("length")) / 2 for c in cylinders])
        self.axial_offset = np.array([origin(c)[0][1] for c in cylinders])

    def inverse(self, local):
        x, y, z = np.moveaxis(local - self.abad_origin, -1, 0)
        x = x - self.hip_x
        sagittal_sq = y * y + z * z - self.lateral**2
        sagittal_z = -np.sqrt(np.maximum(sagittal_sq, 0.))
        abad = np.arctan2(z, y) - np.arctan2(sagittal_z, self.lateral)
        abad = (abad + np.pi) % (2 * np.pi) - np.pi
        cosine = (x * x + sagittal_sq - self.upper**2 - self.lower**2) / (2 * self.upper * self.lower)
        knee = self.knee_sign * np.arccos(np.clip(cosine, -1, 1))
        hip = np.arctan2(-x, -sagittal_z) - np.arctan2(self.lower * np.sin(knee),
                                                     self.upper + self.lower * np.cos(knee))
        q = np.stack([abad, hip, knee], axis=-1)
        valid = ((sagittal_sq > 0) & (np.abs(cosine) <= 1)
                 & np.all((q >= self.limits[..., 0]) & (q <= self.limits[..., 1]), axis=-1))
        return q, valid

    def arm_to_contact(self, axis):
        """Exact support of the URDF offset cylinder, including tilt and tread width."""
        vertical = axis[..., 2]
        radial = -UP + vertical[..., None] * axis
        radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
        # The lowest rim switches sides at zero tilt. Use a 0.2 degree blend
        # for rolling velocity there, while keeping the exact height below.
        axial = self.axial_offset - self.halfwidth * np.clip(vertical / .0035, -1, 1)
        return radial * self.radius[..., None] + axis * axial[..., None]

    def depth(self, axis):
        vertical = axis[..., 2]
        return (self.radius * np.sqrt(np.maximum(0, 1 - vertical**2))
                - self.axial_offset * vertical + self.halfwidth * np.abs(vertical))

    @staticmethod
    def axis(rotation, q):
        abad = q[..., 0]
        local = np.stack([np.zeros_like(abad), np.cos(abad), np.sin(abad)], axis=-1)
        return np.einsum("...ij,...kj->...ki", rotation, local)

    def targets(self, base, rotation, yaw, floor):
        heading = Rotation.from_euler("z", yaw).as_matrix().reshape(-1, 3, 3)[:, :2, :2]
        wheel_xy = base[:, None, :2] + np.einsum("tij,kj->tki", heading, self.stand_xy)
        centers, q, valid = self.targets_from_wheel_xy(base, rotation, wheel_xy, np.zeros(wheel_xy.shape[:-1]), floor)
        if not valid.all():
            frame, leg = np.argwhere(~valid)[0]
            raise ValueError(f"Wheel center outside {self.spec.name} workspace at frame {frame}, wheel {self.spec.wheel_links[leg]}")
        return centers, q

    def targets_from_wheel_xy(self, base, rotation, wheel_xy, clearance, floor, iterations=8):
        """Fit the tilted cylindrical tread to the specified clearance, in metres."""
        offset = np.empty((*wheel_xy.shape[:-1], 3))
        offset[..., :2] = wheel_xy - base[..., None, :2]
        ground_offset = floor + clearance - base[..., None, 2]
        offset[..., 2] = ground_offset + self.radius
        for _ in range(iterations):
            q, _ = self.inverse(np.einsum("...ji,...kj->...ki", rotation, offset))
            offset[..., 2] = ground_offset + self.depth(self.axis(rotation, q))
        q, valid = self.inverse(np.einsum("...ji,...kj->...ki", rotation, offset))
        return base[..., None, :] + offset, q.reshape(*q.shape[:-2], 12), valid


def inner_pad_midpoint(mesh, sign):
    """Midpoint of the main flat, inward-facing CAD pad in the jaw link frame."""
    mesh = mesh.copy()
    mesh.merge_vertices()
    pads = [faces for faces in mesh.facets
            if mesh.face_normals[faces[0], 2] > .999
            and np.allclose(mesh.triangles[faces, :, 2], -.002, atol=1e-5)
            and np.min(sign * mesh.triangles[faces, :, 1]) > .030]
    if not pads:
        raise ValueError("The Piper-X jaw mesh has no matching inner pad face")
    faces = max(pads, key=lambda indices: mesh.area_faces[indices].sum())
    points = mesh.triangles[faces].reshape(-1, 3)
    midpoint = (points.min(axis=0) + points.max(axis=0)) / 2
    _, distance, _ = trimesh.proximity.closest_point_naive(mesh.submesh([faces], append=True), midpoint[None])
    if distance[0] > 1e-5:
        raise ValueError("The measured Piper-X pad midpoint is outside the pad surface")
    return midpoint


class ArmIK:
    def __init__(self, robot, *, grasp_center="legacy_tcp", grasp_center_offset_tool_m=None):
        self.robot = robot
        spec = robot.spec
        m = robot.model
        self.data = mj.MjData(m)
        self.dofs = np.array([m.joint(name).dofadr[0] for name in spec.arm_joints])
        self.lower, self.upper = m.jnt_range[[m.joint(name).id for name in spec.arm_joints]].T
        self.data.qpos[3] = 1
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros_like(self.jacp)
        # Keep the original command TCP and measure the pad center separately.
        # The URDF fixes both jaw origins at the same tool-frame point. The
        # replay model slides them symmetrically along the tool x axis.
        xml = ET.parse(spec.urdf).getroot()
        if not spec.m1:
            self.configure_pads(xml, spec)
            return
        legacy_pads, measured_pads = [], []
        self.pad_geometry = []
        self.inner_pad_points = []
        for i, link in enumerate(spec.finger_links):
            v = xml.find(f"./link[@name='{link}']/visual")
            mesh = load_mesh(mesh_path(v.find("geometry/mesh")))
            sign = -1 if i == 0 else 1
            distal = mesh.vertices[:, 1] * sign
            tip = distal.max()
            legacy_pad = np.array([-.016, sign * (tip - .0445), -.002])
            joint = xml.find(f"./joint[@name='piper_x_joint{i + 7}']")
            pos, rot = origin(joint)
            legacy_pads.append(pos + rot.apply(legacy_pad))
            midpoint = inner_pad_midpoint(mesh, sign)
            measured_pads.append(pos + rot.apply(midpoint))
            self.inner_pad_points.append(midpoint)
            self.pad_geometry.append((mesh, pos, rot, sign))
        legacy_pads = np.asarray(legacy_pads)
        measured_pads = np.asarray(measured_pads)
        self.control_tcp = legacy_pads.mean(axis=0)
        self.pad_midpoint = measured_pads.mean(axis=0)
        self.jaw_bodies = [m.body(link).id for link in spec.finger_links]
        if grasp_center not in ("legacy_tcp", "pad_midpoint"):
            raise ValueError(f"Unknown Piper-X grasp_center {grasp_center!r}")
        self.pads = measured_pads if grasp_center == "pad_midpoint" else legacy_pads
        self.tcp = self.pads.mean(axis=0)
        self.neutral_gap = self.pads[1, 0] - self.pads[0, 0]
        if grasp_center_offset_tool_m is not None:
            offset = np.asarray(grasp_center_offset_tool_m, dtype=float)
            if grasp_center != "pad_midpoint" or offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError("grasp_center_offset_tool_m requires pad_midpoint and three finite coordinates")
            self.tcp += offset

    def configure_pads(self, xml, spec):
        self.inner_pad_points = np.asarray(spec.pad_points)
        self.jaw_bodies = self.robot.fingers
        self.pad_geometry = []
        self.pads = []
        for name, link, point in zip(spec.finger_joints, spec.finger_links, self.inner_pad_points):
            joint = xml.find(f"./joint[@name='{name}']")
            position, rotation = origin(joint)
            axis = rotation.apply(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            collision = xml.find(f"./link[@name='{link}']/collision/geometry/mesh")
            mesh = load_mesh(mesh_path(collision, spec.urdf))
            self.pad_geometry.append((mesh, position, rotation, axis))
            self.pads.append(position + rotation.apply(point))
        self.pads = np.asarray(self.pads)
        self.tcp = self.pad_midpoint = self.pads.mean(axis=0)
        self.control_tcp = np.asarray(spec.control_tcp)
        self.neutral_gap = np.linalg.norm(self.pads[1] - self.pads[0])

    def measured_pad_center(self, data):
        """Read the center between the two actual pad surfaces after jaw FK."""
        rotations = data.xmat[self.jaw_bodies].reshape(2, 3, 3)
        return (data.xpos[self.jaw_bodies] + np.einsum("nij,nj->ni", rotations, self.inner_pad_points)).mean(axis=0)

    def jaw_displacement(self, axis, slide):
        return [axis * slide, 0, 0] if self.robot.spec.m1 else axis * slide

    def grasp_jaw_floor_clearances(self, orientation, radius, slide):
        """Lowest jaw vertices when the selected TCP is on a floor-supported sphere."""
        return [float(radius + ((origin_pos + rotation.apply(mesh.vertices) + self.jaw_displacement(axis, slide)
                                 - self.tcp) @ orientation[2]).min())
                for mesh, origin_pos, rotation, axis in self.pad_geometry]

    def jaw_contacts(self, slide, center=None):
        """Closest points on the original jaw triangles, in the rigid tool frame."""
        center = self.tcp if center is None else center
        points, distances = [], []
        for jaw_slide, (mesh, origin_pos, origin_rot, axis) in zip(np.broadcast_to(slide, (2,)), self.pad_geometry):
            displacement = self.jaw_displacement(axis, jaw_slide)
            position = origin_pos + displacement
            # Preserve the legacy subtraction order at the calibrated grip.
            local = origin_rot.inv().apply(center - origin_pos - displacement)
            point, distance, _ = trimesh.proximity.closest_point_naive(mesh, local[None])
            points.append(position + origin_rot.apply(point[0]))
            distances.append(float(distance[0]))
        return np.asarray(points), distances

    def pad_surface_distances(self, slide):
        return self.jaw_contacts(slide)[1]

    def pose(self, data):
        rotation = data.xmat[self.robot.tool].reshape(3, 3).copy()
        return data.xpos[self.robot.tool] + rotation @ self.tcp, rotation

    def evaluate(self, q):
        d = self.data
        d.qpos[self.robot.arm] = q
        mj.mj_kinematics(self.robot.model, d)
        mj.mj_comPos(self.robot.model, d)
        return self.pose(d)

    def solve(self, position, rotation, seed, max_iterations=36, tolerance=2e-6):
        m, d = self.robot.model, self.data
        q = np.clip(seed, self.lower + 1e-6, self.upper - 1e-6)
        for _ in range(max_iterations):
            point, axes = self.evaluate(q)
            delta_pos = position - point
            delta_rot = Rotation.from_matrix(rotation @ axes.T).as_rotvec()
            if np.linalg.norm(delta_pos) < tolerance and np.linalg.norm(delta_rot) < 5 * tolerance:
                return q
            mj.mj_jac(m, d, self.jacp, self.jacr, point, self.robot.tool)
            jac = np.vstack([self.jacp[:, self.dofs], .22 * self.jacr[:, self.dofs]])
            error = np.r_[delta_pos, .22 * delta_rot]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
            q = np.clip(q + step / max(1., np.max(np.abs(step)) / .22),
                        self.lower + 1e-6, self.upper - 1e-6)
        raise ValueError(f"Piper TCP IK residual {np.linalg.norm(delta_pos):.4f} m / "
                         f"{np.linalg.norm(delta_rot):.4f} rad at {position.round(4)}")


def stand_pose(height, floor, spec=None):
    spec = spec or robot_description()
    urdf = URDFModel(spec.urdf, wheel_links=spec.wheel_links)
    legs = LegIK(urdf, spec)
    position = np.array([[0., 0., height]])
    _, q = legs.targets(position, np.eye(3)[None], np.zeros(1), floor)
    return q[0]
