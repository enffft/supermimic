"""CPU MuJoCo environment for the physical M1 ball teacher."""

from math import cos, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import mujoco
import numpy as np
import torch
from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg
from unisim.backend.base import TensorIOSpec

from supermimic.kinematics.rotations import matrix_from_quat, quat_apply, quat_apply_inverse
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_reference import WHEEL_NAMES
from supermimic.sugarv2.ball_task import JAW_LINKS, JAW_NAMES, JAW_TRAVEL
from supermimic.sugarv2.control import TCP_BODY, TCP_OFFSET

CONTACT_GROUPS = {
    "grasp_contacts": tuple(f"grasp_contacts_{link}_pad_found" for link in JAW_LINKS),
    "basket_support": ("basket_support_sphere_found",),
    "basket_collision": ("basket_collision_BASE_LINK_found",),
}
WHEEL_GEOMS = tuple(f"robot/{wheel}_FOOT_LINK_collision" for wheel in WHEEL_NAMES)
WHEEL_FIELDS = ("contact", "framepos", "framequat", "framelinvel", "frameangvel")
CONTACT_SLOTS = 4  # MuJoCo plane-cylinder collisions return at most three contacts.
FOLLOW_HOLD_CONSTRAINT = "m1_follow_hold"


def wheel_sensor_fragment(path):
    root = ElementTree.Element("mujoco")
    sensors = ElementTree.SubElement(root, "sensor")
    names = {field: tuple(f"m1_{wheel}_{field}" for wheel in WHEEL_NAMES) for field in WHEEL_FIELDS}
    for field, channels in names.items():
        for geom, name in zip(WHEEL_GEOMS, channels, strict=True):
            if field == "contact":
                # Slots carry contact-frame force and world-frame contact position.
                ElementTree.SubElement(
                    sensors, field, name=name, geom1=geom, geom2="terrain",
                    data="force pos", reduce="mindist", num=str(CONTACT_SLOTS),
                )
            else:
                ElementTree.SubElement(sensors, field, name=name, objtype="geom", objname=geom)
    ElementTree.ElementTree(root).write(path)
    return names


def follow_hold_fragment(path):
    root = ElementTree.Element("mujoco")
    equality = ElementTree.SubElement(root, "equality")
    ElementTree.SubElement(
        equality, "connect", name=FOLLOW_HOLD_CONSTRAINT, body1=f"robot/{TCP_BODY}",
        body2="ball/ball", anchor="0 0 0", active="false", solref="0.015 1",
    )
    ElementTree.ElementTree(root).write(path)


class Entity:
    def __init__(self, env, model, body, joint_names=()):
        self.env = env
        joint = model.body(body).jntadr[0]
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Expected a free joint on {body}")
        self.qadr = model.jnt_qposadr[joint]
        self.vadr = model.jnt_dofadr[joint]
        self.joint_names = tuple(joint_names)
        joints = [model.joint(f"robot/{name}").id for name in joint_names]
        self.joint_q = torch.as_tensor(model.jnt_qposadr[joints], dtype=torch.long)
        self.joint_v = torch.as_tensor(model.jnt_dofadr[joints], dtype=torch.long)
        self.body_names = (TCP_BODY,) if joints else ()
        self.data = SimpleNamespace()

    def find_joints(self, names, *, preserve_order):
        if not preserve_order:
            raise ValueError("Ball policy requires a fixed joint order")
        return [self.joint_names.index(name) for name in names], names

    def write_root_state_to_sim(self, state, env_ids):
        qadr, vadr = self.qadr, self.vadr
        self.env.reset_qpos[env_ids, qadr:qadr + 7] = state[:, :7]
        self.env.reset_qvel[env_ids, vadr:vadr + 3] = state[:, 7:10]
        self.env.reset_qvel[env_ids, vadr + 3:vadr + 6] = quat_apply_inverse(state[:, 3:7], state[:, 10:13])

    def write_joint_state_to_sim(self, pos, vel, *, joint_ids, env_ids):
        self.env.reset_qpos[env_ids[:, None], self.joint_q[joint_ids]] = pos
        self.env.reset_qvel[env_ids[:, None], self.joint_v[joint_ids]] = vel

    def refresh(self, qpos, qvel):
        qadr, vadr = self.qadr, self.vadr
        self.data.root_link_pos_w = qpos[:, qadr:qadr + 3]
        quat = qpos[:, qadr + 3:qadr + 7]
        self.data.root_link_quat_w = quat
        self.data.root_link_lin_vel_w = qvel[:, vadr:vadr + 3]
        self.data.root_link_ang_vel_w = quat_apply(quat, qvel[:, vadr + 3:vadr + 6])
        self.data.joint_pos = qpos[:, self.joint_q]
        self.data.joint_vel = qvel[:, self.joint_v]


class UniLabBallEnv:
    """Run the shared packed CPU physics step and dispatch task callbacks."""

    def __init__(self, task, scene_file, cpu_ids, *, physical_step=None, after_reset=None, restore_dynamics=False):
        if task.device != "cpu":
            raise ValueError("UniLab ball collection requires CPU tensors")
        self.task = task
        self.physical_step = physical_step
        self.after_reset = after_reset
        self.device = "cpu"
        self.num_envs = task.count
        model = mujoco.MjModel.from_xml_path(str(scene_file))
        if physical_step is not None and model.neq:
            raise ValueError("Hierarchical ball training requires an equality-free physical scene")
        self.sim = SimpleNamespace(mj_model=model, data=SimpleNamespace(), model=SimpleNamespace(),
                                   expand_model_fields=self.expand_model_fields)
        self.decimation = round(.02 / model.opt.timestep)
        self.step_dt = self.decimation * model.opt.timestep
        if not np.isclose(self.step_dt, .02):
            raise ValueError("M1 checkpoints require a 50 Hz control rate")
        names = M1_JOINTS + JAW_NAMES
        robot = Entity(self, model, "robot/BASE_LINK", names)
        ball = Entity(self, model, "ball/ball")
        self.scene = {"robot": robot, "ball": ball}
        self.scene.update({name: SimpleNamespace(data=SimpleNamespace()) for name in CONTACT_GROUPS})
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.reset_terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        actions = torch.zeros(self.num_envs, len(M1_JOINTS) + 1)
        self.action_manager = SimpleNamespace(action=actions, prev_action=actions.clone())
        self.qpos0 = torch.tensor(model.qpos0, dtype=torch.float32)
        self.reset_qpos = self.qpos0.repeat(self.num_envs, 1)
        self.reset_qvel = torch.zeros(self.num_envs, model.nv)
        self.rows = torch.arange(self.num_envs)
        self.steps_max = int(task.length.max())
        joint_ids = [model.joint(f"robot/{name}").id for name in names]
        self.actuators = [np.flatnonzero(model.actuator_trnid[:, 0] == i).item() for i in joint_ids]
        if set(self.actuators) != set(range(model.nu)):
            raise ValueError("Scene actuators differ from the M1 teacher motor contract")
        self.ctrl = torch.zeros(self.num_envs, model.nu)
        self.center = torch.tensor(task.center)
        self.scale = torch.tensor(task.scales)
        limits = torch.tensor(model.jnt_range[joint_ids[:len(M1_JOINTS)]], dtype=torch.float32)
        limited = torch.as_tensor(model.jnt_limited[joint_ids[:len(M1_JOINTS)]] != 0)
        self.lower = torch.where(limited, limits[:, 0], -torch.inf)
        self.upper = torch.where(limited, limits[:, 1], torch.inf)
        self.wheel_sensors = {}
        self.follow_active = None
        follow_hold = getattr(task, "follow_hold", False)
        with TemporaryDirectory(prefix="m1_scene_fragments_") as directory:
            fragments = []
            if getattr(task, "contact_gait", False):
                self.configure_wheels(model)
                fragment = Path(directory) / "wheel_sensors.xml"
                self.wheel_sensors = wheel_sensor_fragment(fragment)
                fragments.append(str(fragment))
            if follow_hold:
                if not np.allclose(model.geom("ball/sphere").pos, 0.0):
                    raise ValueError("Follow hold requires the sphere centered at the ball body origin")
                fragment = Path(directory) / "follow_hold.xml"
                follow_hold_fragment(fragment)
                fragments.append(str(fragment))
            scene = SceneCfg(model_file=str(scene_file), fragment_files=fragments)
            self.backend = create_backend(
                "mujoco", scene, self.num_envs, model.opt.timestep, base_name="robot/BASE_LINK",
                cpu_ids=cpu_ids, body_state_required=True,
                tracked_body_names=("robot/BASE_LINK", f"robot/{TCP_BODY}"),
            )
        try:
            self.backend.materialize()
            if follow_hold:
                compiled = self.backend._model
                eq = compiled.equality(FOLLOW_HOLD_CONSTRAINT).id
                self.expand_model_fields(("eq_data",))
                self.follow_active = self.sim.data.eq_active[:, eq]
                self.follow_anchor = self.sim.model.eq_data[:, eq, :3]
                self.sim.model.eq_data[:, eq, 3:6] = 0.0
                self.follow_active.zero_()
                self.tcp_offset = self.follow_anchor.new_tensor(TCP_OFFSET)
            sensors = (*CONTACT_GROUPS.values(), *self.wheel_sensors.values())
            self.io = self.backend.bind_host_bridge_io(TensorIOSpec(
                state_fields=("qpos", "qvel"),
                sensor_names=tuple(sensor for group in sensors for sensor in group),
                body_names=(f"robot/{TCP_BODY}",), body_fields=("pos_w", "quat_w"), device="cpu",
            ))
            self.dynamics = {}
            if restore_dynamics:
                # UniSim 2.7 does not expose these channels in its packed I/O.
                # The MJBatch bindings are synchronized by the same native step.
                self.dynamics = {
                    "ctrl": torch.from_numpy(self.backend._ctrl_view),
                    "qacc_warmstart": torch.from_numpy(self.backend._warm_view),
                    "act": torch.from_numpy(self.backend._act_view),
                }
        except BaseException:
            self.backend.close()
            raise

    def configure_wheels(self, model):
        floor = model.geom("terrain")
        body = floor.bodyid.item()
        if (
            floor.type.item() != mujoco.mjtGeom.mjGEOM_PLANE
            or model.body_parentid[body] != 0
            or model.body_jntnum[body]
            or model.body_mocapid[body] != -1
        ):
            raise ValueError("M1 wheel measurements require the static terrain plane")
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        if not np.allclose(data.geom_xmat[floor.id].reshape(3, 3)[:, 2], (0.0, 0.0, 1.0)):
            raise ValueError("M1 wheel measurements require a horizontal terrain plane")
        self.floor_height = float(data.geom_xpos[floor.id, 2])
        geom_ids = [model.geom(geom).id for geom in WHEEL_GEOMS]
        if not (model.geom_type[geom_ids] == mujoco.mjtGeom.mjGEOM_CYLINDER).all():
            raise ValueError("M1 wheel clearance requires cylindrical collision geoms")
        sizes = torch.tensor(model.geom_size[geom_ids, :2], dtype=torch.float32)
        self.wheel_radius, self.wheel_half_width = sizes.unbind(-1)

    def wheel_state(self):
        """Read actual loads, cylinder clearances, and load-weighted tread slip."""
        contacts, center, quat, linear, angular = (
            torch.stack([self.packet[name] for name in names], dim=1)
            for names in self.wheel_sensors.values()
        )
        contacts = contacts.reshape(self.num_envs, len(WHEEL_GEOMS), CONTACT_SLOTS, 6)
        # The contact basis starts with the unsigned compressive normal.
        # All selected contacts are with the horizontal floor, so this is Fz.
        load = contacts[..., 0].clamp_min(0.0)
        axis = matrix_from_quat(quat)[..., :, 2]
        vertical = axis[..., 2].abs()
        depth = self.wheel_radius * (1.0 - vertical.square()).clamp_min(0.0).sqrt()
        depth += self.wheel_half_width * vertical
        clearance = center[..., 2] - self.floor_height - depth
        lateral = torch.nn.functional.normalize(axis[..., :2], dim=-1)
        offset = contacts[..., 3:6] - center.unsqueeze(2)
        material = linear.unsqueeze(2) + torch.linalg.cross(angular.unsqueeze(2), offset)
        slip = (material[..., :2] * lateral.unsqueeze(2)).sum(-1).abs()
        normal_force = load.sum(-1)
        loaded_slip = (load * slip).sum(dim=(1, 2)) / normal_force.sum(-1).clamp_min(1e-6)
        return normal_force, clearance, loaded_slip

    def expand_model_fields(self, fields):
        if fields != ("eq_data",):
            raise ValueError("The M1 hold constraint only mutates equality anchors")
        # UniSim 2.7's public CPU API has no equality buffer access. Keep
        # the native mjbatch binding for per-world anchor/activity here.
        pool = self.backend._pool
        self.sim.model.eq_data = torch.from_numpy(pool.expand("eq_data"))
        self.sim.data.eq_active = torch.from_numpy(pool.bind("eq_active")).view(torch.bool)

    def set_follow_hold(self, active, engage, ball_in_tcp):
        # Connect the sphere's body origin to its current tool-frame point.
        # The native constraint applies reaction forces without overwriting ball state.
        anchor = self.tcp_offset + ball_in_tcp.to(self.follow_anchor.dtype)
        self.follow_anchor.copy_(torch.where(engage[:, None], anchor, self.follow_anchor))
        self.follow_active.copy_(active)

    def refresh(self):
        packet = self.io.read_state_sensors()
        self.packet = packet
        self.sim.data.qpos = packet["qpos"]
        self.sim.data.qvel = packet["qvel"]
        for name in ("robot", "ball"):
            self.scene[name].refresh(packet["qpos"], packet["qvel"])
        pose = self.io.get_body_pose_views()
        self.scene["robot"].data.body_link_pos_w = pose.pos_w
        self.scene["robot"].data.body_link_quat_w = pose.quat_w
        for name, sensors in CONTACT_GROUPS.items():
            self.scene[name].data.found = torch.cat([packet[sensor] for sensor in sensors], dim=1)

    def reset(self, env_ids=None):
        ids = self.rows if env_ids is None else env_ids
        if self.follow_active is not None:
            self.follow_active[ids] = False
        self.reset_qpos[ids] = self.qpos0
        self.reset_qvel[ids] = 0.
        self.episode_length_buf[ids] = 0
        self.reset_terminated[ids] = False
        self.action_manager.action[ids] = 0.
        self.action_manager.prev_action[ids] = 0.
        self.task.reset_reference(self, ids)
        self.backend.set_state_tensor(ids, self.reset_qpos[ids], self.reset_qvel[ids])
        if self.after_reset is not None:
            self.after_reset(self, ids)
        self.refresh()

    def step(self, action, *, jaw_target=None):
        manager = self.action_manager
        manager.prev_action.copy_(manager.action)
        manager.action.copy_(action)
        joint = (self.center + self.scale * action[:, :-1].clamp(-1., 1.)).clamp(self.lower, self.upper)
        if jaw_target is None:
            jaw_target = (action[:, -1].clamp(-1., 1.) + 1.) * (.5 * JAW_TRAVEL)
        self.ctrl[:, self.actuators[:-2]] = joint
        self.ctrl[:, self.actuators[-2:]] = jaw_target[:, None].expand(-1, 2)
        self.io.write_control(self.ctrl)
        self.io.step(nsteps=self.decimation)
        self.refresh()
        self.episode_length_buf += 1
        robot = self.scene["robot"].data
        tilt = 2. * robot.root_link_quat_w[:, 1:3].square().sum(-1)
        fallen = (robot.root_link_pos_w[:, 2] < .23) | (tilt > 1. - cos(pi / 4.))
        if self.physical_step is not None:
            reward, self.reset_terminated, timeout, info = self.physical_step(self, fallen)
            return {}, reward, self.reset_terminated, timeout, info
        drop = self.task.drop_terminal(self)
        self.reset_terminated = drop | fallen
        timeout = self.task.clip_end(self) | (self.episode_length_buf >= self.steps_max)
        reward = self.task.reward(self)
        return {}, reward, self.reset_terminated, timeout, {}

    def close(self):
        self.backend.close()
