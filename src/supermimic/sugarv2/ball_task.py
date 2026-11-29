"""Physical single-ball interaction for the frozen sampled M1 WBC."""

from dataclasses import dataclass
import json

import mujoco
import numpy as np
import torch
from torch.nn import functional as F
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from scipy.spatial.transform import Rotation

from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse
from supermimic.robots.mjlab_assets import _convert_visual_mesh
from supermimic.robots.spec import M1_ARM_JOINTS, M1_JOINTS, get_robot_spec
from supermimic.sugarv2 import ground_wbc
from supermimic.sugarv2.sampled_wbc import TCP_BODY, TCP_OFFSET, make_environment
from supermimic.sugarv2.student import privileged_features
from supermimic.sugarv2.wbc import commands_from_reference

JAW_NAMES = ("piper_x_joint7", "piper_x_joint8")
JAW_LINKS = ("piper_x_link7", "piper_x_link8")
JAW_TRAVEL = .05
GRASP_HOLD_FRAMES = 12
BASKET_POSITION = (0., -4., 0.)


@dataclass
class Reference:
    episode: str
    root: np.ndarray
    joints: np.ndarray
    velocities: np.ndarray
    tcp: np.ndarray
    command: np.ndarray
    ball: np.ndarray
    attached: np.ndarray
    grasp_frame: int
    release_frame: int


def load_references(dataset, window):
    refs = []
    for line in (dataset / "dataset_index.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["ball_count"] != 1:
            continue
        scene = json.loads((dataset / row["scene_path"]).read_text())
        origin = np.asarray(scene["basket_pose"][:3]) - BASKET_POSITION
        event, = row["operations"]
        grasp = event["grasp_start_frame"]
        first = max(0, grasp - 35)
        last = event["safe_lift_frame"] + 80 if window == "pickup" else event["settled_frame"] + 60
        with np.load(dataset / row["npz_path"], allow_pickle=False) as clip:
            selection = slice(first, last + 1)
            root = np.column_stack([clip[k][selection] for k in (
                "base_pos", "base_quat", "base_lin_vel", "base_ang_vel",
            )])
            root[:, :3] -= origin
            count = len(root)
            joints = np.column_stack((
                np.concatenate((clip["leg_q"][selection].reshape(count, 4, 3),
                                clip["wheel_q"][selection, :, None]), axis=-1).reshape(count, 16),
                clip["arm_q"][selection], clip["gripper_q"][selection],
            ))
            velocities = np.column_stack((
                np.concatenate((clip["leg_qd"][selection].reshape(count, 4, 3),
                                clip["wheel_qd"][selection, :, None]), axis=-1).reshape(count, 16),
                clip["arm_qd"][selection], np.zeros((count, 2)),
            ))
            command = commands_from_reference(clip)[selection][:, [0, 1, 2, 6, 7, 8, 9, 10, 11]].numpy()
            tcp = clip["ee_pose_reference_world"][selection, :3] - origin
            refs.append(Reference(
                row["episode_id"], root, joints, velocities, tcp, command,
                clip["ball_reference_positions"][selection, 0] - origin,
                clip["object_attached_reference"][selection, 0],
                grasp - first, event["release_frame"] - first,
            ))
        if not np.isclose(clip_dt := float(row["dt"]), .02):
            raise ValueError(f"Expected a 50 Hz reference, got dt={clip_dt}")
    if len(refs) < 3:
        raise ValueError("The pilot needs at least three independent single-ball scenes")
    return refs, scene


def ground_pickup_references(refs):
    """Keep the V3 ball locations and initialize a local, stationary pickup."""
    local = []
    for ref in refs:
        contact = ref.grasp_frame
        heading = Rotation.from_quat(ref.root[contact, 3:7], scalar_first=True).as_euler("zyx")[0]
        yaw = Rotation.from_euler("z", heading)
        rot = yaw * ground_wbc.BASE_ROTATION
        ball = ref.ball[contact].copy()
        root_position = ball - yaw.apply((.72, 0., 0.))
        root_position[2] = ground_wbc.HEIGHT_REFERENCE
        count = 236
        root = np.zeros((count, 13))
        root[:, :3] = root_position
        root[:, 3:7] = rot.as_quat(scalar_first=True)
        t = np.arange(count) * .02
        u = np.clip((t - .55) / .80, 0., 1.)
        v = np.clip((t - 2.13) / 1.25, 0., 1.)
        down = u*u*(3. - 2.*u)
        lift = v*v*(3. - 2.*v)
        tcp = np.tile(ball, (count, 1))
        # Compensate the observed approach error before closing. Lift follows
        # a short squeeze hold so the compliant pads can settle on the ball.
        tcp += down[:, None] * yaw.apply((-.015, 0., -.009))
        tcp[:, 2] += .054 * (1. - down) + .105 * lift
        command = np.zeros((count, 9))
        command[:, 3:6] = rot.inv().apply(tcp - root_position)
        command[:, 6:9] = np.gradient(command[:, 3:6], .02, axis=0)
        joints = np.tile((*ground_wbc.LEGS, *ground_wbc.ARM, JAW_TRAVEL, JAW_TRAVEL), (count, 1))
        # Geometry-only IK at the reset base height and original ground ball.
        floor_arm = np.array((.001640, 3.063560, -1.850985, -.549666, .001382, 3.092489))
        joints[:, 16:22] += down[:, None] * (floor_arm - ground_wbc.ARM)
        close = np.clip((t - 1.40) / .28, 0., 1.)
        joints[:, -2:] = (JAW_TRAVEL - .040 * close)[:, None]
        object_pos = np.tile(ball, (count, 1))
        object_pos[:, 2] += .105 * lift
        local.append(Reference(ref.episode, root, joints, np.zeros_like(joints), tcp, command,
                               object_pos, t >= 1.68, 70, count + 1))
    return local


def _ball_spec(radius, mass):
    spec = mujoco.MjSpec()
    ball = spec.worldbody.add_body(name="ball", pos=(4., 0., .2))
    ball.add_freejoint(name="free")
    ball.add_geom(name="sphere", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius, 0., 0.),
                  mass=mass, rgba=(.45, .87, .12, 1.), friction=(.8, .005, .0001),
                  contype=1, conaffinity=5)
    return spec


class BallTask:
    """One free sphere, two actuated jaws and reference-state episode resets."""

    def __init__(self, refs, scene, device, seed, num_envs, *, deterministic=False, ground=False):
        self.device = device
        self.count = num_envs
        self.deterministic = deterministic
        self.ground = ground
        self.rng = torch.Generator(device=device).manual_seed(seed + 1)
        self.scene = scene
        self.refs = refs
        self.radius = float(scene["balls"][0]["radius"])
        self.basket = torch.tensor(BASKET_POSITION, device=device)
        self.half = torch.tensor(scene["basket_inner_size"], device=device) / 2.
        self.top = float(scene["basket_height"])
        self.thickness = float(scene["basket_thickness"])
        self.length = torch.tensor([len(r.root) for r in refs], device=device)
        self.grasp_frame = torch.tensor([r.grasp_frame for r in refs], device=device)
        self.release_frame = torch.tensor([r.release_frame for r in refs], device=device)
        self.clip_id = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.start = torch.zeros_like(self.clip_id)
        self.jitter = torch.zeros(num_envs, 3, device=device)
        self.hold = torch.zeros_like(self.clip_id)
        self.ever_grasped = torch.zeros_like(self.clip_id, dtype=torch.bool)
        self.settle = torch.zeros_like(self.clip_id)
        self.ever_placed = torch.zeros_like(self.ever_grasped)
        self.grasp_event = torch.zeros_like(self.ever_grasped)
        self.place_event = torch.zeros_like(self.ever_grasped)
        self.step_contact = torch.zeros_like(self.ever_grasped)
        self.distance = torch.zeros(num_envs, device=device)
        self.received_reward = torch.zeros_like(self.distance)
        self.filtered_command = torch.zeros(num_envs, 10, device=device)
        self.data = {}
        width = max(len(r.root) for r in refs)
        for key in ("root", "joints", "velocities", "tcp", "command", "ball", "attached"):
            blocks = []
            for reference in refs:
                values = getattr(reference, key)
                blocks.append(values[np.minimum(np.arange(width), len(values) - 1)])
            self.data[key] = torch.as_tensor(np.stack(blocks), device=device, dtype=torch.float32)
        self.env, self.action_scales = make_environment(num_envs, seed, device, configure=self.configure)
        model = self.env.sim.mj_model
        sphere = model.geom("ball/sphere").id
        pads = [model.geom(f"robot/{link}_pad").id for link in JAW_LINKS]
        if not np.all(model.geom_contype[pads] & model.geom_conaffinity[sphere]):
            self.env.close()
            raise RuntimeError("Both Piper-X pads must be able to collide with the physical ball")

    def configure(self, cfg):
        if self.ground:
            ground_wbc.configure(cfg)
        robot = cfg.scene.entities["robot"]
        original_spec = robot.spec_fn
        source = get_robot_spec("m1_piper").model_path.parent / "meshes/piper_x/dae"

        def with_jaws():
            spec = original_spec()
            for sign, name, link, mesh_name in zip((-1., 1.), JAW_NAMES, JAW_LINKS, ("J7", "J8")):
                jaw = spec.body(link)
                quat = jaw.quat
                outward = Rotation.from_quat(quat, scalar_first=True).inv().apply([sign, 0., 0.])
                jaw.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=outward,
                              range=(0., JAW_TRAVEL), limited=True, damping=.4, armature=.0005)
                spec.add_mesh(name=mesh_name + "_contact", file=str(_convert_visual_mesh(source / f"{mesh_name}.dae")))
                jaw.add_geom(name=link + "_pad", type=mujoco.mjtGeom.mjGEOM_MESH,
                             meshname=mesh_name + "_contact", contype=4, conaffinity=0, group=3,
                             friction=(1., .01, .001))
            return spec

        robot.spec_fn = with_jaws
        robot.articulation.actuators += (BuiltinPositionActuatorCfg(
            target_names_expr=JAW_NAMES, stiffness=850., damping=4., effort_limit=15.,
        ),)
        robot.init_state.joint_pos.update({name: JAW_TRAVEL for name in JAW_NAMES})
        for name in ("joint_pos", "joint_vel"):
            cfg.observations["policy"].terms[name].params["asset_cfg"].preserve_order = True
        cfg.scene.entities["ball"] = EntityCfg(
            init_state=EntityCfg.InitialStateCfg(pos=(1., 0., self.radius)),
            spec_fn=lambda: _ball_spec(self.radius, float(self.scene["ball_mass"])),
        )

        def basket_and_floor(spec):
            # Entity collision editing disables unmatched geoms. Register the
            # new pad contacts on the final spec, after those edits.
            for link in JAW_LINKS:
                pad = spec.geom(f"robot/{link}_pad")
                pad.contype, pad.conaffinity = 4, 0
            for geom in spec.geoms:
                if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                    geom.conaffinity |= 4
            hx, hy = self.scene["basket_inner_size"]
            hx, hy = hx / 2., hy / 2.
            t, h = self.thickness, self.top
            boxes = [((0., 0., t / 2), (hx + t, hy + t, t / 2))]
            for sign in (-1., 1.):
                boxes.extend((
                    ((sign * (hx + t / 2), 0., h / 2), (t / 2, hy, h / 2)),
                    ((0., sign * (hy + t / 2), h / 2), (hx + t, t / 2, h / 2)),
                ))
            basket = spec.worldbody.add_body(name="basket", pos=BASKET_POSITION)
            for i, (pos, size) in enumerate(boxes):
                basket.add_geom(name=f"basket_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                        pos=pos, size=size, rgba=(.12, .54, .77, 1.),
                                        contype=1, conaffinity=5)

        cfg.scene.spec_fn = basket_and_floor
        cfg.scene.sensors = (*cfg.scene.sensors, ContactSensorCfg(
            name="grasp_contacts", primary=ContactMatch("geom", r"piper_x_link[78]_pad", "robot"),
            secondary=ContactMatch("geom", "sphere", "ball"), fields=("found",), reduce="mindist",
        ))
        # Manager configs are copied during initialization. These callbacks share
        # the task state that the rollout and evaluation code also read.
        def reset_reference(env, env_ids):
            self.reset_reference(env, env_ids)

        def reward(env):
            return self.reward(env)

        def clip_end(env):
            return self.clip_end(env)

        cfg.events["reference_reset"] = EventTermCfg(func=reset_reference, mode="reset")
        cfg.rewards["interaction"] = RewardTermCfg(func=reward, weight=1.)
        cfg.episode_length_s = float(self.length.max()) * .02
        cfg.terminations["clip_end"] = type(cfg.terminations["time_out"])(
            func=clip_end, time_out=True,
        )

    def reset_reference(self, env, env_ids):
        if self.deterministic:
            ids = env_ids % len(self.refs)
            start = torch.zeros_like(ids)
        else:
            ids = torch.randint(len(self.refs), env_ids.shape, device=self.device, generator=self.rng)
            start = torch.randint(0, 10, env_ids.shape, device=self.device, generator=self.rng)
            if self.ground:
                # Start some trials just before closing, with the real ball on
                # the ground and the fingers open. Evaluation uses full resets.
                near_contact = torch.rand(start.shape, device=self.device, generator=self.rng) < .30
                start += 60 * near_contact
            self.jitter[env_ids, :2] = .024 * (
                torch.rand((len(env_ids), 2), device=self.device, generator=self.rng) - .5
            )
        self.clip_id[env_ids], self.start[env_ids] = ids, start
        robot, ball = env.scene["robot"], env.scene["ball"]
        joint_ids = robot.find_joints(M1_JOINTS + JAW_NAMES, preserve_order=True)[0]
        root_state = self.data["root"][ids, start].clone()
        if self.ground:
            root_state[:, 2] = ground_wbc.RESET_HEIGHT
        robot.write_root_state_to_sim(root_state, env_ids)
        robot.write_joint_state_to_sim(self.data["joints"][ids, start], self.data["velocities"][ids, start],
                                       joint_ids=joint_ids, env_ids=env_ids)
        ball_state = torch.zeros((len(ids), 13), device=self.device)
        ball_state[:, :3] = self.data["ball"][ids, start] + self.jitter[env_ids]
        ball_state[:, 3] = 1.
        ball.write_root_state_to_sim(ball_state, env_ids)
        self.hold[env_ids] = 0
        self.settle[env_ids] = 0
        self.ever_grasped[env_ids] = False
        self.ever_placed[env_ids] = False
        self.filtered_command[env_ids, :-1] = self.data["command"][ids, start]
        self.filtered_command[env_ids, -1] = 1.

    def frame(self, env, lookahead=0):
        return (env.episode_length_buf + self.start + lookahead).minimum(self.length[self.clip_id] - 1)

    def clip_end(self, env):
        return env.episode_length_buf + self.start >= self.length[self.clip_id] - 1

    def objects(self, env):
        robot = env.scene["robot"]
        data = robot.data
        tool = robot.body_names.index(TCP_BODY)
        offset = data.root_link_pos_w.new_tensor(TCP_OFFSET).expand(self.count, -1)
        tcp = data.body_link_pos_w[:, tool] + quat_apply(data.body_link_quat_w[:, tool], offset)
        return data, tcp, env.scene["ball"].data

    def contact(self, env):
        return (env.scene["grasp_contacts"].data.found > 0).all(dim=-1)

    def reward(self, env):
        robot, tcp, ball = self.objects(env)
        frame = self.frame(env)
        ids = self.clip_id
        contact = self.contact(env)
        self.step_contact = contact
        self.distance = (tcp - ball.root_link_pos_w).norm(dim=-1)
        ref_tcp = self.data["tcp"][ids, frame]
        ref_root = self.data["root"][ids, frame, :3]
        ref_ball = self.data["ball"][ids, frame] + self.jitter
        intended = self.data["attached"][ids, frame]
        lifted = (ball.root_link_pos_w[:, 2] > self.radius + .05) & contact
        self.hold = torch.where(lifted, self.hold + 1, 0)
        self.grasp_event = (self.hold >= GRASP_HOLD_FRAMES) & ~self.ever_grasped
        self.ever_grasped |= self.grasp_event
        inside = (((ball.root_link_pos_w[:, :2] - self.basket[:2]).abs() + self.radius <= self.half).all(dim=-1)
                  & (ball.root_link_pos_w[:, 2] >= self.radius)
                  & (ball.root_link_pos_w[:, 2] < self.top - self.radius)
                  & (ball.root_link_lin_vel_w.norm(dim=-1) < .08) & ~contact & self.ever_grasped)
        self.settle = torch.where(inside, self.settle + 1, 0)
        self.place_event = (self.settle >= GRASP_HOLD_FRAMES) & ~self.ever_placed
        self.ever_placed |= self.place_event
        track = (1.4 * torch.exp(-(tcp - ref_tcp).square().sum(dim=-1) / .15**2)
                 + .5 * torch.exp(-(robot.root_link_pos_w - ref_root).square().sum(dim=-1) / .22**2)
                 + torch.exp(-(ball.root_link_pos_w - ref_ball).square().sum(dim=-1) / .10**2))
        near = torch.exp(-self.distance.square() / .08**2) * (frame < self.release_frame[ids])
        score = track + .8 * near + .8 * intended * contact + 2. * lifted + 3. * inside
        if self.ground:
            tcp_error = (tcp - ref_tcp - self.jitter).square().sum(dim=-1)
            lift_progress = ((ball.root_link_pos_w[:, 2] - self.radius) / .09).clamp(0., 1.)
            score = (2. * torch.exp(-tcp_error / .045**2) + .65 * near
                     + 1.2 * intended * contact + 2.4 * contact * lift_progress
                     + 3. * lifted + 3. * self.grasp_event)
            score -= 1.5 * robot.root_link_lin_vel_w[:, :2].norm(dim=-1)
            score -= 5. * F.relu(.015 - tcp[:, 2])
        self.received_reward = score - 5. * env.reset_terminated
        return self.received_reward

    def observations(self):
        env = self.env
        robot = env.scene["robot"]
        data, tcp, ball = self.objects(env)
        arm = robot.find_joints(M1_ARM_JOINTS, preserve_order=True)[0]
        jaws = robot.find_joints(JAW_NAMES, preserve_order=True)[0]
        pos, quat = data.root_link_pos_w, data.root_link_quat_w
        features = privileged_features(
            pos, quat, data.root_link_lin_vel_w, data.root_link_ang_vel_w,
            data.joint_pos[:, arm], data.joint_vel[:, arm], tcp, ball.root_link_pos_w,
            self.basket.expand_as(pos), self.contact(env),
        )
        student = torch.cat((
            features, data.joint_pos[:, jaws] / JAW_TRAVEL,
            quat_apply_inverse(quat, ball.root_link_lin_vel_w),
            self.ever_grasped[:, None].float(),
        ), dim=-1)
        if self.ground:
            elapsed = env.episode_length_buf[:, None].to(student.dtype) * env.step_dt
            student = torch.cat((student, self.filtered_command, (elapsed / 4.7).clamp_max(1.)),
                                dim=-1)
        ids, frame = self.clip_id, self.frame(env, 4)
        command = self.data["command"][ids, frame].clone()
        reference_tcp = self.data["tcp"][ids, frame]
        pregrasp = (frame < self.grasp_frame[ids] + 25) | self.ground
        command[:, 3:6] = quat_apply_inverse(
            quat, reference_tcp + pregrasp[:, None] * self.jitter - pos,
        )
        jaw = self.data["joints"][ids, frame, -2:].mean(dim=-1, keepdim=True) / JAW_TRAVEL
        teacher_command = torch.cat((command, jaw), dim=-1)
        reference = torch.cat((
            teacher_command,
            quat_apply_inverse(quat, self.data["root"][ids, frame, :3] - pos),
            quat_apply_inverse(quat, self.data["ball"][ids, frame] - ball.root_link_pos_w),
            self.data["attached"][ids, frame, None],
        ), dim=-1)
        return student, reference, teacher_command

    def apply(self, wbc, obs, command):
        robot = self.env.scene["robot"]
        jaws = robot.find_joints(JAW_NAMES, preserve_order=True)[0]
        if self.ground:
            self.filtered_command.lerp_(command, .30)
            command = self.filtered_command
        robot.set_joint_position_target(command[:, -1:].expand(-1, 2) * JAW_TRAVEL, joint_ids=jaws)
        return self.env.step(wbc(obs, command[:, :-1]).tanh())
