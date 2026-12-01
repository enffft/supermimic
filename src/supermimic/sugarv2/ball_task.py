"""Physical single-ball interaction for the frozen sampled M1 WBC."""

from dataclasses import dataclass
import json

import mujoco
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation

from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse
from supermimic.robots.mjlab_assets import _convert_visual_mesh
from supermimic.robots.spec import M1_ARM_JOINTS, M1_JOINTS, get_robot_spec
from supermimic.sugarv2.control import TCP_BODY, TCP_OFFSET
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
    transport_frame: int = -1


def reference_joints(clip, selection, count):
    def interleave(legs, wheels):
        return np.concatenate((legs.reshape(count, 4, 3), wheels[..., None]), axis=-1).reshape(count, 16)

    joints = np.column_stack((interleave(clip["leg_q"][selection], clip["wheel_q"][selection]),
                              clip["arm_q"][selection], clip["gripper_q"][selection]))
    velocities = np.column_stack((interleave(clip["leg_qd"][selection], clip["wheel_qd"][selection]),
                                  clip["arm_qd"][selection], np.zeros((count, 2))))
    return joints, velocities


def load_references(dataset, window, *, ball_count=1):
    refs, scenes = [], []
    for line in (dataset / "dataset_index.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["ball_count"] != ball_count:
            continue
        scene = json.loads((dataset / row["scene_path"]).read_text())
        origin = np.asarray(scene["basket_pose"][:3]) - BASKET_POSITION
        scenes.append(scene)
        with np.load(dataset / row["npz_path"], allow_pickle=False) as clip:
            commands = commands_from_reference(clip)[:, [0, 1, 2, 6, 7, 8, 9, 10, 11]].numpy()
            for event in row["operations"]:
                ball_id = event["ball_id"]
                grasp = event["grasp_start_frame"]
                first = max(0, grasp - 35) if ball_count == 1 else event["prepare_start_frame"]
                last = event["safe_lift_frame"] + 80 if window == "pickup" else event["settled_frame"] + 60
                selection = slice(first, last + 1)
                root = np.column_stack([clip[k][selection] for k in (
                    "base_pos", "base_quat", "base_lin_vel", "base_ang_vel",
                )])
                root[:, :3] -= origin
                count = len(root)
                joints, velocities = reference_joints(clip, selection, count)
                command = commands[selection]
                tcp = clip["ee_pose_reference_world"][selection, :3] - origin
                refs.append(Reference(
                    row["episode_id"] if ball_count == 1 else f'{row["episode_id"]}/ball_{ball_id}',
                    root, joints, velocities, tcp, command,
                    clip["ball_reference_positions"][selection, ball_id] - origin,
                    clip["object_attached_reference"][selection, ball_id],
                    grasp - first, event["release_frame"] - first,
                ))
        if not np.isclose(clip_dt := float(row["dt"]), .02):
            raise ValueError(f"Expected a 50 Hz reference, got dt={clip_dt}")
    if len(scenes) < 3:
        raise ValueError("The pilot needs at least three independent source scenes")
    return refs, scenes[-1]


def ground_pickup_references(refs):
    """Keep the V3 ball locations and initialize a local, stationary pickup."""
    from supermimic.sugarv2 import ground_wbc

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
        reference = Reference(ref.episode, root, joints, np.zeros_like(joints), tcp, command,
                              object_pos, t >= 1.68, 70, count + 1)
        local.append(reference)
    return local


def coordinated_place_references(refs, *, standoffs=None, drop_offsets=None, cruise_speeds=None):
    local = []
    multi = drop_offsets is not None
    for index, ref in enumerate(refs):
        standoff = (.43, .445, .455, .435, .450)[index % 5] if standoffs is None else standoffs[index]
        lateral = 0. if multi else (0., .006, -.006, .004, -.004)[index % 5]
        roll_start, roll_duration, release = 2.90, 1.35, 4.34
        travel = standoff - .112
        lift_delay = 0.
        if multi:
            travel += drop_offsets[index]
            roll_start, release = 2.64, 4.70
            lift_delay = max(standoff - .55, 0.) * 4.
            release += lift_delay
            if standoff >= .64:
                roll_start -= .13
        t = np.arange(0., 7.30 if multi else 6.65, .02)
        n = len(t)
        u = np.clip((t - roll_start) / roll_duration, 0., 1.)
        r = u**2 * (3. - 2. * u)
        speed = travel * 6. * u * (1. - u) / roll_duration
        if multi:
            # Ramp on and off around a constant-speed approach. Start rolling
            # after the grasp is off the ground so the ball reaches the rim
            # while the grip is still stable.
            ramp = .24
            cruise = .242 if cruise_speeds is None else cruise_speeds[index]
            if cruise > .242:
                elapsed = t - 2.64
            else:
                elapsed = t - roll_start
            duration = travel / cruise + ramp
            speed = cruise * np.minimum(
                (elapsed / ramp).clip(0., 1.), ((duration - elapsed) / ramp).clip(0., 1.),
            )
            distance = cruise * (
                elapsed.clip(0., ramp)**2 / (2. * ramp)
                + (elapsed - ramp).clip(0., duration - 2. * ramp)
                + ramp / 2. - (duration - elapsed).clip(0., ramp)**2 / (2. * ramp)
            )
            r = distance / travel
        start = np.array(BASKET_POSITION) + (-standoff - .72, lateral, ground_wbc.COORDINATED_HEIGHT)
        root = np.zeros((n, 13))
        root[:, :3] = start
        root[:, 0] += travel * r
        root[:, 3:7] = ground_wbc.RESET_QUAT
        root[:, 7] = speed
        command = np.zeros((n, 9))
        command[:, 0] = root[:, 7]
        delay_progress = ((t - 3.25) / 1.10).clip(0., 1.)
        arm_time = t - lift_delay * delay_progress**2 * (3. - 2. * delay_progress)
        command[:, 3:6] = ground_wbc.coordinated_tcp(arm_time)
        if multi and standoff >= .64:
            rim_lift = ((arm_time - 3.02) / .95).clip(0., 1.)
            upward = ground_wbc.COORDINATED_ROTATION.inv().apply((0., 0., .018))
            command[:, 3:6] += (rim_lift**2 * (3. - 2. * rim_lift))[:, None] * upward
        command[:, 6:9] = np.gradient(command[:, 3:6], .02, axis=0)
        tcp = ground_wbc.COORDINATED_ROTATION.apply(command[:, 3:6]) + root[:, :3]
        close = np.clip((t - 1.75) / .30, 0., 1.)
        opening = np.clip((t - release) / .30, 0., 1.)
        squeeze = .029 if multi and standoff >= .64 else .025
        jaw = .05 - squeeze * close**2 * (3. - 2. * close) + squeeze * opening**2 * (3. - 2. * opening)
        joints = np.tile((*ground_wbc.LEGS, *ground_wbc.ARM, 0., 0.), (n, 1))
        joints[:, -2:] = jaw[:, None]
        ball = tcp + (.027, 0., .004)
        ball[t < 2.20] = start + (.72, 0., .0275 - start[2])
        after = t >= release
        ball[after, 2] = np.maximum(.0425, ball[after, 2] - 4.905 * (t[after] - release)**2)
        local.append(Reference(ref.episode, root, joints, np.zeros_like(joints), tcp, command, ball,
                               (t >= 2.05) & ~after, 88, int(np.searchsorted(t, release)),
                               int(np.searchsorted(t, roll_start))))
    return local


def _ball_spec(radius, mass, slot=0):
    spec = mujoco.MjSpec()
    ball = spec.worldbody.add_body(name="ball", pos=(4., slot * .2, .2))
    ball.add_freejoint(name="free")
    ball.add_geom(name="sphere", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius, 0., 0.),
                  mass=mass, rgba=(.45, .87, .12, 1.) if slot % 2 == 0 else (.97, .64, .10, 1.),
                  friction=(.8, .005, .0001),
                  contype=1, conaffinity=5)
    return spec


def unilab_environment_factory(scene, cpu_ids):
    if scene is None:
        return None
    from supermimic.sugarv2.ball_unilab import UniLabBallEnv

    scene = scene.resolve()

    def make(task):
        return UniLabBallEnv(task, scene, cpu_ids), task.scales

    return make


class BallTask:
    """One free sphere, two actuated jaws and reference-state episode resets."""
    from supermimic.sugarv2 import ground_wbc


    def __init__(self, refs, scene, device, seed, num_envs, *, deterministic=False, ground=False,
                 place=False, ball_count=1, environment_factory=None):
        self.device = device
        self.count = num_envs
        self.deterministic = deterministic
        self.ground = ground
        self.place = place
        self.ball_names = ("ball", *(f"ball_{i}" for i in range(1, ball_count)))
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
        self.transport_frame = torch.tensor([r.transport_frame for r in refs], device=device)
        self.clip_id = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.start = torch.zeros_like(self.clip_id)
        self.jitter = torch.zeros(num_envs, 3, device=device)
        self.hold = torch.zeros_like(self.clip_id)
        self.ever_grasped = torch.zeros_like(self.clip_id, dtype=torch.bool)
        self.settle = torch.zeros_like(self.clip_id)
        self.ever_placed = torch.zeros_like(self.ever_grasped)
        self.cleared_rim = torch.zeros_like(self.ever_grasped)
        self.basket_collision = torch.zeros_like(self.ever_grasped)
        self.basket_touched = torch.zeros_like(self.ever_grasped)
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
        if environment_factory is None:
            from supermimic.sugarv2.sampled_wbc import make_environment

            self.env, self.action_scales = make_environment(num_envs, seed, device, configure=self.configure)
        else:
            self.env, self.action_scales = environment_factory(self)
        model = self.env.sim.mj_model
        pads = [model.geom(f"robot/{link}_pad").id for link in JAW_LINKS]
        spheres = [model.geom(f"{name}/sphere").id for name in self.ball_names]
        if not np.all(model.geom_contype[pads, None] & model.geom_conaffinity[spheres]):
            self.env.close()
            raise RuntimeError("Both Piper-X pads must be able to collide with the physical ball")

    def configure(self, cfg):
        from mjlab.actuator import BuiltinPositionActuatorCfg
        from mjlab.entity import EntityCfg
        from mjlab.managers import EventTermCfg, RewardTermCfg
        from mjlab.sensor import ContactMatch, ContactSensorCfg

        from supermimic.sugarv2 import ground_wbc

        if self.ground:
            ground_wbc.configure(cfg, place=self.place)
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
        for i, name in enumerate(self.ball_names):
            cfg.scene.entities[name] = EntityCfg(
                init_state=EntityCfg.InitialStateCfg(pos=(1., i * .2, self.radius)),
                spec_fn=lambda slot=i: _ball_spec(self.radius, float(self.scene["ball_mass"]), slot),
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
        for i, name in enumerate(self.ball_names):
            suffix = "" if i == 0 else f"_{i}"
            cfg.scene.sensors += (ContactSensorCfg(
                name=f"grasp_contacts{suffix}",
                primary=ContactMatch("geom", r"piper_x_link[78]_pad", "robot"),
                secondary=ContactMatch("geom", "sphere", name), fields=("found",), reduce="mindist",
            ),)
            if self.place:
                cfg.scene.sensors += (ContactSensorCfg(
                                 name=f"basket_support{suffix}", primary=ContactMatch("geom", "sphere", name),
                                 secondary=ContactMatch("geom", "basket_0"),
                                 fields=("found",), reduce="mindist"),)
        if self.place:
            cfg.scene.sensors += (
                ContactSensorCfg(name="basket_collision", primary=ContactMatch("subtree", "BASE_LINK", "robot"),
                                 secondary=ContactMatch("subtree", "basket"),
                                 fields=("found",), reduce="mindist"),
            )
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
            if self.ground and not self.place:
                # Start some trials just before closing, with the real ball on
                # the ground and the fingers open. Evaluation uses full resets.
                near_contact = torch.rand(start.shape, device=self.device, generator=self.rng) < .30
                start += 60 * near_contact
            jitter_width = .006 if self.place else .024
            self.jitter[env_ids, :2] = jitter_width * (
                torch.rand((len(env_ids), 2), device=self.device, generator=self.rng) - .5
            )
        self.clip_id[env_ids], self.start[env_ids] = ids, start
        robot, ball = env.scene["robot"], env.scene["ball"]
        joint_ids = robot.find_joints(M1_JOINTS + JAW_NAMES, preserve_order=True)[0]
        root_state = self.data["root"][ids, start].clone()
        if self.ground:
            from supermimic.sugarv2 import ground_wbc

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
        self.cleared_rim[env_ids] = False
        self.basket_collision[env_ids] = False
        self.basket_touched[env_ids] = False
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

    def update_interaction(self, env):
        robot, tcp, ball = self.objects(env)
        jaw_contacts = env.scene["grasp_contacts"].data.found > 0
        contact = jaw_contacts.all(dim=-1)
        self.step_contact = contact
        self.distance = (tcp - ball.root_link_pos_w).norm(dim=-1)
        lifted = (ball.root_link_pos_w[:, 2] > self.radius + .05) & contact
        self.hold = torch.where(lifted, self.hold + 1, 0)
        self.grasp_event = (self.hold >= GRASP_HOLD_FRAMES) & ~self.ever_grasped
        self.ever_grasped |= self.grasp_event
        over_opening = ((ball.root_link_pos_w[:, :2] - self.basket[:2]).abs() + self.radius <= self.half).all(dim=-1)
        inside = (over_opening
                  & (ball.root_link_pos_w[:, 2] >= self.radius)
                  & (ball.root_link_pos_w[:, 2] < self.top - self.radius)
                  & (ball.root_link_lin_vel_w.norm(dim=-1) < .08) & ~contact & self.ever_grasped)
        if self.place:
            self.basket_collision = (env.scene["basket_collision"].data.found > 0).any(dim=-1)
            self.basket_touched |= self.basket_collision
            support = (env.scene["basket_support"].data.found > 0).any(dim=-1)
            above_rim = ball.root_link_pos_w[:, 2] - self.radius > self.top
            self.cleared_rim |= self.ever_grasped & contact & over_opening & above_rim
            inside &= support & self.cleared_rim & ~self.basket_touched & ~jaw_contacts.any(dim=-1)
        self.settle = torch.where(inside, self.settle + 1, 0)
        self.place_event = (self.settle >= GRASP_HOLD_FRAMES) & ~self.ever_placed
        self.ever_placed |= self.place_event
        return robot, tcp, ball, contact, lifted, inside

    def reward(self, env):
        robot, tcp, ball, contact, lifted, inside = self.update_interaction(env)
        frame = self.frame(env)
        ids = self.clip_id
        ref_tcp = self.data["tcp"][ids, frame]
        ref_root = self.data["root"][ids, frame, :3]
        ref_ball = self.data["ball"][ids, frame] + self.jitter
        intended = self.data["attached"][ids, frame]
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
            if self.place:
                carry_error = (ball.root_link_pos_w - ref_ball).square().sum(dim=-1)
                score += (1.0 * torch.exp(-carry_error / .12**2) * intended * contact
                          + 2.0 * intended * self.cleared_rim + 5. * inside + 12. * self.place_event)
                score -= 2. * self.basket_collision
                ref_speed = self.data["root"][ids, frame, 7:9]
                score -= 1.5 * (robot.root_link_lin_vel_w[:, :2] - ref_speed).norm(dim=-1)
            else:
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
            horizon = self.length[self.clip_id, None] * env.step_dt if self.place else 4.7
            student = torch.cat((student, self.filtered_command, (elapsed / horizon).clamp_max(1.)),
                                dim=-1)
        if self.place:
            student = torch.cat((student, self.cleared_rim[:, None].float()), dim=-1)
        ids, frame = self.clip_id, self.frame(env, 0 if self.place else 4)
        command = self.data["command"][ids, frame].clone()
        reference_tcp = self.data["tcp"][ids, frame]
        pregrasp = (frame < self.grasp_frame[ids] + 25) | self.ground
        if self.place:
            tcp_jitter = quat_apply_inverse(quat, self.jitter)
            command[:, 3:6] += tcp_jitter * (frame < self.release_frame[ids])[:, None]
            position_error = self.data["root"][ids, frame, 0] - pos[:, 0]
            drive = (command[:, 0] + 2.13 * position_error).clamp(-.2522, .2522)
            hold = (.097 * 22. * position_error).clamp(-.0776, .0776)
            command[:, 0] = torch.where(frame >= self.transport_frame[ids], drive, hold)
        else:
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
        if self.place:
            self.filtered_command.copy_(command)
        elif self.ground:
            self.filtered_command.lerp_(command, .30)
            command = self.filtered_command
        robot.set_joint_position_target(command[:, -1:].expand(-1, 2) * JAW_TRAVEL, joint_ids=jaws)
        return self.env.step(wbc(obs, command[:, :-1]).tanh())
