"""Task-space keyframes, seeded leg IK, and robot-only MotionLibrary export."""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .dynamics import contact_points
from .kinematics import LegIK, orientation
from .scene import FREE, GROUND, NORMALS, PRESS, SPEC, WALL
from .workspace import make_press_foot

PHASES = (
    "initial_standing", "approach", "prepare", "body_raise", "double_brace", "load_transfer",
    "reaching", "pressing", "retraction", "detachment", "recovery",
)
DEFAULT_KINDS = np.full(4, GROUND)


def smooth(t):
    return t*t*t*(10. + t*(-15. + 6.*t))


def bump(t):
    return (4.*t*(1.-t))**3


@dataclass
class Pose:
    position: np.ndarray
    rotation: Rotation
    feet: np.ndarray


class Timeline:
    def __init__(self, pose, config):
        self.pose = pose
        self.config = config["motion"]
        self.frames = []
        self.velocities = []
        self.press = 0.

    def move(self, phase, duration, end=None, kinds=DEFAULT_KINDS, lift=None,
             press=0., contact_gain=None, end_kinds=None, ramp_from=None):
        n = max(2, round(duration*self.config["fps"]/self.config["speed"]))
        start = self.pose
        end = start if end is None else end
        rotation = Slerp([0., 1.], Rotation.concatenate([start.rotation, end.rotation]))
        lift = np.zeros((4, 3)) if lift is None else lift
        contact_gain = np.ones(4) if contact_gain is None else contact_gain
        linear_delta = end.position-start.position
        angular_delta = (end.rotation*start.rotation.inv()).as_rotvec()
        foot_delta = end.feet-start.feet
        rate = self.config["fps"]/n
        for j in range(0 if not self.frames else 1, n+1):
            u = j/n
            t = smooth(u)
            progress_rate = 30.*u*u*(1.-u)**2*rate
            lift_rate = 12.*(4.*u*(1.-u))**2*(1.-2.*u)*rate
            self.velocities.append((linear_delta*progress_rate, angular_delta*progress_rate,
                                    foot_delta*progress_rate+lift*lift_rate,
                                    (press-self.press)*progress_rate))
            frames_kinds = end_kinds if end_kinds is not None and j == n else kinds
            self.frames.append((
                Pose(start.position + (end.position-start.position)*t, rotation(t),
                     start.feet + (end.feet-start.feet)*t + lift*bump(u)),
                np.array(frames_kinds), self.press+(press-self.press)*t,
                phase, np.array(contact_gain) if ramp_from is None else
                ramp_from+(contact_gain-ramp_from)*t,
            ))
        self.pose = end
        self.press = press


def standing(scene, position, yaw=0.):
    pos = np.array(position, dtype=float)
    rot = orientation(yaw=yaw)
    scene.set_state(np.r_[pos, rot.as_quat(scalar_first=True), SPEC.default_joint_pos])
    feet = scene.data.geom_xpos[scene.foot].copy()
    # Keep nominal angles close to the reference while placing all four spheres
    # on the floor. The front and rear nominal angles yield different heights.
    pos[2] -= np.mean(feet[:, 2]-scene.radius)
    feet[:, 2] = scene.radius
    return Pose(pos, rot, feet)


def approach(scene, timeline, goal):
    c = timeline.config
    start = timeline.pose
    run = goal.position[0]-start.position[0]
    if run <= 0.:
        raise ValueError("Initial distance must exceed the standing approach endpoint")
    count = max(2, math.ceil(run/(c["stride"]/2)))
    offset = goal.feet - goal.position
    yaw = c["initial_yaw"]
    for i in range(count+2):
        fraction = min(count, i+1)/count
        p = start.position + fraction*(goal.position-start.position)
        rot = orientation(yaw=yaw*(1-smooth(fraction)))
        swing = [0, 3] if i % 2 == 0 else [1, 2]
        feet = timeline.pose.feet.copy()
        feet[swing] = (p + offset @ rot.as_matrix().T)[swing]
        feet[:, 2] = scene.radius
        # Swing diagonal advances with a smooth lift. Final two half-cycles
        # settle each diagonal to the common preparation stance.
        lift = np.zeros((4, 3))
        lift[swing, 2] = c["swing_height"]
        if np.max(np.abs(feet-timeline.pose.feet)) < .001:
            lift[...] = 0.
        kinds = np.full(4, GROUND)
        kinds[swing] = FREE
        duration = c["approach_half_cycle"]
        if i < 2 or i >= count-1:
            duration += c["approach_end_buffer"]
        timeline.move("approach", duration, Pose(p, rot, feet), kinds, lift,
                      end_kinds=DEFAULT_KINDS)


def with_foot(pose, leg, foot):
    feet = pose.feet.copy()
    feet[leg] = foot
    return Pose(pose.position, pose.rotation, feet)


def support_pose(candidate):
    return Pose(np.asarray(candidate["base"]), orientation(candidate["roll_deg"], candidate["nose_up_deg"]),
                np.asarray(candidate["brace_feet"]))


def construct(scene, candidate, mirrored=False):
    c = scene.config["motion"]
    path = scene.config["path"]
    duration = c["phase_duration"]
    manip, support = (1, 0) if mirrored else (0, 1)
    brace = support_pose(candidate)
    if mirrored:
        # Reflect the robot around the button's central sagittal plane in relative
        # coordinates, then translate by the same offset to keep the target fixed.
        y_shift = 2*scene.button_center[0, 1]
        brace.position[1] = y_shift-brace.position[1]
        brace.feet = brace.feet[[1, 0, 3, 2]].copy()
        brace.feet[:, 1] = y_shift-brace.feet[:, 1]
        brace.rotation = orientation(-candidate["roll_deg"], candidate["nose_up_deg"])
    y = brace.position[1]
    side = -1 if mirrored else 1
    seed_z = path["ground_stance_z_seed"]
    initial = standing(scene, [-c["initial_distance"], y, seed_z], c["initial_yaw"])
    goal = standing(scene, [path["approach_end_x"], y, seed_z])
    timeline = Timeline(initial, scene.config)
    timeline.move("initial_standing", duration["initial_standing"])
    approach(scene, timeline, goal)
    # Place the hind feet under the rising base, with the front pair still
    # grounded. Move each front foot ahead of the corresponding hind foot.
    prep_feet = brace.feet.copy()
    prep_feet[:2, 0] = path["front_ground_x"]
    prep_feet[:2, 2] = scene.radius[:2]
    prep_feet[:2, 1] = y + np.array([.173, -.173])
    prep_pitch = path["prep_nose_up"]
    prep = Pose(np.array([path["prep_x"], y, path["prep_z"]]),
                orientation(nose_up=prep_pitch), prep_feet)
    for indices, ratio in [([0], .18), ([1], .40), ([3], .72), ([2], 1.)]:
        feet = timeline.pose.feet.copy()
        feet[indices] = prep.feet[indices]
        # Shift the two pairs progressively when the adjustment is longer than
        # an ordinary stride.
        target = Pose(goal.position+(prep.position-goal.position)*ratio,
                      orientation(nose_up=prep_pitch*ratio), feet)
        lift = np.zeros((4, 3))
        lift[indices, 2] = c["swing_height"]
        kinds = np.full(4, GROUND)
        kinds[indices] = FREE
        timeline.move("prepare", duration["prepare"]/4, target, kinds, lift,
                      end_kinds=DEFAULT_KINDS)

    double = np.array([WALL, WALL, GROUND, GROUND])
    ground_rear = np.array([FREE, FREE, GROUND, GROUND])
    single = double.copy()
    single[manip] = FREE
    press_kinds = single.copy()
    press_kinds[manip] = PRESS

    lift = np.zeros((4, 3))
    lift[:2, 0] = -path["raise_clearance"]
    raise_time = duration["body_raise"]
    if path["staged"]:
        feet = prep.feet.copy()
        feet[support] = brace.feet[support]
        intermediate = Pose(
            prep.position+path["intermediate_fraction"]*(brace.position-prep.position)
            + [path["intermediate_x"], -side*.020, path["intermediate_z"]],
            orientation(nose_up=prep_pitch+path["intermediate_fraction"]*(candidate["nose_up_deg"]-prep_pitch)
                        + path["intermediate_pitch"]), feet,
        )
        one_front_ground = DEFAULT_KINDS.copy()
        one_front_ground[support] = FREE
        one_front_each = DEFAULT_KINDS.copy()
        one_front_each[support] = WALL
        support_swing = lift*(np.arange(4)==support)[:, None]
        manip_swing = lift*(np.arange(4)==manip)[:, None]
        timeline.move("body_raise", raise_time*.53, intermediate, one_front_ground,
                      support_swing, end_kinds=one_front_each)
        timeline.move("body_raise", raise_time*.47, brace, single, manip_swing, end_kinds=double)
    else:
        timeline.move("body_raise", raise_time, brace, ground_rear, lift, end_kinds=double)
    timeline.move("double_brace", duration["double_brace"], kinds=double)
    loaded_base = brace.position + [-path["load_retreat"], -side*path["loaded_y"], -path["load_drop"]]
    loaded = Pose(loaded_base, orientation(side*(candidate["roll_deg"]-path["load_roll"]),
                                          candidate["nose_up_deg"]+path["load_nose_up_delta"]), brace.feet)
    # Evaluate the three remaining supports before releasing the manipulation paw.
    contact_gain = np.ones(4)
    contact_gain[manip] = 0.
    timeline.move("load_transfer", duration["load_transfer"]*.65, loaded, double,
                  contact_gain=contact_gain, ramp_from=np.ones(4))
    timeline.move("load_transfer", duration["load_transfer"]*.35, kinds=double,
                  contact_gain=contact_gain)
    pre_reach = loaded.feet[manip].copy()
    pre_reach[0] -= c["pre_reach_clearance"]
    prepress = make_press_foot(scene, manip)
    prepress[0] -= c["prepress_clearance"]
    touch = make_press_foot(scene, manip)
    pressed = make_press_foot(scene, manip, c["press_depth"])
    timeline.move("reaching", duration["reaching"]-c["prepress_duration"],
                  with_foot(loaded, manip, pre_reach), single)
    timeline.move("reaching", c["prepress_duration"], with_foot(loaded, manip, prepress), single)
    timeline.move("pressing", duration["pressing"]*.43, with_foot(loaded, manip, touch),
                  single, end_kinds=press_kinds)
    timeline.move("pressing", duration["pressing"]*.32, with_foot(loaded, manip, pressed),
                  press_kinds, press=c["press_depth"])
    timeline.move("pressing", duration["pressing"]*.25, kinds=press_kinds, press=c["press_depth"])
    timeline.move("retraction", duration["retraction"]*.22, with_foot(loaded, manip, touch),
                  press_kinds, end_kinds=single)
    timeline.move("retraction", duration["retraction"]*.21, with_foot(loaded, manip, prepress), single)
    timeline.move("retraction", duration["retraction"]*.32, with_foot(loaded, manip, pre_reach), single)
    timeline.move("retraction", duration["retraction"]*.25, brace, single, end_kinds=double)
    lift = np.zeros((4, 3))
    lift[:2, 0] = -path["raise_clearance"]
    if path["staged"]:
        down_time = duration["detachment"]
        timeline.move("detachment", down_time*.47, intermediate, single, manip_swing,
                      end_kinds=one_front_each)
        timeline.move("detachment", down_time*.53, prep, one_front_ground, support_swing,
                      end_kinds=DEFAULT_KINDS)
    else:
        timeline.move("detachment", duration["detachment"], prep, ground_rear, lift,
                      end_kinds=DEFAULT_KINDS)
    for indices, ratio in [([2], .28), ([3], .60), ([1], .82), ([0], 1.)]:
        feet = timeline.pose.feet.copy()
        feet[indices] = goal.feet[indices]
        target = Pose(prep.position+(goal.position-prep.position)*ratio,
                      orientation(nose_up=prep_pitch*(1.-ratio)), feet)
        lift = np.zeros((4, 3))
        lift[indices, 2] = c["swing_height"]
        kinds = DEFAULT_KINDS.copy()
        kinds[indices] = FREE
        timeline.move("recovery", duration["recovery"]*.19, target, kinds, lift,
                      end_kinds=DEFAULT_KINDS)
    timeline.move("recovery", duration["recovery"]*.24)
    return timeline, manip, support


def sample(scene, timeline, manip, support):
    r = scene.config["motion"]
    dt = 1./r["fps"]
    ik = LegIK(scene)
    m, d = scene.model, scene.data
    qpos, valid, qvel = [], [], []
    previous = None
    jac = np.zeros((3, m.nv))
    angular_w = []
    press_velocity = []
    for frame, speed in zip(timeline.frames, timeline.velocities, strict=True):
        pose = frame[0]
        base_lin, base_ang, foot_vel, slide_vel = speed
        angles, ok = ik.qpos(pose.position, pose.rotation, pose.feet, previous)
        previous = angles[7:]
        velocity = np.r_[base_lin, pose.rotation.inv().apply(base_ang), np.zeros(12)]
        d.qpos[:19] = angles
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        for leg, geom in enumerate(scene.foot):
            cols = slice(6+3*leg, 9+3*leg)
            mj.mj_jac(m, d, jac, None, d.geom_xpos[geom], m.geom_bodyid[geom])
            # Differentiate each leg constraint at the current pose. At a
            # contact boundary the polynomial evaluates to zero swing speed.
            relative = foot_vel[leg] - jac[:, :6]@velocity[:6]
            if ok[leg]:
                try:
                    velocity[cols] = np.linalg.solve(jac[:, cols], relative)
                except np.linalg.LinAlgError:
                    ok[leg] = False
        qpos.append(angles)
        valid.append(ok)
        qvel.append(velocity)
        angular_w.append(base_ang)
        press_velocity.append(slide_vel)
    qpos, qvel, angular_w = np.array(qpos), np.array(qvel), np.array(angular_w)
    qacc = np.gradient(qvel, dt, axis=0, edge_order=2)
    kinds = np.array([f[1] for f in timeline.frames])
    press = np.array([f[2] for f in timeline.frames])
    phases = np.array([f[3] for f in timeline.frames])
    phase_ids = np.array([PHASES.index(p) for p in phases])
    events = np.full(len(qpos), "", dtype="U32")
    changes = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1]])
    events[changes] = phases[changes]
    changed = (press >= scene.trigger) & np.r_[True, press[:-1] < scene.trigger]
    events[changed] = "expected_target_trigger"
    goals = np.array([f[0].feet for f in timeline.frames])
    return {
        "fps": r["fps"], "dt": dt, "timestamps": np.arange(len(qpos))*dt,
        "qpos": qpos, "qvel": qvel, "qacc": qacc,
        "base_pos": qpos[:, :3], "base_quat": qpos[:, 3:7],
        "base_lin_vel": qvel[:, :3], "base_ang_vel": angular_w,
        "joint_pos": qpos[:, 7:], "joint_vel": qvel[:, 6:],
        "joint_names": np.array(SPEC.joint_names), "ik_valid": np.array(valid),
        "foot_target": goals, "contact_type": kinds, "contact_mask": kinds != FREE,
        "contact_point": contact_points(scene, goals, kinds), "contact_normal": NORMALS[kinds],
        "contact_gain": np.array([f[4] for f in timeline.frames]),
        "button_press_reference": press, "button_press_velocity_reference": np.array(press_velocity),
        "button_position_world": scene.button_center.copy(),
        "button_normal_world": NORMALS[PRESS], "button_radius": scene.config["scene"]["button_diameter"]/2,
        "wall_position": np.zeros(3), "wall_normal": NORMALS[WALL],
        "task_phase": phases, "task_phase_id": phase_ids, "task_events": events,
        "support_leg_id": support, "manipulation_leg_id": manip,
        "physics_segment_valid": False, "physics_full_valid": False,
    }


def body_state(scene, feet):
    d, m = scene.data, scene.model
    links = np.r_[scene.root, m.geom_bodyid[scene.foot]]
    position = np.vstack((d.xpos[scene.root], feet))
    quat = d.xquat[links].copy()
    lin, ang = np.zeros((5, 3)), np.zeros((5, 3))
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for i, link in enumerate(links):
        mj.mj_jac(m, d, jp, jr, position[i], link)
        lin[i], ang[i] = jp@d.qvel, jr@d.qvel
    return position, quat, lin, ang
