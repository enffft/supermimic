"""Geometry and workspace for the low-stance sampled M1 WBC."""

import mujoco
import numpy as np
import torch
from torch import nn
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from supermimic.robots.mjlab_assets import load_robot_spec_model
from supermimic.robots.spec import M1_ARM_JOINTS, M1_JOINTS

RESET_HEIGHT = .30
HEIGHT_REFERENCE = .270
PITCH = .15
RESET_QUAT = tuple(Rotation.from_euler("y", PITCH).as_quat(scalar_first=True))
# Wheel centres solved against the floor with the URDF cylinders and this base pose.
LEGS = (0., 1.316350, -2.568976, 0., 0., 1.316350, -2.568976, 0.,
        0., -1.340999, 2.172800, 0., 0., -1.340999, 2.172800, 0.)
# Nominal open-gripper pregrasp from TCP position/rotation IK.
ARM = (.001666, 2.869709, -1.633167, -.573634, .001404, 3.092501)
# Joint 2 needs room for both the retracted lift pose and its gravity offset.
ACTION_SCALES = (.26, .28, .31, 9.) * 4 + (.35, .85, .48, .38, .32, .26)
MAX_TWIST = (.12, 0., 0.)
TCP_BODY = "piper_x_gripper_base"
TCP_OFFSET = (0., -.016, .108)
WORLD_MIN = (.685, -.040, .029)
WORLD_MAX = (.754, .040, .170)
WORLD_STANCE = (.72, 0., .08)
BASE_ROTATION = Rotation.from_quat(RESET_QUAT, scalar_first=True)
APPROACH = np.array([np.cos(.72), 0., -np.sin(.72)])
CLOSING = np.array([0., 1., 0.])
WRIST_WORLD = Rotation.from_matrix(
    np.column_stack((CLOSING, np.cross(APPROACH, CLOSING), APPROACH))
) * Rotation.from_euler("z", -.05)
WRIST_BODY = tuple((BASE_ROTATION.inv() * WRIST_WORLD).as_quat(scalar_first=True))


def configure(cfg):
    robot = cfg.scene.entities["robot"]
    robot.init_state.pos = (0., 0., RESET_HEIGHT)
    robot.init_state.rot = RESET_QUAT
    robot.init_state.joint_pos.update(zip(M1_JOINTS, LEGS + ARM))
    # Reuse the original URDF limits. The near-standing range would exclude
    # the crouch and wrist branch required to approach the floor.
    robot.articulation.soft_joint_pos_limit_factor = 1.
    cfg.actions["mixed"].action_scales = ACTION_SCALES


def reachable_targets(seed, count=512, *, fit_prior=False):
    """Sample Cartesian positions through bounded IK without trajectory data."""
    rng = np.random.default_rng(seed)
    model = load_robot_spec_model("m1_piper")
    data = mujoco.MjData(model)
    data.qpos[3] = 1.
    all_ids = [model.joint(name).id for name in M1_JOINTS]
    arm_ids = [model.joint(name).id for name in M1_ARM_JOINTS]
    qpos = model.jnt_qposadr[arm_ids]
    data.qpos[model.jnt_qposadr[all_ids]] = LEGS + ARM
    lower, upper = model.jnt_range[arm_ids].T
    lower = np.maximum(lower + .012, np.array(ARM) - np.array(ACTION_SCALES[-6:]))
    upper = np.minimum(upper - .012, np.array(ARM) + np.array(ACTION_SCALES[-6:]))
    tool = model.body(TCP_BODY).id
    wrist = Rotation.from_quat(WRIST_BODY, scalar_first=True).as_matrix()

    def residual(joints, target):
        data.qpos[qpos] = joints
        mujoco.mj_kinematics(model, data)
        axes = data.xmat[tool].reshape(3, 3)
        position = data.xpos[tool] + axes @ TCP_OFFSET
        angular = Rotation.from_matrix(axes @ wrist.T).as_rotvec()
        return np.r_[position - target, .22 * angular]

    def penetrating_pairs():
        mujoco.mj_forward(model, data)
        return {tuple(sorted(map(int, c.geom))) for c in data.contact if c.dist < -.001}

    nominal = BASE_ROTATION.inv().apply(np.asarray(WORLD_STANCE) - (0., 0., RESET_HEIGHT))
    base_contacts = penetrating_pairs()
    points = []
    controls = []
    # Cover floor and lift evenly. Physics later sees gravity and motor dynamics.
    for sample in rng.uniform(WORLD_MIN, WORLD_MAX, size=(8 * count, 3)):
        target = BASE_ROTATION.inv().apply(sample - (0., 0., HEIGHT_REFERENCE))
        solution = least_squares(residual, ARM, args=(target,), bounds=(lower, upper), max_nfev=22)
        if np.linalg.norm(solution.fun) > .0015:
            continue
        data.qpos[qpos] = solution.x
        if penetrating_pairs() - base_contacts:
            continue
        points.append(target)
        if fit_prior:
            data.qpos[:7] = (0., 0., RESET_HEIGHT, *RESET_QUAT)
            mujoco.mj_forward(model, data)
            bias = data.qfrc_bias[model.jnt_dofadr[arm_ids]]
            controls.append((solution.x + bias / 32. - ARM) / ACTION_SCALES[-6:])
            data.qpos[:7] = (0., 0., 0., 1., 0., 0., 0.)
        if len(points) == count:
            positions = np.asarray(points)
            if not fit_prior:
                return nominal, positions
            center, scale = positions.mean(axis=0), positions.std(axis=0)
            normalized = torch.as_tensor((positions - center) / scale)
            features = quadratic_features(normalized).numpy()
            weights = np.linalg.lstsq(features, controls, rcond=None)[0]
            return nominal, positions, GroundPrior(center, scale, weights)
    raise ValueError(f"Only {len(points)} of {count} requested ground commands passed IK")


def quadratic_features(position):
    x, y, z = position.unbind(-1)
    return torch.stack((torch.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z), dim=-1)


class GroundPrior(nn.Module):
    """Fit local 6D wrist IK and static gravity torque from sampled geometry."""

    def __init__(self, center, scale, weights):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, command):
        # Modest velocity preview compensates the position servo delay.
        position = command[:, 3:6] + .045 * command[:, 6:9]
        normalized = ((position - self.center) / self.scale).clamp(-3., 3.)
        arm = quadratic_features(normalized) @ self.weights
        wheel = command[:, :1] / (.097 * ACTION_SCALES[3])
        zero_leg = torch.zeros_like(command[:, :3])
        leg = torch.cat((zero_leg, wheel), dim=-1).repeat(1, 4)
        return torch.cat((leg, arm), dim=-1).clamp(-.95, .95).atanh()


class GroundController(nn.Module):
    def __init__(self, policy, prior):
        super().__init__()
        self.policy = policy
        self.prior = prior

    def forward(self, obs, command):
        return self.prior(command) + .50 * self.policy(obs, command)
