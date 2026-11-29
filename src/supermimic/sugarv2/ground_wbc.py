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
PLACE_ACTION_SCALES = ACTION_SCALES[:17] + (1.28,) + ACTION_SCALES[18:]
MAX_TWIST = (.12, 0., 0.)
TCP_BODY = "piper_x_gripper_base"
TCP_OFFSET = (0., -.016, .108)
WORLD_MIN = (.685, -.040, .029)
WORLD_MAX = (.754, .040, .170)
WORLD_STANCE = (.72, 0., .08)
PLACE_WORLD_MAX = (.754, .035, .263)
COORDINATED_HEIGHT = .269
COORDINATED_ROTATION = Rotation.from_euler("y", .17)
BASE_ROTATION = Rotation.from_quat(RESET_QUAT, scalar_first=True)
APPROACH = np.array([np.cos(.72), 0., -np.sin(.72)])
CLOSING = np.array([0., 1., 0.])
WRIST_WORLD = Rotation.from_matrix(
    np.column_stack((CLOSING, np.cross(APPROACH, CLOSING), APPROACH))
) * Rotation.from_euler("z", -.05)
WRIST_BODY = tuple((BASE_ROTATION.inv() * WRIST_WORLD).as_quat(scalar_first=True))


def configure(cfg, *, place=False):
    robot = cfg.scene.entities["robot"]
    robot.init_state.pos = (0., 0., RESET_HEIGHT)
    robot.init_state.rot = RESET_QUAT
    robot.init_state.joint_pos.update(zip(M1_JOINTS, LEGS + ARM))
    # Reuse the original URDF limits. The near-standing range would exclude
    # the crouch and wrist branch required to approach the floor.
    robot.articulation.soft_joint_pos_limit_factor = 1.
    cfg.actions["mixed"].action_scales = PLACE_ACTION_SCALES if place else ACTION_SCALES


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
    scales = np.array(ACTION_SCALES[-6:])
    lower = np.maximum(lower + .012, np.array(ARM) - scales)
    upper = np.minimum(upper - .012, np.array(ARM) + scales)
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
        if fit_prior:
            data.qpos[:7] = (0., 0., RESET_HEIGHT, *RESET_QUAT)
            mujoco.mj_forward(model, data)
            bias = data.qfrc_bias[model.jnt_dofadr[arm_ids]]
            control = (solution.x + bias / 32. - ARM) / scales
            data.qpos[:7] = (0., 0., 0., 1., 0., 0., 0.)
            controls.append(control)
        points.append(target)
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


def coordinated_tcp(time):
    """Cartesian approach and lift with a deeper grip on the jaw pads."""
    lower = np.clip((time - .5) / 1., 0., 1.)
    lower = lower**2 * (3. - 2. * lower)
    lift = np.clip((time - 2.2) / 1.8, 0., 1.)
    lift = lift**2 * (3. - 2. * lift)
    world = np.column_stack((.72 - .034 * lower, np.zeros_like(time),
                             .087 - .073 * lower + .242 * lift))
    return COORDINATED_ROTATION.inv().apply(world - (0., 0., COORDINATED_HEIGHT))


class CoordinatedPlacementController(nn.Module):
    """Local Cartesian-to-motor calibration with position and gravity feedforward."""

    def __init__(self, *, max_forward=.2522):
        super().__init__()
        self.max_wheel_speed = max_forward / .097
        points = coordinated_tcp(np.arange(0., 4.80, .02))
        model = load_robot_spec_model("m1_piper")
        data = mujoco.MjData(model)
        data.qpos[:7] = (0., 0., COORDINATED_HEIGHT,
                         *COORDINATED_ROTATION.as_quat(scalar_first=True))
        ids = [model.joint(name).id for name in M1_JOINTS]
        qpos = model.jnt_qposadr[ids]
        data.qpos[qpos] = LEGS + ARM
        dofs = model.jnt_dofadr[ids[-6:]]
        lower, upper = model.jnt_range[ids[-6:]].T
        tool = model.body(TCP_BODY).id
        wrist = WRIST_WORLD.as_matrix()
        scales = np.asarray(PLACE_ACTION_SCALES[-6:])
        jac_position = np.zeros((3, model.nv))
        jac_rotation = np.zeros_like(jac_position)
        actions, jacobians = [], []
        state = np.array(ARM)

        def residual(q, target):
            data.qpos[qpos[-6:]] = q
            mujoco.mj_kinematics(model, data)
            rotation = data.xmat[tool].reshape(3, 3)
            return np.r_[data.xpos[tool] + rotation @ TCP_OFFSET - target,
                         .18 * Rotation.from_matrix(rotation @ wrist.T).as_rotvec()]

        for point in points:
            target = COORDINATED_ROTATION.apply(point) + (0., 0., COORDINATED_HEIGHT)
            result = least_squares(residual, np.clip(state, lower + .001, upper - .001),
                                   args=(target,), bounds=(lower + .001, upper - .001), max_nfev=22)
            state = result.x
            data.qpos[qpos[-6:]] = state
            mujoco.mj_forward(model, data)
            lever = data.xmat[tool].reshape(3, 3) @ TCP_OFFSET
            mujoco.mj_jac(model, data, jac_position, jac_rotation, data.xpos[tool] + lever, tool)
            jac = np.vstack((jac_position[:, dofs], .18 * jac_rotation[:, dofs]))
            local = np.linalg.solve(jac.T @ jac + .002 * np.eye(6), jac.T)[:, :3]
            actions.append((state + data.qfrc_bias[dofs] / 32. - ARM) / scales)
            jacobians.append((local @ COORDINATED_ROTATION.as_matrix()) / scales[:, None])
        self.register_buffer("points", torch.as_tensor(points, dtype=torch.float32))
        self.register_buffer("actions", torch.as_tensor(np.array(actions), dtype=torch.float32))
        self.register_buffer("jacobians", torch.as_tensor(np.array(jacobians), dtype=torch.float32))

    def forward(self, obs, command):
        diff = command[:, None, 3:6] - self.points
        indices = diff.square().sum(-1).argmin(-1)
        local = command[:, 3:6] - self.points[indices]
        correction = (self.jacobians[indices] @ local[:, :, None]).squeeze(-1)
        arm = self.actions[indices] + correction.clamp(-.10, .10)
        wheel_limit = self.max_wheel_speed / PLACE_ACTION_SCALES[3]
        wheel = (command[:, :1] / (.097 * PLACE_ACTION_SCALES[3])).clamp(-wheel_limit, wheel_limit)
        legs = torch.cat((torch.zeros_like(command[:, :3]), wheel), dim=-1).repeat(1, 4)
        return torch.cat((legs, arm), dim=-1).clamp(-.999, .999).atanh()
