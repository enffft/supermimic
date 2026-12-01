"""Contact-driven reward for M1 diagonal wheel-leg transitions."""

import numpy as np
import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

from supermimic.kinematics.rotations import quat_apply


WHEELS = ("FAR", "FBL", "RAR", "RBL")
LOAD_SENSOR = "m1_wheel_loads"
WHEEL_RADIUS = .0975


def configure_wheel_loads(cfg):
    cfg.scene.sensors += (ContactSensorCfg(
        name=LOAD_SENSOR, primary=ContactMatch("body", r"(FAR|FBL|RAR|RBL)_FOOT_LINK", "robot"),
        secondary=ContactMatch("geom", "terrain"), fields=("force",), reduce="netforce",
    ),)


def gait_command(command):
    return (command[..., 1].abs() > .025) | (command[..., 2].abs() > .08)


def gait_progress(command, actual):
    """Project the signed motion onto the lateral and yaw command."""
    unit = command.new_tensor((.12, .32))
    target = command[..., 1:3] / unit
    return (((actual[..., 1:3] / unit) * target).sum(-1) /
            target.square().sum(-1).clamp_min(.10)).clamp(0., 1.)


def diagonal_support(load):
    """Score both diagonals using the weaker support and heavier swing wheel."""
    pair_load = load[..., [0, 3, 1, 2]].reshape(*load.shape[:-1], 2, 2)
    stance = ((pair_load.amin(dim=-1) - 15.) / 50.).clamp(0., 1.)
    # Keep a partial-unloading signal even while both diagonals carry a heavy load.
    excess = (pair_load.amax(dim=-1) - 12.).clamp_min(0.) / 82.
    unload = (1. + excess).reciprocal().square()
    soft = stance * unload.flip((-1,))
    confirmed = (pair_load.amin(dim=-1) >= 40.) & (pair_load.amax(dim=-1).flip((-1,)) < 18.)
    return soft, confirmed


class DiagonalTransitions:
    """Confirm an alternating pair only after three consecutive loaded samples."""

    def __init__(self, count, device, step_dt):
        self.step_dt = step_dt
        self.count = torch.zeros((count, 2), dtype=torch.long, device=device)
        self.last_pair = torch.full((count,), -1, dtype=torch.long, device=device)
        self.age = torch.zeros(count, device=device)

    def update(self, confirmed, active):
        self.count = torch.where(confirmed & active[:, None], self.count + 1, 0)
        observed = self.count.argmax(dim=1)
        stable = self.count.amax(dim=1) >= 3
        different = observed != self.last_pair
        register = stable & different & ((self.last_pair < 0) | (self.age >= .14))
        alternated = register & (self.last_pair >= 0)
        self.last_pair = torch.where(active, torch.where(register, observed, self.last_pair), -1)
        holding = active & (self.last_pair >= 0) & ~register
        self.age = torch.where(holding, self.age + self.step_dt, 0.)
        return stable, alternated

    def support_score(self, score):
        """Decay the score for holding the confirmed pair and keep the other pair eligible."""
        hold = 1. - ((self.age - .50) / .45).clamp(0., 1.)
        last_confirmed = self.last_pair[:, None] == self.last_pair.new_tensor((0, 1))
        weighted = torch.where(last_confirmed, score * hold[:, None], score)
        return weighted.amax(dim=1)

    def reset(self, done):
        self.count[done] = 0
        self.last_pair[done] = -1
        self.age[done] = 0.


class ContactGait:
    """Read support force and the lateral velocity at each loaded tire."""

    def __init__(self, env):
        self.robot = env.scene["robot"]
        self.sensor = env.scene[LOAD_SENSOR]
        self.order = [next(i for i, name in enumerate(self.sensor.primary_names)
                           if name.endswith(f"{wheel}_FOOT_LINK")) for wheel in WHEELS]
        self.bodies = [self.robot.body_names.index(f"{wheel}_FOOT_LINK") for wheel in WHEELS]
        model = env.sim.mj_model
        axes = [model.jnt_axis[model.joint(f"robot/{wheel}_FOOT_JOINT").id] for wheel in WHEELS]
        self.axes = torch.as_tensor(np.stack(axes), dtype=torch.float32, device=env.device)
        self.transitions = DiagonalTransitions(env.num_envs, env.device, env.step_dt)

    def observe(self, command):
        load = self.sensor.data.force[:, self.order, 2].abs()
        data = self.robot.data
        axis = quat_apply(data.body_link_quat_w[:, self.bodies], self.axes.expand(len(load), -1, -1))
        radial = -torch.linalg.cross(axis, torch.linalg.cross(axis, axis.new_tensor((0., 0., -1.)).expand_as(axis)))
        lever = WHEEL_RADIUS * torch.nn.functional.normalize(radial, dim=-1)
        velocity = data.body_link_lin_vel_w[:, self.bodies] + torch.linalg.cross(
            data.body_link_ang_vel_w[:, self.bodies], lever,
        )
        lateral_axis = torch.nn.functional.normalize(axis[..., :2], dim=-1)
        slip_per_wheel = (velocity[..., :2] * lateral_axis).sum(dim=-1).abs()
        loaded = load > 18.
        slip = (slip_per_wheel * loaded).sum(dim=1) / loaded.sum(dim=1).clamp_min(1)
        active = gait_command(command)
        return load, slip, active

    def reward(self, command, actual, done, root_height, tilt):
        load, slip, active = self.observe(command)
        active &= ~done & (root_height > .32) & (tilt < .40)
        score, confirmed = diagonal_support(load)
        stable, alternated = self.transitions.update(confirmed, active)
        progress = gait_progress(command, actual)
        balance = self.transitions.support_score(score)
        reward = active * (.90 * balance * (.30 + .70 * progress) + 2.0 * alternated * (.40 + .60 * progress))
        reward -= .65 * (slip / .09).clamp_max(2.) * (~done)
        self.transitions.reset(done)
        return reward, active, stable, alternated, slip
