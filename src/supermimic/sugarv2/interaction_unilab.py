"""Batched native MuJoCo lanes for the shared M1 interaction teacher."""

from math import cos, pi

import mujoco
import numpy as np
import torch
from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg
from unisim.backend.base import TensorIOSpec

from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse, quat_mul
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES, JAW_NAMES, JAW_TRAVEL
from supermimic.sugarv2.control import TCP_BODY, TCP_OFFSET
from supermimic.sugarv2.interaction_reference import BUTTON, DT, GRASP, HANDLE, PUSH, TASKS


class Lane:
    """A physical scene replicated across one task's lane allocation."""

    def __init__(self, clip, xml, count, cpu_ids, center, scale, rng, *, assist=True, evaluation=False,
                 offset=(0., 0., 0.), tcp_offset=TCP_OFFSET, independent_references=False, extra_sensors=()):
        self.clip, self.count = clip, count
        self.rng, self.assist, self.evaluation = rng, assist, evaluation
        self.offset = torch.tensor(offset)
        self.tcp_offset = torch.tensor(tcp_offset, dtype=torch.float32)
        self.rows = torch.arange(count)
        self.target_ids = torch.arange(len(clip.targets))
        model = self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.decimation = round(DT / model.opt.timestep)
        if not np.isclose(self.decimation * model.opt.timestep, DT) or model.nmocap:
            raise ValueError("Expected a passive 50 Hz closed-loop scene")
        names = M1_JOINTS + JAW_NAMES
        robot_joints = [model.joint(f"robot/{name}").id for name in names]
        self.robot_q = torch.tensor(model.jnt_qposadr[robot_joints].copy(), dtype=torch.long)
        self.robot_v = torch.tensor(model.jnt_dofadr[robot_joints].copy(), dtype=torch.long)
        self.motors = [np.flatnonzero(model.actuator_trnid[:, 0] == j).item() for j in robot_joints]
        limited = torch.from_numpy(model.jnt_limited[robot_joints[:-2]] != 0)
        bounds = torch.from_numpy(model.jnt_range[robot_joints[:-2]].astype(np.float32))
        self.lower = torch.where(limited, bounds[:, 0], -torch.inf)
        self.upper = torch.where(limited, bounds[:, 1], torch.inf)
        self.center, self.scale = torch.tensor(center), torch.tensor(scale)
        self.origin = torch.as_tensor(clip.origin, dtype=torch.float32)
        self.floor = float(clip.scene["floor_height"])
        self.object_joints = [model.joint(target.joint).qposadr.item() if target.joint else 0 for target in clip.targets]
        self.kinds = torch.tensor([target.kind for target in clip.targets])
        self.free = self.kinds == GRASP
        self.handle = self.kinds == HANDLE
        self.button = self.kinds == BUTTON
        self.push = self.kinds == PUSH
        self.jointed = self.button | self.handle
        self.goal = torch.from_numpy(np.stack([target.goal for target in clip.targets]).astype(np.float32))
        self.initial = torch.from_numpy(np.stack([target.initial for target in clip.targets]).astype(np.float32))
        self.anchor = torch.from_numpy(np.stack([target.anchor for target in clip.targets]).astype(np.float32))
        self.travel = torch.tensor([target.travel for target in clip.targets])
        self.radii = torch.tensor([target.radius for target in clip.targets])
        self.origins = torch.tensor(clip.root.copy(), dtype=torch.float32)
        self.origins[:, :3] += self.origin
        self.joints = torch.tensor(clip.joints, dtype=torch.float32)
        self.velocities = torch.tensor(clip.velocities, dtype=torch.float32)
        self.slots = torch.tensor(clip.slot)
        self.impact = torch.tensor([x.impact for x in clip.targets])
        self.grasp_start = torch.tensor([x.start for x in clip.targets])
        self.release = torch.tensor([x.release for x in clip.targets])
        close = [self.joints[x.impact:x.start + 1, -2:].mean(-1).min().item() for x in clip.targets]
        self.opening = torch.tensor([max(.025, jaw + .004) for jaw in close])
        self.frame = torch.zeros(count, dtype=torch.long)
        self.elapsed = torch.zeros_like(self.frame)
        self.roots = torch.from_numpy(model.qpos0.astype(np.float32)).repeat(count, 1)
        self.controls = torch.zeros(count, model.nu)
        self.angular_zero = torch.zeros(count, model.nv)
        self.hold_ids = [model.equality(f"hold_{i}").id
                         if not independent_references and target.kind in (GRASP, HANDLE) else -1
                         for i, target in enumerate(clip.targets)]
        self.grip_sensors = tuple(tuple(f"grip_{i}_{j}" for j in range(2)) for i in range(len(clip.targets)))
        self.basket_sensors = tuple(f"floor_{i}" for i, x in enumerate(clip.targets) if x.radius)
        self.extra_sensors = extra_sensors
        self.body_names = (f"robot/{TCP_BODY}", *(x.body for x in clip.targets))
        self.backend = create_backend("mujoco", SceneCfg(model_file=str(xml)), count, model.opt.timestep,
                                      base_name="robot/BASE_LINK", cpu_ids=cpu_ids,
                                      body_state_required=True, tracked_body_names=("robot/BASE_LINK", *self.body_names))
        try:
            self.backend.materialize()
            self.io = self.backend.bind_host_bridge_io(TensorIOSpec(
                state_fields=("qpos", "qvel"), sensor_names=(
                    *(name for pair in self.grip_sensors for name in pair), *self.basket_sensors, *extra_sensors,
                ), body_names=self.body_names, body_fields=("pos_w", "quat_w"), device="cpu",
            ))
            if model.neq:
                pool = self.backend._pool
                self.eq_active = torch.from_numpy(pool.bind("eq_active")).view(torch.bool)
                self.eq_data = torch.from_numpy(pool.expand("eq_data"))
            else:
                self.eq_active = torch.zeros(count, 0, dtype=torch.bool)
                self.eq_data = None
            shape = (count, len(clip.targets))
            self.grip = torch.zeros(shape, dtype=torch.long)
            self.settle = torch.zeros_like(self.grip)
            self.qualified = torch.zeros(shape, dtype=torch.bool)
            self.assisted = torch.zeros_like(self.qualified)
            self.released = torch.zeros_like(self.qualified)
            self.pressed = torch.zeros_like(self.qualified)
            self.completed = torch.zeros_like(self.qualified)
            self.peak = torch.zeros(shape)
            self.max_height = torch.zeros(shape)
            self.object_velocity = torch.zeros((*shape, 3))
            self.fallen = torch.zeros(count, dtype=torch.bool)
            self.last = torch.zeros(count, 23)
        except BaseException:
            self.backend.close()
            raise

    def close(self):
        self.backend.close()

    def refresh(self):
        p = self.io.read_state_sensors()
        self.qpos, self.qvel = p["qpos"], p["qvel"]
        views = self.io.get_body_pose_views()
        self.tool, self.tool_q = views.pos_w[:, 0], views.quat_w[:, 0]
        self.tcp = self.tool + quat_apply(self.tool_q, self.tcp_offset.expand_as(self.tool))
        self.objects, self.object_q = views.pos_w[:, 1:], views.quat_w[:, 1:]
        self.points = self.objects + quat_apply(self.object_q, self.anchor.expand_as(self.objects))
        self.local = quat_apply_inverse(self.tool_q[:, None].expand_as(self.object_q), self.points - self.tcp[:, None])
        self.normal = torch.stack([
            torch.cat([p[name][:, :1] for name in pair], dim=1) for pair in self.grip_sensors
        ], dim=1).clamp_min(0.)
        self.progress = self.qpos[:, self.object_joints] / self.travel
        self.progress = torch.where(self.jointed, self.progress, 0.)
        if self.basket_sensors:
            self.basket_support = torch.cat([p[name][:, :1] for name in self.basket_sensors], dim=1) > 0.
        if self.extra_sensors:
            self.extra_sensor_values = torch.cat([p[name] for name in self.extra_sensors], dim=1)

    def reset(self, ids):
        if not ids.numel():
            return
        self.frame[ids] = 0
        if not self.evaluation:
            first = int(self.impact.min())
            # Keep all objects at their physical spawn. RSI only samples
            # pre-contact robot states and cannot seed assisted holds.
            pick = torch.randint(max(1, first - 5), (len(ids),), generator=self.rng)
            use_rsi = torch.rand(len(ids), generator=self.rng) < .45
            self.frame[ids] = torch.where(use_rsi, pick, 0)
        idx = self.frame[ids]
        qpos = self.roots[ids].clone()
        qvel = self.angular_zero[ids].clone()
        ref = self.origins[idx]
        qpos[:, :7] = ref[:, :7]
        qvel[:, :3] = ref[:, 7:10]
        qvel[:, 3:6] = quat_apply_inverse(ref[:, 3:7], ref[:, 10:13])
        qpos[:, self.robot_q] = self.joints[idx]
        qvel[:, self.robot_v] = self.velocities[idx]
        perturbation = self.offset.expand(len(ids), -1)
        if not self.evaluation:
            perturbation = (torch.rand((len(ids), 3), generator=self.rng) * 2. - 1.) * torch.tensor([.027, .027, .05])
        qpos[:, :2] += perturbation[:, :2]
        theta = perturbation[:, 2] * .5
        yaw = torch.stack((theta.cos(), torch.zeros_like(theta), torch.zeros_like(theta), theta.sin()), dim=1)
        qpos[:, 3:7] = quat_mul(yaw, qpos[:, 3:7])
        self.eq_active[ids] = False
        for value in (self.grip, self.settle, self.qualified, self.assisted, self.released, self.pressed,
                      self.completed, self.peak, self.max_height, self.elapsed, self.fallen, self.last):
            value[ids] = 0
        self.backend.set_state_tensor(ids, qpos, qvel)
        self.refresh()
        self.object_velocity[ids] = 0.

    def state(self):
        slot = self.slots[self.frame]
        idx = (self.rows, slot)
        q = self.qpos[:, self.robot_q].clone()
        q[:, [3, 7, 11, 15]] = 0.
        latch = torch.zeros_like(self.qualified)
        for i, eq in enumerate(self.hold_ids):
            if eq >= 0:
                latch[:, i] = self.eq_active[:, eq]
        root_q = self.qpos[:, 3:7]
        category = self.tcp.new_zeros(self.count, len(TASKS))
        category[:, tuple(TASKS).index(self.clip.episode)] = 1.
        return torch.cat((
            self.qpos[:, :3] - self.origin, root_q, self.qvel[:, :3], quat_apply(root_q, self.qvel[:, 3:6]),
            q, self.qvel[:, self.robot_v], self.tcp - self.origin, self.points[idx] - self.origin,
            self.object_velocity[idx], (self.normal[idx] > .05).float(),
            self.progress[idx][:, None],
            latch[idx][:, None].float(), category,
        ), dim=1)

    def apply_action(self, action):
        self.last.copy_(action)
        self.controls[:, self.motors[:-2]] = (self.center + self.scale * action[:, :-1]).clamp(self.lower, self.upper)
        jaw = (action[:, -1] + 1.) * (.5 * JAW_TRAVEL)
        self.controls[:, self.motors[-2:]] = jaw[:, None].expand(-1, 2)
        return jaw

    def step(self, raw_action):
        action = raw_action.clamp(-1., 1.)
        previous = self.state()
        jaw = self.apply_action(action)
        slot = self.slots[self.frame]
        target_active = slot[:, None] == self.target_ids
        for i, eq in enumerate(self.hold_ids):
            if eq < 0:
                continue
            active = self.eq_active[:, eq]
            opened = jaw > self.opening[i]
            self.released[:, i] |= opened & (active | self.qualified[:, i]) & target_active[:, i]
            engage = (self.assist & ~opened & self.qualified[:, i] & ~active
                      & ~self.released[:, i] & target_active[:, i])
            if engage.any():
                anchor = self.local[engage, i] + self.tcp_offset
                self.eq_data[engage, eq, :3] = anchor.to(self.eq_data.dtype)
                self.eq_data[engage, eq, 3:6] = self.anchor[i].to(self.eq_data.dtype)
            self.assisted[:, i] |= engage
            active.copy_((active & ~opened) | engage)
        prev_local = self.local.clone()
        prev_points = self.points.clone()
        self.io.write_control(self.controls)
        self.io.step(nsteps=self.decimation)
        self.refresh()
        self.object_velocity.copy_((self.points - prev_points) / DT)
        self.elapsed += 1
        self.frame.add_(1).clamp_(max=len(self.clip.root) - 1)
        dual = (self.normal > .05).all(dim=-1)
        speed = (self.local - prev_local).norm(dim=-1) / DT
        raised = self.points[..., 2] - self.initial[:, 2] >= .028
        self.max_height = self.max_height.maximum((self.points[..., 2] - self.initial[:, 2]).clamp_min(0.))
        eligible = dual & (self.local.norm(dim=-1) < .045) & (speed < .35)
        eligible &= (self.handle | (self.free & raised))
        eligible &= target_active & (self.frame[:, None] >= self.impact) & (jaw[:, None] <= self.opening)
        self.grip.copy_(torch.where(eligible, self.grip + 1, 0))
        old_qualified = self.qualified.clone()
        self.qualified |= self.grip >= GRASP_HOLD_FRAMES
        free_rotation_error = 2. * (self.object_q * self.goal[:, 3:7]).sum(-1).abs().clamp_max(1.).acos()
        placed = ((self.points - self.goal[:, :3]).norm(dim=-1) <= .05) & (
            (free_rotation_error <= pi / 9) | self.push)
        if self.basket_sensors:
            scene = self.clip.scene
            basket = self.points.new_tensor(scene["basket_pose"][:3])
            half = self.points.new_tensor(scene["basket_inner_size"]) / 2
            delta = self.points - basket
            placed = ((delta[..., :2].abs() + self.radii[:, None]) <= half).all(-1) & (
                delta[..., 2] < scene["basket_height"]) & self.basket_support
        settled = self.object_velocity.norm(dim=-1) < .05
        released = (jaw[:, None] > self.opening) & ~dual
        self.released |= released & self.qualified & target_active
        eligible_place = placed & settled & ((self.free & self.released & ~dual) | self.push)
        self.settle.copy_(torch.where(eligible_place, self.settle + 1, 0))
        self.peak = self.peak.maximum(self.progress)
        self.pressed |= self.button & (self.progress >= .90) & (self.normal > .05).any(-1)
        # End-state joint progress matters for drawers/doors; pressing requires return.
        finished = ((self.settle >= 12) & (self.free | self.push)) | (
            self.handle & (self.progress >= .90) & self.qualified & self.released) | (
            self.button & self.pressed & (self.progress.abs() < .15) & (self.frame[:, None] >= self.release))
        new = finished & ~self.completed
        self.completed |= finished
        tilt = 2. * self.qpos[:, 4:6].square().sum(-1)
        self.fallen = (self.qpos[:, 2] < self.floor + .18) | (tilt > 1. - cos(pi / 4))
        timeout = self.frame >= len(self.clip.root) - 1
        return previous, self.fallen, timeout, new.sum(-1), (self.qualified & ~old_qualified).sum(-1)

    def success(self):
        # A handle can be released and then pushed back. Report final travel,
        # and require objects that were placed to remain at their target.
        final = torch.where(self.handle, self.completed & (self.progress >= .90),
                            torch.where(self.button, self.completed & (self.progress.abs() < .15), self.settle >= 12))
        return final & ~self.fallen[:, None]
