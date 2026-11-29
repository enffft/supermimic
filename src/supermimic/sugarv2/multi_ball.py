"""Continuous multi-ball curriculum derived from V3 operation schedules."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.robots.spec import M1_ARM_JOINTS
from supermimic.sugarv2 import ground_wbc
from supermimic.sugarv2.ball_task import (
    BASKET_POSITION, GRASP_HOLD_FRAMES, JAW_NAMES, JAW_TRAVEL, BallTask, Reference,
    coordinated_place_references,
)
from supermimic.sugarv2.student import privileged_features

FOUR_BALL_MAX_FORWARD = .45


@dataclass
class MultiPlan:
    reference: Reference
    initial_balls: np.ndarray
    active_ball: np.ndarray
    phase: np.ndarray
    rolling: np.ndarray
    before_release: np.ndarray
    source: list[dict]


def _return_to_pick(previous, following):
    """Move away from the rim with the jaws high before approaching the next ball."""
    t = np.arange(0., 4.8, .02)
    u = (t / 2.7).clip(0., 1.)
    retreat = u**3 * (10. - 15. * u + 6. * u**2)
    root = np.tile(previous.root[-1], (len(t), 1))
    root[:, 0] = np.interp(retreat, (0., 1.), (previous.root[-1, 0], following.root[0, 0]))
    root[:, 7] = np.gradient(root[:, 0], .02)
    # Retrace the calibrated lift in reverse after the wrist has cleared the rim.
    pose_time = np.interp(t, (0., 2.65, 4.10, 4.8), (4., 4., .5, .5))
    command = np.zeros((len(t), 9))
    command[:, :1] = root[:, 7:8]
    command[:, 3:6] = ground_wbc.coordinated_tcp(pose_time)
    blend = np.interp(t, (0., 2.65, 4.1, 4.8), (0., 0., 1., 1.))
    command[:, 4] += (1. - blend) * previous.command[-1, 4] + blend * following.command[0, 4]
    command[:, 6:9] = np.gradient(command[:, 3:6], .02, axis=0)
    tcp = ground_wbc.COORDINATED_ROTATION.apply(command[:, 3:6]) + root[:, :3]
    joints = np.tile(following.joints[0], (len(t), 1))
    ball = np.tile(following.ball[0], (len(t), 1))
    return Reference(following.episode, root, joints, np.zeros_like(joints), tcp, command, ball,
                     np.zeros(len(t), dtype=bool), 0, 0)


def _compile_plan(episode, source, radius, *, fast_carry=False):
    count = len(source)
    rank = np.argsort(np.argsort([-row["basket_slot_m"][0] + .05 * row["basket_slot_m"][1]
                                  for row in source], kind="stable"), kind="stable")
    drop_offsets = np.linspace(.070, .015, count)[rank]
    standoffs = [.43 + .095 * i + .006 * ((row["release_frame"] // 50) % 3)
                 for i, row in enumerate(source)]
    if count == 3:
        standoffs[-1] -= .020
    if count == 4:
        standoffs = [.415 + .082 * i + .004 * ((row["release_frame"] // 50) % 3)
                     for i, row in enumerate(source)]
    ids = [row["ball_id"] for row in source]
    cruise_speeds = (.242, .242, .285, .35) if fast_carry and count == 4 else None
    stages = coordinated_place_references(
        [SimpleNamespace(episode=episode) for _ in source], standoffs=standoffs, drop_offsets=drop_offsets,
        cruise_speeds=cruise_speeds,
    )
    initial = np.zeros((count, 3))
    segments, active, phases, rolling, before = [], [], [], [], []
    for i, (ball_id, stage) in enumerate(zip(ids, stages)):
        initial[ball_id] = stage.ball[0]
        initial[ball_id, 2] = radius
        if i:
            retreat = _return_to_pick(stages[i - 1], stage)
            size = len(retreat.root)
            segments.append(retreat)
            active.extend([ball_id] * size)
            phases.extend([-1.] * size)
            rolling.extend([True] * size)
            before.extend([False] * size)
        size = len(stage.root)
        segments.append(stage)
        active.extend([ball_id] * size)
        phases.extend(np.arange(size) / size)
        rolling.extend(np.arange(size) >= stage.transport_frame)
        before.extend(np.arange(size) < stage.release_frame)
        source[i]["local_pick_world_m"] = initial[ball_id].tolist()
        source[i]["local_drop_x_offset_m"] = float(drop_offsets[i])
        source[i]["local_operation_start_frame"] = len(active) - size
    if count == 4:
        # The last deposited ball can roll for several seconds before settling.
        size = 150
        segments.append(Reference(
            episode, *(np.repeat(getattr(stages[-1], key)[-1:], size, axis=0)
                       for key in ("root", "joints", "velocities", "tcp", "command", "ball", "attached")),
            0, 0,
        ))
        active.extend([ids[-1]] * size)
        phases.extend([1.] * size)
        rolling.extend([True] * size)
        before.extend([False] * size)
    fields = ("root", "joints", "velocities", "tcp", "command", "ball", "attached")
    ref = Reference(episode, *(np.concatenate([getattr(segment, key) for segment in segments])
                               for key in fields), 0, 0)
    return MultiPlan(ref, initial, np.array(active), np.array(phases), np.array(rolling),
                     np.array(before), source)


def load_multi_references(dataset, ball_count, *, fast_carry=False):
    plans = []
    scene = None
    for line in (dataset / "dataset_index.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["ball_count"] != ball_count:
            continue
        if not np.isclose(float(row["dt"]), .02):
            raise ValueError(f"{row['episode_id']} is not a 50 Hz reference")
        candidate = json.loads((dataset / row["scene_path"]).read_text())
        if scene is not None:
            keys = ("ball_mass", "basket_inner_size", "basket_height", "basket_thickness")
            if any(candidate[key] != scene[key] for key in keys):
                raise ValueError("Multi-ball references must share the simulation geometry")
        scene = candidate
        radius = float(scene["balls"][0]["radius"])
        if any(not np.isclose(ball["radius"], radius) for ball in scene["balls"]):
            raise ValueError("The multi-ball curriculum expects equal-radius balls")
        basket = np.asarray(scene["basket_pose"][:3])
        operations = sorted(row["operations"], key=lambda event: event["grasp_start_frame"])
        if sorted(op["ball_id"] for op in operations) != list(range(ball_count)):
            raise ValueError(f"{row['episode_id']} lacks a unique operation per ball")
        with np.load(dataset / row["npz_path"], allow_pickle=False) as clip:
            source = [{
                "ball_id": op["ball_id"], "grasp_start_frame": op["grasp_start_frame"],
                "release_frame": op["release_frame"], "settled_frame": op["settled_frame"],
                "grasp_yaw_rad": float(clip["base_rpy"][op["grasp_start_frame"], 2]),
                "v3_ball_world_m": clip["ball_reference_positions"][0, op["ball_id"]].tolist(),
                "basket_slot_m": (clip["ball_reference_positions"][op["settled_frame"], op["ball_id"]]
                                   - basket).tolist(),
            } for op in operations]
        plans.append(_compile_plan(row["episode_id"], source, radius, fast_carry=fast_carry))
    if len(plans) < 3:
        raise ValueError("Need three or more scene-disjoint references for this ball count")
    return plans, scene


class MultiBallTask(BallTask):
    def __init__(self, plans, scene, device, seed, num_envs, *, deterministic=False, fast_carry=False,
                 settle_seconds=0.):
        self.plans = plans
        self.ball_count = len(plans[0].initial_balls)
        self.max_forward = FOUR_BALL_MAX_FORWARD if fast_carry else .2522
        self.settle_steps = round(settle_seconds / .02)
        self.rows = torch.arange(num_envs, device=device)
        self.initial_balls = torch.tensor(np.stack([p.initial_balls for p in plans]),
                                          device=device, dtype=torch.float32)
        buffers = ("ball_hold", "ball_settle", "ball_grasped", "ball_cleared", "ball_placed")
        for name in buffers:
            dtype = torch.long if name in ("ball_hold", "ball_settle") else torch.bool
            setattr(self, name, torch.zeros((num_envs, self.ball_count), device=device, dtype=dtype))
        self.final_retained = torch.zeros_like(self.ball_placed)
        self.step_ball_contacts = torch.zeros_like(self.ball_placed)
        self.physical_settle = torch.zeros_like(self.ball_settle)
        self.episode_complete = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.last_pos = torch.zeros((num_envs, self.ball_count, 3), device=device)
        self.ball_shift = torch.zeros_like(self.last_pos)
        for name, dtype in (("active_ball", torch.long), ("phase", torch.float32),
                            ("rolling", torch.bool), ("before_release", torch.bool)):
            setattr(self, name, torch.tensor(np.stack([getattr(p, name) for p in plans]), dtype=dtype, device=device))
        super().__init__([p.reference for p in plans], scene, device, seed, num_envs,
                         deterministic=deterministic, ground=True, place=True, ball_count=self.ball_count)

    def configure(self, cfg):
        super().configure(cfg)
        cfg.episode_length_s += self.settle_steps * .02
        if self.deterministic:
            cfg.auto_reset = False

    def clip_end(self, env):
        return env.episode_length_buf + self.start >= self.length[self.clip_id] + self.settle_steps - 1

    def reset_reference(self, env, env_ids):
        # The parent initializes the robot and all task counters. Every free
        # ball is present from this reset onward, including downstream targets.
        super().reset_reference(env, env_ids)
        state = torch.zeros((len(env_ids), 13), device=self.device)
        state[:, 3] = 1.
        base = self.initial_balls[self.clip_id[env_ids]]
        if not self.deterministic:
            self.ball_shift[env_ids, :, :2] = .004 * (
                torch.rand((len(env_ids), self.ball_count, 2), device=self.device, generator=self.rng) - .5
            )
        for i, name in enumerate(self.ball_names):
            state[:, :3] = base[:, i] + self.ball_shift[env_ids, i]
            env.scene[name].write_root_state_to_sim(state, env_ids)
        for value in (self.ball_hold, self.ball_settle, self.ball_grasped, self.ball_cleared,
                      self.ball_placed, self.physical_settle):
            value[env_ids] = 0

    def _physics(self, env):
        robot, tcp, _ = self.objects(env)
        balls = [env.scene[name].data for name in self.ball_names]
        pos = torch.stack([ball.root_link_pos_w for ball in balls], dim=1)
        vel = torch.stack([ball.root_link_lin_vel_w for ball in balls], dim=1)
        jaws = torch.stack([env.scene["grasp_contacts" if i == 0 else f"grasp_contacts_{i}"].data.found > 0
                            for i in range(self.ball_count)], dim=1)
        return robot, tcp, pos, vel, jaws

    def reward(self, env):
        robot, tcp, pos, vel, jaws = self._physics(env)
        ids, frame = self.clip_id, self.frame(env)
        target = self.active_ball[ids, frame]
        both = jaws.all(dim=-1)
        lifted = both & (pos[..., 2] > self.radius + .05)
        self.ball_hold = torch.where(lifted, self.ball_hold + 1, 0)
        fresh_grasp = (self.ball_hold >= GRASP_HOLD_FRAMES) & ~self.ball_grasped
        self.ball_grasped |= fresh_grasp
        eligible = ((pos[..., :2] - self.basket[:2]).abs() + self.radius <= self.half).all(dim=-1)
        self.ball_cleared |= both & self.ball_grasped & eligible & (pos[..., 2] - self.radius > self.top)
        self.basket_collision = (env.scene["basket_collision"].data.found > 0).any(dim=-1)
        self.basket_touched |= self.basket_collision
        support = torch.stack([
            (env.scene["basket_support" if i == 0 else f"basket_support_{i}"].data.found > 0).any(dim=-1)
            for i in range(self.ball_count)
        ], dim=1)
        inside = (eligible & support & (pos[..., 2] >= self.radius) & (pos[..., 2] < self.top - self.radius)
                  & (vel.norm(dim=-1) < .08) & ~jaws.any(dim=-1))
        self.physical_settle = torch.where(inside, self.physical_settle + 1, 0)
        inside &= self.ball_cleared & ~self.basket_touched[:, None]
        self.ball_settle = torch.where(inside, self.ball_settle + 1, 0)
        self.final_retained = self.ball_settle >= GRASP_HOLD_FRAMES
        fresh_place = self.final_retained & ~self.ball_placed
        self.ball_placed |= fresh_place
        self.episode_complete = (self.final_retained & self.ball_placed).all(dim=-1) & ~env.reset_terminated
        self.grasp_event = fresh_grasp.sum(dim=-1)
        self.place_event = fresh_place.sum(dim=-1)
        self.last_pos = pos
        self.step_ball_contacts = both
        delta = self.ball_shift[self.rows, target]
        actual = pos[self.rows, target]
        self.distance = (tcp - actual).norm(dim=-1)
        true_target = self.data["ball"][ids, frame] + delta
        ref_tcp = self.data["tcp"][ids, frame] + delta
        intended = self.data["attached"][ids, frame]
        contact = both[self.rows, target]
        carry_error = (actual - true_target).square().sum(-1)
        near = torch.exp(-self.distance.square() / .08**2) * self.before_release[ids, frame]
        score = (2. * torch.exp(-(tcp - ref_tcp).square().sum(-1) / .045**2) + .6 * near
                 + 2. * intended * contact * torch.exp(-carry_error / .12**2)
                 + 3. * lifted[self.rows, target] + 3. * self.grasp_event
                 + 1.5 * self.final_retained.sum(-1) + 14. * self.place_event)
        ref_speed = self.data["root"][ids, frame, 7:9]
        score -= 1.5 * (robot.root_link_lin_vel_w[:, :2] - ref_speed).norm(dim=-1)
        self.received_reward = score - 2. * self.basket_collision - 5. * env.reset_terminated
        return self.received_reward

    def observations(self):
        env = self.env
        robot, tcp, all_pos, all_vel, jaws = self._physics(env)
        ids, frame = self.clip_id, self.frame(env)
        target = self.active_ball[ids, frame]
        pos, quat = robot.root_link_pos_w, robot.root_link_quat_w
        ball, velocity = all_pos[self.rows, target], all_vel[self.rows, target]
        entity = env.scene["robot"]
        arm_ids = entity.find_joints(M1_ARM_JOINTS, preserve_order=True)[0]
        jaw_ids = entity.find_joints(JAW_NAMES, preserve_order=True)[0]
        live = privileged_features(pos, quat, robot.root_link_lin_vel_w, robot.root_link_ang_vel_w,
                                   robot.joint_pos[:, arm_ids], robot.joint_vel[:, arm_ids], tcp, ball,
                                   self.basket.expand_as(pos), jaws[self.rows, target].all(dim=-1))
        phase = self.phase[ids, frame]
        live = torch.cat((live, robot.joint_pos[:, jaw_ids] / JAW_TRAVEL,
                          quat_apply_inverse(quat, velocity), self.ball_grasped[self.rows, target, None],
                          self.filtered_command, phase.clamp_min(0.)[:, None],
                          self.ball_cleared[self.rows, target, None]), dim=-1)
        local_balls = quat_apply_inverse(quat[:, None].expand(-1, self.ball_count, -1), all_pos - pos[:, None])
        live = torch.cat((live, local_balls.flatten(1), self.ball_placed.float(),
                          (phase < 0)[:, None]), dim=-1)
        ref_root = self.data["root"][ids, frame, :3]
        cmd = self.data["command"][ids, frame].clone()
        jitter = self.ball_shift[self.rows, target]
        cmd[:, 3:6] += quat_apply_inverse(quat, jitter) * self.before_release[ids, frame, None]
        error = ref_root[:, 0] - pos[:, 0]
        if self.ball_count == 4:
            # Recenter on a ball that moved during an earlier operation.
            # Blend back to the basket approach once the ball is carried.
            displacement = ball - self.initial_balls[ids, target] - jitter
            weight = ((.32 - phase) / .05).clamp(0., 1.) * (phase >= 0.)
            error += displacement[:, 0].clamp(-.10, .10) * weight
            cmd[:, 4] += displacement[:, 1].clamp(-.060, .060) * weight
        move = (cmd[:, 0] + 2.13 * error).clamp(-self.max_forward, self.max_forward)
        hold = (.097 * 22. * error).clamp(-.0776, .0776)
        cmd[:, 0] = torch.where(self.rolling[ids, frame], move, hold)
        jaw = self.data["joints"][ids, frame, -2:].mean(dim=-1, keepdim=True) / JAW_TRAVEL
        desired = torch.cat((cmd, jaw), dim=-1)
        ref = torch.cat((desired, quat_apply_inverse(quat, ref_root - pos),
                         quat_apply_inverse(quat, self.data["ball"][ids, frame] + jitter - ball),
                         self.data["attached"][ids, frame, None]), dim=-1)
        return live, ref, desired


@torch.no_grad()
def evaluate_multi(task, wbc, limits, actor, task_inputs, *, record):
    env = task.env
    obs, _ = env.reset()
    active = torch.ones(task.count, device=task.device, dtype=torch.bool)
    falls = torch.zeros_like(active)
    steps = torch.zeros_like(task.hold)
    collisions = torch.zeros_like(steps)
    result = torch.zeros((*task.ball_grasped.shape, 4), device=task.device, dtype=torch.bool)
    contact_frames = torch.zeros_like(task.ball_hold)
    final_pos = task._physics(env)[2].clone()
    start_pos = final_pos.clone()
    max_height = final_pos[..., 2].clone()
    frames = [env.sim.data.qpos.cpu().numpy().copy()] if record is not None else None
    horizon = int(task.length.max()) - 1 + task.settle_steps
    for _ in range(horizon):
        live, privileged, baseline = task_inputs(task, limits)
        action = baseline if actor is None else actor(privileged if actor.teacher else live, baseline).tanh()
        obs, _, fall, timeout, _ = task.apply(wbc, obs["policy"], limits.decode(action))
        falls |= active & fall
        collisions += active & task.basket_collision
        steps += active
        status = torch.stack((task.ball_grasped, task.ball_cleared, task.ball_placed,
                              task.physical_settle >= GRASP_HOLD_FRAMES), dim=-1)
        result = torch.where(active[:, None, None], status, result)
        contact_frames += active[:, None] & task.step_ball_contacts
        final_pos = torch.where(active[:, None, None], task.last_pos, final_pos)
        max_height = torch.where(active[:, None], max_height.maximum(task.last_pos[..., 2]), max_height)
        if frames is not None:
            frames.append(env.sim.data.qpos.cpu().numpy().copy())
        done = fall | timeout
        active &= ~done
        if not active.any():
            break
        if done.any():
            obs, _ = env.reset(env_ids=done.nonzero(as_tuple=False).flatten())
    success = result.all(dim=(1, 2)) & ~falls & (collisions == 0)
    results = {}
    for i, plan in enumerate(task.plans):
        episode = plan.reference.episode
        results[episode] = {
            "steps": int(steps[i]), "complete": bool(success[i]), "fell": bool(falls[i]),
            "extra_settle_seconds": task.settle_steps * env.step_dt,
            "robot_basket_contact_frames": int(collisions[i]),
            "grasped_count": int(result[i, :, 0].sum()),
            "retained_count": int(result[i, :, 3].sum()),
            "operation_order": [row["ball_id"] for row in plan.source],
            "balls": [
                {"ball_id": ball, "physical_grasp": grasp, "cleared_rim_while_held": rim,
                 "physical_place": place, "retained_at_end": retained,
                 "both_jaws_contact_frames": int(contact_frames[i, ball]),
                 "max_ball_height_m": float(max_height[i, ball]),
                 "start_world_m": start_pos[i, ball].tolist(),
                 "final_world_m": final_pos[i, ball].tolist()}
                for ball, (grasp, rim, place, retained) in enumerate(result[i].tolist())
            ],
        }
    if frames is not None:
        poses = np.stack(frames)
        best = int((100 * success.int() + 10 * result[..., 3].sum(1) + result[..., 0].sum(1)).argmax())
        for i, plan in enumerate(task.plans):
            episode = plan.reference.episode
            path = record.with_name(f"{record.stem}_{episode}").with_suffix(".npz")
            data = dict(qpos=poses[:int(steps[i]) + 1, i], dt=env.step_dt, episode_id=episode)
            np.savez_compressed(path, **data)
            if i == best:
                np.savez_compressed(record.with_suffix(".npz"), **data)
    return results
