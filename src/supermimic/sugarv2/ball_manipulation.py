"""Single-ball physical interaction and training-only reference guidance."""

from math import tau
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.kinematics.rotations import (
    heading_quat,
    matrix_from_quat,
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
)
from supermimic.sugarv2.ball_reference import (
    DIAGONALS,
    DT,
    ReferenceClock,
    gait_timing,
    interpolate_quat,
    phase_error,
)
from supermimic.sugarv2.ball_reset import TRACKING_POOL_PHASES, BallStatePool
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES, JAW_TRAVEL, BallTask
from supermimic.sugarv2.ball_tracker_config import TRACKER_TUNING
from supermimic.sugarv2.control import TCP_BODY
from supermimic.sugarv2.hierarchical import PLANNER_SIZE, command_errors
from supermimic.sugarv2.wbc import frame_commands

WHEELS = (3, 7, 11, 15)
POSITION_JOINTS = tuple(i for i in range(24) if i not in WHEELS)
CRITIC_SIZE = PLANNER_SIZE + 2 * 16 + 12
STAGED_CRITIC_SIZE = CRITIC_SIZE + 1 + 16
APPROACH_RADIUS = 0.738  # Median root-to-ball distance at grasp start in the training split.
ASSIST_MAX_FORCE = 0.45
INIT_SOURCES = ("full", "rsi", "pspi")
PLANNER_DRIFT_LIMIT = (0.008, 0.008, 0.008, 0.015, 0.015, 0.015, 0.035, 0.035, 0.02)
COMMAND_DRIFT_LIMIT = (0.04, 0.04, 0.075, 0.008, 0.025, 0.025, 0.008, 0.008, 0.008)
MOTION_WEIGHTS = (1.0, 0.7, 1.0)
COMMAND_WEIGHTS = (0.35, 0.25, 0.30, 0.25, 0.10)


class BallManipulation(BallTask):
    def __init__(
        self,
        refs,
        scene,
        xml,
        commands,
        envelope,
        *,
        count,
        seed,
        cpu_ids,
        training=True,
        pickup=True,
        adaptive=True,
        pspi=True,
        wait_seconds=2.0,
        stage=None,
        clock_mode="events",
        assist_hold=False,
        follow_hold=False,
        contact_gait=False,
    ):
        if contact_gait and stage != "tracker":
            raise ValueError("Reference gait and residual jaw require the Stage 1 Tracker")
        if contact_gait and any(r.contact_mask is None for r in refs):
            raise ValueError("Contact-gait training requires NPZ wheel contact, phase and clearance")
        self.contact_gait = contact_gait
        self.center, self.scales = envelope
        self.commands = commands
        self.training = training
        self.pickup = pickup
        self.stage = stage
        self.assist_hold = assist_hold or follow_hold
        self.follow_hold = follow_hold
        self.assist_force = torch.zeros(count)
        self.clock = ReferenceClock(
            refs,
            count,
            adaptive=adaptive,
            mode=clock_mode if stage else None,
            wait_seconds=wait_seconds,
            pickup=pickup,
        )
        self.pool = None
        if training and pspi:
            self.pool = BallStatePool(phases=TRACKING_POOL_PHASES) if stage else BallStatePool()
        self.init_source = torch.zeros(count, dtype=torch.long)
        self.init_counts = torch.zeros(3, dtype=torch.long)
        self.rows = torch.arange(count)
        self.grasp_start = torch.tensor([r.events["grasp_start"] for r in refs])
        self.start_rsi = torch.tensor([max(r.events["prepare_start"], r.grasp_frame - 45) for r in refs])
        self.end_rsi = (self.grasp_start - 4).maximum(self.start_rsi)
        if stage:
            frames = []
            for ref in refs:
                valid = np.flatnonzero(
                    ~ref.attached[: ref.grasp_frame]
                    & (ref.ball[: ref.grasp_frame, 2] <= scene["balls"][0]["radius"] + 0.008)
                )
                if len(valid) < 5:
                    raise ValueError(f"Too few pregrasp ground frames in {ref.episode}")
                near = np.searchsorted(valid, ref.grasp_frame - 45)
                split = np.linspace(0, np.clip(near, 4, len(valid) - 1), 5).astype(int)
                bounds = np.r_[split, len(valid)]
                frames.append((valid, bounds))
            self.rsi_bounds = torch.as_tensor(np.stack([bounds for _, bounds in frames]))
            width = max(len(valid) for valid, _ in frames)
            self.rsi_frames = torch.as_tensor(
                np.stack([valid[np.arange(width).clip(max=len(valid) - 1)] for valid, _ in frames])
            )
        self.counter = {
            name: torch.zeros(count, dtype=torch.long)
            for name in ("grip", "hold", "episode_hold", "loss", "settle")
        }
        self.flag = {
            name: torch.zeros(count, dtype=torch.bool)
            for name in (
                "first_contact",
                "grasp",
                "lift",
                "ready",
                "release_intent",
                "released",
                "placed",
                "hold_1s",
                "hold_2s",
                "collision",
                "assisted",
                "restored_hold",
                "restored_stable",
            )
        }
        self.history = {
            "local_ball": torch.zeros(count, 3),
            "slip": torch.zeros(count, 3),
            "have_ball_history": torch.zeros(count, dtype=torch.bool),
            "basket_distance": torch.zeros(count),
            "approach_distance": torch.zeros(count),
            "basket_goal": torch.zeros(count, dtype=torch.bool),
            "assist_active": torch.zeros(count, dtype=torch.bool),
            "assist_anchor": torch.zeros(count, 3),
            "assist_jaw": torch.zeros(count),
            "assist_blocked": torch.zeros(count, dtype=torch.bool),
            "command": torch.zeros(count, 16),
            "planner_drift": torch.zeros(count, 9),
            "command_drift": torch.zeros(count, 9),
        }
        if contact_gait:
            self.history.update(
                grasp_ball=torch.zeros(count, 3),
                grasp_mix=torch.zeros(count),
                grasp_blend_remaining=torch.zeros(count, dtype=torch.long),
            )

        def environment(task):
            from supermimic.sugarv2.ball_unilab import UniLabBallEnv

            env = UniLabBallEnv(
                task,
                xml,
                cpu_ids,
                physical_step=task.finish_step,
                after_reset=task.restore_dynamics,
                restore_dynamics=task.pool is not None,
            )
            return env, task.scales

        super().__init__(
            refs,
            scene,
            "cpu",
            seed,
            count,
            deterministic=not training,
            place=True,
            environment_factory=environment,
        )
        tool = self.env.scene["robot"].body_names.index(TCP_BODY)
        self.tool = tool
        model = self.env.sim.mj_model
        self.assist_bodies = self.env.backend.get_body_ids(("ball/ball", f"robot/{TCP_BODY}"))
        tool_id = model.body(f"robot/{TCP_BODY}").id
        self.tool_com = torch.as_tensor(model.body_ipos[tool_id].copy(), dtype=torch.float32)
        dims = {key: model.geom(key) for key in ("ball/sphere", "basket_0", "basket_1")}
        basket_dim = (*dims["basket_0"].size[:2], dims["basket_0"].size[2] * 2)
        ball_ok = np.isclose(dims["ball/sphere"].size[0], self.radius) and np.isclose(
            model.body("ball/ball").mass.item(), scene["ball_mass"]
        )
        basket_ok = (
            np.allclose(basket_dim, (*[float(h) + self.thickness for h in self.half], self.thickness))
            and np.isclose(dims["basket_1"].size[2] * 2, self.top)
            and np.allclose(model.body("basket").pos, self.basket.numpy())
        )
        if not ball_ok or not basket_ok:
            self.env.close()
            raise ValueError("Reference ball and basket geometry must match the physical scene")
        lengths = torch.arange(self.data["root"].shape[1])
        self.data["tcp"] = torch.as_tensor(
            np.stack([r.tcp_pose[lengths.clamp_max(len(r.root) - 1).numpy()] for r in refs]),
            dtype=torch.float32,
        )
        if contact_gait:
            self.load_gait(refs, lengths.numpy())
        self.q_center = torch.tensor((*self.center, JAW_TRAVEL / 2, JAW_TRAVEL / 2))
        self.q_scale = torch.tensor((*self.scales, JAW_TRAVEL / 2, JAW_TRAVEL / 2))
        self.v_scale = torch.tensor((5.0, 5.0, 5.0, 10.0) * 4 + (4.0,) * 6 + (0.3, 0.3))
        self.planner_limit = torch.tensor(PLANNER_DRIFT_LIMIT)
        self.command_limit = torch.tensor(COMMAND_DRIFT_LIMIT)
        self.motion_weights = torch.tensor(MOTION_WEIGHTS)
        self.command_weights = torch.tensor(COMMAND_WEIGHTS)
        self.saved_dynamics = {name: torch.empty_like(value) for name, value in self.env.dynamics.items()}

    def load_gait(self, refs, frames):
        masks, heights, phases, active = [], [], [], []
        for reference, length in zip(refs, self.clock.length.tolist(), strict=True):
            frame = frames.clip(max=length - 1)
            support = reference.contact_mask[:length]
            phase, enabled = gait_timing(support)
            masks.append(support[frame])
            heights.append(reference.wheel_clearance[frame])
            phases.append(phase[frame])
            active.append(enabled[frame])
        self.data.update(
            contact_mask=torch.as_tensor(np.stack(masks)),
            wheel_clearance=torch.as_tensor(np.stack(heights), dtype=torch.float32),
            gait_phase=torch.as_tensor(np.stack(phases)),
            gait_active=torch.as_tensor(np.stack(active)),
        )
        clip = torch.arange(len(refs))
        grasp = self.clock.landmarks[:, 0]
        tcp = self.data["tcp"][clip, grasp]
        self.grasp_center = quat_apply_inverse(tcp[:, 3:7], self.data["ball"][clip, grasp] - tcp[:, :3])

    def reset_reference(self, env, rows):
        self.assist_force[rows] = 0.0
        draw = torch.rand((len(rows), 3), generator=self.rng)
        clip = (
            torch.randint(len(self.refs), rows.shape, generator=self.rng)
            if self.training
            else rows % len(self.refs)
        )
        bank_size = len(self.pool) if self.pool is not None else 0
        pool_probability = (0.2 if self.stage else 0.4) * min(1.0, bank_size / 32.0)
        rsi_fraction = 0.5 if self.stage else 2.0 / 3.0
        use_pool = draw[:, 0] >= 1.0 - pool_probability
        rsi = (draw[:, 0] >= (1.0 - pool_probability) * rsi_fraction) & ~use_pool & self.training
        self.init_source[rows] = rsi.long() + 2 * use_pool.long()
        self.init_counts += torch.bincount(self.init_source[rows], minlength=3)
        frame = (
            self.start_rsi[clip] + draw[:, 1] * (1 + self.end_rsi[clip] - self.start_rsi[clip])
        ).long() * rsi
        if self.stage:
            band = (draw[:, 2] * 5).long()
            lo, hi = self.rsi_bounds[clip, band], self.rsi_bounds[clip, band + 1]
            frame = self.rsi_frames[clip, lo + (draw[:, 1] * (hi - lo)).long()] * rsi
        self.clip_id[rows], self.start[rows] = clip, frame
        self.clock.reset(rows, clip, frame)
        for tensor in (*self.counter.values(), *self.flag.values(), *self.history.values()):
            tensor[rows] = 0
        fresh = ~use_pool
        if fresh.any():
            clip, frame, ids = clip[fresh], frame[fresh], rows[fresh]
            robot, ball = env.scene["robot"], env.scene["ball"]
            robot.write_root_state_to_sim(self.data["root"][clip, frame], ids)
            q, qd = self.data["joints"][clip, frame], self.data["velocities"][clip, frame]
            robot.write_joint_state_to_sim(q, qd, joint_ids=list(range(24)), env_ids=ids)
            ball_state = torch.zeros(len(ids), 13)
            ball_state[:, :3] = self.data["ball"][clip, frame]
            ball_state[:, 3] = 1.0
            ball.write_root_state_to_sim(ball_state, ids)
            action = (q[:, :22] - env.center) / env.scale
            action[:, WHEELS] = qd[:, WHEELS] / env.scale[list(WHEELS)]
            jaw = q[:, -2:].mean(dim=-1, keepdim=True)
            if self.contact_gait:
                preview = self.clock.target_frame(self.clip_id)[ids]
                jaw_ff = self.sample(self.data["command"][..., 15:16], clip, preview).clamp(0.0, JAW_TRAVEL)
                jaw = (jaw - jaw_ff) / TRACKER_TUNING.jaw_residual_scale
            else:
                jaw = jaw * (2.0 / JAW_TRAVEL) - 1.0
            action = torch.cat((action, jaw), dim=-1).clamp(-1.0, 1.0)
            env.action_manager.action[ids] = action
            env.action_manager.prev_action[ids] = action
            self.history["command"][ids] = self.commands.project(
                self.commands.normalize(self.data["command"][clip, frame])
            )
        if use_pool.any():
            ids = rows[use_pool]
            saved = self.pool.sample(len(ids), self.rng)
            self.flag["restored_hold"][ids] = saved["counter.grip"] >= GRASP_HOLD_FRAMES
            for name, tensor in self.state_fields(env).items():
                tensor[ids] = saved[name]
            if self.stage:
                clock = self.clock
                self.start[ids] = clock.progress[ids].long()
                remaining = (clock.deadline[ids] - clock.elapsed[ids]).clamp_min(1)
                budget = clock.remaining_budget(
                    self.clip_id[ids], clock.progress[ids], clock.event[ids], clock.wait[ids]
                )
                clock.deadline[ids] = remaining.minimum(budget)
                clock.elapsed[ids] = 0
                self.counter["episode_hold"][ids] = 0
                for flag in ("hold_1s", "hold_2s"):
                    self.flag[flag][ids] = False
                self.history["have_ball_history"][ids] = False

    def state_fields(self, env, *, capture=False):
        state = {
            "qpos": env.sim.data.qpos if capture else env.reset_qpos,
            "qvel": env.sim.data.qvel if capture else env.reset_qvel,
            "clip": self.clip_id,
            "start": self.start,
            "action": env.action_manager.action,
            "prev_action": env.action_manager.prev_action,
        }
        # Evaluation-only reset metrics are local to each restored trial.
        state.update((f"counter.{name}", tensor) for name, tensor in self.counter.items())
        state.update(
            (f"flag.{name}", tensor) for name, tensor in self.flag.items() if not name.startswith("restored_")
        )
        state.update((f"history.{name}", tensor) for name, tensor in self.history.items())
        state.update(
            (f"clock.{name}", getattr(self.clock, name))
            for name in ("progress", "phase", "rate", "elapsed", "wait", "event", "event_timeout", "deadline")
        )
        dynamics = env.dynamics if capture else self.saved_dynamics
        state.update((f"dynamics.{name}", field) for name, field in dynamics.items())
        return state

    def restore_dynamics(self, env, ids):
        if not self.saved_dynamics:
            return
        rows = ids[self.init_source[ids] == 2]
        if len(rows):
            for name, tensor in env.dynamics.items():
                tensor[rows] = self.saved_dynamics[name][rows]
            env.ctrl[rows] = self.saved_dynamics["ctrl"][rows]

    def sample(self, table, clip, progress):
        lo = progress.long()
        hi = (lo + 1).minimum(self.length[clip] - 1)
        return table[clip, lo].lerp(table[clip, hi], (progress - lo)[:, None])

    def gait_condition(self):
        if not self.contact_gait:
            return None
        clip = self.clip_id
        progress = self.clock.target_frame(clip)
        lo = progress.long()
        hi = (lo + 1).minimum(self.clock.length[clip] - 1)
        active = self.data["gait_active"][clip, lo]
        phases = self.data["gait_phase"]
        phase = phases[clip, lo]
        delta = (phases[clip, hi] - phase + 0.5).remainder(1.0) - 0.5
        phase += delta * (progress - lo) * self.data["gait_active"][clip, hi]
        angle = tau * torch.where(active, phase, 0.0)
        support = self.data["contact_mask"][clip, lo]
        return torch.cat((support.float(), angle.sin()[:, None], angle.cos()[:, None]), dim=-1)

    def target(self, progress):
        clip = self.clip_id
        lo = progress.long()
        hi = (lo + 1).minimum(self.length[clip] - 1)
        mix = (progress - lo)[:, None]
        out = {}
        for name in ("root", "tcp", "joints", "velocities", "command", "ball"):
            table = self.data[name]
            first, second = table[clip, lo], table[clip, hi]
            value = first.lerp(second, mix)
            if name in ("root", "tcp"):
                value[:, 3:7] = interpolate_quat(first[:, 3:7], second[:, 3:7], mix)
            out[name] = value
        out["root"][:, 7:] *= self.clock.rate[:, None]
        out["velocities"] *= self.clock.rate[:, None]
        out["command"][:, :3] *= self.clock.rate[:, None]
        if self.contact_gait:
            out["frame"] = progress
        # Ball positions are geometric targets. After nominal release, use the real
        # ball and basket support for rewards; no ball velocity is time-scaled.
        return out

    def measure(self, env):
        robot, tcp, ball = self.objects(env)
        root, quat = robot.root_link_pos_w, robot.root_link_quat_w
        tcp_quat = robot.body_link_quat_w[:, self.tool]
        world_ball = ball.root_link_pos_w
        matrix = matrix_from_quat(quat)
        rpy = torch.stack(
            (
                torch.atan2(matrix[:, 2, 1], matrix[:, 2, 2]),
                (-matrix[:, 2, 0]).clamp(-1.0, 1.0).asin(),
            ),
            dim=-1,
        )
        motion = frame_commands(
            root,
            quat,
            robot.root_link_lin_vel_w,
            robot.root_link_ang_vel_w,
            rpy,
            tcp,
            tcp_quat,
            torch.zeros_like(tcp),
        )
        motion = torch.cat(
            (motion[:, :9], motion[:, 12:], robot.joint_pos[:, -2:].mean(-1, keepdim=True)), dim=-1
        )
        ball_local = quat_apply_inverse(tcp_quat, world_ball - tcp)
        contacts = env.scene["grasp_contacts"].data.found > 0
        return SimpleNamespace(
            robot=robot,
            ball_data=ball,
            root=root,
            quat=quat,
            tcp=tcp,
            tcp_quat=tcp_quat,
            motion=motion,
            ball=world_ball,
            local=ball_local,
            contacts=contacts,
        )

    def drift(self, planner_strength, command_strength):
        for name, limit, strength in (
            ("planner_drift", self.planner_limit, planner_strength),
            ("command_drift", self.command_limit, command_strength),
        ):
            state = self.history[name]
            if strength:
                innovation = torch.randn(state.shape, generator=self.rng) * (limit * strength * 0.18)
                state.mul_(0.93).add_(innovation).clamp_(-limit * strength, limit * strength)
            else:
                state.zero_()

    def reference_command(self, target, actual_quat):
        command = target["command"].clone()
        if self.stage:
            command[:, :2] = quat_apply_inverse(heading_quat(actual_quat), target["root"][:, 7:10])[:, :2]
        return self.commands.project(self.commands.normalize(command))

    @staticmethod
    def smoothstep(x):
        x = x.clamp(0.0, 1.0)
        return x.square() * (3.0 - 2.0 * x)

    def tcp_mix(self, distance):
        tuning = TRACKER_TUNING
        outer, inner = tuning.tcp_correction_outer_distance, tuning.tcp_correction_inner_distance
        return self.smoothstep((outer - distance) / (outer - inner))

    def tcp_targets(self, ref, state, command):
        """Use the same ball-relative rule at the command and imitation clocks."""
        tuning = TRACKER_TUNING
        ref_pos, ref_quat = ref["tcp"][:, :3], ref["tcp"][:, 3:7]
        offset = quat_apply_inverse(ref_quat, ref["ball"] - ref_pos)
        # Reconstruct the exact projected Body Frame orientation sent to the actor.
        first, second = command[:, 9:15].reshape(-1, 3, 2).unbind(-1)
        third = torch.linalg.cross(first, second)
        body_offset = first * offset[:, :1] + second * offset[:, 1:2] + third * offset[:, 2:]

        grasp = self.flag["grasp"]
        history = self.history
        goal_ball = torch.where(grasp[:, None], history["grasp_ball"], state.ball)
        remaining = history["grasp_blend_remaining"] / tuning.tcp_blend_frames
        mix = torch.where(
            grasp,
            history["grasp_mix"] * self.smoothstep(remaining),
            self.tcp_mix(state.local.norm(dim=-1)),
        )
        since_prepare = ref["frame"] - self.clock.phases[self.clip_id, 0]
        mix *= self.smoothstep(since_prepare / tuning.tcp_blend_frames)
        goal_body = quat_apply_inverse(state.quat, goal_ball - state.root) - body_offset

        center, scale = self.commands.center[6:9], self.commands.scale[6:9]
        base_body = center + scale * command[:, 6:9]
        delta = goal_body - base_body
        norm = delta.norm(dim=-1, keepdim=True).clamp_min(tuning.tcp_correction_limit)
        delta *= tuning.tcp_correction_limit / norm
        normalized = (command[:, 6:9] + mix[:, None] * delta / scale).clamp(-1.0, 1.0)
        corrected = torch.cat((command[:, :6], normalized, command[:, 9:]), dim=-1)
        world_base = state.root + quat_apply(state.quat, base_body)
        world_delta = quat_apply(state.quat, scale * (normalized - command[:, 6:9]))
        # Preserve the world imitation target remotely, and agree with the
        # projected Body Frame command at full blend.
        motion_goal = ref_pos.lerp(world_base, mix[:, None]) + world_delta
        return corrected, motion_goal

    def goal_mode(self):
        return self.flag["lift"] & (not self.pickup)

    def observations(self):
        env, state = self.env, self.measure(self.env)
        robot, quat = state.robot, state.quat
        heading = heading_quat(quat)
        linear = quat_apply_inverse(heading, robot.root_link_lin_vel_w)
        angular = quat_apply_inverse(quat, robot.root_link_ang_vel_w)
        q = ((robot.joint_pos - self.q_center) / self.q_scale)[:, POSITION_JOINTS]
        last = env.action_manager.action
        proprio = torch.cat(
            (
                projected_gravity(quat),
                linear / 0.7,
                angular / 2.0,
                (state.root[:, 2:3] - 0.4) / 0.2,
                q,
                robot.joint_vel / self.v_scale,
                last,
            ),
            dim=-1,
        )
        actual = self.commands.normalize(state.motion)
        stable = (self.counter["grip"] >= GRASP_HOLD_FRAMES) & state.contacts.all(dim=-1)
        slip = self.history["slip"] / 0.20
        local = torch.cat(
            (actual[:, 6:15], state.local / 0.4, slip, state.contacts.float(), stable[:, None]),
            dim=-1,
        )
        tracker = torch.cat((proprio, local), dim=-1)

        drift = self.history["planner_drift"]
        precise = state.local.norm(dim=-1, keepdim=True) < 0.18
        ball = state.ball + drift[:, :3] * torch.where(precise, 0.35, 1.0)
        basket = self.basket + drift[:, 3:6]
        planner_proprio = torch.cat((proprio[:, :3], (linear + drift[:, 6:]) / 0.7, proprio[:, 6:]), dim=-1)
        ball_local = quat_apply_inverse(state.tcp_quat, ball - state.tcp) / 0.4
        planner_local = torch.cat((local[:, :9], ball_local, local[:, 12:]), dim=-1)
        relative = quat_apply_inverse(quat, state.ball_data.root_link_lin_vel_w - robot.root_link_lin_vel_w)
        geometry = torch.cat(
            (
                quat_apply_inverse(quat, ball - state.root) / 3.0,
                quat_apply_inverse(quat, basket - state.root) / 3.0,
                quat_apply_inverse(quat, ball - basket) / 3.0,
                quat_apply_inverse(quat, state.tcp - basket) / 3.0,
                relative / 0.7,
                (ball[:, 2:3] - basket[:, 2:3] - self.top) / 0.4,
                self.half.expand(self.count, -1) * 2.0,
                self.flag["lift"][:, None],
                self.release_region(state.ball)[:, None],
                self.flag["placed"][:, None],
            ),
            dim=-1,
        )
        planner = torch.cat((planner_proprio, planner_local, geometry), dim=-1).clamp(-10.0, 10.0)
        target = self.target(self.clock.progress)
        preview = self.target(self.clock.target_frame(self.clip_id))
        command = self.reference_command(preview, quat)
        current_command = self.reference_command(target, quat)
        if self.contact_gait:
            command, _ = self.tcp_targets(preview, state, command)
            current_command, _ = self.tcp_targets(target, state, current_command)
        if self.stage:
            planner = torch.cat((planner, self.goal_mode()[:, None]), dim=-1)
        clock = self.clock
        error = phase_error(
            clock.phase, state.root, quat, state.local, state.ball, self.basket, target, self.pickup
        )
        privileged = torch.cat(
            (
                current_command,
                command,
                (target["root"][:, :3] - state.root) / 2.0,
                (clock.progress / (clock.length[self.clip_id] - 1))[:, None],
                clock.rate[:, None],
                (
                    clock.elapsed
                    / (clock.deadline if self.stage else clock.timeout[self.clip_id]).clamp_min(1)
                )[:, None],
                torch.nn.functional.one_hot(clock.phase, 6),
            ),
            dim=-1,
        )
        critic = torch.cat((planner, privileged), dim=-1)
        return (
            planner.nan_to_num(),
            tracker.clamp(-10.0, 10.0).nan_to_num(),
            critic.nan_to_num(),
            command,
            (1.0 / (1.0 + error.square())).nan_to_num(),
        )

    def release_region(self, ball):
        local = ball - self.basket
        return (local[:, :2].abs() + self.radius <= self.half).all(-1) & (
            local[:, 2] - self.radius >= self.top + 0.005
        )

    def step(self, action, used_command):
        self.issued_command = used_command
        if self.contact_gait:
            self.jaw_command = self.commands.center[-1] + self.commands.scale[-1] * used_command[:, -1]
            self.jaw_residual = TRACKER_TUNING.jaw_residual_scale * action[:, -1]
            opening = (self.jaw_command + self.jaw_residual).clamp(0.0, JAW_TRAVEL)
            base = self.sample(self.data["command"][..., 6:9], self.clip_id, self.clock.target_frame(self.clip_id))
            center, scale = self.commands.center[6:9], self.commands.scale[6:9]
            base = (base - center).div(scale).clamp(-1.0, 1.0)
            self.correction_norm = ((used_command[:, 6:9] - base) * scale).norm(dim=-1)
        else:
            opening = (action[:, -1] + 1.0) * (0.5 * JAW_TRAVEL)
        ball = self.env.scene["ball"].data.root_link_pos_w
        # Opening can move the sphere past the clearance test within one physics tick.
        self.opening = opening > 0.025
        established = self.counter["grip"] >= GRASP_HOLD_FRAMES
        if self.follow_hold:
            established |= self.history["assist_active"]
        self.authorize_release = (
            self.flag["lift"]
            & established
            & self.release_region(ball)
            & self.opening
        )
        if self.follow_hold:
            self.apply_follow_hold()
        elif self.assist_hold:
            self.apply_hold_assist(opening)
        return self.env.step(action, jaw_target=opening) if self.contact_gait else self.env.step(action)

    def apply_follow_hold(self):
        history = self.history
        active, blocked = history["assist_active"], history["assist_blocked"]
        # Latch only after the real airborne-grip counter has qualified.
        # A deliberate opening releases the ball until the next episode.
        released = active & self.opening
        blocked.logical_or_(released)
        state = self.measure(self.env)
        local = state.local
        engage = (
            (self.counter["hold"] >= GRASP_HOLD_FRAMES)
            & state.contacts.all(dim=-1)
            & (state.ball[:, 2] >= self.radius + 0.028)
            & (local.norm(dim=-1) < 0.045)
            & ~self.opening & ~active & ~blocked & ~self.flag["released"]
        )
        history["assist_anchor"].copy_(
            torch.where(engage[:, None], local, history["assist_anchor"])
        )
        active.copy_((active & ~released) | engage)
        self.env.set_follow_hold(active, engage, local)
        self.flag["assisted"] |= active

    def apply_hold_assist(self, opening):
        state = self.measure(self.env)
        history = self.history
        raised = state.ball[:, 2] >= self.radius + 0.028
        slip = history["slip"]
        active = history["assist_active"]
        eligible = (
            raised
            & ~self.flag["released"]
            & ~self.opening
            & (state.local.norm(dim=-1) < 0.04)
            & (state.robot.joint_pos[:, -2:].mean(dim=-1) < 0.035)
            & (state.root[:, 2] >= 0.23)
        )
        # A hold must have persisted with real airborne bilateral contact first.
        established = (self.counter["hold"] >= GRASP_HOLD_FRAMES) & state.contacts.all(-1)
        blocked = history["assist_blocked"]
        blocked.copy_(
            (blocked & established) | (active & (self.opening | (opening > history["assist_jaw"] + 0.004)))
        )
        engage = eligible & established & ~active & ~blocked
        history["assist_anchor"][engage] = state.local[engage]
        history["assist_jaw"][engage] = opening[engage]
        active.copy_(eligible & (active | engage) & ~blocked)
        force_local = (14.0 * (history["assist_anchor"] - state.local) - 0.5 * slip).nan_to_num(
            nan=0.0, posinf=0.0, neginf=0.0
        )
        force_local *= ASSIST_MAX_FORCE / force_local.norm(dim=-1, keepdim=True).clamp_min(ASSIST_MAX_FORCE)
        force = quat_apply(state.tcp_quat, torch.where(active[:, None], force_local, 0.0))
        self.assist_force.copy_(force.norm(dim=-1))
        self.flag["assisted"] |= self.assist_force > 1e-5
        if not active.any():
            return
        robot = state.robot
        tool_origin = robot.body_link_pos_w[:, self.tool]
        tool_com = tool_origin + quat_apply(state.tcp_quat, self.tool_com.expand_as(force))
        reaction = torch.cross(state.ball - tool_com, -force, dim=-1)
        self.env.backend.apply_body_force(
            self.assist_bodies,
            torch.stack((force, -force), dim=1).numpy(),
            torch.stack((torch.zeros_like(force), reaction), dim=1).numpy(),
        )

    def finish_step(self, env, fallen):
        state = self.measure(env)
        target = self.target(self.clock.progress)
        c, f, h = self.counter, self.flag, self.history
        near = state.local.norm(dim=-1)
        slip = torch.where(h["have_ball_history"][:, None], (state.local - h["local_ball"]) / DT, 0.0)
        dual = state.contacts.all(-1)
        centered = near < 0.045
        grip = dual & centered & (slip.norm(dim=-1) < 0.35)
        c["grip"] = torch.where(grip, c["grip"] + 1, 0)
        stable = c["grip"] >= GRASP_HOLD_FRAMES
        raised = state.ball[:, 2] >= self.radius + 0.028
        c["hold"] = torch.where(grip & raised, c["hold"] + 1, 0)
        lifted = c["hold"] >= GRASP_HOLD_FRAMES
        supported = h["assist_active"] & self.follow_hold
        held = stable | supported
        rim = self.release_region(state.ball)
        f["first_contact"] |= state.contacts.any(-1)
        new_grasp = stable & ~f["grasp"]
        if self.contact_gait:
            h["grasp_ball"][new_grasp] = state.ball[new_grasp]
            h["grasp_mix"][new_grasp] = self.tcp_mix(near[new_grasp])
            h["grasp_blend_remaining"][new_grasp] = TRACKER_TUNING.tcp_blend_frames
        f["grasp"] |= stable
        f["lift"] |= lifted
        c["episode_hold"] = torch.where((grip | supported) & raised, c["episode_hold"] + 1, 0)
        hold_steps = c["episode_hold"] if self.stage or self.follow_hold else c["hold"]
        f["hold_1s"] |= hold_steps >= 50
        f["hold_2s"] |= hold_steps >= 100
        f["ready"] |= held & rim
        f["release_intent"] = self.opening & (f["release_intent"] | self.authorize_release)
        f["released"] |= f["release_intent"] & ~dual
        lost = f["grasp"] & ~f["released"] & ~supported & (~dual | ~centered)
        b = state.ball - self.basket
        missed = (
            f["released"]
            & ~dual
            & (b[:, 2] < self.top)
            & ((b[:, :2].abs() - self.radius) > self.half).any(-1)
        )
        lost |= missed
        c["loss"] = torch.where(lost, c["loss"] + 1, 0)
        dropped = c["loss"] >= 5
        collision = (env.scene["basket_collision"].data.found > 0).any(-1)
        f["collision"] |= collision
        inside = (
            (b[:, :2].abs() + self.radius <= self.half).all(-1)
            & (b[:, 2] >= self.radius)
            & (b[:, 2] + self.radius <= self.top)
        )
        support = (env.scene["basket_support"].data.found > 0).any(-1)
        stopped = state.ball_data.root_link_lin_vel_w.norm(dim=-1) < 0.08
        settling = f["released"] & inside & support & ~state.contacts.any(-1) & stopped
        c["settle"] = torch.where(settling, c["settle"] + 1, 0)
        f["placed"] |= c["settle"] >= GRASP_HOLD_FRAMES
        f["restored_stable"] |= (env.episode_length_buf == 10) & stable & f["restored_hold"]
        success = f["hold_2s"] if self.pickup else f["placed"]
        invalid = ~torch.isfinite(env.sim.data.qpos).all(-1) | ~torch.isfinite(env.sim.data.qvel).all(-1)
        fail = fallen | dropped | invalid
        terminated = success | fail
        basket_goal = self.goal_mode()
        distance = (b[:, :2]).norm(dim=-1)
        approach = torch.zeros_like(distance)
        if self.stage:
            target_z = self.top + self.radius + 0.015
            distance = torch.cat((b[:, :2], (b[:, 2:3] - target_z)), dim=-1).norm(dim=-1)
            stand_distance = (state.ball[:, :2] - state.root[:, :2]).norm(dim=-1)
            approach_distance = (stand_distance - APPROACH_RADIUS).abs()
            far = ((near - 0.10) / 0.25).clamp(0.0, 1.0)
            approach = torch.where(
                ~f["grasp"] & ~dual & h["have_ball_history"],
                (h["approach_distance"] - approach_distance).clamp(-0.03, 0.03) * far,
                0.0,
            )
            h["approach_distance"].copy_(approach_distance)
        transport = torch.where(
            held & basket_goal & h["basket_goal"] & h["have_ball_history"],
            (h["basket_distance"] - distance).clamp(-0.03, 0.03),
            0.0,
        )
        reward, groups, errors, diagnostics = self.reward_groups(
            env,
            state,
            target,
            state.local,
            slip,
            dual,
            raised,
            transport,
            success,
            fail,
            collision,
            approach=approach,
            settling=settling,
            supported=supported,
        )
        if self.follow_hold:
            follow_error = (state.local - h["assist_anchor"]).norm(dim=-1)
            diagnostics["assist/follow_position_error_m"] = (follow_error, supported)
        if self.contact_gait:
            h["grasp_blend_remaining"].sub_((~new_grasp).long()).clamp_min_(0)
        h["local_ball"].copy_(state.local)
        h["slip"].copy_(slip)
        h["basket_distance"].copy_(distance)
        h["basket_goal"].copy_(basket_goal)
        h["have_ball_history"].fill_(True)
        h["command"].copy_(self.issued_command)

        error = phase_error(
            self.clock.phase,
            state.root,
            state.quat,
            state.local,
            state.ball,
            self.basket,
            target,
            self.pickup,
        )
        ready = torch.stack(
            (dual & centered & (c["grip"] >= 3), lifted | (supported & raised), held & rim), dim=-1
        )
        old_wait = self.clock.wait
        old_event = self.clock.event.clone()
        self.clock.advance(self.clip_id, error.nan_to_num(nan=100.0), ready)
        if self.contact_gait:
            gait_reward, slip_penalty, gait_metrics = self.gait_rewards(env)
            reward += DT * (gait_reward - slip_penalty)
            diagnostics.update(gait_metrics)
        if self.stage:
            event_failed = self.clock.event_timeout & ~terminated
            terminated |= event_failed
            reward -= 2.0 * event_failed
            timeout = (self.clock.elapsed >= self.clock.deadline) & ~terminated
        else:
            timeout = (
                (self.clock.elapsed >= self.clock.timeout[self.clip_id]) | self.clock.event_timeout
            ) & ~terminated
        if self.stage and self.pool is not None:
            cadence = (self.rows + self.clock.elapsed) % 8 == 0
            moving = (
                (state.motion[:, :2].norm(dim=-1) >= 0.06)
                | (state.motion[:, 2].abs() >= 0.12)
                | (approach > 0.001)
            )
            locomotion = ~f["grasp"] & moving
            manipulation = stable
            active = ~(terminated | timeout | collision | f["released"] | f["assisted"] | h["assist_active"])
            self.pool.add(
                self.state_fields(env, capture=True),
                manipulation.long(),
                active & cadence & (locomotion | manipulation),
                training=self.training,
                assisted=False,
            )
        elif not self.stage:
            if self.pool is not None:
                active = ~(terminated | timeout | collision | f["released"])
                if self.follow_hold:
                    active &= ~f["assisted"]
                cadence = (self.rows + self.clock.elapsed) % 8 == 0
                approached = (
                    (self.clock.phase == 1)
                    & (near < 0.16)
                    & ~f["grasp"]
                    & (state.ball[:, 2] < self.radius + 0.012)
                )
                clean_grip = stable & (slip.norm(dim=-1) < 0.15)
                phase = torch.where(
                    rim & lifted,
                    4,
                    torch.where(
                        lifted & (self.clock.phase >= 3),
                        3,
                        torch.where(lifted, 2, torch.where(clean_grip, 1, 0)),
                    ),
                )
                self.pool.add(
                    self.state_fields(env, capture=True),
                    phase,
                    active & cadence & (approached | (clean_grip & ((phase < 2) | raised))),
                    training=self.training,
                    assisted=False,
                )

        info = {
            "success": success,
            "fallen": fallen,
            "dropped": dropped,
            "invalid": invalid,
            "new_grasp": new_grasp,
            "rate": self.clock.rate,
            "waiting": self.clock.wait > 0,
            "wait_start": (old_wait == 0) & (self.clock.wait > 0),
            "wait_event": old_event,
            "event_timeout": self.clock.event_timeout,
            "reward_groups": groups,
            "command_tracking": errors,
            "transport_progress": transport,
            "approach_progress": approach,
            "assist_force": self.assist_force,
            "goal_mode": basket_goal,
        }
        if diagnostics:
            info["tracker_metrics"] = diagnostics
        return reward.nan_to_num(nan=-2.0, posinf=-2.0, neginf=-2.0), terminated, timeout, info

    def gait_rewards(self, env):
        tuning = TRACKER_TUNING
        clip, progress = self.clip_id, self.clock.progress
        lo = progress.long()
        active = self.data["gait_active"][clip, lo]
        support = self.data["contact_mask"][clip, lo]
        swing = ~support
        height = self.sample(self.data["wheel_clearance"], clip, progress)
        load, clearance, slip = env.wheel_state()
        support_quality = (load / tuning.support_force_scale).clamp(0.0, 1.0)
        unload_quality = (-(load / tuning.unload_force_scale).square()).exp()
        contact = torch.where(support, support_quality, unload_quality).mean(-1)
        clearance_quality = (-((clearance - height) / tuning.clearance_sigma).square()).exp()
        swing_height = (swing * clearance_quality).sum(-1) / swing.sum(-1).clamp_min(1)
        contact_term = tuning.contact_reward_weight * active * contact
        height_term = tuning.clearance_reward_weight * active * swing_height
        slip_penalty = tuning.lateral_slip_weight * (slip / tuning.lateral_slip_scale).clamp(0.0, 2.0)
        matched = ((load > 1.0) == support).float().mean(-1)
        swinging = swing[:, DIAGONALS].all(-1)
        clear_pair = (clearance[:, DIAGONALS] > 0.015).all(-1)
        # Each metric supplies a per-lane value and a denominator mask.
        all_steps = torch.ones_like(active)
        metrics = {
            "gait/contact_reward": (contact_term, all_steps),
            "gait/clearance_reward": (height_term, all_steps),
            "gait/lateral_slip_penalty": (slip_penalty, all_steps),
            "gait/loaded_lateral_slip": (slip, load.sum(-1) > 0.0),
            "gait/contact_match_ratio": (matched, active),
            "gait/diagonal_swing_clearance_ratio": ((swinging & clear_pair).any(-1), swinging.any(-1)),
        }
        return contact_term + height_term, slip_penalty, metrics

    def reward_groups(
        self,
        env,
        state,
        ref,
        local,
        slip,
        dual,
        raised,
        transport,
        success,
        fail,
        collision,
        *,
        approach=None,
        settling=None,
        supported,
    ):
        def quality(error):
            return (-error).exp()

        root_error = ((state.root - ref["root"][:, :3]) / 0.25).square().mean(-1)
        root_error += 3.0 * (1.0 - (state.quat * ref["root"][:, 3:7]).sum(-1).square()).clamp_min(0.0)
        joint_error = (
            (
                (
                    state.robot.joint_pos[:, :22][:, POSITION_JOINTS[:-2]]
                    - ref["joints"][:, POSITION_JOINTS[:-2]]
                )
                / 0.35
            )
            .square()
            .mean(-1)
        )
        wheel_error = (
            ((state.robot.joint_vel[:, WHEELS] - ref["velocities"][:, WHEELS]) / 5.0).square().mean(-1)
        )
        motion_tcp = ref["tcp"][:, :3]
        if self.contact_gait:
            _, motion_tcp = self.tcp_targets(ref, state, self.reference_command(ref, state.quat))
        tcp_error = ((state.tcp - motion_tcp) / 0.12).square().mean(-1)
        tcp_error += 2.0 * (1.0 - (state.tcp_quat * ref["tcp"][:, 3:7]).sum(-1).square()).clamp_min(0.0)
        motion = (
            quality(torch.stack((root_error, joint_error + 0.4 * wheel_error, tcp_error), dim=-1))
            * self.motion_weights
        ).sum(-1)
        actual = self.commands.normalize(state.motion)
        errors = command_errors(actual, self.issued_command)
        errors[:, -1] = torch.where(dual & (self.issued_command[:, -1] < 0.0), 0.0, errors[:, -1])
        tracking = (quality(2.0 * errors) * self.command_weights).sum(-1)
        align = quality((local / 0.075).square().sum(-1)) * (self.clock.phase <= 1)
        hold_quality = (dual | supported) * quality(
            (local / 0.045).square().sum(-1) + (slip / 0.25).square().mean(-1)
        )
        interaction = 0.6 * align + (1.0 + 2.0 * raised) * hold_quality
        if not self.pickup:
            interaction += (
                0.25
                * hold_quality
                * (self.clock.phase >= 2)
                * (self.clock.phase < 5)
                * quality(((state.ball - ref["ball"]) / 0.20).square().mean(-1))
            )
            interaction += 4.0 * transport / DT
        actions = env.action_manager
        regularization = (
            0.25 * (actions.action - actions.prev_action).square().mean(-1)
            + 0.025 * actions.action.square().mean(-1)
            + 0.50 * collision
        )
        if self.stage:
            # Give reference velocity one weight when it is also the Tracker's command.
            if self.stage == "tracker":
                tracking += (0.7 - self.command_weights[0]) * quality(2.0 * errors[:, 0])
            else:
                expected = self.reference_command(ref, state.quat)
                motion += 0.7 * quality(2.0 * (actual[:, :3] - expected[:, :3]).square().mean(dim=-1))
            reaching = ~self.flag["grasp"] & ~self.goal_mode()
            hold = ~self.flag["released"]
            hold_weight = torch.where(self.flag["ready"] & self.goal_mode(), 0.25, 1.0)
            interaction = (
                2.0 * approach / DT
                + 0.6 * quality((local / 0.075).square().sum(-1)) * reaching
                + (1.0 + 2.0 * raised) * hold_quality * hold * hold_weight
            )
            if not self.pickup:
                interaction += 4.0 * transport / DT + 0.6 * settling
        else:
            motion *= self.clock.rate
            tracking *= 0.1 + 0.9 * self.clock.rate
        diagnostics = {}
        if self.contact_gait:
            tuning = TRACKER_TUNING
            fine_active = (
                (ref["frame"] >= self.clock.phases[self.clip_id, 0])
                & (ref["frame"] <= self.clock.landmarks[self.clip_id, 0])
                & ~self.flag["grasp"]
            )
            align_error = (local - self.grasp_center[self.clip_id]).norm(dim=-1)
            fine = tuning.fine_align_weight * quality((align_error / tuning.fine_align_sigma).square())
            fine *= fine_active
            interaction += fine
            all_steps = torch.ones_like(fine_active)
            diagnostics = {
                "manipulation/tcp_correction_norm": (self.correction_norm, all_steps),
                "manipulation/fine_align_reward": (fine, all_steps),
                "manipulation/tcp_alignment_error": (align_error, fine_active),
                "manipulation/jaw_command": (self.jaw_command, all_steps),
                "manipulation/jaw_residual": (self.jaw_residual, all_steps),
                "manipulation/jaw_motor_target": (env.ctrl[:, env.actuators[-2]], all_steps),
                "manipulation/jaw_actual_position": (state.robot.joint_pos[:, -2:].mean(-1), all_steps),
            }
        groups = torch.stack((motion, tracking, interaction, regularization), dim=-1)
        reward = DT * (motion + tracking + interaction - regularization - 1.0) + 20.0 * success - 2.0 * fail
        metrics = torch.cat(
            (
                (state.motion - self.commands.physical(self.issued_command)).abs()[:, :3],
                errors[:, 2:4].sqrt(),
            ),
            dim=-1,
        )
        groups = torch.nan_to_num(groups, nan=0.0, posinf=0.0, neginf=0.0)
        metrics = torch.nan_to_num(metrics, nan=0.0, posinf=0.0, neginf=0.0)
        return reward, groups, metrics, diagnostics
