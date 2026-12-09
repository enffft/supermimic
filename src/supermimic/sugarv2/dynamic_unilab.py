"""Independently reset single-ball references in a shared native MuJoCo batch."""

import torch

from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse, quat_from_yaw, quat_mul
from supermimic.sugarv2.dynamic_reference import BALL, CONTACT, JOINTS, ROOT, TCP, VELOCITIES
from supermimic.sugarv2.interaction_reference import DT, build_scene, load_clip
from supermimic.sugarv2.interaction_unilab import Lane


class SingleBallLane(Lane):
    def __init__(self, bank, source, output, count, cpu_ids, center, scale, rng, evaluation=False):
        self.bank = bank
        clip = load_clip(bank.paths[0])
        build_scene(clip, source, output, assist_constraints=False)
        super().__init__(clip, output, count, cpu_ids, center, scale, rng, assist=False,
                         evaluation=evaluation, tcp_offset=bank.signature[-1], independent_references=True)
        ball = self.model.joint("ball_0")
        self.ball_q = int(ball.qposadr[0])
        self.ball_v = int(ball.dofadr[0])
        self.reference = torch.zeros_like(self.frame)
        self.gate = torch.zeros(count, 6, dtype=torch.long)
        self.tool_velocity = torch.zeros(count, 3)
        self.last_reset = torch.zeros(count, dtype=torch.long)
        self.stable_frames = torch.zeros(count, dtype=torch.long)
        if self.model.neq:
            self.close()
            raise ValueError("Single-ball Teacher needs an unconstrained free ball")

    def reset(self, ids, *, reference=None, frame=None, jitter=True):
        if reference is None:
            reference = self.bank.sample(len(ids), self.rng)
        impact = self.bank.events[reference, 0]
        if frame is None:
            frame = torch.zeros_like(ids)
            if not self.evaluation:
                draw = torch.rand((2, len(ids)), generator=self.rng)
                pick = (draw[1] * (impact - 5).clamp_min(1)).long()
                frame = torch.where(draw[0] < .45, pick, frame)
        if torch.any((frame < 0) | (frame >= impact)):
            raise ValueError("Physical RSI must start before jaw contact")
        self.reference[ids] = reference
        self.frame[ids] = frame
        ref = self.bank.at(reference, frame)
        qpos = self.roots[ids].clone()
        qvel = self.angular_zero[ids].clone()
        root = ref[:, ROOT]
        qpos[:, :7] = root[:, :7]
        qvel[:, :3] = root[:, 7:10]
        qvel[:, 3:6] = quat_apply_inverse(root[:, 3:7], root[:, 10:13])
        qpos[:, self.robot_q] = ref[:, JOINTS]
        qvel[:, self.robot_v] = ref[:, VELOCITIES]
        qpos[:, self.ball_q:self.ball_q + 3] = self.bank.get_scene(reference)[:, :3]
        if jitter and not self.evaluation:
            perturbation = (torch.rand((len(ids), 3), generator=self.rng) * 2. - 1.) * self.offset.new_tensor((.027, .027, .05))
            qpos[:, :2] += perturbation[:, :2]
            qpos[:, 3:7] = quat_mul(quat_from_yaw(perturbation[:, 2]), qpos[:, 3:7])
        for value in (self.gate, self.elapsed, self.last, self.stable_frames, self.tool_velocity):
            value[ids] = 0
        self.last_reset[ids] = reference
        self.backend.set_state_tensor(ids, qpos, qvel)
        self.refresh()

    def state(self):
        q = self.qpos[:, self.robot_q].clone()
        q[:, self.bank.wheels] = 0.
        root_q = self.qpos[:, 3:7]
        ball = self.qpos[:, self.ball_q:self.ball_q + 3]
        ball_vel = self.qvel[:, self.ball_v:self.ball_v + 3]
        return torch.cat((
            self.qpos[:, :7], self.qvel[:, :3], quat_apply(root_q, self.qvel[:, 3:6]), q,
            self.qvel[:, self.robot_v], self.tcp, ball, ball_vel, (self.normal[:, 0] > .05).float(),
            self.tool_q, self.tool_velocity,
        ), dim=-1)

    def step(self, action):
        self.apply_action(action)
        tcp = self.tcp
        self.io.write_control(self.controls)
        self.io.step(nsteps=self.decimation)
        self.refresh()
        self.tool_velocity = (self.tcp - tcp) / DT
        self.elapsed += 1
        state = self.state()
        self.frame, self.gate, done, events = self.bank.interaction(
            state, action, self.reference, self.frame, self.gate, self.basket_support[:, 0],
        )
        self.stable_frames += events[2]
        return state, done, events

    def verify_reset(self):
        """Check measured FK, goal and command for diverse references and RSI frames."""
        reference = torch.arange(self.count) % len(self.bank.records)
        frame = torch.arange(self.count) * 23 % self.bank.events[reference, 0]
        self.reset(self.rows, reference=reference, frame=frame, jitter=False)
        state = self.state()
        obs, goal, command, future = self.bank.condition(state, self.last, reference, frame, self.gate)
        root_ref = self.bank.at(reference, frame)
        ball_ref = self.bank.get_scene(reference)[:, :3]
        _, place_goal, _, _ = self.bank.condition(
            state, self.last, reference, frame, torch.ones_like(self.gate),
        )
        from supermimic.kinematics.rotations import heading_quat

        heading = heading_quat(state[:, 3:7])
        basket_floor = self.model.geom("basket_0").pos
        expected_floor = self.bank.basket.clone()
        expected_floor[2] += self.bank.signature[4] / 2
        errors = dict(
            basket_m=float((expected_floor - torch.tensor(basket_floor)).abs().max()),
            ball_m=float((state[:, BALL] - ball_ref).abs().max()),
            root_m=float((state[:, :3] - root_ref[:, :3]).abs().max()),
            tcp_m=float((state[:, TCP] - root_ref[:, TCP]).norm(dim=-1).max()),
            pick_goal_m=float((quat_apply(heading, goal[:, :3]) + state[:, :3] - ball_ref).abs().max()),
            place_goal_m=float((quat_apply(heading, place_goal[:, :3]) + state[:, :3]
                                - self.bank.get_scene(reference)[:, 3:]).abs().max()),
            command=float((command - root_ref[:, -3:]).abs().max()),
        )
        errors["reference_ids"] = int(reference.unique().numel())
        errors["rsi_frames"] = int(frame.unique().numel())
        errors["shapes"] = [list(value.shape) for value in (obs, goal, command, future)]
        assert max(errors[key] for key in ("basket_m", "ball_m", "root_m", "pick_goal_m", "place_goal_m", "command")) < 1e-5, errors
        assert errors["tcp_m"] < .001, errors
        assert not state[:, CONTACT].any() and not goal[:, 3].any() and place_goal[:, 3].all()
        return errors
