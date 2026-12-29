"""One native MuJoCo batch with four free spheres and independent references."""

from dataclasses import replace
from typing import NamedTuple

import torch
from supermimic.sugarv2.dynamic_control import FIXED_PRIOR_RESIDUAL, basket_heading_error

from supermimic.kinematics.rotations import (
    heading_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_yaw,
    quat_mul,
)
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES
from supermimic.sugarv2.ball_teacher import GOAL_SIZE
from supermimic.sugarv2.dynamic_dual_head import PRIOR_FEATURES
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    BALL,
    CONTACT,
    BASKET_WAIT,
    GATE_WAIT_FRAMES,
    IMPACT,
    JOINTS,
    LOST,
    MAX_BALLS,
    OBS_SIZE,
    PLACE,
    RECOVER,
    RELEASED,
    ROOT,
    SETTLE,
    TASK,
    TCP,
    VELOCITIES,
    WAIT,
)
from supermimic.sugarv2.dynamic_wheels import WHEEL_LINKS, wheel_tread
from supermimic.sugarv2.interaction_reference import DT, build_scene, load_clip
from supermimic.sugarv2.interaction_unilab import Lane


class GraspWaitStep(NamedTuple):
    frozen: torch.Tensor
    entered: torch.Tensor
    resumed: torch.Tensor
    timeout: torch.Tensor
    lifted_after_wait: torch.Tensor
    duration: torch.Tensor


class BasketWaitStep(NamedTuple):
    frozen: torch.Tensor
    entered: torch.Tensor
    resumed: torch.Tensor
    timeout: torch.Tensor
    duration: torch.Tensor
    error: torch.Tensor


END_REASONS = ("step_budget", "safe_lift_timeout", "placement_timeout", "grasp_end_timeout", "dropped_ball",
               "assist_drop", "task_completed", "completion_unretained", "fall", "basket_heading_timeout", "severe_tracking", "invalid_physics")


class BallCollectionLane(Lane):
    def __init__(self, bank, source, output, count, cpu_ids, center, scale, rng, evaluation=False, wheel_contacts=False):
        self.bank = bank
        clip = load_clip(bank.paths[0])
        # Park unused balls at rest on the infinite physical ground plane, beyond the task workspace.
        # Separate locations keep them out of mutual contact and out of all selected observations.
        floor = bank.signature[1]
        self.parking = torch.tensor([[100. + i, -100., floor + bank.radius] for i in range(MAX_BALLS)])
        balls = [dict(id=i, position=p.tolist(), radius=bank.radius) for i, p in enumerate(self.parking)]
        targets = tuple(replace(clip.targets[0], body=f"ball_{i}", geom=f"ball_{i}") for i in range(MAX_BALLS))
        clip = replace(clip, targets=targets, scene={**clip.scene, "balls": balls})
        sensors = tuple((f"wheel_ground_{i}", f"robot/{link}_collision", "terrain")
                        for i, link in enumerate(WHEEL_LINKS)) if wheel_contacts else ()
        basket_sensors = (tuple((f"robot_basket_{i}", f"basket_{i}") for i in range(5))
                          if bank.action_config.mode == FIXED_PRIOR_RESIDUAL else ())
        self.wheel_sensor_count = len(sensors)
        build_scene(clip, source, output, assist_constraints=bank.assist_hold, contact_sensors=sensors,
                    basket_collision_sensors=basket_sensors)
        super().__init__(clip, output, count, cpu_ids, center, scale, rng, assist=bank.assist_hold,
                         evaluation=evaluation, tcp_offset=bank.signature[-1], independent_references=True,
                         extra_sensors=tuple(name for name, *_ in (*sensors, *basket_sensors)))
        if wheel_contacts:
            try:
                bank.tread = wheel_tread(self.model).to(dtype=bank.frames.dtype, device=bank.device)
            except ValueError:
                self.close()
                raise
        joints = [self.model.joint(f"ball_{i}") for i in range(MAX_BALLS)]
        self.ball_q = torch.tensor([int(j.qposadr[0]) for j in joints])[:, None] + torch.arange(3)
        self.ball_v = torch.tensor([int(j.dofadr[0]) for j in joints])[:, None] + torch.arange(3)
        self.reference = torch.zeros_like(self.frame)
        self.gate = torch.zeros(count, bank.gate_size, dtype=torch.long)
        self.tool_velocity = torch.zeros(count, 3)
        self.completed_balls = torch.zeros(count, MAX_BALLS, dtype=torch.bool)
        self.stable_frames = torch.zeros(count, dtype=torch.long)
        self.held_2s = torch.zeros_like(self.completed_balls)
        self.assist_step = torch.zeros(count, 4, dtype=torch.bool)
        self.wait_released = torch.zeros(count, dtype=torch.bool)
        self.seen_finger_contact = torch.zeros(count, 2, dtype=torch.bool)
        self.grasp_wait_step = None
        self.basket_wait_step = None
        self.full_start = torch.ones(count, dtype=torch.bool)
        self.end_reason = torch.zeros(count, dtype=torch.long)
        self.episode_assisted = torch.zeros(count, dtype=torch.bool)
        self.episode_grasps = torch.zeros(count, dtype=torch.long)
        if self.model.neq != (MAX_BALLS if self.assist else 0):
            self.close()
            raise ValueError("Unexpected ball collection constraint topology")
        if self.assist:
            self.hold_ids = torch.tensor([self.model.equality(f"hold_{i}").id for i in range(MAX_BALLS)])

    @property
    def wheel_ground_contacts(self):
        return self.extra_sensor_values[:, :self.wheel_sensor_count] > 0

    @property
    def robot_basket_contact(self):
        return (self.extra_sensor_values[:, self.wheel_sensor_count:] > 0).any(-1)

    def reset(self, ids, *, reference=None, frame=None, jitter=True):
        if reference is None:
            reference = self.bank.sample(len(ids), self.rng)
        impact = self.bank.events[reference, 0, IMPACT]
        full_start = torch.ones_like(ids, dtype=torch.bool) if frame is None else frame == 0
        if frame is None:
            frame = torch.zeros_like(ids)
            if not self.evaluation:
                draw = torch.rand((2, len(ids)), generator=self.rng)
                pick = (draw[1] * (impact - 5).clamp_min(1)).long()
                full_start = draw[0] >= .45
                frame = torch.where(full_start, frame, pick)
        if torch.any((frame < 0) | (frame >= impact)):
            raise ValueError("Physical RSI must start before the first target's contact")
        self.reference[ids] = reference
        self.frame[ids] = frame
        self.full_start[ids] = full_start
        qpos, qvel = self.reference_state(ids, reference, frame)
        enabled = torch.arange(MAX_BALLS) < self.bank.ball_count[reference, None]
        qpos[:, self.ball_q] = torch.where(enabled[..., None], self.bank.get_scene(reference), self.parking)
        if jitter and not self.evaluation:
            perturbation = (torch.rand((len(ids), 3), generator=self.rng) * 2. - 1.) * self.offset.new_tensor((.027, .027, .05))
            qpos[:, :2] += perturbation[:, :2]
            qpos[:, 3:7] = quat_mul(quat_from_yaw(perturbation[:, 2]), qpos[:, 3:7])
        for value in (self.gate, self.elapsed, self.last, self.stable_frames, self.tool_velocity,
                      self.completed_balls, self.held_2s, self.wait_released, self.seen_finger_contact,
                      self.episode_assisted, self.episode_grasps, self.end_reason):
            value[ids] = 0
        if self.assist:
            self.eq_active[ids] = False
            self.assist_step[ids] = False
        self.backend.set_state_tensor(ids, qpos, qvel)
        self.refresh()

    def reference_state(self, ids, reference, frame):
        ref = self.bank.at(reference, frame)
        qpos = self.roots[ids].clone()
        qvel = self.angular_zero[ids].clone()
        root = ref[:, ROOT]
        qpos[:, :7] = root[:, :7]
        qvel[:, :3] = root[:, 7:10]
        qvel[:, 3:6] = quat_apply_inverse(root[:, 3:7], root[:, 10:13])
        qpos[:, self.robot_q] = ref[:, JOINTS]
        qvel[:, self.robot_v] = ref[:, VELOCITIES]
        return qpos, qvel

    def state(self, ball=None):
        if ball is None:
            ball = self.bank.target(self.reference, self.gate)
        q = self.qpos[:, self.robot_q]
        q[:, self.bank.wheels] = 0.
        root_q = self.qpos[:, 3:7]
        return torch.cat((
            self.qpos[:, :7], self.qvel[:, :3], quat_apply(root_q, self.qvel[:, 3:6]), q,
            self.qvel[:, self.robot_v], self.tcp, self.qpos[self.rows[:, None], self.ball_q[ball]],
            self.qvel[self.rows[:, None], self.ball_v[ball]], (self.normal[self.rows, ball] > .05).float(),
            self.tool_q, self.tool_velocity,
        ), dim=-1)

    def advance(self, action, assist_drop=None):
        ball = self.bank.target(self.reference, self.gate)
        state = self.state(ball)
        frame, gate, done, switch, events = self.bank.interaction(
            state, action, self.reference, self.frame, self.gate, self.basket_support[self.rows, ball], assist_drop=assist_drop,
        )
        fall, grasp, stable, placed, success = events
        if self.bank.freeze_at_grasp_end:
            was_frozen = self.bank.grasp_waiting(self.reference, self.frame, self.gate)
            frozen = self.bank.grasp_waiting(self.reference, frame, gate)
            resumed = was_frozen & (frame > self.frame) & ~done
            self.wait_released |= resumed
            timeout = frozen & (gate[:, WAIT] >= self.bank.grasp_wait_steps) & ~fall
            duration = torch.where(was_frozen & (resumed | done), self.gate[:, WAIT] + 1, 0)
            self.grasp_wait_step = GraspWaitStep(frozen, frozen & ~was_frozen & ~done, resumed, timeout,
                                                grasp & self.wait_released & ~done, duration)
            self.wait_released.masked_fill_(switch, False)
        if self.bank.basket_wait_steps:
            before = self.gate[:, BASKET_WAIT]
            after = gate[:, BASKET_WAIT]
            resumed = (before > 0) & (after == 0) & (frame > self.frame) & ~done
            duration = torch.where((before > 0) & (resumed | done), before, 0)
            self.basket_wait_step = BasketWaitStep(after > 0, (before == 0) & (after > 0) & ~done,
                                                  resumed, (after > self.bank.basket_wait_steps) & ~fall,
                                                  duration, basket_heading_error(state, self.bank.basket))
        if self.assist and not self.bank.reference_gripper:
            engaged = gate[:, ASSIST_ACTIVE].bool() & ~self.gate[:, ASSIST_ACTIVE].bool()
            self.anchor_assist(engaged, ball, state)
        self.episode_grasps += grasp
        self.completed_balls[self.rows, ball] |= placed
        self.stable_frames = torch.where(stable, self.stable_frames + 1, 0)
        long_hold = (self.stable_frames == round(2 / DT)) & ~self.held_2s[self.rows, ball]
        self.held_2s[self.rows, ball] |= long_hold
        self.frame = frame + switch.long()
        self.gate = torch.where(switch[:, None], 0, gate)
        self.gate[:, TASK] = gate[:, TASK] + switch.long()
        self.stable_frames.masked_fill_(switch, 0)
        if success.any():
            all_inside = self.bank.inside_basket(self.qpos[:, self.ball_q], self.qvel[:, self.ball_v])
            enabled = torch.arange(MAX_BALLS) < self.bank.ball_count[self.reference, None]
            success = success & ((all_inside & self.basket_support) | ~enabled).all(-1) & ~fall
        if self.evaluation:
            wait = gate[:, WAIT] >= GATE_WAIT_FRAMES
            reason = torch.where(wait & gate[:, PLACE].bool(), 2, torch.where(wait, 1, 7))
            if self.grasp_wait_step is not None:
                reason = torch.where(self.grasp_wait_step.timeout, 3, reason)
            if self.basket_wait_step is not None:
                reason = torch.where(self.basket_wait_step.timeout, 9, reason)
            reason = torch.where(gate[:, LOST] >= 3, 4, reason)
            if assist_drop is not None:
                reason = torch.where(assist_drop, 5, reason)
            reason = torch.where(success, 6, reason)
            self.end_reason = torch.where(done, torch.where(fall, 8, reason), 0)
        return state, frame, done, switch, (fall, grasp, stable, placed, success), long_hold

    def anchor_assist(self, engaged, ball, state):
        rows = self.rows[engaged]
        anchor = quat_apply_inverse(self.tool_q[rows], state[rows, BALL] - self.tool[rows])
        eq = self.hold_ids[ball[rows]]
        self.eq_data[rows, eq, :3] = anchor.to(self.eq_data.dtype)
        self.eq_data[rows, eq, 3:6] = 0.
        self.assist_step[:, 0] = engaged
        self.episode_assisted |= engaged

    def step(self, action):
        self.apply_action(action)
        assist_drop = None
        if self.assist:
            ball = self.bank.target(self.reference, self.gate)
            state = self.state(ball)
            previously_active = self.gate[:, ASSIST_ACTIVE].bool()
            self.gate, assist_drop, released = self.bank.assist_control(state, action, self.gate)
            active = self.gate[:, ASSIST_ACTIVE].bool()
            if self.bank.reference_gripper:
                self.anchor_assist(active & ~previously_active, ball, state)
            self.assist_step[:, 1] = active
            self.assist_step[:, 2] = released
            self.assist_step[:, 3] = assist_drop
            self.eq_active.zero_()
            self.eq_active[self.rows, self.hold_ids[ball]] = active
        tcp = self.tcp
        self.io.write_control(self.controls)
        self.io.step(nsteps=self.decimation)
        self.refresh()
        self.tool_velocity = (self.tcp - tcp) / DT
        self.elapsed += 1
        return self.advance(action, assist_drop)

    def verify_reset(self):
        """Compare all sphere poses, FK, active goals and commands in mixed RSI resets."""
        reference = torch.arange(self.count) % len(self.bank.records)
        frame = torch.arange(self.count) * 23 % self.bank.events[reference, 0, IMPACT]
        self.reset(self.rows, reference=reference, frame=frame, jitter=False)
        state = self.state()
        dual = self.bank.action_config.mode == "dual_head_total_ff_v1"
        widths = (OBS_SIZE, 4, 3, GOAL_SIZE, PRIOR_FEATURES) if dual else (OBS_SIZE, 4, 3, GOAL_SIZE)

        def checked_condition(gate):
            values = self.bank.condition(state, self.last, reference, frame, gate)
            expected = [(self.count, width) for width in widths]
            shapes = [tuple(value.shape) for value in values]
            if shapes != expected or any(value.device != state.device or not value.isfinite().all()
                                         for value in values):
                raise ValueError(f"{self.bank.action_config.mode}: expected finite conditions {expected}, got {shapes}")
            if dual:
                bank = self.bank
                index = bank.offset[reference] + bank.command_frame(reference, frame, gate)
                bits = bank.prior_support[index].long()
                expected_support = ((bits[:, None] >> torch.arange(4)) & 1).to(state)
                if not torch.equal(values[-1][:, -4:], expected_support):
                    raise ValueError("Prior support features disagree with the command frame")
            return values

        condition = checked_condition(self.gate)
        _, goal, command, _ = condition[:4]
        root_ref = self.bank.at(reference, frame)
        scene = self.bank.get_scene(reference)
        ball_ref = scene[self.rows, self.bank.target(reference, self.gate)]
        active = torch.arange(MAX_BALLS) < self.bank.ball_count[reference, None]
        place_gate = self.gate.clone()
        place_gate[:, PLACE] = 1
        place_goal = checked_condition(place_gate)[1]
        heading = heading_quat(state[:, 3:7])
        floor = self.bank.basket.clone()
        floor[2] += self.bank.signature[4] / 2
        errors = dict(
            basket_m=float((floor - torch.tensor(self.model.geom("basket_0").pos)).abs().max()),
            ball_m=float((self.qpos[:, self.ball_q] - torch.where(active[..., None], scene, self.parking)).abs().max()),
            root_m=float((state[:, :3] - root_ref[:, :3]).abs().max()),
            tcp_m=float((state[:, TCP] - root_ref[:, TCP][..., :3]).norm(dim=-1).max()),
            pick_goal_m=float((quat_apply(heading, goal[:, :3]) + state[:, :3] - ball_ref).abs().max()),
            place_goal_m=float((quat_apply(heading, place_goal[:, :3]) + state[:, :3]
                                - self.bank.release_points[reference, 0]).abs().max()),
            command=float((command - root_ref[:, -3:]).abs().max()),
        )
        assert max(errors[key] for key in ("basket_m", "ball_m", "root_m", "pick_goal_m", "place_goal_m", "command")) < 1e-5, errors
        assert errors["tcp_m"] < .001, errors
        assert not self.last.any(), "Reset must clear all previous motor commands"
        assert not state[:, CONTACT].any() and not goal[:, 3].any() and place_goal[:, 3].all()
        errors.update(reference_ids=int(reference.unique().numel()), rsi_frames=int(frame.unique().numel()),
                      counts=self.bank.ball_count[reference].bincount(minlength=MAX_BALLS + 1)[1:].tolist(),
                      shapes=[list(value.shape) for value in condition])
        return errors

    def verify_handoff(self):
        """Exercise the handoff on a real basket-supported sphere, from a controlled test state."""
        bank = self.bank
        references = torch.cat([group[:1] for group in bank.classes[1:] if len(group)]) if any(
            len(group) for group in bank.classes[1:]) else torch.empty(0, dtype=torch.long)
        if not len(references) or self.count < len(references):
            return {}
        ids = self.rows[:len(references)]
        frame = bank.events[references, 0, RECOVER]
        self.reset(ids, reference=references, jitter=False)
        qpos, qvel = self.reference_state(ids, references, frame)
        ball = bank.order[references, 0]
        active = torch.arange(MAX_BALLS) < bank.ball_count[references, None]
        qpos[:, self.ball_q] = torch.where(active[..., None], bank.get_scene(references), self.parking)
        resting = bank.release_points[references, 0].clone()
        resting[:, 2] = bank.basket[2] + bank.signature[4] + bank.radius - .0001
        qpos[torch.arange(len(ids))[:, None], self.ball_q[ball]] = resting
        self.backend.set_state_tensor(ids, qpos, qvel)
        self.io.write_control(self.controls)
        self.io.step(nsteps=self.decimation)
        self.refresh()
        assert self.basket_support[ids, ball].all(), "Expected physical basket floor contact"
        before_q, before_v = self.qpos.clone(), self.qvel.clone()
        self.frame[ids] = frame
        self.gate[ids, PLACE] = 1
        self.gate[ids, RELEASED] = 1
        self.gate[ids, SETTLE] = GRASP_HOLD_FRAMES - 1
        next_ref = bank.at(references, frame + 1)
        _, scored_frame, done, switched, events, _ = self.advance(self.last)
        assert switched[ids].all() and not done[ids].any() and events[3][ids].all()
        assert (scored_frame[ids] == frame).all() and (self.frame[ids] == frame + 1).all()
        assert self.gate[ids, TASK].eq(1).all() and self.gate[ids, PLACE].eq(0).all()
        assert torch.equal(self.qpos, before_q) and torch.equal(self.qvel, before_v)
        state = self.state()
        target = bank.order[references, 1]
        assert torch.equal(state[ids, BALL], self.qpos[ids[:, None], self.ball_q[target]])
        assert (next_ref[:, -3:] == bank.get_future(references, self.frame[ids], self.gate[ids])[:, 0, -3:]).all()
        return dict(counts=bank.ball_count[references].tolist(), switched=len(references), physics_state_change=0.)
