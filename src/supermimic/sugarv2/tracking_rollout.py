"""Teacher tracking rewards, rollout diagnostics and real-physics RSI seeds."""

from time import perf_counter

import torch
from torch.nn import functional as F

from supermimic.sugarv2.ball_teacher import BALL, CONTACT, QD, TCP
from supermimic.sugarv2.command_latent import INPUT_CONTRACT, ObservationHistory, future_reference, motor_coordinates, physical_observation
from supermimic.sugarv2.command_latent_rollout import step_with_reward
from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, LOST, PLACE, REF_TCP, RELEASED, TASK, VELOCITIES
from supermimic.sugarv2.learned_dynamics import ARMS, LEGS, physical_proprioception
from supermimic.sugarv2.learned_dynamics_eval import tracking
from supermimic.sugarv2.tracking_rsi import BIN_SIZE, PHASES, REASONS, STARTS, phases, snapshot

METRICS = ("base_xy_m", "yaw_rad", "height_m", "tilt_rad", "leg_pos_rad", "arm_pos_rad",
           "tcp_m", "wheel_center_m", "base_linear_m_s", "base_angular_rad_s", "leg_vel_rad_s",
           "arm_vel_rad_s", "wheel_speed_rad_s", "side_slip_m_s", "leg_action_rate",
           "wheel_action_rate", "arm_action_rate", "jaw_action_rate")
TASK_METRICS = ("episodes", "first_contact", "first_lift", "transport", "release", "placements", "success", *REASONS[:-1])


class TrackingReward(PhysicalTeacherReward):
    def __init__(self, lane, config, weights, sigmas):
        super().__init__(lane, config)
        self.weights = weights
        self.sigmas = sigmas

    def evaluate(self, previous, state, clip, frame, gate, action, last, events, done, switch,
                 context, *, stationary=None):
        reward, parts, cleared, touched = super().evaluate(
            previous, state, clip, frame, gate, action, last, events, done, switch, context,
            stationary=stationary,
        )
        if any(self.weights):
            ref = self.bank.at(clip, frame, stationary=stationary)
            velocities = state[:, QD] - ref[:, VELOCITIES]
            for name, error, weight, sigma in zip(
                ("leg_velocity", "arm_velocity", "angular_velocity"),
                (velocities[:, list(LEGS)], velocities[:, list(ARMS)], state[:, 10:13] - ref[:, 10:13]),
                self.weights, self.sigmas, strict=True,
            ):
                value = weight * torch.exp(-error.square().mean(-1) / sigma**2)
                value = value.masked_fill((parts["drop"] < 0) | events[0], 0.)
                parts[name] = value
                reward = reward + value
        if hasattr(self, "unrecoverable"):
            parts["unrecoverable_tracking"] = -7. * self.unrecoverable
            reward = reward + parts["unrecoverable_tracking"]
        return reward, parts, cleared, touched


def expert_target(expert, bank, state, last, clip, frame, gate):
    logits = expert.actor(*bank.condition(state, last, clip, frame, gate))
    zero = state.new_zeros((len(state), 18))
    _, execution = bank.execute(logits, clip, frame, state=state, gate=gate,
                                return_exec=True, feedforward=zero)
    return execution[:, :23]


@torch.no_grad()
def seed_pool(expert, lane, dynamics, output, max_steps, identity, *, require_success=True):
    history = ObservationHistory(lane.count)
    reward = PhysicalTeacherReward(lane, expert.config.reward)
    done = torch.zeros(lane.count, dtype=torch.bool)
    visited = torch.full_like(lane.frame, -1)
    rows, stage, reference = [], [], []
    recovered = torch.zeros(lane.count, dtype=torch.bool)
    for _ in range(max_steps):
        state = lane.state()
        clip, frame, gate = lane.reference, lane.frame, lane.gate
        current_phase = phases(lane.bank, clip, frame, gate)
        index = frame // BIN_SIZE * len(PHASES) + current_phase
        select = (index != visited) & ~done
        if select.any():
            rows.append(snapshot(lane, history, reward, select))
            stage.append(current_phase[select])
            reference.append(clip[select])
            visited[select] = index[select]
        proprio = physical_proprioception(state)
        history.push(physical_observation(state, lane.last, lane.floor, proprio=proprio))
        logits = expert.actor(*lane.bank.condition(state, lane.last, clip, frame, gate))
        torque, _ = dynamics.limited(proprio[:, None])
        motor = lane.bank.execute(logits, clip, frame, state=state, gate=gate, feedforward=torque)
        terminal, events = step_with_reward(lane, state, motor, reward)
        recovered |= ~done & events[-1]
        done |= terminal
        # Hold terminal rows for the rest of this seed episode. Keep valid snapshots
        # based only on the prefix before termination.
        if done.all():
            break
    phase = torch.cat(stage)
    snapshots = {k: torch.cat([part[k] for part in rows]) for k in rows[0]}
    # Require a completed physical task from the old policy before admitting its states.
    good = recovered[torch.cat(reference)]
    if require_success and not good.any():
        raise ValueError("Old Controller produced no successful training snapshot trajectories")
    data = {k: v[good] for k, v in snapshots.items()}
    stages = phase[good]
    if good.any():
        torch.save({"input_contract": INPUT_CONTRACT, "identity": identity,
                    "paths": [str(p) for p in lane.bank.paths], "phase": stages, "data": data}, output)
    return {"scenes": lane.count, "success": int(recovered.sum()), "snapshots": int(good.sum()),
            "phase": dict(zip(PHASES, stages.bincount(minlength=len(PHASES)).tolist(), strict=True)),
            "connected": int(data["eq_active"].any(-1).sum())}


class TrackingObserver:
    def __init__(self, lane, control, reward, starts, recovery, steps, label_count, aux_count, rng,
                 early_termination=True, record_snapshots=True):
        self.lane, self.control, self.reward, self.starts = lane, control, reward, starts
        self.recovery, self.rng = recovery, rng
        self.steps, self.labels_remaining, self.aux_remaining = steps, label_count, aux_count
        self.states, self.supervision = [], []
        self.early_termination, self.record_snapshots = early_termination, record_snapshots
        self.reason = torch.full_like(lane.frame, -1)
        self.last_support = lane.wheel_ground_contacts.clone()
        self.support_age = torch.zeros_like(lane.frame)
        self.phase_steps = torch.zeros(len(PHASES), dtype=torch.long)
        self.tasks = torch.zeros(len(STARTS), len(TASK_METRICS), dtype=torch.long)
        self.task_totals = torch.zeros(lane.count, 5, dtype=torch.long)
        self.terminal = []
        self.metric_sum = torch.zeros(len(METRICS), dtype=torch.float64)
        self.ticks = 0
        self.snapshot_seconds = 0.
        self.last_snapshot = torch.full_like(lane.frame, -1)
        self.tracking_since = torch.zeros_like(lane.frame)
        self.units = motor_coordinates(lane.bank.execution_spec)[1]
        self.transition_rows = None

    def begin(self, labels, auxiliary):
        self.labels_remaining, self.aux_remaining = labels, auxiliary
        self.states.clear()
        self.supervision.clear()
        self.terminal.clear()
        self.metric_sum.zero_()
        self.tasks.zero_()
        self.phase_steps.zero_()
        self.snapshot_seconds = 0.
        self.ticks = 0

    def state_dict(self):
        return {name: getattr(self, name) for name in (
            "task_totals", "last_support", "support_age", "last_snapshot", "tracking_since",
        )} | {"recovery": {name: getattr(self.recovery, name) for name in ("age", "first", "initial_distance")}}

    def load_state_dict(self, saved):
        for name, value in saved.items():
            if name == "recovery":
                for field, tensor in value.items():
                    setattr(self.recovery, field, tensor)
            else:
                setattr(self, name, value)

    def choose(self, stage, number, eligible):
        ids = eligible.nonzero(as_tuple=True)[0]
        if not number or not len(ids):
            return ids[:0]
        ids = ids[torch.randperm(len(ids), generator=self.rng)]
        counts = stage[ids].bincount(minlength=len(PHASES)).float()
        prob = counts[stage[ids]].rsqrt()
        return ids[torch.multinomial(prob, min(number, len(ids)), replacement=False, generator=self.rng)]

    def before_step(self, state, clip, frame, gate, condition, action, execution, torque):
        bank = self.lane.bank
        stage = phases(bank, clip, frame, gate)
        self.phase_steps += stage.bincount(minlength=len(PHASES))
        support = self.lane.wheel_ground_contacts
        changed = (support != self.last_support).any(-1) | (self.lane.elapsed == 0)
        self.support_age = torch.where(changed, 0, self.support_age + 1)
        self.last_support = support.clone()
        ref = bank.at(clip, frame)
        error = (state[:, :2] - ref[:, :2]).norm(dim=-1)
        self.starts.observe(clip, frame, error)
        count = (self.labels_remaining + self.steps - self.ticks - 1) // (self.steps - self.ticks)
        rows = self.choose(stage, count, error < .60)
        self.transition_rows = rows
        self.label_batch = None
        self.labels_remaining -= len(rows)
        if len(rows):
            _, stopped = future_reference(bank, state[rows], clip[rows], frame[rows], gate[rows], return_stopped=True)
            ball = bank.target(clip[rows], gate[rows])
            self.label_batch = dict(
                qpos=self.lane.qpos[rows].clone(), qvel=self.lane.qvel[rows].clone(),
                clip=clip[rows], frame=frame[rows], gate=gate[rows],
                state=state[rows], motion=execution[rows, :23], motor=action[rows], prediction=torque[rows],
                support=support[rows], phase=stage[rows], stationary=stopped[:, 0],
                tracking_error=error[rows], contact_switch=self.support_age[rows] < 2,
                connect=self.lane.eq_active[rows, self.lane.hold_ids[ball]].clone(),
            )
        count = (self.aux_remaining + self.steps - self.ticks - 1) // (self.steps - self.ticks)
        tcp_error = (state[:, TCP] - ref[:, REF_TCP.start:REF_TCP.start + 3]).norm(dim=-1)
        aux_ids = self.choose(stage, count, (error < .23) & (tcp_error < .16) & (state[:, 2] > .25))
        self.aux_remaining -= len(aux_ids)
        self.aux_batch = None
        if len(aux_ids):
            self.aux_batch = (aux_ids, tuple(x[aux_ids] for x in condition), state[aux_ids],
                              self.lane.last[aux_ids].clone(), clip[aux_ids], frame[aux_ids], gate[aux_ids])

    def after_step(self, state, following, clip, frame, reward_frame, gate, action, last,
                   events, done, switch, stationary):
        bank, lane = self.lane.bank, self.lane
        stationary = (reward_frame <= frame) | (stationary if stationary is not None else False)
        wait = stationary & ~switch
        stop = self.recovery.observe(bank, state, following, clip, reward_frame, gate, wait, done | switch)
        stop = stop & ~done & ~switch if self.early_termination else torch.zeros_like(done)
        self.reward.unrecoverable = stop
        fall, _, _, _, success = events
        drop = ~fall & ((lane.gate[:, LOST] >= 3) | lane.assist_step[:, 3])
        self.reason = torch.full_like(frame, -1)
        for index, mask in enumerate((fall, drop & done, done & ~fall & ~drop & ~success,
                                       stop, torch.zeros_like(done), success)):
            self.reason[mask] = index
        done = done | stop
        self.current_clip, self.current_frame = clip, reward_frame
        target = bank.at(clip, reward_frame, stationary=stationary)
        components = tracking(following, target)
        speeds = following[:, QD] - target[:, VELOCITIES]
        _, _, slip = bank.wheel_contact(following)
        rate = (action - last) * self.units / .02
        squared = [
            (following[:, 7:10] - target[:, 7:10]).square().mean(-1),
            (following[:, 10:13] - target[:, 10:13]).square().mean(-1),
            *(speeds[:, j].square().mean(-1) for j in (bank.legs, bank.arms, bank.wheels)),
            (slip.square() * lane.wheel_ground_contacts).sum(-1) / lane.wheel_ground_contacts.sum(-1).clamp_min(1),
            *(rate[:, j].square().mean(-1) for j in (bank.legs, bank.wheels, bank.arms, [-1])),
        ]
        self.metric_sum += torch.cat((components.square(), torch.stack(squared, dim=-1)), -1).sum(0, dtype=torch.float64)
        self.tracking_since += (self.recovery.first < 0).long()
        if self.label_batch is not None:
            ids = self.transition_rows
            self.label_batch["failed"] = done[ids] & ~success[ids]
            self.label_batch["contact_switch"] |= (lane.wheel_ground_contacts[ids] != self.label_batch["support"]).any(-1)
            self.label_batch["contact_switch"] |= switch[ids]
            self.states.extend({key: value[i] for key, value in self.label_batch.items()} for i in range(len(ids)))
        if self.aux_batch is not None:
            ids, condition, *inputs = self.aux_batch
            safe = ~done[ids] & ~lane.robot_basket_contact[ids]
            if safe.any():
                self.supervision.append((tuple(x[safe] for x in condition), tuple(x[safe] for x in inputs)))
        self.ticks += 1
        return done, stationary

    def record_tasks(self, following, gate, events, done, switch, parts):
        lane = self.lane
        _, grasp, _, placed, success = events
        # States restored after grasp cannot be credited with a new first grasp simply for already holding.
        first = gate[:, TASK] == 0
        self.task_totals[:, 0] |= (first & ~gate[:, PLACE].bool() & (following[:, CONTACT] > .5).all(-1)).long()
        self.task_totals[:, 1] |= (first & grasp).long()
        self.task_totals[:, 2] += (parts["rim"] > 0).long()
        self.task_totals[:, 3] += (lane.assist_step[:, 2] & ~gate[:, RELEASED].bool()).long()
        self.task_totals[:, 4] += placed.long()
        self.finish(done)
        if not self.record_snapshots:
            return
        tick = perf_counter()
        key = self.starts.key(lane.reference, lane.frame)
        stage = phases(lane.bank, lane.reference, lane.frame, lane.gate)
        stamp = key * len(PHASES) + stage
        target = lane.bank.at(lane.reference, lane.frame)
        state = lane.state()
        keep = (~done & ((stamp != self.last_snapshot) | switch | grasp)
                & (self.recovery.age == 0) & (state[:, 2] - lane.floor > .24)
                & ((state[:, :2] - target[:, :2]).norm(dim=-1) < .18)
                & ((state[:, TCP] - target[:, REF_TCP.start:REF_TCP.start + 3]).norm(dim=-1) < .12)
                & (~lane.gate[:, PLACE].bool() | lane.gate[:, RELEASED].bool()
                   | lane.gate[:, ASSIST_ACTIVE].bool() | (state[:, CONTACT] > .5).all(-1)))
        if keep.any():
            # Bound admission per control step while preserving phase coverage.
            ids = self.choose(stage, 12, keep)
            self.starts.add(snapshot(lane, self.control.history, self.reward, ids), stage[ids])
            self.last_snapshot[ids] = stamp[ids]
        self.snapshot_seconds += perf_counter() - tick

    def finish(self, done):
        ids = done.nonzero(as_tuple=True)[0]
        if not len(ids):
            return
        reason = self.reason[ids]
        failures = ids[reason < REASONS.index("episode_timeout")]
        self.starts.fail(self.current_clip[failures], self.current_frame[failures])
        one_hot = F.one_hot(reason, len(REASONS))
        values = torch.cat((torch.ones((len(ids), 1), dtype=torch.long), self.task_totals[ids],
                            one_hot[:, -1:], one_hot[:, :-1]), -1)
        self.tasks.index_add_(0, self.starts.source[ids], values)
        self.terminal.extend(zip(
            self.current_clip[ids].tolist(), self.current_frame[ids].tolist(), reason.tolist(),
            self.recovery.first[ids].tolist(), self.tracking_since[ids].tolist(), strict=True,
        ))
        self.task_totals[ids] = 0
        self.last_snapshot[ids] = -1
        self.tracking_since[ids] = 0

    def truncate(self, rows, clip, frame):
        self.reason[rows] = REASONS.index("episode_timeout")
        self.finish(rows)

    def report(self):
        result = {}
        for start, values in zip(STARTS, self.tasks.tolist(), strict=True):
            row = dict(zip(TASK_METRICS, values, strict=True))
            row.update({name + "_rate": row[name] / row["episodes"] if row["episodes"] else None
                        for name in ("first_contact", "first_lift", "transport", "release", "success",
                                     "fall", "drop", "task_timeout")})
            result[start] = row
        return {
            "tracking_rmse": dict(zip(METRICS, (self.metric_sum / (self.ticks * self.lane.count)).sqrt().tolist(), strict=True)),
            "tasks": result, "terminal": self.terminal, "snapshot_seconds": self.snapshot_seconds,
            "phase_steps": dict(zip(PHASES, self.phase_steps.tolist(), strict=True)),
        }
