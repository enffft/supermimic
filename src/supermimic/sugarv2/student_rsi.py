"""Bounded training-only Student physical starts and local recovery outcomes."""

from collections import defaultdict
from math import exp

import torch

from supermimic.sugarv2.command_latent_rollout import restore, restore_reward
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, RELEASED, TASK
from supermimic.sugarv2.tracking_rsi import PHASES, snapshot

STUDENT_RSI_CONTRACT = {
    "version": 1,
    "mixture": [0.30, 0.35, 0.10, 0.25],
    "per_target_phase": [96, 64],
    "per_reference_window": [2, 3],
    "min_rows": 32,
    "history_stride": 10,
    "history_slots": 3,
    "visited_per_step": 12,
    "pending_per_target_phase": 3,
    "horizon": 125,
    "prior": 0.25,
    "prior_strength": 4.0,
    "uniform_fraction": 0.30,
}
STUDENT_STARTS = ("birth", "teacher_reference", "student_visited", "student_failure")
PAIRS = torch.tensor([[True, False, False, True], [False, True, True, False]])


def support_pair(mask):
    matches = (mask[:, None, :] == PAIRS).all(-1)
    return torch.where(matches.any(-1), matches.long().argmax(-1), -1)


def turning(command):
    return (command[:, 2].abs() >= 0.18) & (command[:, :2].norm(dim=-1) < 0.05)


def verify_labels(latent, motion, command, jobs):
    if not jobs:
        return
    ids, records = zip(*jobs, strict=True)
    for actual, key, tolerance in (
        (latent, "first_z", 5e-5),
        (motion, "first_motion", 5e-5),
        (command, "first_command", 1e-6),
    ):
        if all(key in job for job in records):
            torch.testing.assert_close(
                actual[list(ids)], torch.cat([job[key] for job in records]), rtol=0, atol=tolerance
            )


class RecoveryWindow:
    """Score motion on the initial ball over at most 2.5 s."""

    def __init__(self, count):
        self.age = torch.zeros(count, dtype=torch.long)
        self.spin = torch.zeros(count, dtype=torch.bool)
        self.frame = torch.zeros_like(self.age)
        self.pair = torch.full_like(self.age, -1)
        self.last_pair = self.pair.clone()
        self.pair_age = torch.zeros_like(self.age)
        self.alternations = torch.zeros_like(self.age)
        self.yaw_square = torch.zeros(count)
        self.spin_steps = torch.zeros_like(self.age)
        self.reached = torch.zeros_like(self.spin)
        self.stable = torch.zeros_like(self.age)
        self.milestone = torch.zeros_like(self.spin)

    def reset(self, ids, frame, spin):
        for value in vars(self).values():
            value[ids] = 0
        self.pair[ids] = self.last_pair[ids] = -1
        self.frame[ids], self.spin[ids] = frame, spin

    def observe(self, active, command, velocity, contacts, tracking):
        self.age += active
        spin = active & turning(command)
        pair = support_pair(contacts)
        self.pair_age.copy_(torch.where(spin & (pair == self.pair), self.pair_age + 1, 1))
        stable_pair = spin & (pair >= 0) & (self.pair_age == 3)
        self.alternations += stable_pair & (self.last_pair >= 0) & (self.last_pair != pair)
        self.last_pair.copy_(torch.where(stable_pair, pair, self.last_pair))
        self.pair.copy_(torch.where(spin, pair, -1))
        measured = spin & (self.age > 30)
        self.yaw_square += torch.where(measured, (velocity - command[:, 2]).square(), 0.0)
        self.spin_steps += measured
        near = (tracking < tracking.new_tensor([0.09, 0.12, 0.10])).all(-1)
        self.reached |= measured & near
        self.stable.copy_(torch.where(active & near, self.stable + 1, 0))

    def recovered(self, frame):
        rotation = (
            self.reached
            & (self.alternations >= 2)
            & (self.spin_steps >= 25)
            & (self.yaw_square <= 0.16**2 * self.spin_steps)
        )
        progress = self.milestone | ((frame - self.frame >= 25) & (self.stable >= 12))
        return torch.where(self.spin, rotation, progress)


def dynamic_snapshot(lane, history, reward, rows, old_history, old_ready):
    # Stored before the current input push, while physics/controls are also
    # still at the start of that action. Restore will push the observation once.
    return snapshot(lane, None, reward, rows) | {
        "controls": lane.controls[rows].clone(),
        "end_reason": lane.end_reason[rows].clone(),
        "observation_history": old_history[rows].masked_fill(~old_ready[rows, None, None], 0.0),
        "history_ready": old_ready[rows],
    }


class StudentStarts:
    """Own dynamic snapshots independently of the immutable reference pool."""

    def __init__(self, starts):
        self.starts = starts
        count = starts.lane.count
        self.entries = [{}, {}]
        self.cells = [defaultdict(list), defaultdict(list)]
        self.bins = [defaultdict(list), defaultdict(list)]
        self.pending = {}
        self.next_id = 0
        self.tick = 0
        self.recent = {}
        self.recent_tick = torch.full(
            (STUDENT_RSI_CONTRACT["history_slots"], count), -1, dtype=torch.long
        )
        self.stamp = torch.full((count,), -1, dtype=torch.long)
        self.previous_student = torch.zeros(count, dtype=torch.bool)
        self.milestone = torch.zeros(count, dtype=torch.bool)
        self.previous_pair = torch.full_like(self.stamp, -1)
        self.last_support = self.previous_pair.clone()
        self.support_age = torch.zeros_like(self.stamp)
        self.origin = torch.full_like(self.stamp, -1)
        self.active_cell = self.origin.clone()
        self.window = RecoveryWindow(count)
        self.source_counts = torch.zeros(4, dtype=torch.long)
        self.source_cells = torch.zeros(4, 32, dtype=torch.long)
        self.flow = torch.zeros(
            2, 5, 32, dtype=torch.long
        )  # inserted, replaced, starts, results, failures
        self.verified_labels = torch.zeros(2, dtype=torch.long)
        self.train_failure_signals = torch.zeros(3, 32, dtype=torch.long)
        self.teacher_checks = torch.zeros(2, 32, dtype=torch.long)
        self.fallback = torch.zeros(2, dtype=torch.long)
        self.repeat_draws = torch.zeros(2, dtype=torch.long)
        self.refresh()

    def add(self, pool, job):
        key = int(self.starts.key(torch.tensor(job["clip"]), torch.tensor(job["frame"])))
        cell = job["target"] * 8 + job["phase"]
        ids = self.cells[pool][cell]
        bin_ids = self.bins[pool][(cell, key)]
        group = (
            bin_ids if len(bin_ids) >= STUDENT_RSI_CONTRACT["per_reference_window"][pool] else ids
        )
        limit = (
            STUDENT_RSI_CONTRACT["per_reference_window"][pool]
            if group is bin_ids
            else STUDENT_RSI_CONTRACT["per_target_phase"][pool]
        )
        # Keep the first visit/probe at an exact physical reference frame
        # and its accumulated outcomes when the same reset is encountered again.
        for serial in bin_ids:
            old = self.entries[pool][serial]
            if old["frame"] == job["frame"]:
                return serial
        if len(group) == limit:
            active = set(self.origin[self.origin >= 0].tolist())
            victim = next((serial for serial in group if serial not in active), None)
            if victim is None:
                return None
            previous = self.entries[pool].pop(victim)
            self.bins[pool][cell, previous["bin"]].remove(victim)
            if not self.bins[pool][cell, previous["bin"]]:
                del self.bins[pool][cell, previous["bin"]]
            ids.remove(victim)
            self.flow[pool, 1, cell] += 1
        serial = self.next_id
        self.next_id += 1
        self.entries[pool][serial] = job | {"bin": key, "starts": 0, "results": 0, "failures": 0}
        ids.append(serial)
        self.bins[pool][cell, key].append(serial)
        self.flow[pool, 0, cell] += 1
        return serial

    def probabilities(self, pool, ids, reference_weights):
        args = STUDENT_RSI_CONTRACT
        jobs = [self.entries[pool][serial] for serial in ids]
        failures = torch.tensor([job["failures"] for job in jobs])
        starts = torch.tensor([job["starts"] for job in jobs])
        difficulty = (failures + args["prior_strength"] * args["prior"]) / (
            starts + args["prior_strength"]
        )
        ref = reference_weights[[job["bin"] for job in jobs]]
        weights = difficulty * (1 + ref)
        return (1 - args["uniform_fraction"]) * weights / weights.sum() + args[
            "uniform_fraction"
        ] / len(ids)

    def refresh(self):
        _, self.reference_weights = self.starts.weights()
        self._sampling = [{}, {}]

    def choose(self, pool, size, rng):
        # Use cached weights between reference EMA refreshes. Newly occupied
        # strata and replaced entries are immediately eligible.
        cells = self.cells[pool]
        targets = sorted({cell // 8 for cell, ids in cells.items() if ids})
        target_draw = torch.randint(len(targets), (size,), generator=rng)
        serials = torch.empty(size, dtype=torch.long)
        for i, target in enumerate(targets):
            rows = (target_draw == i).nonzero().flatten()
            phases = sorted(cell for cell, ids in cells.items() if ids and cell // 8 == target)
            phase_draw = torch.randint(len(phases), (len(rows),), generator=rng)
            for j, cell in enumerate(phases):
                selected = rows[phase_draw == j]
                if not len(selected):
                    continue
                ids = cells[cell]
                cached = self._sampling[pool].get(cell)
                if cached is None or cached[0].tolist() != ids:
                    cached = (
                        torch.tensor(ids),
                        self.probabilities(pool, ids, self.reference_weights),
                    )
                    self._sampling[pool][cell] = cached
                indices = torch.multinomial(
                    cached[1], len(selected), replacement=True, generator=rng
                )
                serials[selected] = cached[0][indices]
        return serials.tolist()

    def clear(self, rows):
        self.recent_tick[:, rows] = -1
        self.stamp[rows] = -1
        self.previous_student[rows] = self.milestone[rows] = False
        self.previous_pair[rows] = self.last_support[rows] = -1
        self.support_age[rows] = 0
        self.origin[rows] = self.active_cell[rows] = -1

    def restore(self, rows, mode):
        starts, lane = self.starts, self.starts.lane
        self.clear(rows)
        for pool in range(2):
            mask = mode == pool + 2
            count = int(mask.sum())
            if not count:
                continue
            if len(self.entries[pool]) < STUDENT_RSI_CONTRACT["min_rows"]:
                mode[mask] = 1
                self.fallback[pool] += count
                continue
            target = rows[mask]
            serials = self.choose(pool, count, lane.rng)
            jobs = [self.entries[pool][serial] for serial in serials]
            snaps = {
                key: torch.cat([job["snapshot"][key] for job in jobs])
                for key in jobs[0]["snapshot"]
            }
            restore(lane, target, snaps, history=starts.history)
            restore_reward(starts.reward, target, snaps)
            lane.controls[target] = snaps["controls"]
            lane.io.write_control(lane.controls)
            restored = snapshot(lane, starts.history, starts.reward, target)
            restored.update(controls=lane.controls[target], end_reason=lane.end_reason[target])
            for key, value in restored.items():
                torch.testing.assert_close(value, snaps[key], atol=1e-6, rtol=0)
            cell = torch.tensor([job["target"] * 8 + job["phase"] for job in jobs])
            self.origin[target] = torch.tensor(serials)
            self.active_cell[target] = cell
            self.window.reset(target, snaps["frame"], torch.tensor([job["spin"] for job in jobs]))
            self.flow[pool, 2] += cell.bincount(minlength=32)
            self.source_cells[pool + 2] += cell.bincount(minlength=32)
            for job in jobs:
                self.repeat_draws[pool] += job["starts"] > 0
                job["starts"] += 1

    def first_labels(self, z, motion, command):
        for pool in range(2):
            ids = (
                ((self.starts.source == pool + 2) & (self.origin >= 0) & (self.window.age == 0))
                .nonzero()
                .flatten()
            )
            if len(ids):
                verify_labels(
                    z,
                    motion,
                    command,
                    [(i, self.entries[pool][int(self.origin[i])]) for i in ids.tolist()],
                )
                self.verified_labels[pool] += len(ids)

    def queue(self, job):
        cell = job["target"] * 8 + job["phase"]
        queue = self.pending.setdefault(cell, [])
        if len(queue) < STUDENT_RSI_CONTRACT["pending_per_target_phase"] and not any(
            old["clip"] == job["clip"] and old["trigger"] == job["trigger"] for old in queue
        ):
            queue.append(job)

    def take_jobs(self, count, rng):
        jobs = []
        for offset in torch.randperm(4, generator=rng).tolist():
            # Interleave ball indices before taking a second case from any ball.
            candidates = [
                cell for cell, queue in self.pending.items() if queue and cell // 8 == offset
            ]
            if candidates:
                cell = candidates[int(torch.randint(len(candidates), (), generator=rng))]
                jobs.append(self.pending[cell].pop(0))
        while len(jobs) < count:
            candidates = [cell for cell, queue in self.pending.items() if queue]
            if not candidates:
                break
            cell = candidates[int(torch.randint(len(candidates), (), generator=rng))]
            jobs.append(self.pending[cell].pop(0))
        self.pending.clear()
        return jobs[:count]

    def _saved_candidate(self, row, clip, target, *, preferred_age, trigger):
        ages = self.tick - self.recent_tick[:, row]
        good = (
            (self.recent_tick[:, row] >= 0)
            & (ages >= 10)
            & (ages <= 25)
            & (self.recent["reference"][:, row] == clip)
            & (self.recent["gate"][:, row, TASK] == target)
        )
        slots = good.nonzero().flatten()
        if not len(slots):
            return None
        slot = int(slots[(ages[slots] - preferred_age).abs().argmin()])
        saved = {key: value[slot, row : row + 1].clone() for key, value in self.recent.items()}
        return self._job(saved, trigger, int(ages[slot]))

    @staticmethod
    def _job(saved, trigger, age):
        snap = {
            key: value
            for key, value in saved.items()
            if key not in ("phase", "spin", "first_z", "first_motion", "first_command")
        }
        gate = snap["gate"][0]
        return {
            "snapshot": snap,
            "clip": int(snap["reference"][0]),
            "frame": int(snap["frame"][0]),
            "target": int(gate[TASK]),
            "phase": int(saved["phase"][0]),
            "spin": bool(saved["spin"][0]),
            "group": int(gate[PLACE].bool()) * 2 + int(saved["first_command"][0, 2] < 0),
            "trigger": trigger,
            "lead_steps": age,
            **{key: saved[key] for key in ("first_z", "first_motion", "first_command")},
        }

    def prepare(
        self,
        batch,
        state,
        tracking,
        student_valid,
        allowed,
        safe,
        gait_event,
        gait_age,
        old_history,
        old_ready,
    ):
        starts, lane = self.starts, self.starts.lane
        clip, frame, target, phase = (batch[key] for key in ("clip", "frame", "target", "phase"))
        cmd = batch["command"]
        self.first_labels(batch["teacher_latent"], batch["teacher_motion"], cmd)
        active = (self.origin >= 0) & student_valid
        if active.any():
            self.window.observe(active, cmd, state[:, 12], lane.wheel_ground_contacts, tracking)
        rotating = student_valid & turning(cmd)
        pair = torch.where(rotating, support_pair(lane.wheel_ground_contacts), -1)
        self.support_age.copy_(torch.where(pair == self.previous_pair, self.support_age + 1, 1))
        self.previous_pair.copy_(pair)
        stable_pair = (pair >= 0) & (self.support_age == 3)
        alternation = stable_pair & (self.last_support >= 0) & (pair != self.last_support)
        self.last_support.copy_(
            torch.where(rotating, torch.where(stable_pair, pair, self.last_support), -1)
        )

        def capture(rows):
            return dynamic_snapshot(
                lane, starts.history, starts.reward, rows, old_history, old_ready
            ) | {
                "phase": phase[rows],
                "spin": turning(cmd[rows]),
                "first_command": cmd[rows],
                "first_z": batch["teacher_latent"][rows],
                "first_motion": batch["teacher_motion"][rows],
            }

        stride = STUDENT_RSI_CONTRACT["history_stride"]
        # Stagger across environments and keep approximately half a second of
        # candidates. Unsafe frames never overwrite an earlier safe candidate.
        due = ((lane.rows + self.tick) % stride == 0) & safe
        rows = due.nonzero().flatten()
        if len(rows):
            data = capture(rows)
            shape = self.recent_tick.shape
            if not self.recent:
                self.recent = {
                    key: value.new_zeros((*shape, *value.shape[1:])) for key, value in data.items()
                }
            slots = ((lane.rows[rows] + self.tick) // stride) % shape[0]
            for key, value in data.items():
                self.recent[key][slots, rows] = value
            self.recent_tick[slots, rows] = self.tick

        stamp = starts.key(clip, frame) * 32 + target * 8 + phase
        priority = self.milestone | alternation
        visits = safe & self.previous_student & ((stamp != self.stamp) | priority)
        selected = []
        remaining = STUDENT_RSI_CONTRACT["visited_per_step"]
        for mask in (visits & priority, visits & ~priority):
            rows = mask.nonzero().flatten()
            selected.append(rows[torch.randperm(len(rows), generator=lane.rng)[:remaining]])
            remaining -= len(selected[-1])
        rows = torch.cat(selected)
        if len(rows):
            data = capture(rows)
            for i in range(len(rows)):
                self.add(
                    0,
                    self._job(
                        {key: value[i : i + 1].clone() for key, value in data.items()}, "visited", 0
                    ),
                )
            self.stamp[rows] = stamp[rows]

        baseline = tracking.new_tensor([0.075, 0.15, 0.095])
        geometric = allowed & ((tracking > baseline).any(-1))
        # Geometry probes are spread out in time. Gait events keep the
        # existing three-frame confirmation and one delayed recoverable probe.
        later = allowed & (gait_age == 13)
        event = gait_event | later | (geometric & (((lane.rows + self.tick) % 25) == 0))
        if event.any():
            cells = target * 8 + phase
            self.train_failure_signals[0] += cells[gait_event].bincount(minlength=32)
            self.train_failure_signals[1] += cells[event & ~gait_event].bincount(minlength=32)
            self._queue_events(event, safe, clip, target, phase, capture, gait_event, later)

    def _queue_events(self, event, safe, clip, target, phase, capture=None, gait=None, later=None):
        if not self.recent:
            return
        for cell in (target[event] * 8 + phase[event]).unique().tolist():
            available = STUDENT_RSI_CONTRACT["pending_per_target_phase"] - len(
                self.pending.get(cell, ())
            )
            if available <= 0:
                continue
            ids = (event & (target * 8 + phase == cell)).nonzero().flatten()
            rng = self.starts.lane.rng
            for row in ids[torch.randperm(len(ids), generator=rng)[: available * 2]].tolist():
                if capture is None:
                    trigger = "termination"
                elif gait[row]:
                    trigger = "gait"
                else:
                    trigger = "post_gait" if later[row] else "tracking"
                prior = self._saved_candidate(
                    row, int(clip[row]), int(target[row]), preferred_age=17, trigger=trigger
                )
                if prior is not None and trigger in ("gait", "post_gait"):
                    prior["spin"] = True
                if prior is not None and (
                    capture is None
                    or not safe[row]
                    or torch.rand((), generator=rng) < exp(-prior["lead_steps"] / 25)
                ):
                    self.queue(prior)
                elif capture is not None and safe[row]:
                    self.queue(self._job(capture(torch.tensor([row])), trigger, 0))

    def finish(self, batch, valid, ending, switch, events):
        target, phase = batch["target"], batch["phase"]
        student = valid & ~batch["teacher_executed"]
        failed = ending & ~events[-1]
        terminal = failed & valid & ~batch["teacher_executed"]
        if terminal.any():
            cells = target[terminal] * 8 + phase[terminal]
            self.train_failure_signals[2] += cells.bincount(minlength=32)
            self._queue_events(terminal, terminal & False, batch["clip"], target, phase)
        gate = self.starts.lane.gate
        milestone = events[1] | events[3] | switch
        for field in (ASSIST_ACTIVE, PLACE, RELEASED):
            milestone |= gate[:, field].bool() & ~batch["gate"][:, field].bool()
        self.previous_student.copy_(student & ~ending)
        self.milestone.copy_(milestone & self.previous_student)
        self.window.milestone |= milestone & student
        active = self.origin >= 0
        complete = active & (
            ending
            | switch
            | (self.window.age >= STUDENT_RSI_CONTRACT["horizon"])
            | batch["teacher_executed"]
        )
        if complete.any():
            success = ~failed & self.window.recovered(self.starts.lane.frame)
            for row in complete.nonzero().flatten().tolist():
                serial, cell = int(self.origin[row]), int(self.active_cell[row])
                pool = int(self.starts.source[row]) - 2
                if not batch["teacher_executed"][row]:
                    job = self.entries[pool][serial]
                    job["results"] += 1
                    lost = not bool(success[row])
                    job["failures"] += lost
                    self.flow[pool, 3, cell] += 1
                    self.flow[pool, 4, cell] += lost
            self.origin[complete] = self.active_cell[complete] = -1
        self.recent_tick[:, switch] = -1
        self.previous_pair[switch] = self.last_support[switch] = -1
        self.support_age[switch] = 0
        self.tick += 1

    def teacher_result(self, job, accepted):
        cell = job["target"] * 8 + job["phase"]
        self.teacher_checks[0, cell] += 1
        if accepted:
            self.teacher_checks[1, cell] += 1
            return self.add(1, job)
        return None

    def state_dict(self):
        return {
            name: getattr(self, name)
            for name in (
                "entries",
                "pending",
                "next_id",
                "tick",
                "recent",
                "recent_tick",
                "stamp",
                "previous_student",
                "milestone",
                "previous_pair",
                "last_support",
                "support_age",
                "origin",
                "active_cell",
                "source_counts",
                "source_cells",
                "flow",
                "verified_labels",
                "train_failure_signals",
                "teacher_checks",
                "fallback",
                "repeat_draws",
                "reference_weights",
                "_sampling",
            )
        } | {"window": vars(self.window).copy()}

    def load_state_dict(self, state):
        for name, value in state.items():
            if name == "window":
                vars(self.window).update(value)
            else:
                setattr(self, name, value)
        lane = self.starts.lane
        for pool, entries in enumerate(self.entries):
            for serial, job in entries.items():
                clip = job["clip"]
                if (
                    not 0 <= clip < len(lane.bank.paths)
                    or not 0 <= job["target"] < lane.bank.ball_count[clip]
                ):
                    raise ValueError("Dynamic RSI snapshot is outside the training catalogue")
                cell = job["target"] * 8 + job["phase"]
                self.cells[pool][cell].append(serial)
                self.bins[pool][cell, job["bin"]].append(serial)

    def report(self):
        counts = self.source_counts
        return {
            "contract": STUDENT_RSI_CONTRACT,
            "starts": dict(zip(STUDENT_STARTS, counts.tolist(), strict=True)),
            "actual_fraction": dict(
                zip(STUDENT_STARTS, (counts / counts.sum().clamp_min(1)).tolist(), strict=True)
            ),
            "phases": PHASES,
            "by_source_target_phase": self.source_cells.reshape(4, 4, 8).tolist(),
            "inventory_by_pool_target_phase": [
                [len(cells.get(cell, ())) for cell in range(32)] for cells in self.cells
            ],
            "flow_order": ["inserted", "replaced", "starts", "outcomes", "failed_outcomes"],
            "flow_by_pool_target_phase": self.flow.reshape(2, 5, 4, 8).tolist(),
            "teacher_attempted_accepted": self.teacher_checks.reshape(2, 4, 8).tolist(),
            "signals_gait_geometry_terminal": self.train_failure_signals.reshape(3, 4, 8).tolist(),
            "fallback_to_teacher": self.fallback.tolist(),
            "repeat_draws": self.repeat_draws.tolist(),
            "first_label_matches": self.verified_labels.tolist(),
            "training_clips": [
                sorted({job["clip"] for job in pool.values()}) for pool in self.entries
            ],
            "most_repeated_failures": [
                {
                    key: job[key]
                    for key in ("clip", "target", "phase", "frame", "starts", "results", "failures")
                }
                for job in sorted(
                    self.entries[1].values(),
                    key=lambda j: (j["failures"], j["starts"]),
                    reverse=True,
                )[:20]
            ],
        }
