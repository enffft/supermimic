"""Bounded training-only Student physical starts and local recovery outcomes."""

from collections import defaultdict
from math import exp, sin

import torch

from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_rollout import restore, restore_reward
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, RELEASED, TASK
from supermimic.sugarv2.tracking_rsi import PHASES, snapshot

STUDENT_RSI_V1 = {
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
STUDENT_RSI_CONTRACT = STUDENT_RSI_V1 | {
    "version": 2,
    # Maximum differences in m, rad, m/s, rad/s or the existing SI History.
    "similarity": {
        "root_m": 0.015,
        "root_rad": 0.06,
        "root_linear": 0.10,
        "root_angular": 0.16,
        "joint_rad": [0.04, 0.05],
        "joint_speed": [0.25, 0.25],
        "ball_m": 0.025,
        "ball_linear": 0.15,
        "history_rms": 0.05,
    },
    "eviction": {
        "mastered_results": 6,
        "mastered_failure_rate": 0.20,
        "protected_results": 4,
        "protected_smoothed_rate": 0.55,
        "probation_steps": 512,
        "protected_age_steps": 4096,
        "protected_admit_every": 8,
    },
    "pending_probe_stride": 16,
}
STUDENT_STARTS = ("birth", "teacher_reference", "student_visited", "student_failure")
PAIRS = torch.tensor([[True, False, False, True], [False, True, True, False]])
CONTACT_BITS = torch.tensor([1, 2, 4, 8])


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

    def __init__(self, starts, *, mixture=None):
        self.starts = starts
        self.mixture = STUDENT_RSI_CONTRACT["mixture"] if mixture is None else mixture
        count = starts.lane.count
        self.entries = [{}, {}]
        self.cells = [defaultdict(list), defaultdict(list)]
        self.bins = [defaultdict(list), defaultdict(list)]
        self.pending = {}
        self.pending_service = [0] * 32
        self.pending_clock = 0
        self.pending_probe = [-1] * 32
        self.pending_counts = torch.zeros(5, 32, dtype=torch.long)
        self.evictions = torch.zeros(4, 32, dtype=torch.long)
        self.interrupted = torch.zeros(2, 2, 32, dtype=torch.long)
        self.pool_admissions = torch.zeros(2, 32, dtype=torch.long)
        self.last_eviction = None
        joints = [list(ACTION_GROUPS[name]) for name in ("leg", "arm")]
        self.robot_positions = [starts.lane.robot_q[group] for group in joints]
        self.robot_velocities = [starts.lane.robot_v[group] for group in joints]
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

    def similar(self, left, right):
        if left["clip"] != right["clip"] or left["frame"] != right["frame"]:
            return False
        a, b = left["snapshot"], right["snapshot"]
        if any(
            not torch.equal(a[k], b[k])
            for k in ("gate", "eq_active", "completed_balls", "history_ready")
        ):
            return False
        pair_a, pair_b = left.get("contacts", -1), right.get("contacts", -1)
        if min(pair_a, pair_b) >= 0 and pair_a != pair_b:
            return False
        q, p = a["qpos"][0], b["qpos"][0]
        v, u = a["qvel"][0], b["qvel"][0]
        limits = STUDENT_RSI_CONTRACT["similarity"]
        # Unit quaternions q and -q have identical orientations. The shorter
        # chord is 2*sin(angle/4), so the threshold is a geodesic angle in rad.
        rotation = torch.minimum((q[3:7] - p[3:7]).norm(), (q[3:7] + p[3:7]).norm())
        if (q[:3] - p[:3]).norm() > limits["root_m"] or rotation > 2 * sin(limits["root_rad"] / 4):
            return False
        if (v[:3] - u[:3]).norm() > limits["root_linear"] or (v[3:6] - u[3:6]).norm() > limits[
            "root_angular"
        ]:
            return False
        for i, (positions, velocities) in enumerate(
            zip(self.robot_positions, self.robot_velocities, strict=True)
        ):
            if (q[positions] - p[positions]).abs().amax() > limits["joint_rad"][i] or (
                v[velocities] - u[velocities]
            ).abs().amax() > limits["joint_speed"][i]:
                return False
        balls = self.starts.lane
        if (q[balls.ball_q] - p[balls.ball_q]).norm(dim=-1).amax() > limits["ball_m"] or (
            v[balls.ball_v] - u[balls.ball_v]
        ).norm(dim=-1).amax() > limits["ball_linear"]:
            return False
        return bool(
            (a["observation_history"] - b["observation_history"]).square().mean()
            <= limits["history_rms"] ** 2
        )

    def eviction_rank(self, job):
        cfg = STUDENT_RSI_CONTRACT["eviction"]
        results = job["results"]
        rate = self.difficulty(job)
        age = self.tick - job["added_tick"]
        if (
            results >= cfg["mastered_results"]
            and job["failures"] <= results * cfg["mastered_failure_rate"]
        ):
            return 0, rate, -age
        if results >= cfg["protected_results"] and rate >= cfg["protected_smoothed_rate"]:
            return 3, rate, -age
        if results < cfg["protected_results"] and age < cfg["probation_steps"]:
            return 2, rate, -age
        return 1, rate, -age

    @staticmethod
    def difficulty(job):
        config = STUDENT_RSI_CONTRACT
        strength = config["prior_strength"]
        return (job["failures"] + strength * config["prior"]) / (job["results"] + strength)

    def add(self, pool, job, *, allow_eviction=True):
        self.last_eviction = None
        key = int(self.starts.key(torch.tensor(job["clip"]), torch.tensor(job["frame"])))
        cell = job["target"] * 8 + job["phase"]
        ids = self.cells[pool][cell]
        bin_ids = self.bins[pool].get((cell, key), [])
        group = (
            bin_ids if len(bin_ids) >= STUDENT_RSI_CONTRACT["per_reference_window"][pool] else ids
        )
        limit = (
            STUDENT_RSI_CONTRACT["per_reference_window"][pool]
            if group is bin_ids
            else STUDENT_RSI_CONTRACT["per_target_phase"][pool]
        )
        for serial in bin_ids:
            old = self.entries[pool][serial]
            if self.similar(old, job):
                if pool == 1:
                    self.pool_admissions[0, cell] += 1
                return serial
        if len(group) >= limit:
            if not allow_eviction:
                return None
            active = set(self.origin[self.origin >= 0].tolist())
            eligible = [serial for serial in group if serial not in active]
            victim = next(iter(eligible), None)
            rank = 0
            if pool == 1 and eligible:
                victim = min(
                    eligible, key=lambda serial: self.eviction_rank(self.entries[pool][serial])
                )
                rank = self.eviction_rank(self.entries[pool][victim])[0]
                if rank == 3:
                    cfg = STUDENT_RSI_CONTRACT["eviction"]
                    aged = [
                        serial
                        for serial in eligible
                        if self.tick - self.entries[pool][serial]["added_tick"]
                        >= cfg["protected_age_steps"]
                    ]
                    victim = (
                        min(aged, key=lambda serial: self.entries[pool][serial]["added_tick"])
                        if aged
                        and int(self.teacher_checks[1, cell]) % cfg["protected_admit_every"] == 0
                        else None
                    )
            if victim is None:
                if pool == 1:
                    self.pool_admissions[1, cell] += 1
                return None
            previous = self.entries[pool].pop(victim)
            if pool == 1:
                self.evictions[rank, cell] += 1
                self.last_eviction = {"id": victim, "rank": rank, **self.entry_stats(previous)}
            self.bins[pool][cell, previous["bin"]].remove(victim)
            if not self.bins[pool][cell, previous["bin"]]:
                del self.bins[pool][cell, previous["bin"]]
            ids.remove(victim)
            self.flow[pool, 1, cell] += 1
        serial = self.next_id
        self.next_id += 1
        self.entries[pool][serial] = job | {
            "bin": key,
            "added_tick": self.tick,
            "starts": 0,
            "results": 0,
            "failures": 0,
            "invalid": 0,
            "takeovers": 0,
        }
        ids.append(serial)
        self.bins[pool][cell, key].append(serial)
        self.flow[pool, 0, cell] += 1
        return serial

    def probabilities(self, pool, ids, reference_weights):
        args = STUDENT_RSI_CONTRACT
        jobs = [self.entries[pool][serial] for serial in ids]
        difficulty = torch.tensor([self.difficulty(job) for job in jobs])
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

    def first_labels(self, z, motion, command, valid=None):
        for pool in range(2):
            first = (self.starts.source == pool + 2) & (self.origin >= 0) & (self.window.age == 0)
            if valid is not None:
                first &= valid
            ids = first.nonzero().flatten()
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
        if any(self.similar(old, job) for old in queue):
            self.pending_counts[2, cell] += 1
            return
        job = job | {"enqueued_tick": self.tick}
        if len(queue) < STUDENT_RSI_CONTRACT["pending_per_target_phase"]:
            queue.append(job)
            self.pending_counts[0, cell] += 1
            return

        # Preserve the oldest candidate, favor distinct layouts and use the
        # signal plus age to choose among the other waiting candidates.
        def priority(candidate, others):
            diversity = 0.6 if all(candidate["clip"] != other["clip"] for other in others) else 0.0
            gait = 0.2 if candidate["trigger"] in ("gait", "post_gait") else 0.0
            waiting = min(1.0, (self.tick - candidate["enqueued_tick"]) / 512)
            return diversity + gait + candidate.get("signal", 0.0) + waiting

        ranked = [
            (priority(old, queue[:i] + queue[i + 1 :]), i) for i, old in enumerate(queue) if i != 0
        ]
        if ranked:
            score, victim = min(ranked)
            if priority(job, queue[:victim] + queue[victim + 1 :]) > score:
                del queue[victim]
                queue.append(job)
                self.pending_counts[1, cell] += 1
                return
        self.pending_counts[3, cell] += 1

    def take_jobs(self, count, rng):
        jobs = []
        draws = [0] * 4
        ties = torch.randperm(32, generator=rng).tolist()
        while self.pending and len(jobs) < count:
            # Allocate one attempt per available ball before a second round.
            # Least-recently served phases get priority within each ball.
            cell = min(
                self.pending, key=lambda c: (draws[c // 8], self.pending_service[c], ties[c])
            )
            jobs.append(self.pending[cell].pop(0))
            if not self.pending[cell]:
                del self.pending[cell]
            draws[cell // 8] += 1
            self.pending_clock += 1
            self.pending_service[cell] = self.pending_clock
            self.pending_counts[4, cell] += 1
        return jobs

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
            if key not in ("phase", "spin", "first_z", "first_motion", "first_command", "contacts")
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
            "contacts": int(saved["contacts"][0]) if "contacts" in saved else -1,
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
        contacts = lane.wheel_ground_contacts
        self.first_labels(batch["teacher_latent"], batch["teacher_motion"], cmd, student_valid)
        active = (self.origin >= 0) & student_valid
        if active.any():
            self.window.observe(active, cmd, state[:, 12], contacts, tracking)
        rotating = student_valid & turning(cmd)
        pair = torch.where(rotating, support_pair(contacts), -1)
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
                "contacts": (contacts[rows] * CONTACT_BITS).sum(-1),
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
            risk = (tracking / baseline).amax(-1).clamp(0.0, 2.0) / 2
            self._queue_events(event, safe, clip, target, phase, capture, gait_event, later, risk)

    def _queue_events(
        self, event, safe, clip, target, phase, capture=None, gait=None, later=None, risk=None
    ):
        if not self.recent:
            return
        for cell in (target[event] * 8 + phase[event]).unique().tolist():
            available = STUDENT_RSI_CONTRACT["pending_per_target_phase"] - len(
                self.pending.get(cell, ())
            )
            if available <= 0:
                if (
                    self.tick - self.pending_probe[cell]
                    < STUDENT_RSI_CONTRACT["pending_probe_stride"]
                ):
                    continue
                self.pending_probe[cell] = self.tick
            ids = (event & (target * 8 + phase == cell)).nonzero().flatten()
            rng = self.starts.lane.rng
            for row in ids[
                torch.randperm(len(ids), generator=rng)[: max(1, available * 2)]
            ].tolist():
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
                    self.queue(prior | {"signal": float(risk[row]) if risk is not None else 1.0})
                elif capture is not None and safe[row]:
                    self.queue(
                        self._job(capture(torch.tensor([row])), trigger, 0)
                        | {"signal": float(risk[row])}
                    )

    def interrupt(self, rows, reason):
        for row in rows.tolist():
            serial = int(self.origin[row])
            if serial >= 0:
                pool = int(self.starts.source[row]) - 2
                self.entries[pool][serial][reason] += 1
                self.interrupted[pool, int(reason == "takeovers"), self.active_cell[row]] += 1
        self.origin[rows] = self.active_cell[rows] = -1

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
        self.interrupt((active & ~valid).nonzero().flatten(), "invalid")
        self.interrupt(
            (active & valid & batch["teacher_executed"]).nonzero().flatten(), "takeovers"
        )
        active = self.origin >= 0
        complete = active & (ending | switch | (self.window.age >= STUDENT_RSI_CONTRACT["horizon"]))
        if complete.any():
            success = ~failed & self.window.recovered(self.starts.lane.frame)
            for row in complete.nonzero().flatten().tolist():
                serial, cell = int(self.origin[row]), int(self.active_cell[row])
                pool = int(self.starts.source[row]) - 2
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
        self.last_eviction = None
        if accepted:
            self.teacher_checks[1, cell] += 1
            return self.add(1, job)
        return None

    def import_failure(self, source_id, entry):
        """Import an already verified snapshot, with fresh practice counters."""
        historical = {k: entry[k] for k in ("starts", "results", "failures", "invalid", "takeovers")}
        snapshot = {k: v for k, v in entry.items() if k not in historical and k != "added_tick"}
        return self.add(1, snapshot | {"source_failure_id": source_id, "historical_practice": historical},
                        allow_eviction=False)

    def state_dict(self):
        return {
            name: getattr(self, name)
            for name in (
                "entries",
                "pending",
                "pending_service",
                "pending_clock",
                "pending_probe",
                "pending_counts",
                "pool_admissions",
                "evictions",
                "interrupted",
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

    def load_state_dict(self, state, *, migrate_v1=False):
        if not migrate_v1 and state.keys() != self.state_dict().keys():
            raise ValueError("Dynamic RSI state fields do not match the versioned contract")
        for name, value in state.items():
            if name == "window":
                vars(self.window).update(value)
            else:
                setattr(self, name, value)
        if migrate_v1:
            # Physical snapshots, IDs, unfinished windows and counts survive.
            # The old probability cache used starts as the denominator.
            self._sampling = [{}, {}]
            self.recent = self.recent.copy()
            if self.recent:
                self.recent["contacts"] = torch.full_like(self.recent_tick, -1)
            self.pending = {
                cell: [job | {"enqueued_tick": self.tick} for job in queue]
                for cell, queue in self.pending.items()
                if queue
            }
            self.entries = [
                {
                    serial: job | {"added_tick": self.tick, "takeovers": 0, "invalid": 0}
                    for serial, job in pool.items()
                }
                for pool in self.entries
            ]
        lane = self.starts.lane
        for cells, bins in zip(self.cells, self.bins, strict=True):
            cells.clear()
            bins.clear()
        for pool, entries in enumerate(self.entries):
            for serial, job in entries.items():
                clip = job["clip"]
                if (
                    not 0 <= clip < len(lane.bank.paths)
                    or not 0 <= job["target"] < lane.bank.ball_count[clip]
                ):
                    raise ValueError("Dynamic RSI snapshot is outside the training catalogue")
                cell = job["target"] * 8 + job["phase"]
                if not 0 <= job["failures"] <= job["results"] <= job["starts"]:
                    raise ValueError("Invalid Student RSI practice counters")
                self.cells[pool][cell].append(serial)
                self.bins[pool][cell, job["bin"]].append(serial)
            if any(
                len(ids) > STUDENT_RSI_CONTRACT["per_target_phase"][pool]
                for ids in self.cells[pool].values()
            ) or any(
                len(ids) > STUDENT_RSI_CONTRACT["per_reference_window"][pool]
                for ids in self.bins[pool].values()
            ):
                raise ValueError("Saved Student RSI pool exceeds capacity")
        for cell, queue in self.pending.items():
            if not 0 < len(queue) <= STUDENT_RSI_CONTRACT["pending_per_target_phase"]:
                raise ValueError("Saved Student RSI candidate queue exceeds capacity")
            for job in queue:
                clip = job["clip"]
                if (
                    not 0 <= clip < len(lane.bank.paths)
                    or not 0 <= job["target"] < lane.bank.ball_count[clip]
                    or cell != job["target"] * 8 + job["phase"]
                ):
                    raise ValueError(
                        "Pending Student RSI candidate is outside the training catalogue"
                    )

    @staticmethod
    def entry_stats(job):
        return {
            key: job[key]
            for key in (
                "clip",
                "target",
                "phase",
                "frame",
                "starts",
                "results",
                "failures",
                "added_tick",
                "invalid",
                "takeovers",
            )
        }

    def report(self):
        counts = self.source_counts
        return {
            "contract": STUDENT_RSI_CONTRACT | {"mixture": self.mixture},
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
            "pending_depth": [len(self.pending.get(cell, ())) for cell in range(32)],
            "pending_counts_order": ["added", "replaced", "duplicates", "rejected", "selected"],
            "pending_counts": self.pending_counts.tolist(),
            "pending_oldest_steps": max(
                (
                    self.tick - job["enqueued_tick"]
                    for queue in self.pending.values()
                    for job in queue
                ),
                default=0,
            ),
            "failure_admissions_order": ["duplicates", "blocked"],
            "failure_admissions": self.pool_admissions.tolist(),
            "evictions_order": ["mastered", "ordinary", "probation", "protected_rotation"],
            "failure_evictions": self.evictions.tolist(),
            "interruptions_invalid_takeovers": self.interrupted.reshape(2, 2, 4, 8).tolist(),
            "failure_states": [
                {"id": serial, **self.entry_stats(job), "difficulty": self.difficulty(job)}
                for serial, job in self.entries[1].items()
            ],
            "training_clips": [
                sorted({job["clip"] for job in pool.values()}) for pool in self.entries
            ],
            "most_repeated_failures": [
                {"id": serial, **self.entry_stats(job)}
                for serial, job in sorted(
                    self.entries[1].items(),
                    key=lambda item: (item[1]["failures"], item[1]["starts"]),
                    reverse=True,
                )[:20]
            ],
        }
