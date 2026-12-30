"""Training-only gait mismatch detection and isolated physical Teacher recovery."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory
from supermimic.sugarv2.command_latent_rollout import restore, restore_reward
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, RELEASED, TASK
from supermimic.sugarv2.dynamic_wheels import wheel_contact_kinematics
from supermimic.sugarv2.student_dagger import DaggerReplay
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_gait_coverage import GaitCoverage, stage_key
from supermimic.sugarv2.student_rsi import PAIRS, support_pair, verify_labels
from supermimic.sugarv2.student_dagger_train import (
    healthy,
    open_lane,
    packed_inputs,
    physical_snapshot,
    query_teacher,
    tracking_offsets,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows

LEGS = list(ACTION_GROUPS["leg"])
RECOVERY_CONTRACT = {
    "version": 1, "prefix": 25, "suffix": 100, "confirmation": 3,
    "leg_rad": .08, "swing_rad": .10, "mismatch_swing_rad": .075,
    "branch_envs": 8, "branch_steps": 125, "branch_interval": 64, "branch_capacity": 16384,
    "batch_mix": [614, 410, 512, 256, 256],
}


class SwingWindows:
    """Find every true diagonal support onset before filtering by rotation."""

    def __init__(self, bank):
        windows = []
        for path in bank.paths:
            with np.load(Path(path) / "episode.npz", allow_pickle=False) as raw:
                contact = torch.from_numpy(raw["contact_mask"].copy()).bool()
                cmd = raw["base_command_body"]
                turn = (abs(cmd[:, 2]) >= .10) & (np.linalg.norm(cmd[:, :2], axis=-1) < .05)
            pair = support_pair(contact).numpy()
            cuts = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1, len(pair)]
            # Tag the swing at its true onset. Exclude normal touchdown/lift-off
            # transients from the contact-mismatch test.
            active = torch.full((len(pair),), -1, dtype=torch.long)
            for start, end in zip(cuts[:-1], cuts[1:], strict=True):
                if pair[start] >= 0 and end - start >= 9 and np.any(turn[start:end]):
                    active[start+3:end-3] = int(pair[start])
            windows.append(active)
        self.pair = torch.nn.utils.rnn.pad_sequence(windows, batch_first=True, padding_value=-1)

    def at(self, clip, frame, command):
        pair = self.pair[clip, frame]
        spinning = (command[:, 2].abs() >= .10) & (command[:, :2].norm(dim=-1) < .05)
        return torch.where(spinning, pair, -1)


class EventHistory:
    """Store ring serials for each physical environment, across SGD blocks."""

    def __init__(self, count):
        self.age = torch.zeros(count, dtype=torch.long)
        self.until = torch.full((count,), -1, dtype=torch.long)
        self.episode = torch.zeros(count, dtype=torch.long)
        self.previous = torch.full((RECOVERY_CONTRACT["prefix"], count), -1, dtype=torch.long)
        self.tick = 0

    def clear(self, ids, *, reset=False):
        self.age[ids] = 0
        self.until[ids] = -1
        self.previous[:, ids] = -1
        if reset:
            self.episode[ids] += 1

    def detect(self, wrong):
        self.age = torch.where(wrong, self.age + 1, 0)
        event = (self.age == RECOVERY_CONTRACT["confirmation"]) & (self.until < self.tick)
        self.until[event] = self.tick + RECOVERY_CONTRACT["suffix"]
        return event

    def record(self, replay, valid, event, *, provenance=False):
        # Each serial is written only during this physical tick, even if other
        # environments were filtered out. Never mark a slot after ring overwrite.
        ids = valid.nonzero().flatten()
        serials = torch.arange(replay.clock - len(ids), replay.clock)
        previous = self.previous[:, event & valid].flatten()
        keep = (previous >= replay.clock-replay.size) & (previous < replay.clock)
        backfill = previous[keep] % replay.capacity
        newly_marked = backfill[~replay.data["gait_window"][backfill]] if provenance else None
        replay.data["gait_window"][backfill] = True
        row = self.previous[self.tick % len(self.previous)]
        row.fill_(-1)
        row[ids] = serials
        self.tick += 1
        return newly_marked

    def state_dict(self):
        return vars(self).copy()

    def load_state_dict(self, state):
        self.__dict__.update(state)


class GaitRecovery:
    def __init__(self, lane, replay, seed, *, coverage=False, correction=None):
        self.windows = SwingWindows(lane.bank)
        self.history = EventHistory(lane.count)
        self.replay = replay
        self.pool = DaggerReplay(RECOVERY_CONTRACT["branch_capacity"]) if correction is None else None
        self.pending = [[], [], [], []]
        self.rng = torch.Generator().manual_seed(seed + 41)
        self.lane = None
        self.student_rsi = None
        self.recovery_replay = None
        self.recovery_cases = None
        self.correction = correction
        self.replan = None
        self.coverage = GaitCoverage(len(lane.bank.paths)) if coverage else None

    def migrate_replay(self):
        if self.replay.data:
            shape = (self.replay.capacity,)
            self.replay.data["gait_window"] = torch.zeros(shape, dtype=torch.bool)
            for key in ("environment", "episode", "physical_tick"):
                self.replay.data[key] = torch.full(shape, -1, dtype=torch.long)

    def observe(self, lane, reward, history, old_history, old_ready, inputs, state, clip, frame, gate,
                student, teacher, z, tracking, allowed):
        pair = self.windows.at(clip, frame, inputs[2])
        swing = ~PAIRS[pair.clamp_min(0)]
        error = (student[:, LEGS] - teacher[:, LEGS]).square().reshape(-1, 4, 3).mean(-1)
        leg_rmse = error.mean(-1).sqrt()
        swing_rmse = ((error * swing).sum(-1) / 2).sqrt()
        actual = lane.wheel_ground_contacts
        actual_pair = support_pair(actual)
        contact_wrong = (actual & swing).sum(-1).eq(2) | ((actual_pair >= 0) & (actual_pair != pair))
        strong_action = (leg_rmse >= RECOVERY_CONTRACT["leg_rad"]) & (swing_rmse >= RECOVERY_CONTRACT["swing_rad"])
        wrong = allowed & (pair >= 0) & (
            strong_action | (contact_wrong & (swing_rmse >= RECOVERY_CONTRACT["mismatch_swing_rad"]))
        )
        event = self.history.detect(wrong)
        # Reserve a small queue per carry/direction group, with unique clips
        # within each collection interval.
        qualified = event & (tracking[:, 0] <= .13) & (tracking[:, 1] <= .21) & (tracking[:, 2] <= .14)
        if self.coverage is not None:
            self.predicates = {"planned_swing": pair >= 0, "detector_eligible": allowed & (pair >= 0),
                               "wrong": wrong, "events": event, "qualified": qualified}
        group = gate[:, PLACE].bool().long() * 2 + (inputs[2][:, 2] < 0).long()
        for i, queue in enumerate(self.pending if self.student_rsi is None else ()):
            available = qualified & (group == i)
            ids = available.nonzero().flatten()
            if len(queue) >= 4 or not len(ids):
                continue
            used = {item["clip"] for item in queue}
            ids = ids[torch.randperm(len(ids), generator=self.rng)]
            for slot in ids[:16].tolist():
                ref = int(clip[slot])
                if ref in used or len(queue) >= 4:
                    continue
                rows = lane.rows[slot:slot+1]
                snap = physical_snapshot(lane, history, reward, rows)
                # The normal input builder will push this physical observation on restore.
                snap["observation_history"] = old_history[rows].clone()
                snap["history_ready"] = old_ready[rows].clone()
                _, clearance, _ = wheel_contact_kinematics(
                    state[rows, :13].expand(2, -1, -1),
                    torch.stack((student[rows][:, LEGS], teacher[rows][:, LEGS])),
                    torch.zeros((2, len(rows), 12)), lane.bank.tread, lane.bank.signature[1],
                    coefficients=lane.bank.wheel_coefficients,
                )
                queue.append({"snapshot": snap, "clip": ref, "frame": int(frame[slot]),
                              "group": i, "target": int(gate[slot, TASK]), "tracking": tracking[slot].tolist(),
                              "leg_rmse": float(leg_rmse[slot]), "swing_rmse": float(swing_rmse[slot]),
                              "student_teacher_target_height": clearance[:, 0, swing[slot]].tolist(),
                              "first_z": z[slot:slot+1].clone(), "first_command": inputs[2][rows].clone()})
                used.add(ref)
        stats = {"gait_events": int(event.sum()), "gait_event_contact_mismatch": int((event & contact_wrong).sum()),
                 "gait_event_by_group": group[event].bincount(minlength=4).tolist(),
                 "gait_event_yaw_bins": torch.bucketize(tracking[event, 1],
                     torch.tensor([.08726646, .20943951, .34906585])).bincount(minlength=4).tolist()}
        fields = {"gait_window": self.history.until >= self.history.tick,
                  "environment": lane.rows, "episode": self.history.episode.clone(),
                  "physical_tick": torch.full_like(lane.rows, self.history.tick)}
        return event, fields, stats

    def record(self, batch, valid, events):
        retro = self.history.record(self.replay, valid, events, provenance=self.coverage is not None)
        if self.coverage is None:
            return {}
        def tally(name, rows, mask):
            key = stage_key(*(rows[k][mask] for k in ("target", "phase", "task", "command")))
            return self.coverage.count(name, key, rows["clip"][mask])
        online = valid & ~batch["teacher_executed"]
        counts = {name: tally(name, batch, online & mask) for name, mask in self.predicates.items()}
        counts["visits"] = tally("visits", batch, online)
        counts["gait_tagged"] = tally("gait_tagged", batch, online & batch["gait_window"])
        for index, count in enumerate(tally("gait_tagged", self.replay.data, retro)):
            counts["gait_tagged"][index] += count
        return counts

    @torch.no_grad()
    def collect_teacher(self, args, original, catalog, teacher, iteration):
        if not any(self.pending) and not (self.student_rsi is not None and self.student_rsi.pending):
            return {}
        start = perf_counter()
        if self.lane is None:
            self.lane = open_lane(args, original, catalog, args.output / "gait_recovery.xml",
                                  RECOVERY_CONTRACT["branch_envs"])
        lane = self.lane
        queued = sum(map(len, self.student_rsi.pending.values())) if self.student_rsi is not None else 0
        jobs = (self.student_rsi.take_jobs(lane.count, self.rng)
                if self.student_rsi is not None and not any(self.pending) else [])
        while len(jobs) < lane.count and any(self.pending):
            for queue in self.pending:
                if queue and len(jobs) < lane.count:
                    jobs.append(queue.pop(0))
        count = len(jobs)
        padded = (jobs * lane.count)[:lane.count]
        snapshot = {key: torch.cat([job["snapshot"][key] for job in padded]) for key in jobs[0]["snapshot"]}
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        restore(lane, lane.rows, snapshot, history=history)
        restore_reward(reward, lane.rows, snapshot)
        lane.controls.copy_(snapshot["controls"])
        lane.io.write_control(lane.controls)
        for key in ("qpos", "qvel", "gate", "last", "controls"):
            torch.testing.assert_close(getattr(lane, key), snapshot[key], rtol=0, atol=1e-6)
        alive = lane.rows < count
        invalid = torch.zeros_like(alive)
        early_pair = torch.full_like(lane.rows, -1)
        previous_pair = early_pair.clone()
        alternations = torch.zeros_like(lane.rows)
        pair_age = torch.zeros_like(lane.rows)
        sums, ticks = torch.zeros(lane.count), torch.zeros(lane.count)
        reached = torch.zeros_like(alive)
        yaw_min = torch.full((lane.count,), torch.inf)
        needs_gait = torch.tensor([job.get("spin", True) for job in padded])
        consecutive = torch.zeros_like(lane.rows)
        recovered_task = torch.zeros_like(alive)
        final_frame = snapshot["frame"].clone()
        data = []
        for step in range(RECOVERY_CONTRACT["branch_steps"]):
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device, host=True)
            z, motion = query_teacher(teacher, lane.bank, tuple(x.to(args.device) for x in inputs), clip, frame, gate)
            if step == 0:
                for job_ids in ([(i, j) for i, j in enumerate(jobs) if "first_motion" in j],
                                [(i, j) for i, j in enumerate(jobs) if "first_motion" not in j]):
                    verify_labels(z, motion, inputs[2], job_ids)
            valid = finite_rows(*inputs, z, motion) & healthy(lane, state)
            active = alive & valid
            spinning = active & (inputs[2][:, 2].abs() >= .18)
            current = support_pair(lane.wheel_ground_contacts)
            pair_age = torch.where(current == previous_pair, pair_age + 1, 1)
            stable = spinning & (current >= 0) & (pair_age == 3)
            alternations += (stable & (early_pair >= 0) & (early_pair != current)).long()
            early_pair = torch.where(stable, current, early_pair)
            previous_pair = current
            tracking = tracking_offsets(lane.bank, state, clip, frame)
            near = (tracking < tracking.new_tensor([.09, .12, .10])).all(-1)
            consecutive = torch.where(active & near, consecutive + 1, 0)
            final_frame = torch.where(active, frame, final_frame)
            if step >= 30:
                sums += torch.where(spinning, (state[:, 12] - inputs[2][:, 2]).square(), 0.)
                ticks += spinning
                yaw_min = torch.where(spinning, torch.minimum(yaw_min, tracking[:, 1]), yaw_min)
                reached |= spinning & (tracking[:, 1] < .12) & (tracking[:, 0] < .09) & (tracking[:, 2] < .10)
            safe = teacher.decoder.action_center.cpu()
            before = monitor.before()
            following, _, done, switch, event, _ = lane.step(
                motion_to_motor23(torch.where(valid[:, None], motion, safe), lane.bank.execution_spec))
            warning, auto_reset = monitor.after(before)
            valid &= healthy(lane, following) & ~warning & ~auto_reset
            invalid |= alive & (~valid | (done & ~event[-1]))
            progress = event[1] | event[3] | switch | event[-1]
            for field in (ASSIST_ACTIVE, PLACE, RELEASED):
                progress |= lane.gate[:, field].bool() & ~gate[:, field].bool()
            recovered_task |= active & valid & progress
            keep = active & valid & ((step % 2) == 0)
            if keep.any():
                batch = {"history": inputs[0], "task": inputs[1], "command": inputs[2],
                         "teacher_latent": z, "teacher_motion": motion, "phase": phases(lane.bank, clip, frame, gate),
                         "target": gate[:, TASK], "clip": clip, "frame": frame,
                         **({"executed_motor": motion_to_motor23(motion, lane.bank.execution_spec)}
                            if self.correction is not None else {}),
                         "teacher_executed": torch.ones_like(alive), "group": gate[:, PLACE].bool().long()*2 +
                         (inputs[2][:, 2] < 0).long()}
                data.append((lane.rows[keep], {key: value[keep] for key, value in batch.items()}))
            alive &= valid & ~done & ~switch
            if not alive.any():
                break
        speed_error = (sums / ticks.clamp_min(1)).sqrt()
        gait_pass = reached & (alternations >= 2) & (ticks >= 25) & (speed_error <= .16)
        task_pass = recovered_task | ((final_frame - snapshot["frame"] >= 25) & (consecutive >= 12))
        accepted = ~invalid & torch.where(needs_gait, gait_pass, task_pass)
        if self.replan is not None:
            self.replan.submit([job for i, job in enumerate(jobs) if "trigger" in job and not accepted[i]])
        admissions, evictions = [], []
        for i, job in enumerate(jobs):
            dynamic = self.student_rsi is not None and "trigger" in job
            admissions.append(self.student_rsi.teacher_result(job, bool(accepted[i])) if dynamic else None)
            evictions.append(self.student_rsi.last_eviction if dynamic else None)
        admitted = 0
        labels_per_case = torch.zeros(lane.count, dtype=torch.long)
        for ids, batch in data:
            keep = accepted[ids]
            rows = {key: value[keep] for key, value in batch.items()}
            if self.correction is None:
                self.pool.add(rows)
            else:
                accepted_ids = ids[keep].tolist()
                serials = torch.tensor([admissions[i] if admissions[i] is not None else -1
                                        for i in accepted_ids], dtype=torch.long)
                rows["episode"] = torch.tensor([-(2 + iteration * lane.count + i)
                                                for i in accepted_ids], dtype=torch.long)
                self.correction.add_verified(rows, teacher_executed=True, source=1, rsi_id=serials,
                                             failure_type=1)
            labels_per_case[ids[keep]] += 1
            admitted += int(keep.sum())
        cases = [{key: value for key, value in job.items()
                  if key not in ("snapshot", "first_z", "first_motion", "first_command")} | {
            "accepted": bool(accepted[i]), "alternations": int(alternations[i]),
            "yaw_rate_rmse": float(speed_error[i]), "spin_steps": int(ticks[i]), "invalid": bool(invalid[i]),
            "min_yaw": float(yaw_min[i]) if yaw_min[i].isfinite() else None,
            "admitted_rows": int(labels_per_case[i]),
            "failure_rsi_id": admissions[i],
            "eviction": evictions[i],
        } for i, job in enumerate(jobs)]
        pool_rows = self.pool.size if self.pool is not None else self.correction.retained_size
        stats = {"iteration": iteration, "cases": cases, "collected": count, "accepted": int(accepted[:count].sum()),
                 "new_labels": admitted, "pool_rows": pool_rows, "seconds": perf_counter() - start}
        if self.student_rsi is not None:
            stats.update(pending_before=queued, pending_retained=sum(map(len, self.student_rsi.pending.values())),
                         branch_capacity=lane.count, candidate_tick=self.student_rsi.tick)
        if self.recovery_cases is not None:
            persistent = self.recovery_cases.collect(iteration, jobs, admissions)
            if persistent is not None:
                stats["persistent_case"] = persistent
        with (args.output / "teacher_gait_recovery.jsonl").open("a") as file:
            file.write(json.dumps(stats, allow_nan=False) + "\n")
        return {k: v for k, v in stats.items() if k != "cases"}

    def mix(self, fixed, replay, recent, sampler, expert_rng, recent_fraction, version, *,
            anchor=None, anchor_count=0):
        teacher_count = 256 if self.recovery_replay is not None else min(256, self.pool.size)
        online = replay.sample_adaptive(
            1024 - teacher_count - anchor_count, recent, sampler, recent_fraction, version,
            gait_quota=256, fill_gait_quota=self.recovery_replay is not None)
        priority = online.pop("gait_sample")
        keys = (*LABEL_SHAPES, "target", "clip") if self.coverage is not None else LABEL_SHAPES
        data = {key: online[key] for key in keys}
        recovery_tokens = None
        if self.recovery_replay is not None:
            recovery_rows, recovery_tokens = self.recovery_replay.sample()
            data = {key: torch.cat((value, recovery_rows[key])) for key, value in data.items()}
        elif teacher_count:
            ids = torch.randint(self.pool.size, (teacher_count,), generator=expert_rng)
            assert self.pool.data["teacher_executed"][ids].all()
            data = {key: torch.cat((value, self.pool.data[key][ids])) for key, value in data.items()}
        if anchor_count:
            historical, unique = anchor.sample(anchor_count, expert_rng)
            data = {key: torch.cat((value, historical[key])) for key, value in data.items()}
        mixed = fixed.mix(2048, expert_rng, online=data, provenance=self.coverage is not None)
        source = torch.tensor([0] * 614 + [1] * 410 + [2] * len(priority) + [4] * teacher_count
                              + [5] * anchor_count)
        source[1024:1024+len(priority)][priority] = 3
        mixed["recovery_source"] = source
        if recovery_tokens is not None:
            mixed["recovery_tokens"] = recovery_tokens
        source_count = 6 if anchor_count else 5
        replay.last_sampling["gait_pool_counts"] = source.bincount(minlength=source_count).tolist()
        if anchor_count:
            mixed["anchor_sample"] = source == 5
            key = historical["target"] * 8 + historical["phase"]
            replay.last_sampling.update(anchor_sample_count=anchor_count, anchor_fraction_actual=anchor_count / 2048,
                                        anchor_unique_samples=unique,
                                        anchor_by_target=historical["target"].bincount(minlength=4).tolist(),
                                        anchor_by_phase=historical["phase"].bincount(minlength=8).tolist(),
                                        anchor_by_target_phase=key.bincount(minlength=32).reshape(4, 8).tolist())
        if self.coverage is not None:
            key = stage_key(mixed.pop("target"), mixed["phase"], mixed["task"], mixed["command"])
            clips = mixed.pop("clip")
            replay.last_sampling["gait_stage_draws"] = [
                self.coverage.count(f"draw_{i}", key[source == i], clips[source == i])
                for i in range(source_count)
            ]
        return mixed

    def state_dict(self):
        return {"history": self.history.state_dict(),
                "pending": self.pending, "rng": self.rng.get_state(),
                **({"pool": self.pool.state_dict()} if self.pool is not None else {}),
                **({"replanned_recovery": self.replan.state_dict()} if self.replan else {})}

    def load_state_dict(self, saved):
        self.history.load_state_dict(saved["history"])
        if self.pool is not None:
            self.pool.load_state_dict(saved["pool"])
            if self.pool.data:
                for key in ("target", "clip", "frame"):
                    self.pool.data.setdefault(key, torch.full((self.pool.capacity,), -1, dtype=torch.long))
        self.pending = saved["pending"]
        self.rng.set_state(saved["rng"])
        if self.replan is not None:
            self.replan.load_state_dict(saved.get("replanned_recovery"))

    def close(self):
        if self.replan is not None:
            self.replan.close()
        if self.lane is not None:
            self.lane.close()
