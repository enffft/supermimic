"""Contact-preserving reset snapshots and failure-driven reference sampling."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from time import perf_counter

import mujoco
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from supermimic.kinematics.rotations import heading_yaw, quat_apply_inverse
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_teacher import BALL, CONTACT, TCP
from supermimic.sugarv2.command_latent import unified_task
from supermimic.sugarv2.command_latent_rollout import capture, capture_reward, restore, restore_reward
from supermimic.sugarv2.control import TCP_BODY
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE, COMMAND, GRASP_END, IMPACT, LIFT, LOST, PLACE, REF_TCP, RELEASE, RELEASED, TASK,
)
from supermimic.sugarv2.learned_dynamics import ARMS

BIN_SIZE = 50
REASONS = ("fall", "drop", "task_timeout", "unrecoverable_tracking", "episode_timeout", "success")
STARTS = ("birth", "uniform_rsi", "difficult_rsi")
PHASES = ("approach", "turn", "grasp", "lift", "transport", "align", "deposit", "retreat")


def phases(bank, clip, frame, gate):
    task = gate[:, TASK]
    marks = bank.events[clip, task]
    before_lift = torch.where(frame < marks[:, IMPACT], 0, torch.where(frame <= marks[:, GRASP_END], 2, 3))
    turn = (before_lift == 0) & (bank.at(clip, frame)[:, 12].abs() > .20)
    before_lift.masked_fill_(turn, 1)
    after_lift = torch.where(frame < marks[:, RELEASE], 4, 6)
    aligning = (frame <= bank.basket_turn_ends[clip, task]) & (frame >= marks[:, LIFT])
    after_lift.masked_fill_(aligning, 5)
    after_lift.masked_fill_(gate[:, RELEASED].bool(), 7)
    return torch.where(gate[:, PLACE].bool(), after_lift, before_lift)


class Workspace:
    def __init__(self, model, tcp_offset, seed=731):
        rng = np.random.default_rng(seed)
        data = mujoco.MjData(model)
        body = model.body("robot/" + TCP_BODY).id
        joints = [model.joint("robot/" + M1_JOINTS[index]).id for index in ARMS]
        bounds = model.jnt_range[joints]
        offsets = model.jnt_qposadr[joints]
        inputs = rng.uniform(bounds[:, 0], bounds[:, 1], (24000, len(joints)))
        data.qpos[:7] = (0, 0, 0, 1, 0, 0, 0)
        points = np.empty((len(inputs), 3))
        for i, row in enumerate(inputs):
            data.qpos[offsets] = row
            mujoco.mj_kinematics(model, data)
            points[i] = data.xpos[body] + data.xmat[body].reshape(3, 3) @ tcp_offset
        # Use a conservative overapproximation for termination. Orientation and
        # self-collision are checked by the simulator as the policy executes.
        self.voxel = .04
        lo = np.floor(points.min(0) / self.voxel) - 2
        cells = np.rint(points / self.voxel - lo).astype(int)
        self.origin = torch.tensor(lo * self.voxel, dtype=torch.float32)
        size = cells.max(0) + 3
        occupied = np.zeros(size, dtype=bool)
        occupied[tuple(cells.T)] = True
        self.distance_grid = torch.tensor(distance_transform_edt(~occupied) * self.voxel, dtype=torch.float32)
        self.limit = torch.tensor(size - 1)

    def distance(self, points):
        ids = ((points - self.origin) / self.voxel).round().long()
        inside = ids.clamp_min(0).minimum(self.limit)
        lookup = self.distance_grid[tuple(inside.unbind(-1))]
        return lookup + (inside - ids).float().norm(dim=-1) * self.voxel


@dataclass(frozen=True)
class RecoveryConfig:
    steps: int = 20
    root_gap: float = .35
    workspace_gap: float = .25
    reference_reach: float = .45
    worsening_m: float = .06
    yaw_gap: float = .75
    horizon: float = .75


class Recoverability:
    def __init__(self, count, workspace, config):
        self.workspace, self.config = workspace, config
        self.age = torch.zeros(count, dtype=torch.long)
        self.first = torch.full_like(self.age, -1)
        self.initial_distance = torch.zeros(count)

    def reset(self, rows):
        self.age[rows] = 0
        self.first[rows] = -1

    def observe(self, bank, before, state, clip, frame, gate, waiting, stopped):
        cfg = self.config
        task_goal = unified_task(bank, state, clip, gate)[:, :3]
        local_velocity = quat_apply_inverse(state[:, 3:7], state[:, 7:10])
        t = task_goal.new_tensor([0, .5, 1.]) * cfg.horizon
        angle = state[:, 12:13] * t
        sine, cosine = angle.sin(), angle.cos()
        magnitude = angle.abs() > .001
        denominator = torch.where(magnitude, angle, 1.)
        # Integrate constant body-frame twist and express predicted target in that frame.
        along = torch.where(magnitude, sine / denominator, 1.) * t
        cross = torch.where(magnitude, (1 - cosine) / denominator, angle / 2) * t
        dx = along * local_velocity[:, :1] - cross * local_velocity[:, 1:2]
        dy = cross * local_velocity[:, :1] + along * local_velocity[:, 1:2]
        x, y = task_goal[:, :1] - dx, task_goal[:, 1:2] - dy
        predicted = torch.stack((cosine*x + sine*y, -sine*x + cosine*y,
                                 task_goal[:, 2:3] - t * local_velocity[:, 2:3]), -1)
        out_of_reach = self.workspace.distance(predicted).amin(-1) > cfg.workspace_gap
        ref = bank.at(clip, frame)
        ref_goal = torch.where(gate[:, PLACE:PLACE+1].bool(), bank.release_points[clip, gate[:, TASK]],
                               bank.scene[clip, bank.target(clip, gate)])
        nearby_reference = (ref[:, REF_TCP][:, :3] - ref_goal).norm(dim=-1) < cfg.reference_reach
        root_gap = (ref[:, :2] - state[:, :2]).norm(dim=-1)
        yaw = heading_yaw(ref[:, 3:7]) - heading_yaw(state[:, 3:7])
        yaw_gap = torch.atan2(yaw.sin(), yaw.cos()).abs()
        distance = task_goal[:, :2].norm(dim=-1)
        previous = (unified_task(bank, before, clip, gate)[:, :2]).norm(dim=-1)
        moving_away = (distance - previous > -.0005) & ((local_velocity[:, :2].norm(dim=-1)) > .10)
        stage = phases(bank, clip, frame, gate)
        # Keep turns, contact, release and waits recoverable. Far approach
        # qualifies only once the reference TCP is near the actual goal.
        candidate = (nearby_reference & ((stage == 0) | (stage == 4)) & out_of_reach
                     & (root_gap > cfg.root_gap) & (yaw_gap > cfg.yaw_gap) & moving_away
                     & ~waiting & ~stopped)
        start = candidate & (self.age == 0)
        self.initial_distance[start] = previous[start]
        self.first = torch.where(start & (self.first < 0), frame, self.first)
        self.age = torch.where(candidate, self.age + 1, 0)
        return (self.age >= cfg.steps) & (distance - self.initial_distance > cfg.worsening_m)


def snapshot(lane, history, reward, rows):
    return capture(lane, rows, history=history) | capture_reward(reward, rows)


class DifficultStarts:
    storage_rows = 1024

    def __init__(self, lane, history, reward, probabilities, capacity=3, *, decay=None,
                 uniform_fraction=0.):
        self.lane, self.history, self.reward = lane, history, reward
        self.probabilities = torch.tensor(probabilities)
        self.capacity = capacity
        self.sizes = [(n + BIN_SIZE - 1) // BIN_SIZE for n in lane.bank.length.tolist()]
        self.bin_offsets = torch.tensor([0, *np.cumsum(self.sizes).tolist()])
        self.visits = torch.zeros(sum(self.sizes), dtype=torch.long)
        self.failures = torch.zeros_like(self.visits)
        self.error = torch.zeros_like(self.visits, dtype=torch.float32)
        self.pool = defaultdict(list)
        self.seed_shards = []
        self.online_shards = []
        self.online_length = 0
        self.groups = defaultdict(set)
        self.signature = torch.full((lane.count,), -1, dtype=torch.long)
        self.source = torch.zeros_like(self.signature)
        self.start_counts = torch.zeros(len(STARTS), dtype=torch.long)
        self.stage_counts = torch.zeros(len(PHASES), dtype=torch.long)
        self.recovery = None
        self.reset_seconds = 0.0
        self.distribution = {}
        self.decay = decay
        self.recent_visits = torch.zeros_like(self.error)
        self.recent_failures = torch.zeros_like(self.error)
        self.initializations = torch.zeros_like(self.visits)
        self.uniform_fraction = uniform_fraction
        self.takeovers = torch.zeros_like(self.visits)
        self.recovered = torch.zeros_like(self.visits)
        self.rsi_targets = torch.zeros(4, dtype=torch.long)
        self.gait_coverage = None
        self.gait_start_counts = torch.zeros(33, dtype=torch.long)
        self.student = None

    def key(self, clip, frame):
        return self.bin_offsets[clip] + frame // BIN_SIZE

    def observe(self, clip, frame, error, *, valid=None):
        key = self.key(clip, frame)
        fresh = self.signature != key
        if valid is not None:
            fresh &= valid
        ids = key[fresh]
        self.visits.index_add_(0, ids, torch.ones_like(ids))
        if self.decay is not None:
            self.recent_visits.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
        current = error[fresh]
        if len(ids):
            sums = torch.zeros_like(self.error).index_add_(0, ids, current)
            counts = torch.bincount(ids, minlength=len(self.error))
            self.error = torch.where(counts > 0, .9*self.error + .1*sums/counts.clamp_min(1), self.error)
        self.signature.copy_(key if valid is None else torch.where(valid, key, -1))

    def fail(self, clip, frame):
        ids = self.key(clip, frame)
        self.failures.index_add_(0, ids, torch.ones_like(ids))
        if self.decay is not None:
            self.recent_failures.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))

    def weights(self):
        prior = .03
        visits, failures = ((self.visits, self.failures) if self.decay is None else
                            (self.recent_visits, self.recent_failures))
        difficulty = (failures + 4*prior) / (visits + 4)
        # Advancing into the terminal bin is itself an opportunity.
        difficulty = difficulty.clamp_max(1)
        weights = difficulty.clone()
        for start, end in zip(self.bin_offsets[:-1].tolist(), self.bin_offsets[1:].tolist(), strict=True):
            for n, share in ((1, .8), (2, .64)):
                if end - start > n:
                    weights[start:end-n] += share * difficulty[start+n:end]
        return difficulty, weights

    def add(self, data, stage, *, old=False):
        if old:
            shard = len(self.seed_shards)
            self.seed_shards.append(data)
        offsets = self.bin_offsets.tolist()
        ball_counts = self.lane.bank.ball_count.tolist()
        for i, (clip, frame, phase) in enumerate(zip(data["reference"].tolist(), data["frame"].tolist(),
                                                       stage.tolist(), strict=True)):
            key = offsets[clip] + frame // BIN_SIZE
            bucket = self.pool[key]
            if old:
                if len(bucket) < self.capacity:
                    bucket.append((phase, True, (shard, i)))
            else:
                victim = next((j for j, (p, origin, _) in enumerate(bucket) if p == phase and not origin), None)
                if victim is None and len(bucket) == self.capacity:
                    victim = next((j for j, (_, origin, _) in enumerate(bucket) if not origin), None)
                    if victim is None:
                        continue
                if victim is None:
                    chunk, offset = divmod(self.online_length, self.storage_rows)
                    if offset == 0:
                        self.online_shards.append({
                            name: tensor.new_zeros((self.storage_rows, *tensor.shape[1:]))
                            for name, tensor in data.items()
                        })
                    self.online_length += 1
                    bucket.append((phase, False, (chunk, offset)))
                else:
                    chunk, offset = bucket[victim][2]
                    bucket[victim] = (phase, False, (chunk, offset))
                for name, tensor in data.items():
                    self.online_shards[chunk][name][offset].copy_(tensor[i])
            self.groups[ball_counts[clip]].add(key)

    def state_dict(self):
        names = ("visits", "failures", "error", "signature", "source", "start_counts", "stage_counts", "distribution")
        if self.decay is not None:
            names += ("recent_visits", "recent_failures", "initializations")
        if self.uniform_fraction:
            names += ("takeovers", "recovered", "rsi_targets")
        return {name: getattr(self, name) for name in names} | {
            "online_shards": self.online_shards, "online_length": self.online_length,
            "online_pool": {key: [item for item in bucket if not item[1]] for key, bucket in self.pool.items()
                            if any(not item[1] for item in bucket)},
        }

    def load_state_dict(self, saved):
        for name in ("visits", "failures", "error", "signature", "source", "start_counts", "stage_counts",
                     "distribution", "online_shards", "online_length"):
            setattr(self, name, saved[name])
        for name in ("recent_visits", "recent_failures", "initializations", "takeovers", "recovered", "rsi_targets"):
            if name in saved:
                setattr(self, name, saved[name])
        for key, bucket in saved["online_pool"].items():
            self.pool[key].extend(bucket)
        for count, (keys, _) in self.distribution.items():
            self.groups[count].update(keys.tolist())
        if self.decay is not None:
            for key in saved["online_pool"]:
                clip = int(torch.searchsorted(self.bin_offsets[1:], key, right=True))
                self.groups[int(self.lane.bank.ball_count[clip])].add(key)

    def probabilities_by_group(self):
        difficulty, weighted = self.weights()
        result = {}
        for count, keys in self.groups.items():
            ids = torch.tensor(sorted(keys))
            w = weighted[ids] if self.failures.any() else torch.ones(len(ids))
            probability = w / w.sum()
            if self.uniform_fraction:
                # Redistribute excess weight uniformly. No window may receive
                # more than four times its group's uniform probability.
                probability = probability.clamp_max(3 / len(ids))
                probability += (1 - probability.sum()) / len(ids)
                probability = probability * (1 - self.uniform_fraction) + self.uniform_fraction / len(ids)
            result[count] = (ids, probability)
        return difficulty, result

    def refresh_distribution(self):
        _, self.distribution = self.probabilities_by_group()
        if self.student is not None:
            self.student.refresh()

    def decay_statistics(self):
        if self.decay is not None:
            self.recent_visits.mul_(self.decay)
            self.recent_failures.mul_(self.decay)

    def __call__(self, rows):
        start = perf_counter()
        lane = self.lane
        probabilities = self.probabilities
        if self.student is not None:
            from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT

            probabilities = torch.tensor(getattr(self.student, "mixture", STUDENT_RSI_CONTRACT["mixture"]))
        mode = torch.multinomial(probabilities, len(rows), replacement=True, generator=lane.rng)
        if not self.distribution:
            mode.zero_()
        if self.student is not None:
            self.student.restore(rows, mode)
        refs = lane.bank.sample(len(rows), lane.rng)
        birth = rows[mode == 0]
        if len(birth):
            lane.reset(birth, reference=refs[mode == 0], frame=torch.zeros_like(birth), jitter=False)
            self.history.reset(birth)
            self.reward.reset(birth)
        reference = mode > 0 if self.student is None else mode == 1
        if reference.any():
            groups = self.distribution
            available = torch.tensor(sorted(groups))
            keys_and_row = []
            positions = reference.nonzero(as_tuple=True)[0]
            counts = available[torch.randint(len(available), (len(positions),), generator=lane.rng)]
            for count in available.tolist():
                selected = positions[counts == count]
                ids, prob = groups[count]
                for source in (1, 2):
                    target = selected[mode[selected] == source]
                    if len(target):
                        weights = prob if source == 2 or self.student is not None else torch.ones_like(prob)
                        samples = ids[torch.multinomial(weights, len(target), replacement=True, generator=lane.rng)]
                        keys_and_row.extend(zip(samples.tolist(), target.tolist(), strict=True))
            restored = [
                self.pool[key][int(torch.randint(len(self.pool[key]), (), generator=lane.rng))]
                for key, _ in keys_and_row
            ]
            sources = [
                ((self.seed_shards if old else self.online_shards)[shard], position)
                for _, old, (shard, position) in restored
            ]
            batch = {name: torch.stack([values[name][pos] for values, pos in sources]) for name in sources[0][0]}
            target = rows[torch.tensor([index for _, index in keys_and_row])]
            restore(lane, target, batch, restart=True, history=self.history)
            restore_reward(self.reward, target, batch)
            if "controls" in batch:
                lane.controls[target] = batch["controls"]
                lane.io.write_control(lane.controls)
            self.stage_counts += torch.bincount(torch.tensor([p for p, _, _ in restored]), minlength=len(PHASES))
            if self.student is not None:
                key = lane.gate[target, TASK] * 8 + torch.tensor([p for p, _, _ in restored])
                self.student.source_cells[1] += key.bincount(minlength=32)
            if self.uniform_fraction:
                self.rsi_targets += lane.gate[target, TASK].bincount(minlength=4)
            if self.gait_coverage is not None:
                from supermimic.sugarv2.student_gait_coverage import stage_key

                gate = lane.gate[target]
                clip, frame = lane.reference[target], lane.frame[target]
                stage = torch.tensor([phase for phase, _, _ in restored])
                key = stage_key(gate[:, TASK], stage, gate[:, PLACE, None].expand(-1, 4),
                                lane.bank.at(clip, frame)[:, COMMAND])
                self.gait_start_counts += torch.tensor(self.gait_coverage.count("rsi_starts", key, clip))
        self.source[rows] = mode
        if self.decay is not None:
            keys = self.key(lane.reference[rows], lane.frame[rows])
            self.initializations.index_add_(0, keys, torch.ones_like(keys))
        self.signature[rows] = -1
        if self.student is None:
            self.start_counts += mode.bincount(minlength=len(STARTS))
        else:
            self.student.source_counts += mode.bincount(minlength=4)
            self.student.source_cells[0, :8] += phases(
                lane.bank, lane.reference[birth], lane.frame[birth], lane.gate[birth]).bincount(minlength=8)
        if self.recovery is not None:
            self.recovery.reset(rows)
        self.reset_seconds += perf_counter() - start

    def report(self):
        difficulty, groups = self.probabilities_by_group()
        weights = torch.zeros_like(self.error)
        for ids, prob in groups.values():
            weights[ids] = prob / len(groups)
        return ({"bins": [
            {"reference": record["id"], "bin": i, "start": i*BIN_SIZE,
             "end": min((i+1)*BIN_SIZE, int(length)), "balls": int(balls),
             "visits": int(self.visits[key]), "failures": int(self.failures[key]),
             "difficulty": float(difficulty[key]), "difficult_probability": float(weights[key]),
             "tracking_error": float(self.error[key]), "initializations": int(self.initializations[key]),
             "failure_rate": float(self.failures[key] / self.visits[key].clamp_min(1)), "pool": len(self.pool.get(key, ())),
             "phases": sorted({PHASES[p] for p, _, _ in self.pool.get(key, ())})}
            | ({"takeovers": int(self.takeovers[key]), "takeover_recoveries": int(self.recovered[key]),
                "takeover_recovery_rate": float(self.recovered[key] / self.takeovers[key].clamp_min(1))}
               if self.uniform_fraction else {})
            for record, length, balls, start, end in zip(self.lane.bank.records, self.lane.bank.length,
                self.lane.bank.ball_count, self.bin_offsets[:-1].tolist(), self.bin_offsets[1:].tolist(), strict=True)
            for i, key in enumerate(range(start, end))
        ], "starts": dict(zip(STARTS, self.start_counts.tolist(), strict=True)),
            "rsi_phases": dict(zip(PHASES, self.stage_counts.tolist(), strict=True))}
        | ({"rsi_targets": self.rsi_targets.tolist()} if self.uniform_fraction else {})
        | ({"student_rsi": self.student.report()} if self.student is not None else {}))
