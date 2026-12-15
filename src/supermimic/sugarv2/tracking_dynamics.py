"""Actual-state inverse dynamics and bounded supervised replay for M1."""

import copy
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from types import SimpleNamespace
from zipfile import ZipFile

import mujoco
import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import BALL, CONTACT, TCP
from supermimic.sugarv2.command_latent import motor_coordinates
from supermimic.sugarv2.contact_dynamics import (
    ContactInverseDynamics, ContactQPConfig, equivalent_feedforward, reference_kinematics, reference_payload,
)
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, compose_motion
from supermimic.sugarv2.dynamic_priors import OFFSET_LIMIT_RAD, FLAG_INVALID
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, JOINTS, PLACE, RELEASED, VELOCITIES
from supermimic.sugarv2.learned_dynamics import physical_proprioception
from supermimic.sugarv2.learned_dynamics_fit import normalized_loss


class ActualStateLabels:
    def __init__(self, model, bank, config=ContactQPConfig()):
        self.bank, self.config = bank, config
        self.kernel = ContactInverseDynamics(model, config)
        self.reference = {}
        positions = list(TORQUE_INDICES)
        spec = bank.execution_spec
        self.center, self.scale, self.low, self.high = [
            x[positions].numpy() for x in (spec.motor_center, spec.motor_scale, spec.motor_low, spec.motor_high)
        ]
        self.indices = np.asarray(positions)
        self.geoms = {int(g): i for i, g in enumerate(self.kernel.wheel_geoms)}
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(model.ngeom)]
        self.robot_geoms = {i for i, name in enumerate(names) if name.startswith("robot/")}
        self.basket = {i for i, name in enumerate(names) if name.startswith("basket_")}

    def reference_data(self, clip):
        start = int(self.bank.offset[clip])
        frames = self.bank.frames[start:start + int(self.bank.length[clip])].numpy()
        if clip not in self.reference:
            kernel = self.kernel
            _, _, acceleration = reference_kinematics(
                kernel.model, frames, kernel.qids, kernel.dofs, self.config
            )
            ref = SimpleNamespace(frames=frames, record=self.bank.records[clip])
            self.reference[clip] = (
                np.ascontiguousarray(acceleration[:, kernel.robot]),
                reference_payload(kernel.model, ref, self.config),
            )
        return frames, *self.reference[clip]

    def actual_contacts(self):
        data = self.kernel.data
        points = np.zeros((4, 3))
        count = np.zeros(4)
        obstacle = False
        for contact in data.contact:
            a, b = map(int, contact.geom)
            if contact.dist > .001:
                continue
            if b in self.robot_geoms:
                a, b = b, a
            if a not in self.robot_geoms:
                continue
            if b == self.kernel.ground and a in self.geoms:
                idx = self.geoms[a]
                points[idx] += contact.pos
                count[idx] += 1
            elif b == self.kernel.ground or (b in self.basket and contact.dist < -.005):
                obstacle = True
        points /= np.maximum(count[:, None], 1.)
        return points, count > 0, obstacle

    def label(self, row):
        kernel = self.kernel
        qpos, qvel, state = (row[key].numpy().astype(np.float64) for key in ("qpos", "qvel", "state"))
        clip, frame, phase = (int(row[key]) for key in ("clip", "frame", "phase"))
        gate = row["gate"]
        if not np.isfinite(np.r_[qpos, qvel, state]).all():
            return "nonfinite", None
        if row["failed"]:
            return "terminal_failure", None
        if (state[2] - self.bank.signature[1] < .20 or row["tracking_error"] > .55):
            return "unstable_or_far", None
        kernel.prepare(qpos, qvel)
        points, support, obstacle = self.actual_contacts()
        if obstacle or not support.any():
            return "unsupported_contact", None
        if row["contact_switch"] or not np.array_equal(support, row["support"].numpy()):
            return "contact_switch", None
        frames, ref_a, ref_payload = self.reference_data(clip)
        ref = frames[frame]
        acceleration = np.zeros(kernel.model.nv)
        velocity = np.zeros(len(self.indices))
        stopped = bool(row["stationary"])
        if not stopped:
            acceleration[kernel.robot] = ref_a[frame]
            velocity[:] = ref[VELOCITIES][self.indices]
            # Reference angular acceleration is stored in reference body axes.
            world = np.zeros(3)
            quat = ref[3:7].astype(np.float64)
            quat /= np.linalg.norm(quat)
            mujoco.mju_rotVecQuat(world, acceleration[3:6].copy(), quat)
            mujoco.mju_rotVecQuat(acceleration[3:6], world, qpos[3:7] * [1., -1., -1., -1.])
        attached = bool(row["connect"])
        both = (state[CONTACT] > .5).all() and np.linalg.norm(state[BALL] - state[TCP]) < .045
        carried = attached or (both and bool(gate[PLACE]))
        if ((bool(gate[ASSIST_ACTIVE]) != attached) and not both
                or (bool(gate[PLACE]) and not gate[RELEASED] and not carried)):
            return "ambiguous_payload", None
        payload = np.zeros(3)
        if carried:
            # Ball free-joint inertia is outside the robot's mass block.
            mass = self.bank.records[clip]["scene"]["ball_mass"]
            acceleration_ball = ref_payload[frame] + mass * kernel.model.opt.gravity
            if stopped or not ref_payload[frame].any():
                acceleration_ball.fill(0.)
            payload = acceleration_ball - mass * kernel.model.opt.gravity
        force, status, _, remaining, _ = kernel.solve(
            qpos, qvel, acceleration, points, support.astype(float), payload, state[BALL],
            independent=True, prepared=True,
        )
        residual = np.linalg.norm(np.r_[remaining[:3], remaining[3:6]/self.config.moment_length_m]) / kernel.weight
        diagnostics = (status, residual, force)
        if status not in ("solved", "solved inaccurate"):
            return "qp_failure", diagnostics
        if not np.isfinite(residual) or residual > .22:
            return "base_residual", diagnostics
        p = self.indices
        kp = kernel.kp[p]
        total = remaining[6:][p] + kernel.kd[p] * velocity
        if not np.isfinite(total).all():
            return "nonfinite", diagnostics
        # Match B-table label semantics at the effective reference anchor.
        anchor = ref[JOINTS][p]
        torque, offset, neutral, compensated = equivalent_feedforward(total, kp, anchor, self.center, self.scale)
        motion = row["motion"].numpy()[p]
        needed = motion + torque / kp
        if ((np.abs(total / kp) > 1.5 * OFFSET_LIMIT_RAD).any()
                or (np.maximum(self.low - needed, needed - self.high) > .04).any()
                or ((compensated < self.low) | (compensated > self.high)
                    | (neutral < self.low) | (neutral > self.high)).any()):
            return "execution_limit", diagnostics
        sample = {
            "obs": physical_proprioception(row["state"][None])[0], "torque": torch.tensor(torque, dtype=torch.float32),
            "motion": row["motion"], "phase": phase, "clip": clip, "frame": frame,
            "contact_pattern": int(support @ (1 << np.arange(4))), "valid": True,
            "tracking_error": float(row["tracking_error"]), "source": "actual_qp",
            "clipped": float((offset != total / kp).mean()),
        }
        return "valid", diagnostics + (sample,)

    def annotate(self, states):
        counts, solutions = Counter(), Counter()
        residual, forces, samples = [], [], []
        stages = defaultdict(Counter)
        for row in states:
            reason, result = self.label(row)
            counts[reason] += 1
            stages[int(row["phase"])][reason] += 1
            if result is not None:
                status, error, force = result[:3]
                solutions[status] += 1
                if np.isfinite(error):
                    residual.append(error)
                forces.append(force)
                if reason == "valid":
                    samples.append(result[3])
        def quantiles(values):
            return np.quantile(values, [.5, .95, .99, 1], axis=0).tolist() if len(values) else []
        info = {
            "requested": len(states), "valid": len(samples), "filtered": dict(counts),
            "by_phase": {k: dict(v) for k, v in stages.items()}, "qp_status": dict(solutions),
            "residual_body_weight": quantiles(residual),
            "normal_force_n": quantiles(np.asarray(forces)[..., 2].reshape(-1)) if forces else [],
            "abs_torque_nm": quantiles(torch.stack([s["torque"].abs() for s in samples]).numpy()) if samples else [],
            "offset_clip_fraction": float(np.mean([s["clipped"] for s in samples])) if samples else None,
        }
        return samples, info


class HistoricalReplay:
    """Verified B labels backed by NPY mmap shards materialized from the supplied archives."""

    def __init__(self, labels, cache, control):
        manifest = json.loads((labels / "manifest.json").read_text())
        if manifest["control"] != control:
            raise ValueError("Historical labels do not match the physical Controller")
        self.parts = []
        for shard in json.loads((labels / "shards.json").read_text()):
            path = labels / shard["path"]
            target = cache / path.stem
            target.mkdir(parents=True, exist_ok=True)
            with ZipFile(path) as archive:
                for key in ("obs", "torque", "split", "flags"):
                    file = target / (key + ".npy")
                    if not file.exists():
                        temporary = file.with_suffix(".tmp")
                        with archive.open(file.name) as original, temporary.open("wb") as output:
                            copyfileobj(original, output, 1 << 20)
                        temporary.replace(file)
            parts = [np.load(target / (name + ".npy"), mmap_mode="r") for name in ("obs", "torque", "split", "flags")]
            obs, torque, split, flags = parts
            if obs.shape != (len(flags), 51) or torque.shape != (len(flags), 18):
                raise ValueError(f"Invalid historical label dimensions in {path}")
            eligible = (flags & FLAG_INVALID) == 0
            self.parts.append((obs, torque, tuple(np.flatnonzero((split == i) & eligible) for i in (0, 1))))
        self.sizes = [np.array([len(p[2][i]) for p in self.parts]) for i in (0, 1)]

    def draw(self, number, split, rng):
        if not number:
            return torch.empty(0, 51), torch.empty(0, 18)
        sizes = self.sizes[split]
        counts = rng.multinomial(number, sizes / sizes.sum())
        inputs, labels = [], []
        for count, (observation, torque, candidates) in zip(counts, self.parts, strict=True):
            if count:
                ids = rng.choice(candidates[split], count, replace=False)
                inputs.append(observation[ids])
                labels.append(torque[ids])
        return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(np.concatenate(labels))


class DynamicsReplay:
    def __init__(self, historical, capacity, seed):
        self.historical = historical
        self.capacity = capacity
        self.groups = defaultdict(lambda: deque(maxlen=max(1, capacity // 16)))
        self.rng = np.random.default_rng(seed)
        self.history_val = historical.draw(4096, 1, self.rng)

    def add(self, samples):
        for row in samples:
            validation = row["clip"] % 4 == 0
            self.groups[validation, row["phase"]].append(row)

    def state_dict(self):
        return {"groups": {key: list(rows) for key, rows in self.groups.items()},
                "rng": self.rng.bit_generator.state, "history_val": self.history_val}

    def load_state_dict(self, saved):
        self.groups.clear()
        for key, rows in saved["groups"].items():
            self.groups[key].extend(rows)
        self.rng.bit_generator.state = saved["rng"]
        self.history_val = saved["history_val"]

    def online(self, validation, limit):
        buckets = [list(rows) for (held_out, _), rows in self.groups.items() if held_out == validation]
        available = sum(map(len, buckets))
        if not available or limit <= 0:
            return None
        for bucket in buckets:
            self.rng.shuffle(bucket)
        ordered = []
        while len(ordered) < min(limit, available):
            for bucket in buckets:
                if bucket and len(ordered) < limit:
                    ordered.append(bucket.pop())
        return tuple(torch.stack([row[name] for row in ordered]) for name in ("obs", "torque"))


@dataclass(frozen=True)
class DynamicsUpdate:
    batch: int = 2048
    updates: int = 4
    online_fraction: float = .25
    equivalent_rms_limit: float = .003
    equivalent_max_limit: float = .015
    historical_limit: float = 1.15


def supervised_loss(model, batch, device):
    obs, target = (value.to(device) for value in batch)
    parts = normalized_loss(model(obs[:, None]), target, model)
    split = len(TORQUE_INDICES) - 6
    return .5 * (parts[:, :split].mean() + parts[:, split:].mean())


def update_dynamics(model, optimizer, replay, probes, spec, config, device, paired=None, *, historical_baseline=None):
    base_lr = optimizer.defaults["lr"]
    for group in optimizer.param_groups:
        group["lr"] = base_lr
    online = replay.online(True, 2048)
    if online is None:
        return {"accepted": False, "reason": "no_online_validation", "attempts": 0, "base_lr": base_lr}
    obs, motion = (value.to(device) for value in probes)
    units = motor_coordinates(spec)[1]

    @torch.no_grad()
    def validate():
        torque, clipping = model.limited(obs[:, None])
        motor, _ = compose_motion(motion, torque, spec)
        scores = [float(supervised_loss(model, pair, device)) for pair in (replay.history_val, online)]
        return torque, motor, scores, float(clipping.float().mean())

    original = copy.deepcopy(model.state_dict())
    prior_optimizer = copy.deepcopy(optimizer.state_dict())
    before, motor, old_scores, _ = validate()
    history_limit = min(old_scores[0] * 1.06, config.historical_limit * (
        old_scores[0] if historical_baseline is None else historical_baseline
    ))
    if paired is not None:
        closed_loop = paired(model)
    # Draw once per block so the retry changes only the step size.
    batch = replay.online(False, int(config.batch * config.updates * config.online_fraction))
    mix_batches = (list(zip(*(x.tensor_split(config.updates) for x in batch), strict=True))
                   if batch is not None else [None] * config.updates)
    batches = []
    total_online = 0
    for mix in mix_batches:
        num_online = len(mix[0]) if mix is not None else 0
        total_online += num_online
        hist = replay.historical.draw(config.batch - num_online, 0, replay.rng)
        batches.append(tuple(torch.cat((a, b)) for a, b in zip(hist, mix, strict=True)) if num_online else hist)
    attempts = []
    for lr in (base_lr, base_lr / 2):
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.requires_grad_(True).train()
        finite = True
        try:
            for inputs in batches:
                loss = supervised_loss(model, inputs, device)
                optimizer.zero_grad(set_to_none=True)
                if not loss.isfinite():
                    finite = False
                    break
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not norm.isfinite():
                    finite = False
                    break
                optimizer.step()
        finally:
            model.requires_grad_(False).eval()
        try:
            after, motor_after, scores, clipping = validate() if finite else (None, None, None, None)
        except (FloatingPointError, RuntimeError):
            finite = False
        decision = {"lr": lr, "online": total_online,
                    "online_fraction": total_online / (config.batch * config.updates),
                    "historical_limit": history_limit}
        if finite:
            offset = (after - before) / model.kp
            rms, maximum = float(offset.square().mean().sqrt()), float(offset.abs().max())
            decision.update(historical_before=old_scores[0], historical_after=scores[0], online_before=old_scores[1],
                            online_after=scores[1], equivalent_rms_rad=rms, equivalent_max_rad=maximum,
                            motor_rms_si=((motor_after-motor)*units).square().mean(0).sqrt().tolist(), clip_rate=clipping)
            finite = (rms <= config.equivalent_rms_limit and maximum <= config.equivalent_max_limit
                      and scores[0] <= history_limit and scores[1] <= old_scores[1] * 1.02)
        if finite and paired is not None:
            changed = paired(model)
            decision.update(paired_before=closed_loop, paired_after=changed)
            finite = (changed["falls"] <= closed_loop["falls"]
                      and changed["drops"] <= closed_loop["drops"]
                      and changed["lifts"] >= closed_loop["lifts"]
                      and changed["success"] >= closed_loop["success"]
                      and changed["tcp_rmse"] <= 1.10 * closed_loop["tcp_rmse"] + .002
                      and changed["xy_rmse"] <= 1.10 * closed_loop["xy_rmse"] + .002)
        attempts.append(decision | {"accepted": bool(finite)})
        if finite:
            break
        model.load_state_dict(original)
        optimizer.load_state_dict(copy.deepcopy(prior_optimizer))
    for group in optimizer.param_groups:
        group["lr"] = base_lr
    return {"accepted": attempts[-1]["accepted"], "attempts": len(attempts), "trials": attempts,
            "base_lr": base_lr, "lr": attempts[-1]["lr"] if attempts[-1]["accepted"] else None}
