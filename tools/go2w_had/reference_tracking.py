"""Causal continuous-window matching for the admitted lateral Go2W clips."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from go2w_supermimic.robot.config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES

LEGACY_CONFIG = (
    Path(__file__).resolve().parents[1] / "go2w_reference/reference_tracking_expert_config.json"
)
MOTION_KEYS = ("leg_position", "leg_motion", "wheel_velocity")
VELOCITY_KEYS = ("base_linear_velocity", "base_angular_velocity")


def dual_huber(error, scales, fine_weight):
    fine, coarse, unit = scales
    magnitude = error.abs()
    inner_fine = magnitude.clamp_max(fine)
    inner_coarse = magnitude.clamp_max(coarse)
    return (
        magnitude
        + fine_weight * (inner_fine.square() / (2 * fine) - inner_fine)
        + (1 - fine_weight) * (inner_coarse.square() / (2 * coarse) - inner_coarse)
    ) / unit


def horizontal_velocity(state):
    """Yaw-aligned linear velocity, independent of roll and pitch."""
    g, v = state[..., 1:4], state[..., 4:7]
    roll = torch.atan2(-g[..., 1], -g[..., 2])
    pitch = torch.atan2(g[..., 0], g[..., 1:].norm(dim=-1))
    y = roll.cos() * v[..., 1] - roll.sin() * v[..., 2]
    z = roll.sin() * v[..., 1] + roll.cos() * v[..., 2]
    return torch.stack((pitch.cos() * v[..., 0] + pitch.sin() * z, y), -1)


def motion_features(state):
    return torch.cat((state[..., 10:22], state[..., 34:38]), dim=-1)


def expert_windows(contacts, plateau, minimum=16):
    """Use one representative complete cycle, with continuous samples before it."""
    code = contacts.astype(int) @ np.array([1, 2, 4, 8])
    edges = np.r_[0, np.flatnonzero(np.diff(code)) + 1, len(code)]
    events = [
        (a, code[a])
        for a, b in zip(edges[:-1], edges[1:])
        if b - a >= 2 and code[a] in (6, 9) and plateau[a]
    ]
    cycles = [
        (a, c - a)
        for (a, u), (_, v), (c, w) in zip(events, events[1:], events[2:])
        if u == w and u != v and plateau[a:c].all()
    ]
    if cycles:
        typical = np.median([period for _, period in cycles])
        lo = np.flatnonzero(plateau)[0]
        clean = [(a, k) for a, k in cycles if a - k + 1 >= lo]
        if clean:
            end, length = min(clean, key=lambda row: abs(row[1] - typical))
            return np.arange(end, end + length), length
        start, length = min(cycles, key=lambda row: abs(row[1] - typical))
        # Shift the phase endpoints by using the next same-pair event.
        end = start + length
        stop = np.flatnonzero(plateau)[-1] + 1
        return np.arange(end - 1, min(end + length - 1, stop)), length
    starts = np.flatnonzero(np.convolve(plateau, np.ones(minimum, dtype=int), "valid") == minimum)
    if not len(starts):
        raise ValueError("Expert clip lacks a continuous steady segment")
    ends = starts + minimum - 1
    return ends, minimum


class ReferenceTracking:
    def __init__(self, root, default_q, dt, device, compile_search=False):
        manifest_path = Path(root) / "manifest.json"
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        if (
            not np.isclose(manifest["dt"], dt)
            or tuple(name.removeprefix("robot/") for name in manifest["leg_joint_names"])
            != LEG_JOINT_NAMES
            or tuple(name.removeprefix("robot/") for name in manifest["wheel_joint_names"])
            != WHEEL_JOINT_NAMES
            or manifest["quaternion_order"] not in ("wxyz", "w,x,y,z")
            or not manifest["expert_physical_validated"]
        ):
            raise ValueError("Incompatible expert motion manifest")
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.config = config = json.loads(LEGACY_CONFIG.read_text())
        self.dt = dt
        self.device = torch.device(device)
        self.entries = {}
        commands, clips, candidates, lengths, resets, stats = [], [], [], [], [], []
        self.periods = {}
        nominal_q = default_q.detach().cpu().numpy()
        for entry in manifest["motions"]:
            vx, vy, wz = entry["nominal_command"]
            if (
                vx
                or wz
                or abs(vy) > 0.400001
                or entry["quality_status"] != "qualified"
                or not entry["validation"]["reference_physical_passed"]
            ):
                continue
            path = manifest_path.parent / entry["file_path"]
            key = round(vy * 100)
            if key in self.entries or abs(vy - key / 100) > 1e-6:
                raise ValueError(
                    "Expected a unique reference per lateral speed on the original grid"
                )
            self.entries[key] = (entry, path)
            commands.append((vx, vy, wz))
            with np.load(path, allow_pickle=False) as data:
                plateau = np.isclose(data["command"], [vx, vy, wz], atol=1e-6).all(-1)
                contact = data["contact_mask"]
                q = data["leg_q"] - nominal_q
                clip = np.concatenate((q, data["wheel_qd"], data["wheel_rate_valid"]), -1)
                ends, length = expert_windows(contact, plateau)
                if not vy:
                    ends = ends[:1]  # Identical stand frames.
                self.periods[key] = int(length)
                candidates.append(ends)
                lengths.append(length)
                clips.append(clip)
                both = plateau[1:] & plateau[:-1]
                cfg = config["motion_normalization"]
                stats.append(
                    np.stack(
                        (
                            np.maximum(np.ptp(q[plateau], axis=0) / 2, cfg["position_floor"]),
                            np.maximum(
                                np.sqrt(np.mean((np.diff(q, axis=0)[both] / dt) ** 2, 0)),
                                cfg["motion_floor"],
                            ),
                        )
                    )
                )
                safe = plateau & contact.all(-1)
                frames = np.flatnonzero(safe[:-2] & safe[1:-1] & safe[2:]) + 1
                resets.append(
                    np.concatenate(
                        (
                            data["base_pos"][frames, 2:3],
                            data["base_quat"][frames],
                            data["leg_q"][frames],
                            data["wheel_q"][frames],
                            data["base_lin_vel"][frames],
                            data["base_ang_vel"][frames],
                            data["leg_qd"][frames],
                            data["wheel_qd"][frames],
                        ),
                        -1,
                    )
                )

        def tensor(data, **kwargs):
            return torch.as_tensor(data, device=self.device, **kwargs)

        if 0 not in self.entries or any(not len(rows) for rows in resets):
            raise ValueError("Missing standing reference or safe expert reset states")
        self.commands = tensor(commands, dtype=torch.float32)
        self.id_from_tick = {key: index for index, key in enumerate(self.entries)}
        self.stand_id = self.id_from_tick[0]
        self.history = max(lengths)
        self.lengths = tensor(lengths)
        self.stats = tensor(np.stack(stats), dtype=torch.float32)
        width = max(map(len, candidates))
        windows = np.empty((len(clips), width, self.history, 20), dtype=np.float32)
        for i, (clip, ends) in enumerate(zip(clips, candidates)):
            # Replication only pads the candidate axis. The validity mask
            # later removes history beyond the real contiguous gait period.
            ends = np.pad(ends, (0, width - len(ends)), mode="edge")
            offsets = np.arange(1 - self.history, 1)
            windows[i] = clip[np.maximum(ends[:, None] + offsets, 0)]
        self.windows = tensor(windows)
        self.lag = tensor(np.arange(self.history - 1, -1, -1))
        self.reset_counts = tensor([len(rows) for rows in resets])
        reset_width = max(map(len, resets))
        self.resets = tensor(
            np.stack(
                [np.pad(row, ((0, reset_width - len(row)), (0, 0)), mode="edge") for row in resets]
            ),
            dtype=torch.float32,
        )
        pools = [
            [i for key, i in self.id_from_tick.items() if lo < key * sign <= hi]
            for lo, hi in ((0, 10), (10, 20), (20, 40))
            for sign in (-1, 1)
        ]
        if any(not pool for pool in pools):
            raise ValueError("The bank must cover both signs of all three lateral speed strata")
        self.pools = tensor([row + [row[0]] * (max(map(len, pools)) - len(row)) for row in pools])
        self.pool_sizes = tensor(list(map(len, pools)))
        self.probability = tensor([0.30, 0.30, 0.125, 0.125, 0.075, 0.075])
        weights = [config["weights"][name] for name in MOTION_KEYS + VELOCITY_KEYS]
        self.weights = tensor(np.array(weights, dtype=np.float32) / sum(weights))
        self.search = (
            torch.compile(self._search, fullgraph=True) if compile_search else self._search
        )

    def sample(self, count, rng):
        strata = torch.multinomial(self.probability, count, replacement=True, generator=rng)
        slots = (
            torch.rand(count, device=self.device, generator=rng) * self.pool_sizes[strata]
        ).long()
        return self.pools[strata, slots]

    def reset_sample(self, ids, rng):
        slots = (
            torch.rand(ids.shape, device=self.device, generator=rng) * self.reset_counts[ids]
        ).long()
        return self.resets[ids, slots]

    def _cost(self, actual, target, stats, valid, dynamic):
        config = self.config
        scales, fine = config["huber_scales"], config["fine_weight"]
        normalized = config["motion_normalization"]
        q_error = actual[..., :12] - target[..., :12]
        rate_error = q_error.diff(dim=-2) / self.dt
        q = dual_huber(q_error, scales["leg_position"], fine).mean(-1)
        rate = dual_huber(rate_error, scales["leg_motion"], fine).mean(-1)
        relative_q = dual_huber(
            q_error / stats[..., 0, :], normalized["position_huber"], fine
        ).mean(-1)
        relative_rate = dual_huber(
            rate_error / stats[..., 1, :], normalized["motion_huber"], fine
        ).mean(-1)
        q = torch.where(dynamic, q.lerp(relative_q, normalized["position_mix"]), q)
        rate = torch.where(dynamic, rate.lerp(relative_rate, normalized["motion_mix"]), rate)
        wheel = dual_huber(actual[..., 12:] - target[..., 12:16], scales["wheel_velocity"], fine)
        wheel = (wheel * target[..., 16:]).sum(-1) / target[..., 16:].sum(-1).clamp_min(1.0)
        rate_valid = valid[..., 1:] & valid[..., :-1]
        return torch.stack(
            (
                (q * valid).sum(-1) / valid.sum(-1).clamp_min(1),
                (rate * rate_valid).sum(-1) / rate_valid.sum(-1).clamp_min(1),
                (wheel * valid).sum(-1) / valid.sum(-1).clamp_min(1),
            ),
            -1,
        )

    def _search(self, motion, ids, count):
        valid = self.lag < torch.minimum(count, self.lengths[ids])[:, None]
        cost = self._cost(
            motion[:, None],
            self.windows[ids],
            self.stats[ids, None, None],
            valid[:, None],
            (ids != self.stand_id)[:, None, None],
        )
        return (cost * self.weights[:3]).sum(-1).argmin(-1)

    def match(self, motion, ids, count):
        with torch.no_grad():
            phase = self.search(motion.detach(), ids, count)
        valid = self.lag < torch.minimum(count, self.lengths[ids])[:, None]
        selected = self.windows[ids, phase]
        costs = self._cost(
            motion, selected, self.stats[ids, None], valid, (ids != self.stand_id)[:, None]
        )
        return costs, selected, valid

    def body_cost(self, state, command):
        config = self.config
        scales, fine = config["huber_scales"], config["fine_weight"]
        error = horizontal_velocity(state) - command[:, :2]
        absolute = dual_huber(error, scales["horizontal_velocity"], fine)
        floor = config["linear_relative_floor"]
        denominator = command[:, :2].abs().clamp_min(floor)
        ratio = error.abs() / denominator
        knee = config["relative_tail_start"]
        excess = (ratio - knee).clamp_min(0.0)
        slope = (denominator / scales["horizontal_velocity"][2]).clamp_max(1.0)
        tail = knee + slope * excess + (1.0 - slope) * excess / (1.0 + excess)
        relative = dual_huber(
            torch.where(ratio <= knee, ratio, tail), scales["relative_velocity"], fine
        )
        blend = config["velocity_relative_weight"] * (command[:, :2].abs() / floor).clamp_max(1.0)
        linear = (0.5 * (1.0 - blend) * absolute + blend * relative).sum(-1)
        yaw = dual_huber(state[:, 9] - command[:, 2], scales["yaw_rate"], fine)
        return torch.stack((linear, yaw), -1)

    def reward(self, state, motion, ids, count, action, previous, default_q, limits, failed):
        motion_cost, _, _ = self.match(motion, ids, count)
        cost = torch.cat((motion_cost, self.body_cost(state, self.commands[ids])), -1)
        absolute_q = state[:, 10:22] + default_q
        violation = (limits[:, 0] - absolute_q).clamp_min(0) + (
            absolute_q - limits[:, 1]
        ).clamp_min(0)
        action_rate = (action - previous).square().sum(-1)
        soft_limits = violation.square().mean(-1)
        reward = (1 + (cost * self.weights).sum(-1)).reciprocal()
        return reward - 0.001 * action_rate - 0.01 * soft_limits - self.config[
            "failure_weight"
        ] * failed, cost
