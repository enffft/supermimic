"""Causal continuous-window matching for the admitted Go2W clips."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from go2w_supermimic.robot.config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES
from torch.utils.checkpoint import checkpoint

LEGACY_CONFIG = (
    Path(__file__).resolve().parents[1] / "go2w_reference/reference_tracking_expert_config.json"
)
MOTION_KEYS = ("leg_position", "leg_motion", "wheel_velocity")
VELOCITY_KEYS = ("base_linear_velocity", "base_angular_velocity")
CATEGORIES = ("forward_backward", "lateral", "yaw", "composite", "standing")
CATEGORY_WEIGHTS = (0.25, 0.30, 0.20, 0.15, 0.10)
STAND = (0, 0, 0)
VELOCITY_AXES = ("vx", "vy", "wz")


def command_key(command):
    values = np.asarray(command, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite (vx, vy, wz) command")
    ticks = np.rint(100 * values)
    if not np.allclose(100 * values, ticks, atol=1e-5, rtol=0.0):
        raise ValueError(f"Command {command} is off the expert grid")
    return tuple(int(tick) for tick in ticks)


def category(key):
    axes = [i for i, tick in enumerate(key) if tick]
    return CATEGORIES[axes[0]] if len(axes) == 1 else ("composite" if axes else "standing")


def admitted_entries(manifest, task="omni"):
    seen = set()
    for entry in manifest["motions"]:
        if entry["quality_status"] != "qualified" or not all(
            entry["validation"].get(flag) is True
            for flag in ("kinematic_passed", "physics_passed", "reference_physical_passed")
        ):
            continue
        command = entry["nominal_command"]
        key = command_key(command)
        kind = category(key)
        if task == "lateral" and kind not in ("lateral", "standing"):
            continue
        if key in seen or entry["motion_category"] != kind:
            raise ValueError(f"Duplicate or miscategorized expert command {command}")
        seen.add(key)
        yield key, entry


def body_twist(state):
    return torch.cat((horizontal_velocity(state), state[..., 9:10]), dim=-1)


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


def expert_windows(contacts, plateau, features, minimum=16):
    """Use a real contiguous cycle or a bounded set of steady windows."""
    cuts = np.flatnonzero(np.diff(np.r_[False, plateau, False]))
    if not len(cuts):
        raise ValueError("Expert clip lacks a nominal-speed plateau")
    lo, hi = max(zip(cuts[::2], cuts[1::2]), key=lambda run: run[1] - run[0])
    if hi - lo < minimum:
        raise ValueError("Expert clip lacks a continuous steady segment")
    code = contacts.astype(int) @ np.array([1, 2, 4, 8])
    edges = np.r_[lo, lo + np.flatnonzero(np.diff(code[lo:hi])) + 1, hi]
    events = [
        (a, b, code[a]) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2 and code[a] in (6, 9)
    ]
    cycles = [
        (a, c - a)
        for (a, _, u), (_, _, v), (c, _, w) in zip(events, events[1:], events[2:])
        if u == w and u != v and hi - lo >= 2 * (c - a) - 1
    ]
    if cycles:
        typical = np.median([period for _, period in cycles])
        start, length = min(
            cycles, key=lambda row: (abs(row[1] - typical), row[0] < lo + row[1] - 1)
        )
        first_end = np.clip(start, lo + length - 1, hi - length)
        return np.arange(first_end, first_end + length), int(length), True

    variation = np.ptp(features[lo:hi, :16], axis=0)
    if (code[lo:hi] == 15).all() and max(variation[:12]) < 0.002 and max(variation[12:]) < 0.01:
        return np.array([(lo + hi + minimum - 1) // 2]), minimum, False

    if events:
        # A single observed support bout still carries motion evidence.
        start, end = events[0][0], events[-1][1]
        length = min(hi - lo, end - start + minimum)
        first = max(lo + length - 1, end - 1)
        last = min(hi - 1, start + length - 1)
        ends = np.arange(first, last + 1)
    else:
        length = min(hi - lo, 2 * minimum)
        ends = np.arange(lo + length - 1, hi)
        activity = np.abs(np.diff(features[lo:hi, :12], axis=0)).mean(-1)
        movement = np.convolve(activity, np.ones(length - 1), "valid")
        ends = ends[movement >= 0.5 * movement.max()]
    return ends[np.linspace(0, len(ends) - 1, min(len(ends), 8), dtype=int)], int(length), False


class ReferenceTracking:
    def __init__(
        self,
        root,
        default_q,
        dt,
        device,
        compile_search=False,
        task="omni",
        motion_reward_window=None,
    ):
        manifest_path = Path(root) / "manifest.json"
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        if (
            not np.isclose(manifest["dt"], dt)
            or not np.isclose(manifest["frequency_hz"] * dt, 1.0)
            or tuple(name.removeprefix("robot/") for name in manifest["leg_joint_names"])
            != LEG_JOINT_NAMES
            or tuple(name.removeprefix("robot/") for name in manifest["wheel_joint_names"])
            != WHEEL_JOINT_NAMES
            or tuple(manifest["wheel_order"]) != ("FL", "FR", "RL", "RR")
            or manifest["quaternion_order"] not in ("wxyz", "w,x,y,z")
            or not manifest["expert_physical_validated"]
        ):
            raise ValueError("Incompatible expert motion manifest")
        if task not in ("lateral", "omni"):
            raise ValueError(f"Unknown reference task {task}")
        self.task = task
        if motion_reward_window is not None and (
            type(motion_reward_window) is not int or motion_reward_window < 1
        ):
            raise ValueError("motion_reward_window must be a positive integer or null")
        self.motion_reward_window = motion_reward_window
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.config = config = json.loads(LEGACY_CONFIG.read_text())
        self.dt = dt
        self.device = torch.device(device)
        self.entries = {}
        clips, contacts, candidates, resets, stats = [], [], [], [], []
        self.periods, self.periodic = {}, {}
        nominal_q = default_q.detach().cpu().numpy()
        for key, entry in admitted_entries(manifest, task):
            command = entry["nominal_command"]
            path = manifest_path.parent / entry["file_path"]
            self.entries[key] = (entry, path)
            with np.load(path, allow_pickle=False) as data:
                plateau = np.isclose(data["command"], command, atol=1e-6, rtol=0.0).all(-1)
                contact = data["contact_mask"]
                q = data["leg_q"] - nominal_q
                clip = np.concatenate((q, data["wheel_qd"], data["wheel_rate_valid"]), -1)
                ends, length, periodic = expert_windows(contact, plateau, clip)
                self.periods[key] = length
                self.periodic[key] = periodic
                candidates.append(ends)
                clips.append(clip)
                contacts.append(contact)
                both = plateau[1:] & plateau[:-1]
                scale = config["motion_normalization"]
                stats.append(
                    np.stack(
                        (
                            np.maximum(np.ptp(q[plateau], axis=0) / 2, scale["position_floor"]),
                            np.maximum(
                                np.sqrt(np.mean((np.diff(q, axis=0)[both] / dt) ** 2, 0)),
                                scale["motion_floor"],
                            ),
                        )
                    )
                )
                safe = plateau & contact.all(-1)
                frames = np.flatnonzero(safe[:-2] & safe[1:-1] & safe[2:]) + 1
                if not len(frames):
                    raise ValueError(f"Expert {entry['motion_id']} lacks a safe steady reset")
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

        if STAND not in self.entries:
            raise ValueError("Missing qualified zero-speed reference")
        self.id_from_tick = {key: index for index, key in enumerate(self.entries)}
        self.stand_id = self.id_from_tick[STAND]
        self.commands = self.tensor(np.array(list(self.entries)) / 100, dtype=torch.float32)
        self.categories = self.tensor([CATEGORIES.index(category(key)) for key in self.entries])
        self.history = max(self.periods.values())
        self.lengths = self.tensor(list(self.periods.values()))
        self.stats = self.tensor(np.stack(stats), dtype=torch.float32)
        self.lag = self.tensor(np.arange(self.history - 1, -1, -1))
        self.clips, _ = self.pad(clips, dtype=torch.float32)
        self.contacts, _ = self.pad(contacts, dtype=torch.bool)
        self.ends, self.candidate_counts = self.pad(candidates)
        self.candidate_sizes = dict(zip(self.entries, map(len, candidates), strict=True))
        self.resets, self.reset_counts = self.pad(resets, dtype=torch.float32)
        weights = [config["weights"][name] for name in MOTION_KEYS + VELOCITY_KEYS]
        self.weights = self.tensor(np.array(weights, dtype=np.float32) / sum(weights))
        # Search only the candidate and history bounds for each reference.
        # The two slowest yaw clips need a full 248-frame window. Dense
        # padding to that size across all worlds would dominate GPU memory.
        shape_keys = [
            (1 << (length - 1).bit_length(), 1 << (len(ends) - 1).bit_length())
            for length, ends in zip(self.periods.values(), candidates, strict=True)
        ]
        self.search_shapes = sorted(set(shape_keys))
        self.search_groups = self.tensor([self.search_shapes.index(key) for key in shape_keys])
        self.search_batch = (
            torch.compile(self._search_batch, dynamic=True, fullgraph=True)
            if (compile_search)
            else self._search_batch
        )
        self.make_sampling()

    def tensor(self, data, **kwargs):
        return torch.as_tensor(data, device=self.device, **kwargs)

    def pad(self, rows, **kwargs):
        sizes = [len(row) for row in rows]
        width = max(sizes)
        values = np.stack(
            [
                np.pad(row, ((0, width - len(row)),) + ((0, 0),) * (row.ndim - 1), mode="edge")
                for row in rows
            ]
        )
        return self.tensor(values, **kwargs), self.tensor(sizes)

    def lookup(self, command):
        key = command_key(command)
        if key not in self.id_from_tick:
            raise KeyError(
                f"No qualified reference for command {tuple(value / 100 for value in key)}"
            )
        return self.id_from_tick[key]

    def coverage(self):
        result = {}
        for kind in CATEGORIES:
            keys = [key for key in self.entries if category(key) == kind]
            values = np.asarray(keys) / 100
            result[kind] = dict(
                count=len(keys),
                source=dict(Counter(self.entries[key][0]["source"]["type"] for key in keys)),
                range=np.stack((values.min(0), values.max(0))).tolist() if keys else None,
                positive=(values > 0).sum(0).tolist() if keys else [0] * 3,
                negative=(values < 0).sum(0).tolist() if keys else [0] * 3,
                low_speed_count=sum(0 < max(map(abs, key)) <= 10 for key in keys),
                periods=dict(Counter(self.periods[key] for key in keys if self.periodic[key])),
                max_candidates=max((self.candidate_sizes[key] for key in keys), default=0),
            )
        return result

    def make_sampling(self):
        keys = list(self.entries)

        def size(key):
            return max(map(abs, key))

        def direction(key):
            return tuple(np.sign(key))

        pools, weights = [], []
        self.category_probability = dict.fromkeys(CATEGORIES, 0.0)
        moving = {
            kind: [i for i, key in enumerate(keys) if category(key) == kind]
            for kind in CATEGORIES[:-1]
        }
        normalizer = sum(w for w, group in zip(CATEGORY_WEIGHTS, moving.values()) if group)
        if self.task == "omni" and not normalizer:
            raise ValueError("The omnibus task requires admitted moving references")
        for kind, requested in zip(CATEGORIES[:-1], CATEGORY_WEIGHTS):
            group = moving[kind]
            if not group:
                continue
            probability = 1.0 if self.task == "lateral" else 0.9 * requested / normalizer
            self.category_probability[kind] = probability
            directions = sorted({direction(keys[i]) for i in group})
            for sign in directions:
                bins = defaultdict(list)
                for i in group:
                    if direction(keys[i]) == sign:
                        magnitude = size(keys[i])
                        bins[0 if magnitude <= 10 else 1 if magnitude <= 20 else 2].append(i)
                tier_weights = (0.60, 0.25, 0.15)
                total = sum(tier_weights[tier] for tier in bins)
                for tier, pool in bins.items():
                    pools.append(np.asarray(pool))
                    weights.append(probability / len(directions) * tier_weights[tier] / total)
        if self.task == "omni":
            self.category_probability["standing"] = 0.10
            pools.append(np.asarray([self.stand_id]))
            weights.append(0.10)
        self.pools, self.pool_sizes = self.pad(pools)
        self.probability = self.tensor(weights, dtype=torch.float32)

        if self.task == "omni":
            alternatives, cdfs = [], []
            mass = np.zeros(len(keys))
            for pool, weight in zip(pools, weights, strict=True):
                mass[pool] += weight / len(pool)
            moving_ids = [i for group in moving.values() for i in group]
            for key in keys:
                kind = category(key)
                if key == STAND:
                    options = [moving_ids] * 4
                else:
                    group = moving[kind]
                    opposites = [
                        i for i in group if direction(keys[i]) == direction(tuple(-x for x in key))
                    ]
                    exact = self.id_from_tick.get(tuple(-x for x in key))
                    same = [i for i in group if direction(keys[i]) == direction(key)]
                    low = [i for i in same if size(keys[i]) * 1.5 <= size(key)]
                    high = [i for i in same if size(keys[i]) >= size(key) * 1.5]
                    speed_change = high if size(key) <= 10 else low
                    cross = [i for i in moving_ids if category(keys[i]) != kind]
                    options = [
                        [self.stand_id],
                        [exact] if exact is not None else opposites,
                        speed_change or low or high,
                        cross,
                    ]
                    options = [pool or [self.stand_id] for pool in options]
                for pool in options:
                    alternatives.append(np.asarray(pool))
                    cumulative = np.cumsum(mass[pool])
                    cdfs.append(cumulative / cumulative[-1])
            self.alternatives, _ = self.pad(alternatives)
            self.alternative_cdf, _ = self.pad(cdfs, dtype=torch.float32)

    def sample(self, count, rng):
        strata = torch.multinomial(self.probability, count, replacement=True, generator=rng)
        slots = (
            torch.rand(count, device=self.device, generator=rng) * self.pool_sizes[strata]
        ).long()
        return self.pools[strata, slots]

    def sample_switch(self, ids, rng):
        kind = torch.randint(4, ids.shape, device=self.device, generator=rng)
        row = ids * 4 + kind
        draw = torch.rand((*ids.shape, 1), device=self.device, generator=rng)
        slot = torch.searchsorted(self.alternative_cdf[row], draw, right=True).squeeze(-1)
        return self.alternatives[row, slot]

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

    def target_frames(self, ids, slots, lag):
        return (self.ends[ids, slots][..., None] - lag).clamp_min(0)

    def target_windows(self, ids, slots, lag=None):
        lag = self.lag if lag is None else lag
        return self.clips[ids[..., None], self.target_frames(ids, slots, lag)]

    def _search_batch(self, motion, ids, count, slots, lag):
        valid = lag < torch.minimum(count, self.lengths[ids])[:, None]
        target = self.target_windows(ids[:, None], slots[None], lag)
        cost = self._cost(
            motion[:, None],
            target,
            self.stats[ids, None, None],
            valid[:, None],
            (ids != self.stand_id)[:, None, None],
        )
        score = (cost * self.weights[:3]).sum(-1)
        return score.masked_fill(slots >= self.candidate_counts[ids, None], torch.inf).argmin(-1)

    @torch.no_grad()
    def search(self, motion, ids, count):
        phase = torch.zeros_like(ids)
        groups = self.search_groups[ids]
        for group, (history, candidates) in enumerate(self.search_shapes):
            if candidates == 1:
                continue
            rows = (groups == group).nonzero().flatten()
            if not len(rows):
                continue
            lag = self.lag[-history:]
            slots = torch.arange(min(candidates, self.ends.shape[1]), device=self.device)
            # Bound instantaneous work even if a batch concentrates on long clips.
            limit = max(1, 2_000_000 // (len(lag) * len(slots)))
            for lane in rows.split(limit):
                phase[lane] = self.search_batch(
                    motion[lane, -len(lag) :], ids[lane], count[lane], slots, lag
                )
        return phase

    def match(self, motion, ids, count):
        with torch.no_grad():
            phase = self.search(motion.detach(), ids, count)
        valid = self.lag < torch.minimum(count, self.lengths[ids])[:, None]
        selected = self.target_windows(ids, phase)
        # The discrete phase always sees the complete contiguous reference.
        # Only the differentiable cost takes the matched suffix.
        recent = (
            slice(-self.motion_reward_window, None) if self.motion_reward_window else slice(None)
        )
        args = (
            motion[:, recent],
            selected[:, recent],
            self.stats[ids, None],
            valid[:, recent],
            (ids != self.stand_id)[:, None],
        )
        # Store the selected window and recompute only the PyTorch loss math.
        # The complete motion history and HAD adjoint remain differentiable.
        costs = (
            checkpoint(self._cost, *args, use_reentrant=False, preserve_rng_state=False)
            if (self.task == "omni" and motion.requires_grad and torch.is_grad_enabled())
            else self._cost(*args)
        )
        return costs, selected, valid

    def _relative_cost(self, error, command, scale, floor):
        config = self.config
        scales, fine = config["huber_scales"], config["fine_weight"]
        absolute = dual_huber(error, scales[scale], fine)
        denominator = command.abs().clamp_min(floor)
        ratio = error.abs() / denominator
        knee = config["relative_tail_start"]
        excess = (ratio - knee).clamp_min(0.0)
        slope = (denominator / scales[scale][2]).clamp_max(1.0)
        tail = knee + slope * excess + (1.0 - slope) * excess / (1.0 + excess)
        relative = dual_huber(
            torch.where(ratio <= knee, ratio, tail), scales["relative_velocity"], fine
        )
        blend = config["velocity_relative_weight"] * (command.abs() / floor).clamp_max(1.0)
        return (1.0 - blend) * absolute, blend * relative

    def body_cost(self, state, command, error=None):
        error = body_twist(state) - command if error is None else error
        absolute, relative = self._relative_cost(
            error[:, :2],
            command[:, :2],
            "horizontal_velocity",
            self.config["linear_relative_floor"],
        )
        linear = (0.5 * absolute + relative).sum(-1)
        if self.task == "lateral":
            angular = dual_huber(
                error[:, 2], self.config["huber_scales"]["yaw_rate"], self.config["fine_weight"]
            )
        else:
            yaw = self._relative_cost(
                error[:, 2], command[:, 2], "yaw_rate", self.config["yaw_relative_floor"]
            )
            angular = yaw[0] + yaw[1]
        return torch.stack((linear, angular), -1)

    def reward(
        self,
        state,
        motion,
        ids,
        count,
        action,
        previous,
        default_q,
        limits,
        failed,
        *,
        velocity_error=None,
        report_full=False,
    ):
        motion_cost, selected, valid = self.match(motion, ids, count)
        cost = torch.cat(
            (motion_cost, self.body_cost(state, self.commands[ids], velocity_error)), -1
        )
        absolute_q = state[:, 10:22] + default_q
        violation = (limits[:, 0] - absolute_q).clamp_min(0) + (
            absolute_q - limits[:, 1]
        ).clamp_min(0)
        action_rate = (action - previous).square().sum(-1)
        soft_limits = violation.square().mean(-1)
        reward = (1 + (cost * self.weights).sum(-1)).reciprocal()
        reward = (
            reward
            - 0.001 * action_rate
            - 0.01 * soft_limits
            - self.config["failure_weight"] * failed
        )
        if report_full:
            with torch.no_grad():
                full_cost = motion_cost.detach()
                if self.motion_reward_window is not None:
                    full_cost = self._cost(
                        motion,
                        selected,
                        self.stats[ids, None],
                        valid,
                        (ids != self.stand_id)[:, None],
                    )
            return reward, cost, full_cost
        return reward, cost
