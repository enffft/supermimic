"""V9 reference-only body reward and finite-horizon joint trajectory objective."""

import numpy as np
import torch

from .motion_estimator import horizontal_velocity
from .training_acceleration import compile_kernel
from .reference_tracking import BASE_ANG, BASE_LIN, COMMAND, CONTACT, LEG_Q, WHEEL_QD, WHEEL_VALID, dual_huber
from .world_model import ANG_VEL, LEG_POS, WHEEL_VEL


WINDOW_LOSSES = ("leg_position", "leg_motion", "wheel_velocity")
PHASE_LOSS = "phase_invariant_huber"
MOTION_CRITIC_DIM = 23


def body_losses(state, reference, reference_error, config):
    """Fixed-envelope targets. Relative normalization applies only to the active axis."""
    velocity = torch.cat((horizontal_velocity(state), state[..., ANG_VEL][..., 2:3]), -1)
    target = (reference[..., COMMAND] if config.get("ideal_body_command", False) else
              torch.cat((reference[..., BASE_LIN][..., :2], reference[..., BASE_ANG][..., 2:3]), -1))
    error = velocity - target
    scales = config["huber_scales"]
    fine = config["fine_weight"]
    absolute = torch.cat((
        dual_huber(error[..., :2], scales["horizontal_velocity"], fine),
        dual_huber(error[..., 2:], scales["yaw_rate"], fine),
    ), -1)
    floor = error.new_tensor([config["linear_relative_floor"]] * 2 + [config["yaw_relative_floor"]])
    denominator = torch.maximum(target.abs(), floor)
    ratio = error.abs() / denominator
    knee = config["relative_tail_start"]
    excess = (ratio - knee).clamp_min(0.)
    units = error.new_tensor([scales["horizontal_velocity"][2]] * 2 + [scales["yaw_rate"][2]])
    tail_slope = (denominator / units).clamp_max(1.)
    # Near the target retain command-relative slopes. At gross errors the
    # derivative transitions continuously toward the absolute physical scale.
    # Both branches are unbounded, with positive far-field slope.
    tail = knee + tail_slope * excess + (1. - tail_slope) * excess / (1. + excess)
    relative = dual_huber(torch.where(ratio <= knee, ratio, tail), scales["relative_velocity"], fine)
    command_size = reference[..., COMMAND].abs()
    # Fade the relative contribution with the fixed start/stop envelope.
    # In particular, entering or leaving a zero-speed frame is continuous.
    blend = config["velocity_relative_weight"] * (command_size / floor).clamp_max(1.)
    axes = (1. - blend) * absolute + blend * relative
    # Average the two absolute drift terms. A commanded linear axis keeps
    # its full relative contribution instead of sharing it with an idle axis.
    linear_axes = .5 * (1. - blend[..., :2]) * absolute[..., :2] + blend[..., :2] * relative[..., :2]
    axes = torch.cat((linear_axes, axes[..., 2:]), -1)
    linear = linear_axes.sum(-1)
    translation = dual_huber(reference_error[..., :2], scales["translation"], fine)
    yaw = dual_huber(reference_error[..., 2], scales["yaw"], fine)
    return {
        "base_linear_velocity": linear,
        "base_angular_velocity": axes[..., 2],
        "se2_motion": (translation.sum(-1) + yaw) / 3.,
    }, axes


def motion_features(state):
    return torch.cat((state[..., LEG_POS], state[..., WHEEL_VEL]), -1)


def window_cost(prediction, target, time_weight, config, dt, normalizers=None, *,
                detach_predecessor=None, predecessor_override=None):
    """Discounted losses on [batch, ..., time, features], in reward-rate units."""
    per_step = motion_costs(prediction, target, time_weight > 0, config, dt, normalizers,
                            detach_predecessor=detach_predecessor, predecessor_override=predecessor_override)
    return torch.stack(((per_step[..., 0] * time_weight).sum(-1),
                        (per_step[..., 1:, 1] * time_weight[..., 1:]).sum(-1),
                        (per_step[..., 2] * time_weight).sum(-1)), -1)


def motion_costs(prediction, target, active, config, dt, normalizers=None, *,
                 detach_predecessor=None, predecessor_override=None):
    """Per-frame costs, with a change penalty only after a valid predecessor."""
    scales, fine = config["huber_scales"], config["fine_weight"]
    q_error = prediction[..., :12] - target[..., :12]
    # Zero-weight frames can be beyond the current physical episode. Prevent
    # their values from entering either the loss or neighboring differences.
    q_error = torch.where(active.unsqueeze(-1), q_error, 0.)
    leg = dual_huber(q_error, scales["leg_position"], fine).mean(-1)
    if detach_predecessor is None:
        changes = q_error.diff(dim=-2) / dt
    else:
        prior = q_error[..., :-1, :]
        prior_fixed = prior.detach()
        if predecessor_override is not None:
            prior_fixed = predecessor_override[..., :-1, :12] - target[..., :-1, :12]
            prior_fixed = torch.where(active[..., :-1, None], prior_fixed, 0.)
        prior = torch.where(detach_predecessor[1:, None], prior_fixed, prior)
        changes = (q_error[..., 1:, :] - prior) / dt
    rate = dual_huber(changes, scales["leg_motion"], fine).mean(-1)
    if normalizers is not None:
        position_scale, rate_scale, dynamic = normalizers
        normalized = config["motion_normalization"]
        relative_leg = dual_huber(q_error / position_scale, normalized["position_huber"], fine).mean(-1)
        relative_rate = dual_huber(changes / rate_scale, normalized["motion_huber"], fine).mean(-1)
        leg = torch.where(dynamic, leg.lerp(relative_leg, normalized["position_mix"]), leg)
        rate = torch.where(dynamic, rate.lerp(relative_rate, normalized["motion_mix"]), rate)
    wheel_error = torch.where(active.unsqueeze(-1), prediction[..., 12:16] - target[..., 12:16], 0.)
    wheel = dual_huber(wheel_error, scales["wheel_velocity"], fine)
    valid = target[..., 16:20]
    wheel = (wheel * valid).sum(-1) / valid.sum(-1).clamp_min(1.)
    rate = torch.nn.functional.pad(torch.where(active[..., 1:] & active[..., :-1], rate, 0.), (1, 0))
    return torch.stack((leg, rate, wheel), -1)


class PhaseWindows:
    """Search contiguous same-clip windows, optionally through a complete gait cycle."""

    def __init__(self, bank, config, dt, compile_search=False):
        self.config, self.dt = config, dt
        self.horizon = config["reference_horizon"]
        settings = config["phase_search"]
        self.radius = settings["radius_frames"]
        self.chunk = settings["candidate_chunk"]
        self.minimum_activity = settings["min_candidate_activity_fraction"]
        self.cycle_mode = settings.get("mode", "radius") == "cycle"
        self.continuity_radius = int(settings.get("continuity_radius_frames", 4))
        self.refine_radius = int(settings.get("refine_radius_frames", 7))
        if (self.horizon < 2 or not 0 < 2 * self.radius < self.horizon or self.chunk < 1
                or not 0. < self.minimum_activity <= 1.):
            raise ValueError("Invalid phase window search settings")
        self.lengths = bank.lengths
        self.features = torch.cat((bank.data[..., LEG_Q], bank.data[..., WHEEL_QD],
                                   bank.data[..., WHEEL_VALID]), -1).contiguous()
        self.frames = torch.arange(self.horizon, device=self.features.device)
        offsets = list(range(-self.radius, self.radius + 1))
        offsets.sort(key=abs)
        offsets.extend([0] * (-len(offsets) % self.chunk))
        self.shifts = torch.tensor(offsets, device=self.features.device)
        frame = torch.arange(self.features.shape[1], device=self.features.device)
        plateau = ((bank.data[..., COMMAND] - bank.commands[:, None]).abs().amax(-1) <= 1e-6)
        plateau &= (frame < bank.lengths[:, None]) & (bank.commands.abs().amax(-1, keepdim=True) > 1e-6)
        self.plateau = plateau
        stop = (frame + self.horizon).clamp_max(len(frame))
        prefix = torch.nn.functional.pad(plateau.long().cumsum(-1), (1, 0))
        self.plateau_windows = (prefix[:, stop] - prefix[:, frame]) == self.horizon
        motion = self.features[..., :12].diff(dim=1).abs().mean(-1)
        prefix = torch.nn.functional.pad(motion.cumsum(-1), (1, 0))
        self.activity = prefix[:, (stop - 1).clamp_min(0)] - prefix[:, frame]
        self.normalizers = None
        if "motion_normalization" in config:
            scales = config["motion_normalization"]
            if not scales["position_floor"] > 0 or not scales["motion_floor"] > 0:
                raise ValueError("Motion normalization floors must be positive")
            if not all(0 <= scales[name] <= 1 for name in ("position_mix", "motion_mix")):
                raise ValueError("Motion normalization mixtures must be in [0, 1]")
            q = self.features[..., :12]
            # Compute one physical scale per joint and clip, not per candidate.
            # A phase cannot manipulate its loss by selecting a large denominator.
            normal_q = .5 * (q.masked_fill(~plateau[..., None], -torch.inf).amax(1)
                             - q.masked_fill(~plateau[..., None], torch.inf).amin(1))
            difference = q.diff(dim=1).abs() / dt
            both_active = plateau[:, 1:] & plateau[:, :-1]
            active_count = both_active.sum(1, keepdim=True).clamp_min(1)
            normal_rate = ((difference.square() * both_active[..., None]).sum(1) / active_count).sqrt()
            dynamic = (bank.commands[:, 1:].abs().amax(-1) > 1e-6) & plateau.any(-1)
            self.normalizers = (normal_q.clamp_min(scales["position_floor"]),
                                normal_rate.clamp_min(scales["motion_floor"]), dynamic)
        if self.cycle_mode:
            self._prepare_cycles(bank, int(settings["cycle_candidates"]))
        self.search_cost = compile_kernel(self._search_cost) if compile_search else self._search_cost

    def _prepare_cycles(self, bank, count):
        if count < 4 or count % self.chunk or not 0 < self.continuity_radius <= self.refine_radius:
            raise ValueError("Cycle candidates must fill search chunks and support a positive continuity radius")
        occupancy = (bank.data[..., CONTACT].detach().cpu().numpy() > .5) @ np.array([1, 2, 4, 8])
        valid_windows = self.plateau_windows.detach().cpu().numpy()
        lengths = bank.lengths.detach().cpu().tolist()
        starts, periods, candidates = [], [], []
        for mode, legal, length in zip(occupancy, valid_windows, lengths):
            mode = mode[:length]
            changes = np.r_[0, np.flatnonzero(np.diff(mode)) + 1, length]
            events = [(int(a), int(mode[a])) for a, b in zip(changes[:-1], changes[1:])
                      if mode[a] in (6, 9) and b-a >= 2 and legal[a]]
            cycles = [(a, c-a) for (a, u), (_, v), (c, w) in zip(events, events[1:], events[2:])
                      if u == w and u != v and legal[a:c].all()]
            if cycles:
                typical = np.median([period for _, period in cycles])
                start, period = min(cycles, key=lambda row: abs(row[1]-typical))
            else:
                start, period = 0, 0
            starts.append(start)
            periods.append(period)
            candidates.append((start + np.arange(count) * period // count).tolist())
        def device_tensor(values):
            return torch.as_tensor(values, device=self.features.device, dtype=torch.long)
        self.cycle_start = device_tensor(starts)
        self.cycle_period = device_tensor(periods)
        self.cycle_candidates = device_tensor(candidates)
        self.cycle_period.masked_fill_(self.activity.gather(1, self.cycle_candidates).amax(-1) <= 1e-6, 0)
        nearby = list(range(-self.refine_radius, self.refine_radius + 1))
        self.cycle_near = device_tensor(nearby + [0] * (-len(nearby) % self.chunk))

    def project(self, ids, phase, steps):
        start = self.cycle_start[ids]
        period = self.cycle_period[ids].clamp_min(1)
        return start + (phase - start + steps).remainder(period)

    def scales(self, ids, multiple=False):
        if self.normalizers is None:
            return None
        q, rate, dynamic = self.normalizers
        if multiple:
            return q[ids, None, None], rate[ids, None, None], dynamic[ids, None, None]
        return q[ids, None], rate[ids, None], dynamic[ids, None]

    def targets(self, ids, starts):
        index = starts.unsqueeze(-1) + self.frames
        limit = self.lengths[ids] - 1
        while limit.ndim < index.ndim:
            limit = limit.unsqueeze(-1)
            ids = ids.unsqueeze(-1)
        return self.features[ids, index.clamp_min(0).minimum(limit)]

    @torch.no_grad()
    def causal_targets(self, ids, frames, hint, *, steps=None):
        """Use only the Replay hint for the first successor and advance from there."""
        offsets = torch.arange((self.horizon if steps is None else steps) + 1, device=ids.device)
        scheduled = (frames[:, None] + offsets).clamp_min(0).minimum(self.lengths[ids, None] - 1)
        start = self.cycle_start[ids, None]
        period = self.cycle_period[ids, None]
        from_history = (hint[:, None] >= start) & (hint[:, None] < start + period)
        valid_cycle = from_history & self.plateau[ids[:, None], scheduled]
        projected = self.project(ids[:, None], hint[:, None], offsets - 1)
        index = torch.where(valid_cycle, projected, scheduled)
        target = self.features[ids[:, None], index]
        angle = (index - start) * (2 * torch.pi) / period.clamp_min(1)
        phase = torch.stack((angle.sin(), angle.cos()), -1).masked_fill(~valid_cycle[..., None], 0.)
        condition = torch.cat((target, phase, valid_cycle[..., None]), -1)
        return target, condition

    def _search_cost(self, prediction, ids, starts, time_weight):
        return window_cost(prediction[:, None], self.targets(ids, starts),
                           time_weight[:, None], self.config, self.dt, self.scales(ids, multiple=True))

    @torch.no_grad()
    def choose(self, prediction, ids, anchors, time_weight, hint=None):
        # Only complete plateau windows search. Starts/stops, standing, short
        # tails and incomplete clips use the scheduled window and validity mask.
        anchors = anchors.clamp_min(0).minimum(self.lengths[ids] - 1)
        can_shift = self.plateau_windows[ids, anchors] & (time_weight > 0).all(-1)
        anchor_activity = self.activity[ids, anchors]
        weights = prediction.new_tensor([self.config["weights"][name] for name in WINDOW_LOSSES])
        best = (window_cost(prediction, self.targets(ids, anchors), time_weight, self.config, self.dt, self.scales(ids))
                * weights).sum(-1)
        matched = anchors
        required = self.minimum_activity * anchor_activity
        starts_list = anchors[:, None] + self.shifts
        if self.cycle_mode:
            cyclic = can_shift & (self.cycle_period[ids] > 0)
            near = anchors.new_full(anchors.shape, -1) if hint is None else hint
            period = self.cycle_period[ids].clamp_min(1)
            required = torch.where(cyclic, 0., required)
            continuous = cyclic & (near >= 0)
            cycle_starts = self.cycle_candidates[ids]
            cycle_count = cycle_starts.shape[-1]
            pad = max(0, cycle_count - starts_list.shape[-1])
            starts_list = torch.nn.functional.pad(starts_list, (0, pad), mode="replicate")[:, :cycle_count]
            starts_list = torch.where(cyclic[:, None], cycle_starts, starts_list)
            best = torch.where(cyclic, torch.inf, best)

        def update(starts, prior, selected, active):
            indices = starts.clamp_min(0).minimum(self.lengths[ids, None] - 1)
            eligible = active[:, None] & (indices == starts) & self.plateau_windows[ids[:, None], indices]
            eligible &= self.activity[ids[:, None], indices] + 1e-6 >= required[:, None]
            if self.cycle_mode:
                gap = (indices - near[:, None]).remainder(period[:, None])
                gap = torch.minimum(gap, period[:, None]-gap)
                eligible &= ~continuous[:, None] | (gap <= self.continuity_radius)
            loss = (self.search_cost(prediction, ids, indices, time_weight) * weights).sum(-1)
            score, index = loss.masked_fill(~eligible, torch.inf).min(-1)
            candidate = indices.gather(-1, index[:, None]).squeeze(-1)
            tie = torch.where(continuous, near, matched) if self.cycle_mode else anchors
            better = torch.isfinite(score) & (
                (score < prior) | ((score == prior) & ((candidate-tie).abs() < (selected-tie).abs())))
            return torch.where(better, score, prior), torch.where(better, candidate, selected)

        for starts in starts_list.split(self.chunk, dim=-1):
            best, matched = update(starts, best, matched, can_shift)
        if self.cycle_mode:
            # Refine the coarse search off the attached reference clock. A
            # tracked clip advances the previous phase even through a long
            # valid four-wheel hold.
            center = torch.where(continuous, near, matched)
            fine = self.project(ids[:, None], center[:, None], self.cycle_near)
            for starts in fine.split(self.chunk, dim=-1):
                best, matched = update(starts, best, matched, cyclic)
        return matched

    def loss(self, prediction, ids, anchors, time_weight, hint=None, **cost_options):
        phase = self.choose(prediction.detach(), ids, anchors, time_weight, hint)
        terms = window_cost(prediction, self.targets(ids, phase), time_weight, self.config, self.dt,
                            self.scales(ids), **cost_options)
        return terms, phase


class PhysicalPhaseWindows:
    """Score real H32 blocks with the same auxiliary objective as imagination."""

    def __init__(self, matcher, num_envs, gamma, max_batch):
        self.matcher = matcher
        self.max_batch = max_batch
        self.prediction = matcher.features.new_empty((num_envs, matcher.horizon, 16))
        self.valid = torch.empty(self.prediction.shape[:2], dtype=torch.bool, device=self.prediction.device)
        self.totals = self.prediction.new_zeros(6)
        self.discount = gamma ** matcher.frames
        self.count = 0
        self.last_phase = torch.full((num_envs,), -1, dtype=torch.long, device=self.prediction.device)
        self.last_ids = self.last_phase.clone()
        self.next_anchor = self.last_phase.clone()

    def hint(self, ids, starts):
        offset = starts - self.next_anchor
        same = (self.last_ids == ids) & (self.last_phase >= 0) & (offset >= 0) & (offset < self.matcher.horizon)
        phase = self.matcher.project(ids, self.last_phase, self.matcher.horizon + offset)
        return torch.where(same, phase, -1)

    @torch.no_grad()
    def append(self, state, ids, frame, valid):
        if self.matcher.cycle_mode:
            # A same-command autoreset can land near the old phase's frame
            # range under RSI. Discard the hint on the reset tick itself.
            self.last_phase.masked_fill_(~valid, -1)
        if self.count == 0:
            self.ids = ids
            self.anchors = frame + 1
        self.prediction[:, self.count] = motion_features(state)
        self.valid[:, self.count] = valid
        self.count += 1
        if self.count != self.matcher.horizon:
            return
        # An autoreset cuts the original window. Never score the new clip's observations.
        time_weight = self.discount * self.valid.cumprod(-1)
        hint = self.hint(self.ids, self.anchors) if self.matcher.cycle_mode else None
        if hint is not None:
            self.last_ids.copy_(self.ids)
            self.next_anchor.copy_(self.anchors + self.matcher.horizon)
        for start in range(0, len(ids), self.max_batch):
            part = slice(start, start + self.max_batch)
            terms, phase = self.matcher.loss(self.prediction[part], self.ids[part],
                                             self.anchors[part], time_weight[part],
                                             None if hint is None else hint[part])
            if hint is not None:
                selected = self.ids[part]
                cycle_start = self.matcher.cycle_start[selected]
                in_cycle = (phase >= cycle_start) & (phase < cycle_start + self.matcher.cycle_period[selected])
                self.last_phase[part] = torch.where(in_cycle & self.valid[part].all(-1), phase, -1)
            self.totals[:3] += terms.sum(0)
            self.totals[3] += time_weight[part].sum()
            self.totals[4] += ((phase - self.anchors[part]).abs() * self.valid[part, 0]).sum()
            self.totals[5] += self.valid[part, 0].sum()
        self.count = 0

    def report(self):
        terms = (self.totals[:3] / self.totals[3].clamp_min(1.)).tolist()
        row = {
            "physical_windows": int(self.totals[5]),
            "weighted_frames": float(self.totals[3]),
            "mean_abs_shift_frames": float(self.totals[4] / self.totals[5].clamp_min(1.)),
            "unweighted_loss": dict(zip(WINDOW_LOSSES, terms)),
            "weighted_contribution": {name: -self.matcher.config["weights"][name] * loss
                                      for name, loss in zip(WINDOW_LOSSES, terms)},
        }
        self.totals.zero_()
        return row
