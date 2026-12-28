"""V9 reference-only body reward and finite-horizon joint trajectory objective."""

import torch

from .motion_estimator import horizontal_velocity
from .training_acceleration import compile_kernel
from .reference_tracking import BASE_ANG, BASE_LIN, COMMAND, LEG_Q, WHEEL_QD, WHEEL_VALID, dual_huber
from .world_model import ANG_VEL, LEG_POS, WHEEL_VEL


WINDOW_LOSSES = ("leg_position", "leg_motion", "wheel_velocity")
PHASE_LOSS = "phase_invariant_huber"


def body_losses(state, reference, reference_error, config):
    """Fixed-envelope targets. Relative normalization applies only to the active axis."""
    velocity = torch.cat((horizontal_velocity(state), state[..., ANG_VEL][..., 2:3]), -1)
    target = torch.cat((reference[..., BASE_LIN][..., :2], reference[..., BASE_ANG][..., 2:3]), -1)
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


def window_cost(prediction, target, time_weight, config, dt):
    """Discounted losses on [batch, ..., time, features], in reward-rate units."""
    scales, fine = config["huber_scales"], config["fine_weight"]
    q_error = prediction[..., :12] - target[..., :12]
    # Zero-weight frames can be beyond the current physical episode. Prevent
    # their values from entering either the loss or neighboring differences.
    active = time_weight > 0
    q_error = torch.where(active.unsqueeze(-1), q_error, 0.)
    leg = dual_huber(q_error, scales["leg_position"], fine).mean(-1)
    rate_weight = time_weight[..., 1:] * active[..., :-1]
    rate = dual_huber(q_error.diff(dim=-2) / dt, scales["leg_motion"], fine).mean(-1)
    wheel_error = torch.where(active.unsqueeze(-1), prediction[..., 12:16] - target[..., 12:16], 0.)
    wheel = dual_huber(wheel_error, scales["wheel_velocity"], fine)
    valid = target[..., 16:20]
    wheel = (wheel * valid).sum(-1) / valid.sum(-1).clamp_min(1.)
    return torch.stack(((leg * time_weight).sum(-1), (rate * rate_weight).sum(-1),
                        (wheel * time_weight).sum(-1)), -1)


class PhaseWindows:
    """Search contiguous, same-clip plateau windows within a bounded shift."""

    def __init__(self, bank, config, dt, compile_search=False):
        self.config, self.dt = config, dt
        self.horizon = config["reference_horizon"]
        settings = config["phase_search"]
        self.radius = settings["radius_frames"]
        self.chunk = settings["candidate_chunk"]
        self.minimum_activity = settings["min_candidate_activity_fraction"]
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
        stop = (frame + self.horizon).clamp_max(len(frame))
        prefix = torch.nn.functional.pad(plateau.long().cumsum(-1), (1, 0))
        self.plateau_windows = (prefix[:, stop] - prefix[:, frame]) == self.horizon
        motion = self.features[..., :12].diff(dim=1).abs().mean(-1)
        prefix = torch.nn.functional.pad(motion.cumsum(-1), (1, 0))
        self.activity = prefix[:, (stop - 1).clamp_min(0)] - prefix[:, frame]
        self.search_cost = compile_kernel(self._search_cost) if compile_search else self._search_cost

    def targets(self, ids, starts):
        index = starts.unsqueeze(-1) + self.frames
        limit = self.lengths[ids] - 1
        while limit.ndim < index.ndim:
            limit = limit.unsqueeze(-1)
            ids = ids.unsqueeze(-1)
        return self.features[ids, index.clamp_min(0).minimum(limit)]

    def _search_cost(self, prediction, ids, starts, time_weight):
        return window_cost(prediction[:, None], self.targets(ids, starts),
                           time_weight[:, None], self.config, self.dt)

    @torch.no_grad()
    def choose(self, prediction, ids, anchors, time_weight):
        # Only complete plateau windows search. Starts/stops, standing, short
        # tails and incomplete clips use the scheduled window and validity mask.
        anchors = anchors.clamp_min(0).minimum(self.lengths[ids] - 1)
        can_shift = self.plateau_windows[ids, anchors] & (time_weight > 0).all(-1)
        anchor_activity = self.activity[ids, anchors]
        weights = prediction.new_tensor([self.config["weights"][name] for name in WINDOW_LOSSES])
        best = (window_cost(prediction, self.targets(ids, anchors), time_weight, self.config, self.dt)
                * weights).sum(-1)
        matched = anchors
        for offsets in self.shifts.split(self.chunk):
            starts = anchors[:, None] + offsets
            indices = starts.clamp_min(0).minimum(self.lengths[ids, None] - 1)
            eligible = can_shift[:, None] & (indices == starts) & self.plateau_windows[ids[:, None], indices]
            # Sparse gait references may remain supported for seconds. During
            # scheduled movement opportunities, search only windows with
            # comparable joint travel. The scheduled candidate is always legal.
            eligible &= self.activity[ids[:, None], indices] + 1e-6 >= self.minimum_activity * anchor_activity[:, None]
            loss = (self.search_cost(prediction, ids, indices, time_weight) * weights).sum(-1)
            score, index = loss.masked_fill(~eligible, torch.inf).min(-1)
            candidate = indices.gather(-1, index[:, None]).squeeze(-1)
            # Equal losses favor smallest change from the scheduled start.
            better = (score < best) | ((score == best) & ((candidate - anchors).abs() < (matched - anchors).abs()))
            best = torch.where(better, score, best)
            matched = torch.where(better, candidate, matched)
        return matched

    def loss(self, prediction, ids, anchors, time_weight):
        phase = self.choose(prediction.detach(), ids, anchors, time_weight)
        terms = window_cost(prediction, self.targets(ids, phase), time_weight, self.config, self.dt)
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

    @torch.no_grad()
    def append(self, state, ids, frame, valid):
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
        for start in range(0, len(ids), self.max_batch):
            part = slice(start, start + self.max_batch)
            terms, phase = self.matcher.loss(self.prediction[part], self.ids[part],
                                             self.anchors[part], time_weight[part])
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
