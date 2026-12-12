"""Pre-tanh exploration for real M1 collection lanes."""

from math import sqrt

import torch


class ExplorationNoise:
    def __init__(self, config, bank=None):
        self.std = config.std
        self.scale = config.std
        if config.action_std:
            leg, wheel, arm, jaw = config.action_std
            self.scale = bank.frames.new_full((23,), leg)
            self.scale[bank.wheels] = wheel
            self.scale[bank.arms] = arm
            self.scale[-1] = jaw
        self.enabled = any(config.action_std) if config.action_std else bool(config.std)
        self.rho = config.rho if config.mode == "ar1" else 0.
        self.innovation_std = self.scale * sqrt(1. - self.rho**2)
        self.state = self.valid = None

    def sample(self, mean):
        if not self.enabled:
            return torch.zeros_like(mean)
        # The CPU Torch RNG is restored by the learner. With no live lanes on
        # resume, the first draw initializes each new episode at stationarity.
        innovation = torch.randn_like(mean)
        if self.state is None or not self.rho:
            self.state = self.scale * innovation
        else:
            self.state = self.rho * self.state + self.innovation_std * innovation
        self.valid = torch.ones_like(mean[:, 0], dtype=torch.bool)
        return self.state

    def reset(self, ids):
        if self.state is None:
            return
        self.valid[ids] = False
        if self.rho:
            initial = self.scale * torch.randn_like(self.state[ids])
            self.state = self.state.index_copy(0, ids, initial)


def exploration_metrics(samples, done, previous, previous_valid):
    if not samples:
        return dict(exploration_noise_std=0., exploration_noise_rms=0., exploration_noise_lag1_corr=0.,
                    exploration_noise_lag1_pairs=0)
    noise = torch.stack(samples)
    before = torch.cat((torch.zeros_like(noise[:1]) if previous is None else previous[None], noise[:-1]))
    valid = torch.cat((torch.zeros_like(done[:1]) if previous_valid is None else previous_valid[None], ~done[:-1]))
    x, y = before[valid].flatten(), noise[valid].flatten()
    if x.numel():
        x, y = x - x.mean(), y - y.mean()
        corr = float(x.dot(y) / (x.norm() * y.norm()).clamp_min(torch.finfo(x.dtype).tiny))
    else:
        corr = 0.
    return dict(exploration_noise_std=float(noise.std(unbiased=False)), exploration_noise_rms=float(noise.square().mean().sqrt()),
                exploration_noise_lag1_corr=corr, exploration_noise_lag1_pairs=x.numel())
