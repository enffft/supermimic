"""Observational counts of physical gait states and sampling provenance."""

import torch

# Eight stages per target, in tracking_rsi.PHASES order. Bin 32 is missing provenance.
UNKNOWN = 32


def stage_key(target, phase, task, command):
    spin = (command[:, 2].abs() >= .10) & (command[:, :2].norm(dim=-1) < .05)
    carried = task[:, 3] > .5
    phase = torch.where(phase == 1, 0, torch.where(phase == 5, 4, phase))
    phase = torch.where(spin & (phase != 7), torch.where(carried, 5, 1), phase)
    return torch.where((target >= 0) & (target < 4) & (phase >= 0), target * 8 + phase, UNKNOWN)


class GaitCoverage:
    def __init__(self, layouts):
        self.layouts = layouts
        self.seen = {}

    def count(self, name, key, clip):
        if name not in self.seen:
            self.seen[name] = torch.zeros(UNKNOWN + 1, self.layouts, dtype=torch.bool)
        known = (key != UNKNOWN) & (clip >= 0)
        self.seen[name][key[known], clip[known]] = True
        return key.bincount(minlength=UNKNOWN + 1).tolist()

    def layout_counts(self):
        return {name: group.sum(1).tolist() for name, group in self.seen.items()}
