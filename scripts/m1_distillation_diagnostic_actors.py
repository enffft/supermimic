"""Non-deployable diagnostic comparator with the same 790D condition."""

from copy import deepcopy

import torch
from torch import nn

from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.world_model.dynamics import MLP


class DirectStudent(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.decoder = deepcopy(initial.decoder)
        self.contract = initial.contract
        # Prior has about 0.59M trainable parameters. This head has about 0.62M.
        self.encoder = MLP(790, (576, 256, 128), 23, last_gain=.035)

    def forward(self, history, task, command):
        condition = shared_condition_features(self.decoder, history, task, command)
        raw = self.encoder(condition)
        return raw.new_zeros((*raw.shape[:-1], 64)), self.decoder.motion(raw), raw
