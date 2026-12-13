"""M1 motion-residual plus total-feed-forward Teacher architecture.

This model is versioned separately from ``CommandTeacher`` so existing v3
checkpoints keep their original 352D critic input and 23D actor semantics.
"""

from __future__ import annotations

import torch
from torch import nn

from supermimic.sugarv2.ball_teacher import ACTIONS, GOAL_SIZE
from supermimic.sugarv2.dynamic_reference import CONTEXT_SIZE, CRITIC_TASK_FEATURES, OBS_SIZE
from supermimic.world_model.dynamics import MLP


PRIOR_FEATURES = 46
DUAL_FEATURES = CONTEXT_SIZE + GOAL_SIZE + PRIOR_FEATURES
DUAL_CRITIC_INPUT = OBS_SIZE + 4 + 3 + GOAL_SIZE + PRIOR_FEATURES
TORQUE_DIM = 18
DUAL_CHECKPOINT_SCHEMA = "m1_dynamic_dual_total_ff_v2"


class DualHeadTeacher(nn.Module):
    """Shared future encoder and trunk with independent 23D/18D output heads."""

    def __init__(self, *, standing_residual=False):
        super().__init__()
        self.encoder = MLP(GOAL_SIZE, (192, 128), 64)
        self.trunk = nn.Sequential(
            nn.Linear(CONTEXT_SIZE + 64 + PRIOR_FEATURES, 256), nn.SiLU(),
            nn.Linear(256, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU(),
        )
        self.action_head = nn.Linear(128, ACTIONS)
        self.torque_head = nn.Linear(128, TORQUE_DIM)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)
        if standing_residual:
            nn.init.zeros_(self.torque_head.weight)
        else:
            nn.init.orthogonal_(self.torque_head.weight, gain=0.01)
        nn.init.zeros_(self.torque_head.bias)

    def forward(self, observation, goal, command, future, prior_features):
        if observation.shape[-1] != OBS_SIZE or goal.shape[-1] != 4 or command.shape[-1] != 3:
            raise ValueError("DualHeadTeacher received an incompatible legacy condition")
        if future.shape[-1] != GOAL_SIZE or prior_features.shape[-1] != PRIOR_FEATURES:
            raise ValueError("DualHeadTeacher requires 252D future and 46D prior features")
        latent = self.encoder(future).tanh()
        context = torch.cat((observation, goal, command, latent, prior_features), dim=-1)
        shared = self.trunk(context)
        return self.action_head(shared), self.torque_head(shared)


class DualHeadCritic(nn.Module):
    """Value network over the 398D dual-head state/reference features."""

    def __init__(self, *, task_conditioned=False):
        super().__init__()
        self.task_conditioned = task_conditioned
        self.input_size = DUAL_CRITIC_INPUT + (CRITIC_TASK_FEATURES if task_conditioned else 0)
        self.network = MLP(self.input_size, (256, 192, 128), 1)

    def forward(self, features):
        if features.shape[-1] != self.input_size:
            raise ValueError(f"DualHeadCritic expected {self.input_size}D input, got {features.shape[-1]}")
        return self.network(features)


def configure_trainable_heads(model: DualHeadTeacher, *, action: bool, torque: bool, backbone: bool = False):
    """Freeze shared features by default for the first E0/E1/E2 comparisons."""
    for parameter in model.parameters():
        parameter.requires_grad_(backbone)
    for parameter in model.action_head.parameters():
        parameter.requires_grad_(action)
    for parameter in model.torque_head.parameters():
        parameter.requires_grad_(torque)
