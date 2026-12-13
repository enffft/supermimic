"""Standalone actor and critic for the Mani RSI bracing experiment."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from torch import nn

from .dual_head_ppo import intermediate_layers, observation_scale


class IndependentManiActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, initial_action, initial_std):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        # The task tensor also contains task flags and geometry. Only use its command.
        self.mlp = nn.Sequential(
            observation_scale(258),
            *intermediate_layers(258, 2048, 1024, 512, 256),
            nn.Linear(256, output_dim),
        )
        with torch.no_grad():
            nn.init.uniform_(self.mlp[-1].weight, -1e-3, 1e-3)
            self.mlp[-1].bias.copy_(torch.tensor(initial_action).atanh())
        self.log_std_mani = nn.Parameter(torch.tensor(initial_std).log())
        self.distribution = HeteroscedasticGaussianDistribution(
            output_dim, std_type="log", std_range=(0.005, 1.0)
        )

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        features = torch.cat((obs["proprio"], obs["task"][..., :3], obs["mani_geometry"]), -1)
        mean = self.mlp(features).tanh()
        if stochastic_output:
            self.distribution.update(torch.stack((mean, self.log_std_mani.expand_as(mean)), dim=-2))
            return self.distribution.sample()
        return mean

    def exploration_std(self):
        return self.log_std_mani.clamp(*self.distribution.log_std_range).exp()


class IndependentManiCritic(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,))
        self.mlp = nn.Sequential(
            observation_scale(self.obs_dim),
            *intermediate_layers(self.obs_dim, 512, 256, 128),
            nn.Linear(128, output_dim),
        )
