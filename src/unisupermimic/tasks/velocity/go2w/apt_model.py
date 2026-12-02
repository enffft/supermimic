"""Three-frame variational motion encoder and the deployable torque decoder."""

import torch
from torch import nn

STATE_DIM = 58
LATENT_DIM = 16
FRAMES = 3


class MotionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(STATE_DIM, 128)
        self.position = nn.Parameter(torch.empty(FRAMES, 128))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0.0, batch_first=True, activation="gelu", norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )
        self.posterior = nn.Linear(128, 2 * LATENT_DIM)

    def forward(self, states):
        tokens = self.transformer(self.input(states) + self.position)
        mean, logvar = self.posterior(tokens.mean(dim=1)).chunk(2, dim=-1)
        return mean, logvar.clamp(-12.0, 8.0)


class MotionVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MotionEncoder()
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, FRAMES * STATE_DIM),
        )

    def forward(self, states, sample):
        mean, logvar = self.encoder(states)
        latent = mean + (logvar * 0.5).exp() * torch.randn_like(mean) if sample else mean
        return self.decoder(latent).reshape(-1, FRAMES, STATE_DIM), mean, logvar


class TorqueDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 16),
        )

    def forward(self, latent):
        return self.layers(latent)
