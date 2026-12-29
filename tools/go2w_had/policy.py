"""Go2W's five observable frames and two feed-forward SHAC networks."""

import torch
from torch import nn

HISTORY = 5
FRAME = 53


def actor_frame(state, action, command, bias):
    return torch.cat(
        (
            state[:, 7:10],
            state[:, 1:4],
            state[:, 10:22] + bias,
            state[:, 22:34] * 0.05,
            state[:, 34:38] * 0.05,
            action,
            command,
        ),
        -1,
    )


def append(history, frame):
    return torch.cat((history[:, 1:], frame[:, None]), dim=1)


def mlp(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(HISTORY * FRAME, (512, 256, 128), 16)
        nn.init.uniform_(self.net[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, history, noise=0.0):
        return (self.net(history.flatten(1)) + noise).tanh()


class Critic(nn.Module):
    def __init__(self, motion_history, scheduled=False):
        super().__init__()
        # Actor history, canonical 38D state, scaled motion window, valid
        # sample count, and time until the scheduled zero command.
        # Scheduled command and time to switch are available to the Critic.
        inputs = HISTORY * FRAME + 38 + 16 * motion_history + 2 + 4 * scheduled
        self.net = mlp(inputs, (256, 128, 64), 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observation):
        return self.net(observation).squeeze(-1)
