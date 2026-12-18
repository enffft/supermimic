"""Pure torch optimizer guard tests; no simulator or RSL-RL required."""
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn

from supermimic.push_elevator.contact_tracker.health import guarded_update


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def distribution_parameters(self, obs):
        mean = self.bias.expand_as(obs)
        return mean, torch.full_like(mean, 0.03)

    def get_kl_divergence(self, old, new):
        return torch.distributions.kl_divergence(
            torch.distributions.Normal(*old), torch.distributions.Normal(*new)
        ).sum(-1)


class FakeAlgorithm:
    def __init__(self, catastrophic=False):
        self.actor = Actor()
        self.critic = nn.Linear(1, 1)
        self.optimizer = torch.optim.Adam(
            [*self.actor.parameters(), *self.critic.parameters()], lr=1e-4
        )
        self.learning_rate = 1e-4
        self.storage = SimpleNamespace(clear=lambda: None)
        self.catastrophic = catastrophic

    def save(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict())

    def load(self, state, _, strict):
        self.actor.load_state_dict(state["actor"], strict=strict)
        self.critic.load_state_dict(state["critic"], strict=strict)
        self.optimizer.load_state_dict(state["optimizer"])
        self.learning_rate = self.optimizer.param_groups[0]["lr"]

    def update(self):
        for _ in range(3):
            self.learning_rate = 0.01
            self.optimizer.param_groups[0]["lr"] = self.learning_rate
            self.optimizer.zero_grad()
            (-self.actor.bias.sum() + self.critic(torch.ones(1, 1)).sum()).backward()
            self.optimizer.step()
            if self.catastrophic:
                # Simulate a bad Adam step that is finite but destroys the policy.
                with torch.no_grad():
                    self.actor.bias.fill_(1.0)
        return {"value": 0.0}


def test_lr_is_capped_before_every_step():
    alg = FakeAlgorithm()
    probe = torch.zeros(8, 1)
    old = tuple(x.detach().clone() for x in alg.actor.distribution_parameters(probe))
    losses, stats = guarded_update(alg, probe, old, max_lr=1e-4, mean_limit=0.5, max_limit=10)
    assert losses is not None and stats["ppo/rejected_update"] == 0
    assert stats["ppo/attempted_minibatches"] == 3
    assert stats["ppo/actual_lr_max"] == 1e-4
    assert alg.learning_rate == alg.optimizer.param_groups[0]["lr"] == 1e-4


def test_finite_catastrophic_update_restores_both_models_and_adam():
    alg = FakeAlgorithm()
    probe = torch.zeros(8, 1)
    old = tuple(x.detach().clone() for x in alg.actor.distribution_parameters(probe))
    guarded_update(alg, probe, old, max_lr=1e-4, mean_limit=0.5, max_limit=10)
    old = tuple(x.detach().clone() for x in alg.actor.distribution_parameters(probe))
    saved = deepcopy(alg.save())
    alg.catastrophic = True
    losses, stats = guarded_update(alg, probe, old, max_lr=1e-4, mean_limit=0.5, max_limit=10)
    assert losses is None and stats["ppo/rejected_update"] == 1
    assert stats["ppo/attempted_minibatches"] == 2
    for model in ("actor", "critic"):
        for key, value in alg.save()[model].items():
            torch.testing.assert_close(value, saved[model][key], atol=0, rtol=0)
    for key, state in alg.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, saved["optimizer"]["state"][key][name], atol=0, rtol=0)
