import numpy as np
import pytest
import torch

from supermimic.sugarv2.contact_dynamics import ContactQPConfig, _ContactQP, support_weights
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.dynamic_ppo import PPOConfig, sample_action
from supermimic.sugarv2.dynamic_reference import CONTEXT_SIZE, GOAL_SIZE, CommandTeacher


def test_contact_load_ramps_and_keeps_swing_force_zero():
    pytest.importorskip("osqp")
    mask = np.ones((16, 4), dtype=bool)
    mask[5:8, 0] = False
    alpha = support_weights(mask, 5)
    assert np.all(alpha[5:8, 0] == 0.)
    assert 0 < alpha[4, 0] < alpha[3, 0] < alpha[0, 0]
    assert 0 < alpha[8, 0] < alpha[9, 0] < alpha[-1, 0]
    jac = np.zeros((30, 12))
    jac[:3] = np.tile(np.eye(3), 4)
    jac[6, 0] = 1.
    demand = np.zeros(30)
    demand[:3] = [24., 0., 130.]
    solver = _ContactQP([.65] * 4, 180., ContactQPConfig())
    low, high = np.full(24, -20.), np.full(24, 20.)
    force, status = solver.solve(jac, demand, alpha[5], low, high)
    force = force.reshape(4, 3)
    assert status == "solved"
    np.testing.assert_array_equal(force[0], 0.)
    assert np.all(np.abs(force[:, :2]).sum(1) <= .65 * force[:, 2] + .01)
    assert sum(force[:, 2]) == pytest.approx(130., rel=.01)
    assert sum(force[:, 0]) == pytest.approx(24., rel=.01)

    demand[6] = 200.
    _, status = solver.solve(jac, demand, alpha[5], low, high)
    assert "infeasible" in status


def test_zero_actor_logits_and_raw_gaussian_likelihood():
    actor = CommandTeacher(zero_residual=True)
    mean = actor(torch.randn(4, CONTEXT_SIZE - 7), torch.randn(4, 4),
                 torch.randn(4, 3), torch.randn(4, GOAL_SIZE))
    assert torch.count_nonzero(mean) == 0
    std = PPOConfig().exploration("cpu")
    raw, old_logp = sample_action(mean, std, torch.Generator().manual_seed(89))
    torch.testing.assert_close(old_logp, torch.distributions.Normal(mean, std).log_prob(raw).sum(-1))
    assert not torch.equal(raw, raw.tanh())


def test_real_gae_includes_next_target_and_cuts_reset_rows():
    values = torch.tensor([[0., 2.], [3., 100.], [4., 90.]])
    rewards = torch.tensor([[15., -15.], [1., 0.], [2., 0.]])
    done = torch.tensor([[False, True], [False, True], [False, True]])
    bootstrap = torch.tensor([5., 1000.])
    # First row switches target on the +15 transition. Second row resets.
    gae = advantages(rewards, values, done, bootstrap, gamma=.9, gae_lambda=1.)
    expected = torch.tensor([15. + .9 * (1. + .9 * (2. + .9 * 5.)), -17.])
    torch.testing.assert_close(gae[0], expected)
