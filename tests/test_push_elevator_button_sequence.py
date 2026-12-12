"""Regression checks for the optional physical press controller."""

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.button_task import ButtonTask, front_ik
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.unilab.feet import go2_feet_world


def test_front_ik_roundtrip_and_unreachable_target():
    state = torch.zeros(2, 37)
    state[:, 3] = 1
    state[:, 7:13] = torch.tensor([0.2, 0.4, -1.8, -0.1, 0.7, -2.1])
    legs = torch.arange(2)
    feet, _ = go2_feet_world(state)
    expected = state[:, 7:13].reshape(2, 2, 3)[legs, legs]
    torch.testing.assert_close(front_ik(feet[legs, legs], legs), expected)
    assert torch.isfinite(front_ik(feet[legs, legs] * 10, legs)).all()


def test_button_sequence_requires_prior_brace_and_supported_contact():
    cfg = ppo.settings(full_mani=True)
    cfg["climbing"]["button_sequence"] = True
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco", key=TaskKey(15, 0.75, 0, "FL"), reset=1)
    try:
        task = env.task
        assert isinstance(task, ButtonTask)
        task.prepare_action(task.previous_action.clone())
        task.attempt[1:] = True
        task.braced[1:] = True
        task.threshold_observed[:] = True
        task.supported_press[:] = True
        task.supported_press[1] = False
        task.bad_press_candidate[2] = True
        task.compute_reward()
        assert task.pressed.tolist() == [False, False, False, True]
        assert task.wrong.tolist() == [True, True, True, False]
        assert task.last_terms["button/trigger"].tolist() == [0, 0, 0, 12]
        task.compute_reward()
        assert not task.last_terms["button/trigger"].any()
        task.collision_latched[3] = True
        assert not task.episode_outcomes()[:, task.OUTCOMES.index("press")].any()
        env.reset()
        assert not (task.attempt | task.wrong | task.pressed | task.recovered).any()
    finally:
        env.close()
