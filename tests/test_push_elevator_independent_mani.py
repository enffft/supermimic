"""Independent Mani architecture and rollback contracts."""

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from rsl_rl.runners import OnPolicyRunner

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey


@pytest.mark.parametrize("course", ["low", "full"])
def test_independent_mani_configuration_and_actor_inputs(course):
    cfg = ppo.settings()
    ppo.configure_independent_mani(cfg, course)
    expected = {15, 20, 30, 40} if course == "low" else {15, 20, 30, 40, 50, 60, 70, 80, 90}
    assert set(cfg["climbing"]["wall_brace"]["initial_slopes"]) == expected
    env = ppo.build_env(
        cfg, backend="mujoco", num_envs=4, key=TaskKey(15, 0.75, 0.0, "FL"), reset=2
    )
    try:
        vector = ppo.DualHeadVector(env)
        runner = OnPolicyRunner(vector, ppo.runner_config(vector, cfg), device="cpu")
        actor, task = runner.alg.actor, env.task
        obs = vector.get_observations()
        assert obs["active_head"].all()
        assert task.reset_kind.eq(2).all()
        torch.testing.assert_close(task.pose_state(), task.restored["state"], atol=2e-6, rtol=0)
        torch.testing.assert_close(task.previous_target, task.restored["target"])
        torch.testing.assert_close(task.history, task.restored["history"])
        assert not task.promotion_success(task.rows, task.mode).any()
        with torch.no_grad():
            mean = actor(obs)
            alternative = obs.clone()
            alternative["teacher"].fill_(20)
            alternative["privileged"].fill_(20)
            alternative["front_regions"].fill_(20)
            alternative["task"][:, 3:].fill_(20)
            torch.testing.assert_close(actor(alternative), mean, atol=0, rtol=0)
            alternative["mani_geometry"].add_(1)
            assert not torch.equal(actor(alternative), mean)
            torch.testing.assert_close(
                task.decode_targets(mean), task.default.expand_as(mean), atol=0.01, rtol=0
            )
            torch.testing.assert_close(
                actor.exploration_std() * task.targets.scale, torch.full_like(task.default, 0.075)
            )
        assert not any("loco" in key for key in actor.state_dict())
    finally:
        env.close()


def test_independent_mani_rejected_update_restores_weights_and_clamps_lr():
    torch.manual_seed(2026)
    cfg = ppo.settings()
    ppo.configure_independent_mani(cfg, "low")
    cfg["ppo"].update(learning_rate=1e-5, rollout_steps=8)
    cfg["climbing"]["mani_rsi"]["max_update_kl"] = 1e-10
    env = ppo.build_env(cfg, backend="mujoco", num_envs=8)
    try:
        vector = ppo.DualHeadVector(env)
        runner = OnPolicyRunner(vector, ppo.runner_config(vector, cfg), device="cpu")
        params = [p for m in (runner.alg.actor, runner.alg.critic) for p in m.parameters()]
        before = [p.detach().clone() for p in params]
        result = ppo.ppo_update(vector, runner, 8)
        assert result["ppo/rollback"] == 1
        assert result["ppo/minibatches_accepted"] == 0
        assert result["ppo/learning_rate"] == runner.alg.min_learning_rate
        assert not runner.alg.optimizer.state
        for actual, initial in zip(params, before, strict=True):
            torch.testing.assert_close(actual, initial, atol=0, rtol=0)
    finally:
        env.close()
