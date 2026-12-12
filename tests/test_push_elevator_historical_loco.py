"""The historical Loco action and observation contract is opt-in and task-fixed."""

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.teacher import make_actor


def test_historical_loco_input_split_and_fixed_position_targets():
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, "brace")
    cfg["historical_loco"] = True
    env = ppo.build_env(cfg, backend="mujoco", command=(-0.3, 0, 0), num_envs=3)
    try:
        task = env.task
        assert env.physics_dt == 0.005
        assert not task.history[..., -12:].any()
        actor = ppo.DualHeadActor(
            ppo.DualHeadVector(env).get_observations(),
            ppo.model_groups(task),
            "actor",
            12,
            **ppo.actor_options(task, cfg),
        )
        source = make_actor().eval()
        # Reproduce the zero-padded layout produced by load_historical_actor.
        with torch.no_grad():
            source.decoder.mlp.net[0].weight[:, 213:].zero_()
        old_mani = {k: v.clone() for k, v in actor.mani_head.state_dict().items()}
        actor.inherit_historical_loco(source)
        assert all(
            torch.equal(value, old_mani[key]) for key, value in actor.mani_head.state_dict().items()
        )
        v = ppo.DualHeadVector(env)
        with torch.no_grad():
            obs = v.get_observations()
            action = actor(obs)
            torch.testing.assert_close(
                action, source(obs["proprio"], obs["task"]), atol=2e-6, rtol=0
            )
            after, _, _, _ = v.step(action)
            torch.testing.assert_close(
                task.previous_target, task.default + 0.25 * action, rtol=0, atol=0
            )
            torch.testing.assert_close(after["proprio"][:, -12:], action, rtol=0, atol=0)
            assert not after["active_head"].any()
            # The other task retains its wider mapping for the very same numeric action.
            task.mode.fill_(True)
            torch.testing.assert_close(
                task.decode_targets(action), task.targets.decode(action), atol=0, rtol=0
            )
        assert "loco_target" in ppo.policy_contract(task)
    finally:
        env.close()


def test_historical_loco_rejects_handover():
    cfg = ppo.settings()
    cfg["historical_loco"] = True
    with pytest.raises(ValueError, match="task-fixed"):
        ppo.build_env(cfg, backend="mujoco", command=(0, 0, 0), num_envs=1)
