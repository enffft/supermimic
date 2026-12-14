import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import FLOOR, OUTPUT, hindsight
from supermimic.push_elevator.contact_tracker.task import ACTOR_GROUPS, OUTCOMES
from supermimic.push_elevator.ppo_climbing import ClimbingVector


def test_simultaneous_swing_retains_next_targets_and_hold_anchors():
    desired = np.asarray([[1, 1, 1, 1], [0, 1, 1, 0], [0, 1, 1, 0], [1, 1, 1, 1]], dtype=bool)
    desired_before = desired.copy()
    anchors = np.zeros((4, 4, 3))
    anchors[3, (0, 3), 0] = 0.2
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), anchors.shape)
    zero = np.zeros(len(anchors), dtype=int)
    plan = hindsight(anchors, normals, desired, np.full_like(zero, FLOOR), zero, zero)
    np.testing.assert_array_equal(plan["swing_mask"][1], [True, False, False, True])
    np.testing.assert_array_equal(plan["next_time"][1], [2, 0, 0, 2])
    np.testing.assert_array_equal(plan["next_position"][1], anchors[3])
    assert plan["valid"][1].all() and plan["valid"][-1].all()
    np.testing.assert_array_equal(desired, desired_before)
    np.testing.assert_array_equal(plan["next_position"][-1], anchors[-1])


def test_pack_preserves_real_expert_swing_without_relabeling_force():
    with (
        np.load(OUTPUT / "loco_rollouts.npz", allow_pickle=False) as raw,
        np.load(OUTPUT / "contact_data.npz", allow_pickle=False) as tracker,
    ):
        row = np.flatnonzero(raw["names"] == "forward_continuous").item()
        clip = np.flatnonzero(tracker["labels"] == "forward_continuous").item()
        n = tracker["lengths"][clip]
        actual = raw["surface_force"][row, :, 0, :, 2] > 0.1
        np.testing.assert_array_equal(tracker["desired"][clip, :n], actual)
        assert ((~actual[:, 0]) & (~actual[:, 3]) & actual[:, 1] & actual[:, 2]).any()
        assert ((~actual[:, 1]) & (~actual[:, 2]) & actual[:, 0] & actual[:, 3]).any()
        identified = ~actual[:-10] & tracker["valid"][clip, : n - 10]
        assert identified.any()
        assert (tracker["next_time"][clip, : n - 10][identified] > 0).all()


def test_position_pd_can_take_over_and_complete_hold_rsi():
    cfg = yaml.safe_load(ppo.SETTINGS.read_text())
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco", evaluation="hold_rsi")
    try:
        task = env.task
        vector = ClimbingVector(env)
        obs = vector.get_observations()
        assert sum(obs[name].shape[-1] for name in ACTOR_GROUPS) == 274
        assert obs["desired"].all() and obs["next_valid"].all() and not obs["next_time"].any()
        actual_target = task.previous_target.clone()
        action = task.encode(actual_target)
        torch.testing.assert_close(task.targets.decode(action), actual_target)
        torch.testing.assert_close(task.history[:, -1, -12:], action)
        with torch.inference_mode():
            for _ in range(260):
                _, _, _, _ = vector.step(action)
                if (task.last_episode_id > 0).all():
                    break
        assert (task.last_episode_id > 0).all()
        assert task.last_episode[:, OUTCOMES.index("stable_5s")].sum() >= 3
        assert not env.overflow
    finally:
        env.close()
