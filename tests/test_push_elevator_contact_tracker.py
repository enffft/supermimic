import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.contact_planning.cli import read
from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker import task as tracker
from supermimic.push_elevator.contact_tracker.data import SOURCE
from supermimic.push_elevator.ppo_climbing import ClimbingVector


def settings():
    return yaml.safe_load(ppo.SETTINGS.read_text())


def test_bank_preserves_order_for_both_routes():
    with np.load(ppo.data_path(settings())) as bank:
        for i, route in enumerate(("plan.json", "alternatives/fr.json")):
            edges = read(SOURCE / "contact_sequences" / route)["edges"]
            for j, edge in enumerate(edges[1:]):
                leg = edge["swing_leg"]
                np.testing.assert_array_equal(bank["move"][i, j], np.arange(4) == leg)
                np.testing.assert_allclose(
                    bank["position"][i, j, leg], edge["end"]["contact_positions"][leg]
                )
                np.testing.assert_allclose(
                    bank["normal"][i, j, leg], edge["end"]["contact_normals"][leg]
                )
                assert bank["source_edge"][i, j] == j + 1
            assert not bank["move"][i, len(edges) - 1].any()
        assert (bank["reset_route"][bank["reset_group"] == 2] == 0).any()
        assert (bank["reset_route"][bank["reset_group"] == 2] == 1).any()


def test_local_goal_uses_heading_and_only_subdivides_the_pending_floor_edge():
    old = torch.zeros(1, 4, 3)
    goal = torch.tensor([[[0.6, 0, 0], [0.6, 0, 0.3], [-0.3, 0, 0], [0.6, 0, 0]]])
    normal = torch.tensor([[[0.0, 0, 1], [-1, 0, 0], [0, 0, 1], [0, 0, 1]]])
    com = torch.zeros(1, 3)
    mask = torch.tensor([[True, True, True, False]])
    current, local = tracker.local_goal(
        old, goal, normal, mask, com, torch.tensor([[1, 0, 0]]), 0.45
    )
    torch.testing.assert_close(current[0, 0], torch.tensor([0.45, 0, 0]))
    torch.testing.assert_close(current[0, 1:], goal[0, 1:])
    assert local.tolist() == [[True, False, False, False]]
    _, turned = tracker.local_goal(old, goal, normal, mask, com, torch.tensor([[0, 1, 0]]), 0.45)
    assert not turned.any()


def test_contact_reward_roles_and_continuous_surface_hold():
    cfg = settings()
    pending = torch.tensor([[True, False, False, False]])
    old = torch.tensor([[True, True, True, True]])
    touching = old.clone()
    arrived = torch.zeros_like(pending)
    errors = torch.full((1, 4), 0.20)
    detach, reach, hold = tracker.contact_terms(
        pending, old, arrived, touching, errors, errors, cfg
    )
    torch.testing.assert_close(detach, torch.zeros(1))
    torch.testing.assert_close(reach, torch.exp(torch.tensor([-1.0])))
    torch.testing.assert_close(hold, 1 + torch.exp(torch.tensor([-0.20 / 0.12])))
    old[:, 0] = False
    detach, _, _ = tracker.contact_terms(pending, old, arrived, touching, errors, errors, cfg)
    assert detach.item() == 1.0
    arrived[:, 0] = True
    detach, _, _ = tracker.contact_terms(pending, old, arrived, touching, errors, errors, cfg)
    assert detach.item() == 0.0


def test_world_goal_survives_elapsed_time_and_needs_five_correct_contact_steps(monkeypatch):
    env = ppo.build_env(settings(), num_envs=1, backend="mujoco", evaluation="autonomous")
    try:
        task = env.task
        qb = task.pose_state()
        old_goal = task.goal.clone()
        old_command = task.observation_parts()[1].clone()
        q = qb.clone()
        task.com[:, 0] += 0.20
        q[:, 0] += 0.20
        monkeypatch.setattr(task, "pose_state", lambda: q)
        foot = old_goal + tracker.GO2_FOOT_RADIUS * task.goal_normal
        monkeypatch.setattr(tracker, "go2_feet_world", lambda state: (foot, torch.zeros_like(foot)))
        task.event_elapsed[:] = 10.0
        assert not task._frame()["next_time"].any()
        assert not torch.allclose(old_command, task.observation_parts()[1])
        task.contact_force[:, 1, :, 0] = -5
        task.contact_force[:, 0] = 0
        for _ in range(6):
            task._score_step(q)
        assert task.cursor.item() == 0
        assert task.last_terms["reach"].item() > 0
        torch.testing.assert_close(task.goal, old_goal)
        assert task.pending.any() and task._frame()["valid"].all()

        task.contact_force[:, 1] = 0
        first_leg = torch.where(task.pending[0])[0].item()
        task.contact_force[:, 0, first_leg, 2] = 5
        for _ in range(4):
            task._score_step(q)
            assert task.cursor.item() == 0
            assert task.last_terms["event"].item() == 0
        task.contact_force[:, 0] = 0
        task._score_step(q)
        task.contact_force[:, 0, first_leg, 2] = 5
        for _ in range(4):
            task._score_step(q)
            assert task.cursor.item() == 0
        task._score_step(q)
        assert task.cursor.item() == 1
        assert task.last_terms["event"].item() == pytest.approx(0.6)
        task._score_step(q)
        assert task.cursor.item() == 1
        assert task.last_terms["event"].item() == 0
        env.episode_length_buf.fill_(env.max_episode_length)
        task._score_step(q)
        assert task.timed_out.item() and task.cursor.item() == 1
        assert task.last_terms["reach"].item() > 0
    finally:
        env.close()


def test_position_pd_takeover_and_actor_action_contract():
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco", evaluation="hold_rsi")
    try:
        task = env.task
        vector = ClimbingVector(env)
        obs = vector.get_observations()
        assert sum(obs[name].shape[-1] for name in tracker.ACTOR_GROUPS) == 277
        assert obs["privileged"].shape[-1] == 24
        assert obs["desired"].all() and obs["next_valid"].all() and not obs["next_time"].any()
        target = task.previous_target.clone()
        torch.testing.assert_close(env._control, target[:, task.actuator_order])
        torch.testing.assert_close(task.contact_force[:, :2], task.reset_force[task.sample])
        action = task.encode(target)
        torch.testing.assert_close(task.targets.decode(action), target)
        torch.testing.assert_close(task.history[:, -1, -12:], action)
        torch.testing.assert_close(
            task.pose_state(), task.reset_state[task.sample], atol=2e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            task.targets.decode(action * 10),
            (task.default + task.targets.scale * action * 10).clamp(
                task.targets.lower, task.targets.upper
            ),
        )
        actor = ppo.ContactActor(obs, ppo.OBS_GROUPS, "actor", 12, **ppo.actor_options(task, cfg))
        mean = actor(obs)
        assert (task.targets.decode(mean) - task.default).abs().max() < 0.005
        raw = actor(obs, stochastic_output=True)
        std = actor.bounded_log_std().exp()
        torch.testing.assert_close(std * task.targets.scale, torch.full_like(std, 0.05))
        expected = torch.distributions.Normal(mean, std).log_prob(raw).sum(-1)
        torch.testing.assert_close(actor.get_output_log_prob(raw).reshape(-1), expected)
        with torch.inference_mode():
            for _ in range(250):
                vector.step(action)
                if (task.last_episode_id > 0).all():
                    break
        assert (task.last_episode_id > 0).all()
        assert task.last_episode[:, tracker.OUTCOMES.index("stable_5s")].sum() == 4
        assert not env.overflow
    finally:
        env.close()
