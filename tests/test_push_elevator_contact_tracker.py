import json

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES
from supermimic.push_elevator.contact_tracker.pspi import NODES, PSPI
from supermimic.push_elevator.ppo_climbing import ClimbingVector
from supermimic.push_elevator.teacher import flatten_history


def settings():
    return yaml.safe_load(ppo.SETTINGS.read_text())


def test_slope_goals_follow_own_surface_and_command_range():
    cfg = settings()
    bank = json.loads(ppo.data_path(cfg).read_text())["slopes"]
    assert tuple(row["slope"] for row in bank) == SLOPES
    for row in bank:
        for case in row["goals"]:
            point = np.array(case["goal"])
            theta = np.deg2rad(row["slope"])
            np.testing.assert_allclose(
                case["normal"][:2],
                [
                    [-np.sin(theta), 0, np.cos(theta)],
                    [-np.sin(theta), 0, np.cos(theta)],
                ],
                atol=1e-8,
            )
            np.testing.assert_allclose((point * case["normal"]).sum(-1), 0, atol=1e-8)
            assert (point[2:, 0] < 0).all()
            assert case["hold"]["stable_seconds"] >= 5.0
            assert not case["hold"]["collision"]
            assert case["hold"]["max_command_residual_rad"] <= cfg["action_scale_rad"]


def test_only_autonomous_success_can_promote_and_lanes_keep_step_budget():
    cfg = settings()["pspi"]
    pspi = PSPI(len(SLOPES), 64, cfg, "cpu", torch.Generator().manual_seed(24), None, None)
    assert not pspi.proposed.any()
    pspi.count[1:4] = 16
    for i in range(1, 5):
        pspi.window[1, :3] = torch.tensor([100.0, 100.0, 100.0])
        pspi.process(i)
    assert pspi.frontier == 0
    pspi.recent[2] = [0.3, 0.50]
    pspi.assign()
    counts = pspi.proposed.bincount(minlength=len(NODES))
    assert counts[0] >= 32 and counts[2] > counts[3] > 0
    assert counts[1:].max() <= 16
    for i in range(cfg["promotion_windows"]):
        pspi.window[0, :2] = torch.tensor([100.0, 70.0])
        pspi.process(i)
    assert pspi.frontier == 1
    assert 0 < int((pspi.proposed < len(NODES)).sum()) < 32


@torch.inference_mode()
def test_live_snapshot_reproduces_actor_observation_and_first_action():
    cfg = settings()
    cfg["near_stand_distance_m"][0] = [0.32, 0.32]
    cfg["near_stand_fraction"] = 1.0
    torch.manual_seed(2026)
    env = ppo.build_env(cfg, num_envs=2, backend="mujoco")
    try:
        vector = ClimbingVector(env)
        task = env.task
        obs = vector.get_observations()
        actor = ppo.ContactActor(obs, ppo.OBS_GROUPS, "actor", 12, **ppo.actor_options(task, cfg))
        assert task.env.render_model.geom("robot/Head_lower_collision").contype[0] == 0
        for _ in range(8):
            obs, _, done, _ = vector.step(actor(obs))
            assert not done.any()
        assert not task.pspi.count.any()
        # Exercise restoration from a state classified after forward progress.
        task.start_x -= 0.06
        task.initial_foot_gap += 0.06
        for _ in range(8):
            obs, _, done, _ = vector.step(actor(obs))
            assert not done.any()
        assert task.pspi.count[1] >= 2
        assert task.node[0] == 1
        live = task.pose_state()[0].clone()
        before = actor(obs)[0].clone()
        prev_target = task.previous_target[0].clone()
        last_history = task.history[0].clone()
        assert torch.equal(obs["proprio"][0], flatten_history(last_history[None])[0])
        task.pspi.count[1] = 1
        assert torch.equal(
            task.pspi.pool["history"][1, 0, -1, -12:],
            task.targets.encode(task.pspi.pool["target"][1, 0]),
        )
        # Capture at this exact policy step with uniquely identifiable state.
        task.pspi.count[1] = 0
        task.pspi.capture(
            task.terrain_level,
            task.node,
            torch.tensor([True, False]),
            {
                "state": task.pose_state(),
                "history": task.history,
                "target": task.previous_target,
                "force": task.contact_force,
                "goal": task.goal,
                "level": task.terrain_level,
                "node": task.node,
            },
            0,
        )
        task.pspi.proposed[0] = 1
        other_history = task.history[1].clone()
        env.reset(torch.tensor([0]))
        after_obs = vector.get_observations()
        torch.testing.assert_close(task.pose_state()[0], live, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(actor(after_obs)[0], before, atol=2e-6, rtol=1e-6)
        assert torch.equal(task.history[0], last_history)
        assert torch.equal(task.history[1], other_history)
        assert torch.equal(task.previous_target[0], prev_target)
        assert task.age[0] == task.hold[0] == 0
        expected = task.targets.decode(actor(after_obs))
        _, _, done, _ = vector.step(actor(after_obs))
        assert not done.any()
        torch.testing.assert_close(task.previous_target, expected)
    finally:
        env.close()
