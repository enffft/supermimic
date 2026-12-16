import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES
from supermimic.push_elevator.contact_tracker.pspi import PSPI, SNAPSHOT
from supermimic.push_elevator.contact_tracker.task import contact_rewards
from supermimic.push_elevator.ppo_climbing import ClimbingVector
from supermimic.push_elevator.scene import SPEC
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from supermimic.push_elevator.unilab.model import FEET
from supermimic.push_elevator.unilab.task import rotate_inverse


def settings():
    return yaml.safe_load(ppo.SETTINGS.read_text())


def make_actor(task, obs, cfg):
    return ppo.ContactActor(obs, ppo.OBS_GROUPS, "actor", 12, **ppo.actor_options(task, cfg))


def snapshot(task):
    return {
        "state": task.pose_state(),
        "target": task.previous_target,
        "force": task.contact_force,
        "level": task.terrain_level,
        **{
            key: getattr(task, key)
            for key in SNAPSHOT
            if key
            not in (
                "state",
                "target",
                "force",
                "level",
                "update",
            )
        },
    }


def test_slope_goals_and_ground_sequences_are_physically_validated():
    cfg = settings()
    goals = json.loads(ppo.data_path(cfg).read_text())["slopes"]
    sequences = json.loads((ppo.ROOT / cfg["ground_sequences"]).read_text())["slopes"]
    assert (
        tuple(row["slope"] for row in goals) == tuple(row["slope"] for row in sequences) == SLOPES
    )
    for row, sequence in zip(goals, sequences, strict=True):
        theta = np.deg2rad(row["slope"])
        for case in row["goals"]:
            np.testing.assert_allclose(
                case["normal"][:2],
                np.tile([-np.sin(theta), 0, np.cos(theta)], (2, 1)),
                atol=1e-8,
            )
            np.testing.assert_allclose(
                (np.array(case["goal"]) * case["normal"]).sum(-1), 0, atol=1e-8
            )
            assert case["hold"]["stable_seconds"] >= 5.0
            assert not case["hold"]["collision"]
            assert case["hold"]["max_command_residual_rad"] <= cfg["action_scale_rad"]
        lo, hi = cfg["stand_distance_m"]
        assert -hi <= sequence["start_x"] <= -lo
        nodes = sequence["nodes"]
        feet = np.asarray([node["position"] for node in nodes])
        assert len(nodes) > 2
        assert (feet[..., 2] == 0).all()
        assert (feet[:, :, 0] < 0).all()
        assert (np.diff(feet[:, :, 0], axis=0) > 1e-5).sum(axis=1).tolist() == [1] * (
            len(nodes) - 1
        )
        assert -0.50 < nodes[-1]["pose"][0] < -0.28
        assert min(n["minimum_terminal_ground_load_n"] for n in nodes) > 2.5
        assert max(n["maximum_terminal_ramp_load_n"] for n in nodes) < 0.1
        assert sequence["minimum_path_clearance_m"] > 0.003
        assert (
            np.abs(np.array([n["target"] for n in nodes]) - SPEC.default_joint_pos).max()
            <= cfg["action_scale_rad"]
        )


def test_only_isolated_results_promote_and_difficult_lanes_get_more_worlds():
    cfg = settings()
    ps = PSPI([13] * 8, 100, cfg["pspi"], "cpu", torch.Generator().manual_seed(24), None, None)
    nodes = len(ps.nodes)
    assert ps.proposed.bincount().tolist() == [90, *([0] * (nodes - 1)), 10]
    ps.count[1:4] = 16
    for i in range(1, 9):
        ps.window[1, :3] = torch.tensor([100.0, 100.0, 100.0])
        ps.process(i)
    assert ps.frontier == 0
    ps.recent[1, 1] = 1.0
    ps.recent[2, 1] = 0.5
    ps.recent[3, 1] = 0.0
    ps.assign()
    counts = ps.proposed.bincount(minlength=ps.groups)
    assert counts[0] == 45
    assert 0 < counts[1] < counts[2] < counts[3] <= 23
    ps.promote(31, 64, threshold=0.5, minimum_episodes=64)
    assert ps.frontier == 0
    ps.promote(32, 64, threshold=0.5, minimum_episodes=64)
    assert ps.frontier == 1
    assert (ps.proposed // nodes).bincount().tolist() == [20, 70, 10]


@torch.inference_mode()
def test_standing_history_and_coordinate_contract():
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco", evaluation=(0, "standing"))
    try:
        task = env.task
        obs = ClimbingVector(env).get_observations()
        state = task.pose_state()
        assert sum(obs[key].shape[-1] for key in ppo.OBS_GROUPS["actor"]) == 269
        assert sum(obs[key].shape[-1] for key in ppo.OBS_GROUPS["critic"]) == 294
        assert task.history.shape == (4, 5, 46)
        assert (state[:, 0] <= -0.60).all() and (state[:, 0] >= -0.85).all()
        assert torch.equal(task.history, task.history[:, :1].expand(-1, 5, -1))
        assert task.history[..., 42:].eq(1).all()
        assert task.history[..., 30:42].eq(0).all()
        assert task.reached_index.eq(-1).all()
        assert all(obs[key].isfinite().all() for key in obs)
        points, normals = task.active_contacts(task.goal, task.terrain_level, task.active_index)
        to_body = lambda x: rotate_inverse(state[:, 3:7], x)
        torch.testing.assert_close(obs["normal"], to_body(normals).flatten(1))
        torch.testing.assert_close(
            obs["position"],
            to_body(points + GO2_FOOT_RADIUS * normals - state[:, None, :3]).flatten(1),
        )
        import mujoco

        data = mujoco.MjData(env.render_model)
        data.qpos[:] = state[0, :19].numpy()
        mujoco.mj_forward(env.render_model, data)
        centers = torch.tensor(np.stack([data.geom(name).xpos for name in FEET]), dtype=state.dtype)
        torch.testing.assert_close(go2_feet_world(state)[0][0], centers, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(
            obs["actual"], to_body(go2_feet_world(state)[0] - state[:, None, :3]).flatten(1)
        )
    finally:
        env.close()


@torch.inference_mode()
def test_commands_and_physically_visited_nodes_have_independent_monotone_progress():
    cfg = settings()
    for level in range(len(SLOPES)):
        env = ppo.build_env(cfg, num_envs=2, backend="mujoco", evaluation=(level, "standing"))
        try:
            task = env.task
            last = int(task.sequence_counts[level]) - 1
            feet = (
                task.sequence_positions[level, last].expand(2, -1, -1) + GO2_FOOT_RADIUS * task.up
            )
            x = task.sequence_base_x[level, last].repeat(2)
            ground = task.default.new_tensor([[20] * 4, [0] * 4])
            safe = torch.ones(2, dtype=torch.bool)
            task.active_index[:] = last
            assert task.reached_index.tolist() == [-1, -1]
            assert task.advance_sequence(feet, x, ground, safe).tolist() == [last, -1]
            assert task.final_active().tolist() == [True, False]
            task.advance_sequence(feet, x - 0.10, ground, safe)
            assert task.reached_index.tolist() == [last, -1]
            assert task.active_index.tolist() == [last + 1, last]
        finally:
            env.close()


@torch.inference_mode()
def test_live_snapshot_reproduces_actor_observation_action_and_selected_reset():
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=2, backend="mujoco")
    try:
        vector = ClimbingVector(env)
        task = env.task
        obs = vector.get_observations()
        actor = make_actor(task, obs, cfg)
        for _ in range(8):
            obs, _, done, _ = vector.step(actor(obs))
            assert not done.any()
        assert not task.pspi.count.any()
        assert env.render_model.geom("robot/Head_lower_collision").contype[0] == 0
        # A selected-row reset regression uses the live state and injected node labels.
        task.node[0] = 3
        task.reached_index[0] = 2
        task.active_index[0] = 3
        before = dict(zip(task.OBS_WIDTHS, task.observation_parts(), strict=True))
        before = {key: value[0].clone() for key, value in before.items()}
        original_pose = task.pose_state()[0].clone()
        history = task.history.clone()
        other_force = task.contact_force[1].clone()
        prev_target = task.previous_target[0].clone()
        task.pspi.capture(
            task.terrain_level, task.node, torch.tensor([True, False]), snapshot(task), 0
        )
        task.pspi.proposed[0] = 3
        env.reset(torch.tensor([0]))
        after = vector.get_observations()
        torch.testing.assert_close(task.pose_state()[0], original_pose, atol=2e-6, rtol=1e-6)
        for key in ppo.ACTOR_GROUPS:
            torch.testing.assert_close(after[key][0], before[key], atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(
            actor(after)[0], actor({k: v[None] for k, v in before.items()})[0], atol=2e-6, rtol=1e-6
        )
        torch.testing.assert_close(task.history, history)
        torch.testing.assert_close(task.contact_force[1], other_force)
        torch.testing.assert_close(task.previous_target[0], prev_target)
        assert task.age[0] == task.hold[0] == 0
        assert task.reached_index[0] == 2 and task.active_index[0] == 3
        expected = task.targets.decode(actor(after))
        vector.step(actor(after))
        torch.testing.assert_close(task.previous_target, expected)
        task.pspi.pool["level"][3, 0] = 1
        with pytest.raises(RuntimeError, match="snapshot slope"):
            env.reset(torch.tensor([0]))
    finally:
        env.close()


@pytest.mark.parametrize("level", range(8))
@torch.inference_mode()
def test_stability_count_bonus_and_horizon_are_separate(level):
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=1, backend="mujoco", evaluation=(level, "standing"))
    try:
        task = env.task
        task.active_index[:] = task.sequence_counts[level]
        task.hold[:] = 148
        first = True

        def measure():
            nonlocal first
            task.contact_force.zero_()
            task.contact_force[:, 0, 2:, 2] = 30
            if first:
                task.contact_force[:, 1, :2] = 20 * task.normals[task.goal, :2]

        task.measure = measure
        assert not task.fallen().item() and task.hold.item() == 149
        assert not task.promotion_success.item()
        assert not task.fallen().item() and task.hold.item() == 150
        assert task.promotion_success.item() == (level < 7)
        assert not task.fallen().item() and task.hold.item() == 151
        task.hold[:] = 249
        assert not task.fallen().item() and task.hold.item() == 250
        assert task.task_success.item()
        awarded = task.stage_reward.item()
        assert not task.fallen().item()
        assert awarded - task.stage_reward.item() == pytest.approx(25, abs=0.002)
        first = False
        task.age[:] = env.max_episode_length - 1
        assert task.fallen().item() and task.hold.item() == 0
        assert not task.timed_out.item()
    finally:
        env.close()


def test_state_dependent_gaussian_contract_and_gradients():
    cfg = settings()
    obs = {name: torch.randn(3, width) for name, width in ppo.ContactTrackerTask.OBS_WIDTHS.items()}
    for scale in (1.3, 1.1):
        task = SimpleNamespace(targets=SimpleNamespace(scale=torch.full((12,), scale)))
        actor = make_actor(task, obs, cfg)
        mean = actor(obs)
        action = actor(obs, stochastic_output=True)
        mu, std = actor.output_distribution_params
        expected = torch.distributions.Normal(mu, std)
        torch.testing.assert_close(mean, mu)
        torch.testing.assert_close(std * scale, torch.full_like(std, 0.04))
        log_prob = actor.distribution.log_prob(action)
        torch.testing.assert_close(log_prob, expected.log_prob(action).sum(-1))
        torch.testing.assert_close(actor.get_kl_divergence((mu, std), (mu, std)), torch.zeros(3))
        torch.testing.assert_close(
            (log_prob - expected.log_prob(action).sum(-1)).exp(), torch.ones(3)
        )
        (-log_prob.mean()).backward()
        assert actor.mean_head.weight.grad.abs().sum() > 0
        assert actor.log_std_head.weight.grad.abs().sum() > 0
        with torch.no_grad():
            actor.log_std_head.weight.normal_(std=0.1)
            actor(obs, stochastic_output=True)
            assert (
                actor.output_distribution_params[1][0] != actor.output_distribution_params[1][1]
            ).any()
            actor.log_std_head.bias[:6] = -100
            actor.log_std_head.bias[6:] = 100
            actor(obs, stochastic_output=True)
            torch.testing.assert_close(
                actor.output_distribution_params[1] * scale,
                torch.tensor([0.001] * 6 + [0.08] * 6).expand(3, -1),
            )


def test_reward_load_surface_and_stability_gates():
    cfg = settings()["rewards"]
    d = torch.tensor([[0.2, 0.2, 0.05, 0.05]] * 4)
    loaded = torch.tensor(
        [[0, 0, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool
    )
    reach, hold, stable, posture = contact_rewards(
        d,
        loaded,
        torch.tensor([True, True, True, False]),
        torch.ones(4),
        torch.zeros(4),
        cfg,
    )
    assert reach.unique().numel() == 1
    assert hold[0] < hold[1] < hold[2]
    assert stable.tolist() == [0, 0, pytest.approx(2.2), 0]
    assert posture.tolist() == [0, 0, pytest.approx(0.1), 0]
