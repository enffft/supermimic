import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES
from supermimic.push_elevator.contact_tracker.pspi import OUTCOMES, PSPI, SNAPSHOT, episode_rates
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
        assert task.contact_force.eq(0).all()
        assert task.history[..., 30:42].eq(0).all()
        assert task.reached_index.eq(-1).all()
        assert all(part.isfinite().all() for part in obs.values())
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
            ramp = torch.zeros_like(ground)
            start_active = task.active_index.clone()
            still = go2_feet_world(task.pose_state())[0]
            stationary, _, _, _ = task.advance_sequence(still, task.start_x, ground, ramp, safe)
            assert (stationary == -1).all() and torch.equal(start_active, task.active_index)
            # All footprints are wrong. Base motion still advances commands.
            early = x - 0.045
            visited, new, activated, _ = task.advance_sequence(feet + 1, early, ground, ramp, safe)
            assert visited.tolist() == [-1, -1]
            assert not new.any() and not activated.any()
            assert task.active_index.tolist() == [last, last]
            assert task.nearest_ground_command(task.terrain_level, x + 0.2).tolist() == [last, last]
            visited, _, activated, _ = task.advance_sequence(feet + 1, x, ground, ramp, safe)
            assert visited.tolist() == [-1, -1]
            assert activated.tolist() == [True, False]
            visited, new, activated, _ = task.advance_sequence(feet, x - 0.1, ground, ramp, ~safe)
            assert not new.any() and not activated.any()
            assert task.reached_index.tolist() == [-1, -1]
            assert task.active_index.tolist() == [last + 1, last]
        finally:
            env.close()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
@torch.inference_mode()
def test_live_snapshot_reproduces_actor_observation_action_and_selected_reset(backend):
    if backend == "mjwarp" and not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=2, backend=backend)
    try:
        vector = ClimbingVector(env)
        task = env.task
        obs = vector.get_observations()
        actor = make_actor(task, obs, cfg).to(env.device)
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
        original_force = task.contact_force.clone()
        prev_target = task.previous_target[0].clone()
        task.pspi.capture(
            task.terrain_level,
            task.node,
            torch.tensor([True, False], device=env.device),
            snapshot(task),
            0,
        )
        task.pspi.proposed[0] = 3
        env.reset(torch.tensor([0], device=env.device))
        after = vector.get_observations()
        torch.testing.assert_close(task.pose_state()[0], original_pose, atol=2e-6, rtol=1e-6)
        for key in ppo.ACTOR_GROUPS:
            torch.testing.assert_close(after[key][0], before[key], atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(
            actor(after)[0], actor({k: v[None] for k, v in before.items()})[0], atol=2e-6, rtol=1e-6
        )
        torch.testing.assert_close(task.history, history)
        torch.testing.assert_close(task.contact_force, original_force)
        torch.testing.assert_close(task.previous_target[0], prev_target)
        assert task.age[0] == task.hold[0] == 0
        assert task.reached_index[0] == 2 and task.active_index[0] == 3
        expected = task.targets.decode(actor(after))
        vector.step(actor(after))
        torch.testing.assert_close(task.previous_target, expected)
        task.pspi.pool["level"][3, 0] = 1
        with pytest.raises(RuntimeError, match="snapshot slope"):
            env.reset(torch.tensor([0], device=env.device))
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
        torch.testing.assert_close(std * scale, torch.full_like(std, cfg["initial_std_rad"]))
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
    cfg.pop("ground_hold", None)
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
    _, reduced_hold, _, _ = contact_rewards(
        d,
        loaded,
        torch.tensor([True, True, True, False]),
        torch.ones(4),
        torch.zeros(4),
        {**cfg, "ground_hold": 0.2},
    )
    torch.testing.assert_close(reduced_hold[:3], hold[:3])
    torch.testing.assert_close(reduced_hold[3], hold[3] * (0.2 / cfg["hold"]))


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
@torch.inference_mode()
def test_ground_progress_uses_actual_displacement_and_resets_origin(backend):
    if backend == "mjwarp" and not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    cfg = settings()
    cfg["rewards"]["ground_progress"] = 12.0
    env = ppo.build_env(cfg, num_envs=2, backend=backend)
    try:
        task = env.task
        vector = ClimbingVector(env)
        column = task.reward_names.index("ground_progress")
        for _ in range(2):
            before = task.pose_state()[:, 0].clone()
            torch.testing.assert_close(
                task.previous_ground_gap, task.near_x[task.terrain_level] - before
            )
            previous_reward = task.reward_sums[:, column].sum().clone()
            _, _, done, _ = vector.step(torch.zeros(2, 12, device=env.device))
            assert not done.any()
            after = task.pose_state()[:, 0]
            expected = 12.0 * (after - before).clamp(-0.65 * task.dt, 0.65 * task.dt).sum()
            torch.testing.assert_close(
                task.reward_sums[:, column].sum() - previous_reward, expected
            )
            env.reset(torch.tensor([0], device=env.device))
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
@torch.inference_mode()
def test_ground_visit_requires_measured_swing_and_landing_when_enabled(backend):
    if backend == "mjwarp" and not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    cfg = settings()
    cfg["stand_distance_m"] = [0.725, 0.725]
    cfg["sequence"]["minimum_airborne_transfer_m"] = 0.02
    env = ppo.build_env(cfg, num_envs=1, backend=backend)
    try:
        task = env.task
        initial, target = task.ground_centers[0, :2]
        base = task.sequence_base_x[0, 1:2]
        load = torch.full((1, 4), 30.0, device=env.device)
        ramp = torch.zeros_like(load)
        safe = torch.ones(1, dtype=torch.bool, device=env.device)
        # A dragged foot at precisely the requested point cannot create a ground visit.
        visited, new, _, _ = task.advance_sequence(target[None], base, load, ramp, safe)
        assert visited.item() == -1 and not new.item()
        swing_load = load.clone()
        swing_load[0, 3] = 0
        swing = initial.clone()
        swing[3, 2] += 0.035
        slope_load = ramp.clone()
        slope_load[0, 3] = 10.0
        task.advance_sequence(swing[None], base, swing_load, slope_load, safe)
        on_slope = swing.clone()
        on_slope[3, 0] = target[3, 0]
        task.advance_sequence(on_slope[None], base, swing_load, slope_load, safe)
        visited, new, _, _ = task.advance_sequence(target[None], base, load, ramp, safe)
        assert visited.item() == -1 and not new.item()
        task.advance_sequence(swing[None], base, swing_load, ramp, safe)
        swing[3, 0] = target[3, 0]
        task.advance_sequence(swing[None], base, swing_load, ramp, safe)
        live = deepcopy(task.curriculum_state())
        task.restore_curriculum(live)
        env.reset()
        for key in task._TRANSFER_FIELDS:
            torch.testing.assert_close(getattr(task, key), live["live"][key])
        visited, new, _, _ = task.advance_sequence(target[None], base, load, ramp, safe)
        assert visited.item() == 1 and new.item()
        visited, new, _, _ = task.advance_sequence(target[None], base, load, ramp, safe)
        assert visited.item() == 1 and not new.item()
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
@torch.inference_mode()
def test_ground_swing_progress_has_no_positive_loaded_motion_reward(backend):
    if backend == "mjwarp" and not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    cfg = settings()
    cfg["sequence"]["minimum_airborne_transfer_m"] = 0.02
    cfg["rewards"]["ground_swing_progress"] = 12.0
    env = ppo.build_env(cfg, num_envs=1, backend=backend)
    try:
        task = env.task
        vector = ClimbingVector(env)
        column = task.reward_names.index("ground_swing_progress")
        for _ in range(5):
            before = task.reward_sums[:, column].sum().clone()
            _, _, done, _ = vector.step(torch.zeros(1, 12, device=env.device))
            assert not done.any()
            assert (task.contact_status()[0] > cfg["rear_load_n"]).all()
            assert task.reward_sums[:, column].sum() <= before
    finally:
        env.close()


@torch.inference_mode()
def test_pspi_adjacent_foot_progress_under_four_cm_and_no_relabeling_credit():
    env = ppo.build_env(settings(), num_envs=1, backend="mujoco")
    try:
        task = env.task
        ground = torch.full((1, 4), 20.0)
        ramp = torch.zeros_like(ground)
        safe = torch.ones(1, dtype=torch.bool)
        feet = task.ground_centers[0, 1:2].clone()
        # The changed foot starts within node 0's capture radius but outside node 1's.
        swing = (task.ground_centers[0, 1, :, 0] > task.ground_centers[0, 0, :, 0]).nonzero().item()
        before = feet.clone()
        before[:, swing, 0] -= 0.06
        after = before.clone()
        after[:, swing, 0] += 0.025
        x = task.sequence_base_x[0, 1:2]
        task.start_x.copy_(x)
        task.start_feet.copy_(before)
        task.reached_index.fill_(0)
        task.from_pool.fill_(True)
        _, new, _, _ = task.advance_sequence(before, x, ground, ramp, safe)
        assert not new.item()
        # This synthetic pose pair represents a completed measured swing.
        task.ground_landing.fill_(True)
        _, new, _, _ = task.advance_sequence(after, x, ground, ramp, safe)
        assert new.item() and task.reached_index.item() == 1
        _, new, _, _ = task.advance_sequence(after, x, ground, ramp, safe)
        assert not new.item()
        # The same last floor physical state can receive a final command without progress credit.
        task.reached_index.fill_(12)
        task.peak.fill_(13)
        task.active_index.fill_(13)
        task.classify_progress(torch.tensor([-1]), safe, ground.bool(), ramp[:, :2].bool(), safe)
        assert task.node.item() == task.near_node and task.peak.item() == 13
        task.classify_progress(torch.tensor([0]), ~safe, ground.bool(), ramp[:, :2].bool(), safe)
        assert task.node.item() == 0
    finally:
        env.close()


@torch.inference_mode()
def test_exploration_uses_real_support_and_reset_stability():
    env = ppo.build_env(settings(), num_envs=6, backend="mujoco")
    try:
        task = env.task
        yes = torch.ones(6, dtype=torch.bool)
        final = torch.tensor([0, 1, 1, 1, 1, 1], dtype=torch.bool)
        near = torch.tensor([0, 1, 0, 1, 1, 1], dtype=torch.bool)
        floor = torch.ones((6, 4), dtype=torch.bool)
        front = torch.tensor([[0, 0], [0, 0], [0, 0], [0, 1], [1, 1], [1, 1]], dtype=torch.bool)
        task.hold[-1] = task.promotion_steps
        assert task.classify_support(final, near, floor, front, yes).tolist() == list(range(6))
        task.hold.zero_()
        task.node[-1] = task.near_node + 3
        assert task.classify_support(final, near, floor, front, yes)[-1] == 4
    finally:
        env.close()


@torch.inference_mode()
def test_physical_pspi_capture_after_safe_entry_and_snapshot_invariant():
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=1, backend="mujoco")
    try:
        task = env.task
        vector = ClimbingVector(env)
        record = json.loads((ppo.ROOT / cfg["ground_sequences"]).read_text())["slopes"][0]["nodes"][
            -1
        ]
        state = task.default.new_zeros((1, 37))
        state[0, :19] = torch.tensor(record["pose"])
        target = torch.tensor([record["target"]])
        original = task.reset

        def setup_fixture(rows):
            original(rows)
            task.write_snapshot(
                rows, state, task.history.clone(), target, task.contact_force.clone()
            )

        task.reset = setup_fixture
        env.reset()
        task.reset = original
        task.age.fill_(8)
        for _ in range(16):
            _, _, ended, _ = vector.step(task.targets.encode(target))
            assert not ended.item()
        assert task.final_active().item()
        assert task.node.item() == task.near_node
        assert task.pspi.count[task.near_node] > 0
        assert not task.pspi.count[1 : task.near_node].any()
        slot = task.pspi.pool["active_index"][task.near_node]
        assert slot[0].item() == task.sequence_counts[0]
        task.pspi.proposed.fill_(task.near_node)
        env.reset()
        _, _, _, _ = vector.step(task.targets.encode(target))
        assert not task.reward_sums[task.near_node, task.reward_names.index("final_activation")]
    finally:
        env.close()


@torch.inference_mode()
def test_safe_success_and_terminal_support_are_separate_from_historical_success():
    env = ppo.build_env(settings(), num_envs=6, backend="mujoco")
    try:
        task = env.task
        task.hold_peak_steps[:] = torch.tensor([150, 250, 250, 250, 250, 0])
        task.hold[:] = torch.tensor([150, 250, 0, 0, 0, 0])
        task.task_success[:] = task.hold_peak_steps >= 250
        task.reached_precision[:] = task.task_success
        task.fall[3] = True
        task.ended_collision[4] = True
        task.finish_episodes(task.rows)
        totals = dict(zip(OUTCOMES, task.last_episode.sum(0).tolist(), strict=True))
        low = episode_rates(totals, final_course=False)
        final = episode_rates(totals, final_course=True)
        assert low["success_rate"] == 3 / 6
        assert final["success_rate"] == 2 / 6
        assert final["ever_stable5_rate"] == 4 / 6
        assert final["terminal_stable_rate"] == 2 / 6
        assert final["precise5_rate"] == 4 / 6
        assert final["safe_precise5_rate"] == 2 / 6
    finally:
        env.close()


def test_course_records_metric_and_evaluated_slope_across_promotion():
    cfg = settings()
    ps = PSPI([13] * 8, 64, cfg["pspi"], "cpu", torch.Generator(), None, None)
    counts = dict.fromkeys(OUTCOMES, 0)
    counts.update(episodes=64, stable3=40, stable5=9, safe_stable3=32, safe_stable5=6)
    assert not ps.evaluation
    ppo.record_course_evaluation(ps, cfg, 0, 50, counts)
    assert ps.frontier == 1
    assert ps.evaluation["evaluated_slope"] == 20
    assert ps.evaluation["promoted_to"] == 30
    assert ps.evaluation["evaluation_safe_success_rate"] == 0.5
    ps.frontier = 7
    ppo.record_course_evaluation(ps, cfg, 7, 100, counts)
    assert ps.frontier == 7 and ps.evaluation["promoted_to"] == 0
    assert ps.evaluation["evaluated_slope"] == 90
    assert ps.evaluation["evaluation_safe_success_rate"] == 6 / 64


@torch.inference_mode()
def test_reward_uses_pre_action_goal_at_final_switch():
    cfg = settings()
    cfg["rewards"]["final_activation"] = 5.0
    env = ppo.build_env(cfg, num_envs=1, backend="mujoco")
    try:
        task = env.task
        idx = int(task.sequence_counts[0]) - 1
        task.active_index.fill_(idx)
        state = task.pose_state()
        state[0, 0] = task.near_x[0] + 0.015

        def measure():
            task.contact_force.zero_()
            task.contact_force[:, 0, :, 2] = 20.0

        task.pose_state = lambda: state
        task.measure = measure
        positions, normals = task.active_contacts(task.goal, task.terrain_level, task.active_index)
        feet = go2_feet_world(state)[0]
        distance = (feet - GO2_FOOT_RADIUS * normals - positions).norm(dim=-1)
        cfg = task.tracker["rewards"]
        expected = cfg["reach"] * (-distance / cfg["reach_sigma_m"]).exp().mean() * task.dt
        task.fallen()
        reach_column = task.reward_names.index("reach")
        activation_column = task.reward_names.index("final_activation")
        assert task.final_active().item()
        torch.testing.assert_close(task.reward_sums[0, reach_column], expected)
        assert task.reward_sums[0, activation_column] == 5
        task.fallen()
        assert task.reward_sums[0, activation_column] == 5
    finally:
        env.close()


@torch.inference_mode()
def test_stable_physical_snapshot_restores_as_dual_until_timer_rebuilds():
    cfg = settings()
    env = ppo.build_env(cfg, num_envs=1, backend="mujoco")
    try:
        task = env.task
        vector = ClimbingVector(env)
        reference = json.loads(ppo.data_path(cfg).read_text())["slopes"][0]["goals"][0]
        state = task.default.new_zeros((1, 37))
        state[0, :19] = torch.tensor(reference["pose"])
        target = torch.tensor([reference["hold"]["target"]])
        original = task.reset

        def setup_fixture(rows):
            original(rows)
            task.write_snapshot(
                rows, state, task.history.clone(), target, task.contact_force.clone()
            )

        task.reset = setup_fixture
        env.reset()
        task.reset = original
        for _ in range(task.promotion_steps + 32):
            _, _, ended, _ = vector.step(task.targets.encode(target))
            assert not ended.item()
        stable = task.near_node + 3
        assert task.node.item() == stable
        assert task.pspi.count[stable] > 0
        task.pspi.proposed.fill_(stable)
        env.reset()
        assert task.group.item() == stable
        assert task.hold.item() == 0 and not task.promotion_success.item()
        assert task.exploration_stage().item() == 4
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
@pytest.mark.parametrize("level", range(8))
@torch.inference_mode()
def test_normal_reset_contact_history_is_backend_independent(backend, level):
    if backend == "mjwarp" and not torch.cuda.is_available():
        pytest.skip("MJWarp needs CUDA")
    cfg = settings()
    cfg["stand_distance_m"] = [0.725, 0.725]
    env = ppo.build_env(cfg, num_envs=2, backend=backend, evaluation=(level, "standing"))
    try:
        task = env.task
        vector = ClimbingVector(env)
        assert task.history[..., 42:].eq(1).all()
        assert task.contact_force.eq(0).all()
        for _ in range(5):
            _, _, done, _ = vector.step(torch.zeros(2, 12, device=env.device))
            assert not done.any()
            ground, _ = task.contact_status()
            assert (ground > cfg["rear_load_n"]).all()
            assert task.history[..., 42:].eq(1).all()
        other_history = task.history[1].clone()
        other_force = task.contact_force[1].clone()
        other_state = task.pose_state()[1].clone()
        other_target = task.previous_target[1].clone()
        other_obs = vector.get_observations()[1].clone()
        env.reset(torch.tensor([0], device=env.device))
        assert task.history[0, :, 42:].eq(1).all()
        assert task.contact_force[0].eq(0).all()
        torch.testing.assert_close(task.history[1], other_history)
        torch.testing.assert_close(task.contact_force[1], other_force)
        torch.testing.assert_close(task.pose_state()[1], other_state)
        torch.testing.assert_close(task.previous_target[1], other_target)
        for key, value in other_obs.items():
            torch.testing.assert_close(vector.get_observations()[1][key], value)
    finally:
        env.close()


def test_guard_probe_does_not_sample_or_mutate_distribution():
    cfg = settings()
    obs = {name: torch.randn(3, width) for name, width in ppo.ContactTrackerTask.OBS_WIDTHS.items()}
    task = SimpleNamespace(targets=SimpleNamespace(scale=torch.full((12,), 1.3)))
    actor = make_actor(task, obs, cfg)
    actor(obs, stochastic_output=True)
    before = tuple(p.clone() for p in actor.output_distribution_params)
    rng = torch.get_rng_state().clone()
    actual = actor.distribution_parameters(obs)
    assert torch.equal(rng, torch.get_rng_state())
    for a, b, c in zip(actual, before, actor.output_distribution_params, strict=True):
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(b, c)
