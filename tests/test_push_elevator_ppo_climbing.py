"""Regression checks for the PPO climbing action, geometry and course contracts."""

import math

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("mujoco")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.climbing import button_region_distance
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.ppo_climbing import (
    ClimbingVector,
    build_actor,
    build_env,
    checkpoint_payload,
    read_checkpoint,
    restore_training,
    resume_contract,
    runner_config,
    save_checkpoint,
    settings,
)
from supermimic.push_elevator.teacher import make_actor
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS, go2_feet_world


@pytest.mark.parametrize("slope", [15, 30, 60, 90])
def test_fixed_targets_cover_bank(slope):
    env = build_env(settings(), num_envs=1, backend="mujoco", key=TaskKey(slope, 0.75, 0, "FL"))
    try:
        task = env.task
        lo, hi = task.targets
        reference = task.bank.qpos[:, 7:19]
        assert ((reference > lo) & (reference < hi)).all()
        torch.testing.assert_close(task.targets.decode(torch.full_like(lo, -3)), lo)
        torch.testing.assert_close(task.targets.decode(torch.full_like(hi, 3)), hi)
        assert ((hi - lo) / task.limits.diff().flatten() > 0.96).all()
        midpoint = task.targets.decode(torch.zeros_like(lo))
        task.approach_memory.fill_(1.0)
        task.prepare_action(torch.zeros_like(task.action))
        torch.testing.assert_close(task.previous_target[0], midpoint)
        task.approach_memory.zero_()
        task.prepare_action(torch.zeros_like(task.action))
        torch.testing.assert_close(task.previous_target[0], midpoint)
    finally:
        env.close()


def test_actor_output_action_feedback_and_gaussian():
    cfg = settings()
    env = build_env(cfg, num_envs=2, backend="mujoco", command=(0.5, 0, 0))
    try:
        task = env.task
        vector = ClimbingVector(env)
        obs = vector.get_observations()
        actor = build_actor(env, cfg)
        original = make_actor()
        actor.inherit(original)
        with torch.inference_mode():
            obs["teacher"].fill_(42.0)
            old = original(obs["proprio"], obs["task"])
            new = actor(obs)
            expected = task.default + old * task.velocity_params.action_scales
            torch.testing.assert_close(task.targets.decode(new), expected)
            next_obs, _, _, _ = vector.step(new)
            torch.testing.assert_close(next_obs["proprio"][:, -12:], old, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(obs["proprio"][:, -12:], torch.zeros_like(old))
            actor.distribution.update(new)
            torch.testing.assert_close(
                actor.output_std[0] * task.targets.scale, torch.full((12,), 0.075)
            )
            raw_sample = torch.full_like(new, 1.25)
            unclipped = actor.get_output_log_prob(raw_sample).clone()
            vector.step(raw_sample)
            torch.testing.assert_close(raw_sample, torch.full_like(new, 1.25))
            assert (actor.get_output_log_prob(raw_sample.clamp(-1, 1)) > unclipped).all()
            torch.testing.assert_close(
                task.previous_target, task.targets.upper.expand_as(raw_sample)
            )
        assert runner_config(vector, cfg)["algorithm"]["num_mini_batches"] == 1
    finally:
        env.close()


def test_region_motion_and_contact_order():
    cfg = settings()
    env = build_env(cfg, num_envs=1, backend="mujoco", key=TaskKey(15, 0.75, 0, "FL"))
    try:
        t = env.task
        state = torch.cat((t.bank.qpos[t.key_index], torch.zeros(1, 18)), -1)
        feet, _ = go2_feet_world(state)
        normal = t.bank.normals[t.key_index]
        os = t.region.rows(t.key_index)
        sole = feet[:, :2] - GO2_FOOT_RADIUS * normal[:, None]
        assert os.within(sole, cfg["climbing"]["normal_tolerance"]).all()
        torch.testing.assert_close(os.distance(sole), torch.zeros(1, 2), atol=1e-6, rtol=0)
        lifted = sole + 0.09 * normal[:, None]
        assert not os.within(lifted, cfg["climbing"]["normal_tolerance"]).any()
        center = t.bank.caps[t.key_index, 0]
        u = os.frame[:, :, 0]
        torch.testing.assert_close(
            button_region_distance(center + normal, center, normal, 0.0175), torch.zeros(1)
        )
        torch.testing.assert_close(
            button_region_distance(center + 0.025 * u, center, normal, 0.0175),
            torch.tensor([0.0075]),
        )

        guide = t.guidance(state)
        assert guide.velocity[0, 0] > 0.10
        guide = guide._replace(gate=torch.ones(1), velocity=torch.tensor([[0.15, 0.0, 0.0]]))
        zero = torch.zeros(1)
        velocity = torch.zeros_like(feet)
        gravity = torch.tensor([[0.0, 0.0, -1.0]])
        common = {"joint_acceleration": zero, "joint_limit": zero}
        t.contact_force[:, 0, 2:, 2] = 25

        def score(fl=0.0, fr=0.0, *, positions=feet, moving=False, fall=False, pose=state):
            pose = pose.clone()
            if moving:
                pose[:, 19] = 0.15
            t.fall.fill_(fall)
            t.preferred_support_force[0] = torch.tensor([fl, fr])
            result = t._manipulation(pose, gravity, positions, velocity, guide, common)
            return sum(result.values()).item()

        toe = feet.clone()
        toe[:, :2] -= 0.44 * u[:, None]
        nose_up = state.clone()
        nose_up[0, 3:7] = torch.tensor([math.cos(0.5), 0, math.sin(0.5), 0])
        assert score(positions=toe, moving=True) > score(positions=toe)
        assert score() > score(positions=toe, pose=nose_up)
        assert score(5) > score()
        assert score(5, 5) > score(5)
        assert score(5, 5) > score(5, 5, positions=toe)
        assert score(5, 5) > score(5, 5, fall=True)
        score(5, 5, positions=toe)
        assert t.guidance(state).velocity[0, 0] > 0.10
        score(5, 5)
        assert abs(float(t.guidance(state).velocity[0, 0])) < 1e-7
        # The Root reference is not a hard threshold. Change only root error in this predicate probe.
        off_reference = state.clone()
        off_reference[0, 1] += 0.4
        for _ in range(t.hold_steps):
            score(5, 5, pose=off_reference)
        assert t.braced[0] and not t.ready[0]
        score(5, 5, fall=True)
        assert not t.hold[0]
    finally:
        env.close()


def test_airborne_reward_is_only_on_productive_landing():
    env = build_env(settings(), num_envs=1, backend="mujoco", key=TaskKey(15, 0.75, 0, "FL"))
    try:
        t = env.task
        up_slope = torch.ones(1, 2) * 0.4
        gate = torch.ones(1)
        planted = torch.ones_like(up_slope, dtype=torch.bool)
        assert not t._landing_reward(planted, torch.full_like(up_slope, 0.25), up_slope, gate).any()
        for _ in range(10):
            assert not t._landing_reward(
                ~planted, torch.full_like(up_slope, 0.10), up_slope, gate
            ).any()
        assert (
            t._landing_reward(planted, torch.full_like(up_slope, 0.10), up_slope, gate) > 0
        ).all()
        assert not t._landing_reward(planted, torch.full_like(up_slope, 0.10), up_slope, gate).any()
    finally:
        env.close()


def test_narrow_configuration_retains_separate_support_regions():
    env = build_env(settings(), num_envs=1, backend="mujoco", key=TaskKey(40, 0.70, 0, "FL"))
    try:
        region = env.task.region
        assert (region.lower[:, 0, 1] - region.upper[:, 1, 1] >= 2 * GO2_FOOT_RADIUS).all()
        assert region.within(env.task.bank.support, 1e-5).all()
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires mjwarp GPU worlds")
def test_full_course_independent_resets_and_credit(tmp_path):
    from copy import deepcopy

    from rsl_rl.runners import OnPolicyRunner

    cfg = settings()
    env = build_env(cfg, num_envs=8)
    try:
        task = env.task
        first, other = task.rows[task.mode][:2].split(1)

        def episode(rows, success, fall=False):
            task.episode_settled[rows] = False
            task.mani_metrics[rows, 1] = 500
            task.approached[rows] = success
            task.braced[rows] = success
            task.episode_fall[rows] = fall
            task.finish_mani(rows)

        for level, slope in enumerate(task.slopes):
            assert int(task.terrain_level[first]) == level
            assert task.bank.keys[int(task.key_index[first])].slope == slope
            episode(first, True)
            credit = 0 if slope == 90 else 1
            assert int(task.success_count[first]) == credit
            assert int(task.terrain_level[first]) == level
            episode(first, False, fall=True)
            assert int(task.success_count[first]) == credit
            assert int(task.terrain_level[other]) == 0
            if slope == 20:
                vector = ClimbingVector(env)
                rsl = runner_config(vector, cfg)
                runner = OnPolicyRunner(vector, deepcopy(rsl), device=str(env.device))
                contract = resume_contract(env, cfg, rsl)
                save_checkpoint(tmp_path, checkpoint_payload(env, runner, contract, cfg, 3, 5, {}))
                task.success_count.zero_()
                saved = read_checkpoint(tmp_path / "checkpoint.pt")
                assert saved["update"] == 3 and (tmp_path / "checkpoint_000003.pt").is_file()
                restore_training(env, runner, saved, contract)
                assert task.bank.keys[int(task.key_index[first])].slope == 20
                assert int(task.success_count[first]) == 1
            episode(first, True)
            assert task.bank.keys[int(task.key_index[first])].slope == slope
            env.reset(first)
            assert (
                task.bank.keys[int(task.key_index[first])].slope == task.slopes[min(8, level + 1)]
            )
            actual = task.fixture_rows.wall_xmat[first, task.fixture_rows.wall]
            torch.testing.assert_close(actual, task.bank.wall_matrix[task.key_index[first]])
        assert int(task.promotion_count) == 8
    finally:
        env.close()


@pytest.mark.parametrize("slope", [15, 90])
def test_ppo_drawing_uses_separate_state(slope):
    import mujoco

    from supermimic.push_elevator.ppo_climbing_viewer import ClimbingView

    env = build_env(
        settings(),
        num_envs=1,
        backend="mujoco",
        key=TaskKey(slope, 0.75, 0, "FL"),
        reset=1,
        visual=True,
    )
    try:
        task = env.task
        real_pose = task.pose_state().clone()
        cap = task.bank.caps.clone()
        view = ClimbingView(env)
        view.snapshot(*(x.numpy() for x in task.qstate()), 0)
        scene = mujoco.MjvScene(view.model, maxgeom=500)
        view.draw_brace_goal(scene)
        ghost_geoms = scene.ngeom
        assert ghost_geoms >= 12
        assert all(abs(float(g.rgba[3]) - 0.35) < 1e-6 for g in scene.geoms[:ghost_geoms])
        view.draw_regions(scene)
        assert scene.ngeom > ghost_geoms + 25
        torch.testing.assert_close(task.bank.caps, cap)
        torch.testing.assert_close(task.pose_state(), real_pose)
        torch.testing.assert_close(
            torch.tensor(view.brace_pose.qpos[:19]).float(), task.bank.qpos[task.key_index[0]]
        )
    finally:
        env.close()
