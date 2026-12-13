"""Contracts for full Mani routing, reset isolation, and physical press eligibility."""

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from rsl_rl.runners import OnPolicyRunner

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.mani_rsi import GEOMETRY_WIDTHS, foot_progress, tracking_multiplier
from supermimic.push_elevator.unilab.feet import go2_feet_world


def make_env(stage, start, *, slope=15, worlds=4, **kwargs):
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, stage)
    env = ppo.build_env(
        cfg,
        num_envs=worlds,
        backend="mujoco",
        key=TaskKey(slope, 0.75, 0.0, "FL"),
        reset=start,
        **kwargs,
    )
    return cfg, env


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_initial_state_and_all_joint_targets(kind):
    _, env = make_env("press", kind)
    try:
        task = env.task
        observation = env.get_teacher_observation()
        geometry = dict(
            zip(
                GEOMETRY_WIDTHS,
                observation["mani_geometry"].split(tuple(GEOMETRY_WIDTHS.values()), -1),
                strict=True,
            )
        )
        assert task.active_head.all() and not task.head_switched.any()
        assert (task.reset_kind == kind).all()
        assert not (
            task.attempt.any() or task.braced.any() or task.hold.any() or task.pressed.any()
        )
        assert torch.isin(geometry["foot_contacts"], torch.tensor([-0.5, 0.5])).all()
        assert not observation["privileged"][:, :24].any()
        # A symmetric perturbation of only force magnitudes and button travel must not leak.
        task.contact_force.mul_(2)
        task.displacement.fill_(123)
        before = task.observation_parts()[-3].clone()
        task.displacement.zero_()
        torch.testing.assert_close(task.observation_parts()[-3], before, rtol=0, atol=0)
        action = torch.linspace(-1.2, 1.2, 12).expand(task.n, -1)
        task.prepare_action(action)
        torch.testing.assert_close(task.previous_target, task.targets.decode(action))
        task.braced.fill_(True)
        task.hold.fill_(task.finish_steps)
        task.pressed.fill_(True)
        task.practice.zero_()
        assert (task.promotion_success(task.rows, task.braced) == (kind == 0)).all()
    finally:
        env.close()


def test_missing_high_slope_auxiliary_stays_unavailable():
    with pytest.raises(ValueError, match="No validated"):
        make_env("brace", 2, slope=90)


def test_press_gate_reward_and_dirty_termination():
    _, env = make_env("press", 2, worlds=5)
    try:
        t = env.task
        action = (t.previous_target - t.targets.midpoint) / t.targets.scale
        t.prepare_action(action)
        t.measure()
        leg = t.bank.legs[t.key_index]
        assert t.qualify_press_support(torch.ones_like(t.mode), leg).sum() == 0
        t.braced[:] = True
        t.attempt[:4] = True
        t.threshold_observed[:4] = True
        t.supported_press[:3] = True
        t.substep_collision[1] = True
        t.bad_press_candidate[2] = True
        assert t.fallen().tolist() == [True, True, True, True, False]
        t.compute_reward()
        assert t.pressed.tolist() == [True, False, False, False, False]
        assert t.wrong[2:4].all()
        assert t.last_terms["mani/button_trigger"].tolist() == [12, 0, 0, 0, 0]
        for name in ("climb/region", "climb/dual_support", "wall/reach", "wall/hold"):
            assert not t.last_terms[name][:4].any()
    finally:
        env.close()


def test_same_loco_and_same_latent_mani_after_expansion():
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, "brace")
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco", command=(0.0, 0.0, -0.5))
    try:
        task = env.task
        obs = ppo.DualHeadVector(env).get_observations()
        new = ppo.DualHeadActor(
            obs, ppo.model_groups(task), "actor", 12, **ppo.actor_options(task, cfg)
        )
        options = ppo.actor_options(task, cfg)
        options.pop("mani_geometry_dim")
        old = ppo.DualHeadActor(obs, ppo.GROUPS, "actor", 12, **options)
        state = old.state_dict()
        state["mani_head.0.weight"] = torch.nn.functional.pad(
            state["mani_head.0.weight"], (0, sum(GEOMETRY_WIDTHS.values()))
        )
        new.load_state_dict(state)
        torch.testing.assert_close(new(obs), old(obs), rtol=0, atol=0)
        torch.testing.assert_close(
            task.targets.decode(new(obs)), task.targets.decode(old(obs)), rtol=0, atol=0
        )
        torch.testing.assert_close(new.log_std_loco, old.log_std_loco, atol=0, rtol=0)
        z = torch.randn(4, 512)
        geo = torch.randn(4, sum(GEOMETRY_WIDTHS.values()))
        torch.testing.assert_close(
            new.mani_head(torch.cat((z, geo), -1)), old.mani_head(z), atol=1e-6, rtol=0
        )
    finally:
        env.close()


def test_guard_rolls_back_parameters_and_optimizer():
    cfg, env = make_env("brace", 0, worlds=4)
    try:
        v = ppo.DualHeadVector(env)
        cfg["ppo"]["rollout_steps"] = 4
        runner = OnPolicyRunner(v, ppo.runner_config(v, cfg), device="cpu")
        alg = runner.alg
        frozen = lambda name: name.startswith(("mlp.", "loco_head.", "log_std_loco"))
        saved = {
            name: value.clone() for name, value in alg.actor.state_dict().items() if frozen(name)
        }
        for _ in range(2):
            metrics = ppo.ppo_update(v, runner, 4)
            assert metrics["head/loco_samples"] == 0
            assert metrics["head/mani_geometry_gradient_max"] > 0
            for name, value in saved.items():
                assert torch.equal(value, alg.actor.state_dict()[name])
        before = [
            value.detach().clone()
            for group in alg.optimizer.param_groups
            for value in group["params"]
        ]
        step_counts = [state["step"].clone() for state in alg.optimizer.state.values()]
        alg.max_update_kl = 1e-12
        lr = alg.learning_rate
        result = ppo.ppo_update(v, runner, 4)
        assert result["ppo/rollback"] == 1 and alg.learning_rate == lr / 2
        after = [value for group in alg.optimizer.param_groups for value in group["params"]]
        assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
        assert all(
            torch.equal(step, state["step"])
            for step, state in zip(step_counts, alg.optimizer.state.values(), strict=True)
        )
    finally:
        env.close()


def test_standing_spawn_clear_all_nominal_slopes():
    for slope in (15, 20, 30, 40, 50, 60, 70, 80, 90):
        _, env = make_env("brace", 0, slope=slope, worlds=32)
        try:
            t = env.task
            state = t.pose_state()
            distance = t.switch_geometry(state, go2_feet_world(state)[0]).toe_setback
            assert ((distance >= 0.50) & (distance <= 1.0)).all()
            assert not t.collision.any() and not t.contact_count[:, 1:].any()
        finally:
            env.close()


@pytest.mark.parametrize(
    "designated_leg,permission,expected_press",
    [
        (0, True, True),
        (0, False, False),
        (1, True, False),
    ],
)
def test_physical_cap_contact(designated_leg, permission, expected_press):
    # Diagnostic start from the historical 30° / 0.75 m press record, frame 387.
    # This pose is excluded from the runtime RSI bank. The cap starts unpressed.
    qpos = torch.tensor(
        [
            0.0666551068,
            -0.0644761696,
            0.3224830925,
            0.9783006310,
            0.0128888087,
            -0.2067747712,
            0.0024416207,
            -0.5419510007,
            -0.7447567582,
            -0.9318687320,
            -0.3079187572,
            -0.0177363250,
            -1.5528327227,
            0.0917782336,
            1.0537407398,
            -1.9037295580,
            -0.1774272472,
            1.1474155188,
            -1.9328649044,
        ]
    )
    _, env = make_env("press", 0, slope=30, worlds=1)
    try:
        t = env.task
        q, qd = (value.clone() for value in t.qstate())
        q[0, :19] = qpos
        q[:, 19:] = 0
        qd.zero_()
        env.backend.set_state_tensor(t.rows, q, qd)
        t.reset_kind.fill_(2)
        t.attempt.fill_(permission)
        t.braced.fill_(permission)
        t.bank.legs.fill_(designated_leg)
        action = ((q[0, 7:19] - t.targets.midpoint) / t.targets.scale)[None]
        vector = ppo.DualHeadVector(env)
        for _ in range(3):
            _, _, done, _ = vector.step(action)
            if done[0]:
                break
        outcomes = dict(zip(t.OUTCOMES, t.last_stats["climb_outcomes"][0].tolist(), strict=True))
        assert done[0]
        assert bool(outcomes["press"]) == expected_press
        assert bool(outcomes["collision"]) != expected_press
        assert not outcomes["standing_press"]
    finally:
        env.close()


def test_wallward_progress_only_rewards_actual_approach():
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, "brace")
    cfg["climbing"]["mani_rsi"]["approach_progress_weight"] = 60.0
    env = ppo.build_env(
        cfg, num_envs=7, backend="mujoco", key=TaskKey(60, 0.75, 0.0, "FL"), reset=0
    )
    try:
        task = env.task
        before = task.pose_state()
        yaw = task.approach_goals[task.key_index, 2]
        forward = torch.stack((yaw.cos(), yaw.sin()), -1)
        toe = task.region.origin[task.key_index, :2]
        before[:, :2] = toe - 0.75 * forward
        before[3, :2] = toe[3] - 0.35 * forward[3]
        task.prev_state.copy_(before)
        after = before.clone()
        after[:, :2] += (
            torch.tensor([0.003, 0.0, -0.003, 0.003, 0.003, 0.003, 0.003])[:, None] * forward
        )
        clean = task.mode.clone()
        clean[4] = False
        task.reset_kind[5] = 1
        task.dual_region_support[6] = True
        torch.testing.assert_close(
            task._standing_approach_reward(after, clean),
            torch.tensor([0.18, 0.0, -0.18, 0.0, 0.0, 0.0, 0.0]),
            atol=3e-6,
            rtol=0,
        )
    finally:
        env.close()


def test_near_tracking_profile():
    distance = torch.tensor([0.35, 0.42, 0.46, 0.5, 0.8])
    torch.testing.assert_close(
        tracking_multiplier(distance, 0.15), torch.tensor([0.15, 0.15, 0.575, 1.0, 1.0])
    )
    torch.testing.assert_close(tracking_multiplier(distance, 1), torch.ones(5))


def test_each_foot_can_earn_progress_once():
    distance = torch.tensor([[0.4, 0.5], [0.5, 0.4]])
    best = (-distance / 0.32).exp()
    valid = torch.tensor([True, True])
    moved = distance.clone()
    moved[0, 0] = moved[1, 1] = 0.2
    gain = foot_progress(moved, best, valid, 0.32, True)
    torch.testing.assert_close(
        gain, ((-0.2 / torch.tensor(0.32)).exp() - (-0.4 / torch.tensor(0.32)).exp()).expand(2) / 2
    )
    assert not foot_progress(distance, best, valid, 0.32, True).any()
    assert not foot_progress(moved, best, valid, 0.32, True).any()
    assert not foot_progress(torch.zeros_like(moved), best, ~valid, 0.32, True).any()
    assert foot_progress(torch.zeros_like(moved), best, valid, 0.32, True).min() > 0


@pytest.mark.parametrize("start", [0, 1, 2])
def test_independent_reward_initialized_from_actual_feet(start):
    cfg = ppo.settings()
    ppo.configure_mani_rsi(cfg, "brace")
    cfg["climbing"]["mani_rsi"]["brace_reward"] = {"progress_mode": "independent-mean"}
    env = ppo.build_env(
        cfg, num_envs=4, backend="mujoco", key=TaskKey(15, 0.75, 0.0, "FL"), reset=start
    )
    try:
        from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS

        task = env.task
        feet = go2_feet_world(task.pose_state())[0][:, :2]
        sole = feet - GO2_FOOT_RADIUS * task.bank.normals[task.key_index, None]
        distance = task.region.rows(task.key_index).distance(sole)
        torch.testing.assert_close(task.best_reach, (-distance / 0.32).exp())
        task.front_distance.copy_(distance)
        assert not task._front_progress(task.mode)[0].any()
    finally:
        env.close()
