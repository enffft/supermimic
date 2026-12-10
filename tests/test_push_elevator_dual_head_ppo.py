"""Check the dual-head action, physical handoff and PPO math contracts."""

from copy import deepcopy
from math import cos, radians, sin

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("mujoco")
pytest.importorskip("rsl_rl")

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from supermimic.push_elevator import ppo_climbing
from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.dual_head_ppo import (
    DualHeadActor,
    DualHeadPPO,
    DualValueCritic,
    group_weights,
    stratified_batches,
    stratified_indices,
)
from supermimic.push_elevator.dual_head_task import DualHeadTask
from supermimic.push_elevator.unilab.curriculum import advance_terrain
from supermimic.push_elevator.unilab.feet import go2_feet_world

BACKENDS = [
    "mujoco",
    pytest.param(
        "mjwarp",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="requires mjwarp GPU worlds"
        ),
    ),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("slope", [15, 30, 60, 90])
def test_physical_handoff_and_action_contract(slope, backend):
    cfg = ppo.settings()
    key = TaskKey(slope, 0.75, 0.0, "FL")
    env = ppo.build_env(cfg, num_envs=4, backend=backend, key=key, reset=0)
    reference_cfg = deepcopy(cfg)
    reference_cfg["head_switch"]["confirmation_steps"] = 4
    reference_env = ppo.build_env(reference_cfg, num_envs=4, backend=backend, key=key, reset=0)
    wall = ppo.build_env(cfg, num_envs=4, backend=backend, key=key, reset=1)
    try:
        task = env.task
        assert not task.active_head.any()
        assert wall.task.active_head.all() and not wall.task.head_switched.any()
        torch.testing.assert_close(wall.task.pose_state()[:, 7:19], task.default.expand(4, 12))
        assert (
            (task.bank.qpos[:, 7:19] > task.targets.lower)
            & (task.bank.qpos[:, 7:19] < task.targets.upper)
        ).all()

        vector = ppo.DualHeadVector(env)
        reference_vector = ppo.DualHeadVector(reference_env)
        obs = vector.get_observations()
        torch.testing.assert_close(obs["proprio"][:, -12:], task.previous_action)
        assert obs["task_mode"].all() and not obs["task"][:, 3:].any()
        actor = DualHeadActor(obs, ppo.GROUPS, "actor", 12, **ppo.actor_options(task, cfg)).to(
            task.device
        )
        with torch.no_grad():
            means = actor(obs)
            obs["active_head"].fill_(True)
            means_mani = actor(obs)
        for mean in (means, means_mani):
            torch.testing.assert_close(
                task.targets.decode(mean), task.default.expand_as(mean), atol=0.003, rtol=0
            )
        torch.testing.assert_close(
            actor.exploration_std() * task.targets.scale,
            task.default.new_tensor([0.075, 0.15])[:, None].expand(2, 12),
        )

        # Put one ordinary stand just past the line. Two other stands at the same
        # station fail yaw and lateral alignment respectively, and one stays far.
        position, velocity = (state.clone() for state in task.qstate())
        goal = task.approach_goals[task.key_index]
        direction = torch.stack((goal[:, 2].cos(), goal[:, 2].sin()), -1)
        side = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        position[:3, :2] = (goal[:, :2] - 0.12 * direction)[:3]
        bad_yaw = (float(goal[1, 2]) + radians(35)) / 2
        position[1, 3:7] = position.new_tensor([cos(bad_yaw), 0, 0, sin(bad_yaw)])
        position[2, :2] += 0.24 * side[2]
        for e in (env, reference_env):
            e.backend.set_state_tensor(e.task.rows, position, velocity)
        state = task.pose_state()
        geo = task.switch_geometry(state, go2_feet_world(state)[0])
        assert task.can_switch(geo).tolist() == [True, False, False, False]
        assert float(geo.front_clearance[0].min()) > 0.25
        neutral = task.previous_action.clone()
        for index in range(3):
            current_obs, _, done, extra = vector.step(neutral)
            other_obs, _, _, _ = reference_vector.step(neutral)
            assert not done.any()
            assert bool(extra["next_active_head"][0]) == (index == 2)
            assert not extra["next_active_head"][1:].any()
        assert task.head_switched.tolist() == [True, False, False, False]
        assert not reference_env.task.head_switched.any()
        assert not task.contact_count[0, 1, :2].any()
        assert not task.last_terms["climb/region"][0]
        assert current_obs["front_regions"][0].any() and not other_obs["front_regions"].any()
        torch.testing.assert_close(current_obs["proprio"], other_obs["proprio"])
        for measured, expected in zip(task.qstate(), reference_env.task.qstate(), strict=True):
            torch.testing.assert_close(measured, expected)
        torch.testing.assert_close(task.previous_target, reference_env.task.previous_target)

        # First Mani action is charged from the preceding physical target; no
        # head change modifies the affine mapping or action history.
        prior = task.previous_target.clone()
        next_action = neutral.clone()
        next_action[0] += 0.05
        after, _, _, _ = vector.step(next_action)
        delta = task.previous_target[0] - prior[0]
        torch.testing.assert_close(
            task.last_terms["climb/target_rate"][0],
            task.dt * cfg["climbing"]["rewards"]["target_rate"] * delta.square().sum(),
        )
        assert task.jump_count == 1
        torch.testing.assert_close(task.jump_max, delta.abs().max())
        torch.testing.assert_close(after["proprio"][:, -12:], next_action)
        state[:, 0] -= 1.0
        task._advance_head(state, go2_feet_world(state)[0])
        assert task.active_head[0] and task.head_switched.sum() == 1
        env.reset()
        assert not task.active_head.any() and not task.head_switched.any()
    finally:
        for e in (env, reference_env, wall):
            e.close()


def ppo_with_observations(head=(0, 0, 1, 1), task=(0, 1, 1, 1), horizon=2):
    torch.manual_seed(36)
    n = len(head)
    obs = TensorDict(
        {name: torch.randn(n, width) for name, width in DualHeadTask.OBS_WIDTHS.items()},
        batch_size=[n],
    )
    obs["active_head"] = torch.tensor(head).bool()[:, None]
    obs["task_mode"] = torch.tensor(task).bool()[:, None]
    actor = DualHeadActor(
        obs,
        ppo.GROUPS,
        "actor",
        12,
        initial_action=[0.3] * 12,
        initial_std=[[0.075] * 12, [0.15] * 12],
    )
    critic = DualValueCritic(obs, ppo.GROUPS, "critic", 1)
    alg = DualHeadPPO(
        actor,
        critic,
        RolloutStorage("rl", n, horizon, obs, [12]),
        num_mini_batches=2,
        num_learning_epochs=1,
        gamma=0.9,
        lam=0.8,
    )
    return alg, obs


@pytest.mark.parametrize("backend", BACKENDS)
def test_timeout_at_handoff_keeps_terminal_head(backend):
    cfg = ppo.settings()
    env = ppo.build_env(cfg, num_envs=1, backend=backend, key=TaskKey(15, 0.75, 0.0, "FL"), reset=0)
    try:
        task = env.task
        vector = ppo.DualHeadVector(env)
        position, velocity = (tensor.clone() for tensor in task.qstate())
        goal = task.approach_goals[task.key_index[0]]
        position[0, :2] = goal[:2] - 0.09 * torch.stack((goal[2].cos(), goal[2].sin()))
        env.backend.set_state_tensor(task.rows, position, velocity)
        for _ in range(2):
            _, _, done, meta = vector.step(task.previous_action.clone())
            assert not done.any() and not meta["next_active_head"].any()
        env.set_episode_length_buf(
            torch.full_like(env.episode_length_buf, env.max_episode_length - 1)
        )
        obs, _, done, meta = vector.step(task.previous_action.clone())
        assert done.all() and meta["truncated"].all() and not meta["terminated"].any()
        assert meta["next_active_head"].all() and meta["terminal"]["active_head"].all()
        assert not obs["active_head"].any() and not task.head_switched.any()
    finally:
        env.close()


@pytest.mark.parametrize("head", [0, 1])
def test_log_prob_and_routed_gradients(head):
    alg, obs = ppo_with_observations()
    actor = alg.actor
    share = obs["active_head"].flatten().long() == head
    with torch.no_grad():
        action = alg.act(obs)
        old_log_prob = alg.transition.actions_log_prob.clone()
        mean, std = alg.transition.distribution_params
    actor(obs, stochastic_output=True)
    log_prob = actor.get_output_log_prob(action)
    torch.testing.assert_close(log_prob, old_log_prob)
    torch.testing.assert_close(std[0], torch.full((12,), 0.075))
    torch.testing.assert_close(std[-1], torch.full((12,), 0.15))
    forced_raw = action + 1.5
    assert not torch.allclose(
        actor.get_output_log_prob(forced_raw), actor.get_output_log_prob(forced_raw.clamp(-1, 1))
    )
    assert not torch.any(actor.get_kl_divergence((mean, std), actor.output_distribution_params))
    (-log_prob[share].mean()).backward()
    for index, branch in enumerate(alg.actor_heads):
        for param in branch:
            assert bool(param.grad.abs().sum() > 0) == (head == index)
    assert actor.mlp[1].weight.grad.abs().sum() > 0

    # With distinct value biases, a Mani approach row uses Mani's value even
    # though its sampled action uses Loco. Head toggling has no terminal effect.
    with torch.no_grad():
        for layer, bias in ((alg.critic.loco_value[-1], 3), (alg.critic.mani_value[-1], 7)):
            layer.weight.zero_()
            layer.bias.fill_(bias)
        torch.testing.assert_close(alg.critic(obs).flatten(), torch.tensor([3.0, 7.0, 7.0, 7.0]))


def extras(next_obs, done, *, timeout=None, terminal=None):
    if timeout is None:
        timeout = torch.zeros_like(done)
    return {
        "terminated": done & ~timeout,
        "truncated": timeout,
        "next_active_head": next_obs["active_head"].flatten(),
        "timeout": timeout,
        "terminal": terminal,
    }


def test_cross_head_gae_timeout_strata_and_balanced_losses():
    alg, state = ppo_with_observations(head=(0, 0, 0, 1), task=(0, 1, 1, 1))
    after = state.clone()
    after["active_head"][1:3] = True
    zeros = torch.zeros(4, dtype=torch.bool)
    with torch.no_grad():
        for p in alg.critic.parameters():
            p.zero_()
        alg.act(state)
        alg.process_env_step(after, torch.tensor([1.0, 0.0, 0.0, 1.0]), zeros, extras(after, zeros))
        alg.act(after)
        done = torch.ones(4, dtype=torch.bool)
        alg.process_env_step(after, torch.tensor([1.0, 3.0, 5.0, 1.0]), done, extras(after, done))
        alg.compute_returns(after)
    st = alg.storage
    assert not st.dones[0, 1:3].any() and st.dones[1].all()
    assert not st.observations["active_head"][0, 1:3].any()
    assert alg.transition_outcomes["next_active_head"][0, 1:3].all()
    torch.testing.assert_close(st.returns[0, 1:3, 0], 0.9 * 0.8 * torch.tensor([3.0, 5.0]))
    for head in (False, True):
        samples = st.advantages[st.observations["active_head"].squeeze(-1) == head]
        torch.testing.assert_close(samples.mean(), torch.zeros(()), atol=1e-6, rtol=0)
        torch.testing.assert_close(samples.std(correction=0), torch.ones(()))

    obs = st.observations.flatten(0, 1)
    batches = stratified_batches(stratified_indices(obs), 2)
    torch.testing.assert_close(batches.flatten().sort().values, torch.arange(8))
    assert obs["active_head"][batches].sum((1, 2)).tolist() == [2, 2]
    stats = alg.update()
    assert stats["head/loco_samples"] == 4 and stats["head/mani_samples"] == 4

    # Unequal batch counts still weight each head/task by one-half. Value uses
    # the unnormalized returns, and the ratio is exactly one on unchanged weights.
    alg, obs = ppo_with_observations(head=(0, 0, 0, 1), task=(0, 0, 1, 1), horizon=1)
    with torch.no_grad():
        raw = alg.act(obs)
    head_groups = group_weights(obs["active_head"].flatten())
    task_groups = group_weights(obs["task_mode"].flatten())
    batch = RolloutStorage.Batch(
        observations=obs,
        actions=raw,
        advantages=torch.tensor([[1.0], [1.0], [1.0], [5.0]]),
        values=alg.transition.values,
        returns=alg.transition.values + torch.tensor([[1.0], [1.0], [2.0], [2.0]]),
        old_actions_log_prob=alg.transition.actions_log_prob,
        old_distribution_params=alg.transition.distribution_params,
    )
    loss, terms = alg._loss(batch, head_groups, task_groups)
    torch.testing.assert_close(terms[0], torch.tensor([-1.0, -5.0]))
    torch.testing.assert_close(terms[4], torch.tensor([1.0, 4.0]))
    torch.testing.assert_close(loss, torch.tensor(-0.5) - alg.entropy_coef * terms[1].mean())

    # Timeout uses the terminal value while an actual termination does not bootstrap.
    done = torch.ones(4, dtype=torch.bool)
    timeout = torch.tensor([False, True, False, False])
    terminal = obs[timeout].clone()
    terminal["active_head"].fill_(True)
    with torch.no_grad():
        terminal_value = alg.critic(terminal).squeeze()
        alg.process_env_step(
            obs, torch.ones(4), done, extras(obs, done, timeout=timeout, terminal=terminal)
        )
    torch.testing.assert_close(alg.storage.rewards[0, 1, 0], 1 + 0.9 * terminal_value)
    torch.testing.assert_close(alg.storage.rewards[0, [0, 2, 3], 0], torch.ones(3))
    assert alg.transition_outcomes["truncated"][0].tolist() == timeout.tolist()


def test_empty_head_skips_parameters_with_existing_adam_momentum():
    alg, obs = ppo_with_observations(horizon=1)
    for remove in (False, True):
        if remove:
            obs["active_head"].zero_()
            obs["task_mode"].zero_()
        skipped = (*alg.actor_heads[1], *alg.value_heads[1])
        original = [p.detach().clone() for p in skipped]
        done = torch.zeros(4, dtype=torch.bool)
        with torch.no_grad():
            alg.act(obs)
            alg.process_env_step(obs, torch.arange(4.0), done, extras(obs, done))
            alg.compute_returns(obs)
        stats = alg.update()
        if remove:
            assert stats["head/mani_samples"] == 0
            assert stats["ppo/mani_policy_loss"] == stats["ppo/mani_value_loss"] == 0
            assert all(torch.equal(a, b) for a, b in zip(skipped, original, strict=True))
        else:
            assert any(not torch.equal(a, b) for a, b in zip(skipped, original, strict=True))


def test_independent_credit_rules():
    level = torch.zeros(2, dtype=torch.long)
    credit = torch.zeros_like(level)
    for current in range(8):
        for success, expected_credit, expected_level in (
            (True, 1, current),
            (False, 1, current),
            (True, 0, current + 1),
        ):
            level, credit, _ = advance_terrain(
                level, credit, torch.tensor([success, False]), max_level=8, required=2
            )
            assert level.tolist() == [expected_level, 0]
            assert credit.tolist() == [expected_credit, 0]
    level, credit, promoted = advance_terrain(
        level, credit, torch.tensor([True, False]), max_level=8, required=2
    )
    assert level.tolist() == [8, 0] and not credit.any() and not promoted.any()


def test_timed_checkpoint_preserves_closest_update_and_latest(tmp_path):
    for update, elapsed, previous in (
        (1, 1700, 0),
        (2, 1810, 1700),
        (3, 3598, 1810),
        (4, 3615, 3598),
    ):
        ppo_climbing.save_timed_checkpoint(
            tmp_path,
            {"update": update, "elapsed": elapsed},
            previous,
            (30, 60),
            numbered=update in (1, 4),
        )
    for label, expected in (("030min", 2), ("060min", 3), ("000001", 1), ("000004", 4)):
        assert (
            torch.load(tmp_path / f"checkpoint_{label}.pt", weights_only=True)["update"] == expected
        )
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=True)["update"] == 4


def test_mixed_mujoco_update_and_strict_resume(tmp_path):
    cfg = ppo.settings()
    cfg["ppo"].update(rollout_steps=16, minibatch_size=64)
    env = ppo.build_env(cfg, num_envs=16, backend="mujoco")
    try:
        torch.manual_seed(cfg["seed"])
        vector = ppo.DualHeadVector(env)
        runner_cfg = ppo.runner_config(vector, cfg)
        runner = OnPolicyRunner(vector, deepcopy(runner_cfg), device="cpu")
        contract = ppo.resume_contract(env, cfg, runner_cfg)
        stats = ppo.ppo_update(vector, runner, 16)
        assert stats["ppo/minibatches_per_epoch"] == 4
        assert all(stats[f"head/{name}_samples"] > 0 for name in ("loco", "mani"))
        assert stats["head/loco_samples"] + stats["head/mani_samples"] == 256
        changes = [delta for name, delta in stats.items() if name.endswith("_parameter_change")]
        assert len(changes) == 8 and all(delta > 0 for delta in changes)
        ppo_climbing.save_checkpoint(
            tmp_path,
            ppo_climbing.checkpoint_payload(
                env, runner, contract, cfg, 1, 10, {}, schema=ppo.SCHEMA
            ),
        )
        saved = ppo.read_checkpoint(tmp_path / "checkpoint.pt")
        env.task.success_count[env.task.mode] = 1
        with pytest.raises(ValueError, match="original environment"):
            ppo_climbing.restore_training(env, runner, saved, {**contract, "envs": 32})
        restored = OnPolicyRunner(vector, deepcopy(runner_cfg), device="cpu")
        ppo_climbing.restore_training(env, restored, saved, contract)
        assert not env.task.success_count.any()
        assert runner.alg.learning_rate == restored.alg.learning_rate
        assert len(restored.alg.optimizer.state) == len(runner.alg.optimizer.state)
        obs = vector.get_observations()
        torch.testing.assert_close(restored.alg.actor(obs), runner.alg.actor(obs))
        torch.testing.assert_close(restored.alg.critic(obs), runner.alg.critic(obs))
        assert ppo.ppo_update(vector, restored, 16)["head/mani_samples"] > 0
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires mjwarp GPU worlds")
def test_mjwarp_course_reset_and_checkpoint_credit(tmp_path):
    cfg = ppo.settings()
    env = ppo.build_env(cfg, num_envs=8)
    try:
        t = env.task
        vector = ppo.DualHeadVector(env)
        runner_cfg = ppo.runner_config(vector, cfg)
        runner = OnPolicyRunner(vector, deepcopy(runner_cfg), device=str(env.device))
        contract = ppo.resume_contract(env, cfg, runner_cfg)
        first, other = t.rows[t.mode][:2].split(1)

        def complete(success):
            t.mani_metrics[first, 1] = 500
            t.approached[first] = t.braced[first] = success
            t.episode_fall[first] = not success
            t.episode_settled[first] = False
            t.finish_mani(first)
            env.reset(first)
            assert t.terrain_level[other].item() == 0
            assert not t.head_switched[first] and t.time_since_switch[first] == 0
            assert t.active_head[first] == t.direct_mani[first].long()

        for level, slope in enumerate(t.slopes):
            assert t.terrain_level[first].item() == level
            assert t.bank.keys[int(t.key_index[first])].slope == slope
            complete(True)
            assert t.success_count[first].item() == int(slope < 90)
            complete(False)
            assert t.success_count[first].item() == int(slope < 90)
            if slope == 20:
                ppo_climbing.save_checkpoint(
                    tmp_path,
                    ppo_climbing.checkpoint_payload(
                        env, runner, contract, cfg, 3, 10, {}, schema=ppo.SCHEMA
                    ),
                )
                payload = ppo.read_checkpoint(tmp_path / "checkpoint.pt")
                with pytest.raises(ValueError, match="schema"):
                    ppo_climbing.read_checkpoint(tmp_path / "checkpoint.pt")
                t.success_count.zero_()
                ppo_climbing.restore_training(env, runner, payload, contract)
                assert t.success_count[first].item() == 1
                assert t.terrain_level[first].item() == level
            complete(True)
        assert t.promotion_count.item() == 8
        assert t.terrain_level[first].item() == 8 and not t.success_count[first]
    finally:
        env.close()
