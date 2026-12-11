"""Full-Mani contract and stand/contact probes using MuJoCo on CPU."""

import math
from copy import deepcopy

import numpy as np
import pytest
import torch

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from rsl_rl.runners import OnPolicyRunner

from supermimic.push_elevator import ppo_climbing
from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.dual_head_ppo import stratified_indices
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.unilab.model import FEET

SLOPES = (15, 20, 30, 40, 50, 60, 70, 80, 90)


@pytest.mark.parametrize("slope", SLOPES)
def test_local_spawns_are_clear_on_all_slopes(slope):
    cfg = ppo.settings(full_mani=True)
    env = ppo.build_env(cfg, num_envs=32, backend="mujoco", key=TaskKey(slope, 0.75, 0, "FL"))
    try:
        task = env.task
        model = env.render_model
        data = mujoco.MjData(model)
        ground = model.geom("terrain").id
        controls = ppo.DualHeadVector(env)
        for reset, label in enumerate(("medium", "near")):
            task.fixed_reset = reset
            env.reset()
            state = task.pose_state()
            feet, _ = go2_feet_world(state)
            geo = task.switch_geometry(state, feet)
            lo, hi = cfg["mani_spawn"][label]
            assert ((geo.toe_setback >= lo) & (geo.toe_setback <= hi)).all()
            assert geo.lateral_error.abs().max() <= 0.10001
            assert geo.yaw_error.abs().max() <= math.radians(15) + 1e-5
            assert task.active_head.all() and not task.head_switched.any()
            assert not task.approached.any()
            assert (task.guidance(state).velocity[:, 0] > 0).all()
            obs = controls.get_observations()
            assert obs["task"][:, 3:].abs().sum(dim=-1).min() > 0
            assert obs["front_regions"].abs().sum(dim=-1).min() > 0
            p, v = task.qstate()
            torch.testing.assert_close(state[:, 7:19], task.default.expand(32, 12))
            assert not v.any()
            for qpos in p.numpy():
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                for contact in data.contact:
                    assert ground in contact.geom
                    other = next(int(g) for g in contact.geom if g != ground)
                    assert model.geom(other).name in FEET
                    assert contact.dist >= -1e-6
            for _ in range(3):
                _, _, _, extra = controls.step(task.previous_action.clone())
                assert extra["next_active_head"].all()
            assert not task.head_switched.any()
    finally:
        env.close()


def test_front_ramp_pair_changes_only_sliding_parameters():
    key = TaskKey(30, 0.75, 0, "FL")
    cfg = ppo.settings(full_mani=True)
    old = ppo.build_env(
        {**cfg, "front_foot_ramp_friction": 0.65}, backend="mujoco", num_envs=1, key=key
    )
    new = ppo.build_env(
        {**cfg, "front_foot_ramp_friction": 1.0}, backend="mujoco", num_envs=1, key=key
    )
    try:
        original, updated = old.render_model, new.render_model
        assert updated.npair == original.npair + 2
        for field in (
            "geom_friction",
            "geom_priority",
            "geom_condim",
            "actuator_gainprm",
            "actuator_forcerange",
            "body_mass",
            "jnt_stiffness",
            "dof_damping",
        ):
            np.testing.assert_array_equal(getattr(original, field), getattr(updated, field))
        np.testing.assert_allclose(updated.pair_friction[:, :2], 1)
        contacts = []
        for env in (old, new):
            task, m = env.task, env.render_model
            d = mujoco.MjData(m)
            d.qpos[:19] = task.bank.qpos[0].numpy()
            # Probe the same foot/ramp contact with a 4 mm inward shift.
            d.qpos[:3] -= 0.004 * task.bank.normals[0].numpy()
            mujoco.mj_forward(m, d)
            wall = m.geom("support_surface").id
            foot = {m.geom(name).id for name in FEET[:2]}
            contacts.append(
                {
                    tuple(c.geom): (c.friction.copy(), c.solref.copy(), c.solimp.copy(), c.dim)
                    for c in d.contact
                    if wall in c.geom and foot.intersection(c.geom)
                }
            )
        a, b = contacts
        assert len(a) == 2 and a.keys() == b.keys()
        for key in a:
            v, w = a[key], b[key]
            np.testing.assert_allclose(v[0][:2], 0.65)
            np.testing.assert_allclose(w[0][:2], 1.0)
            for i in (1, 2, 3):
                np.testing.assert_array_equal(v[i], w[i])
    finally:
        old.close()
        new.close()


def cpu_runner(env, cfg):
    vector = ppo.DualHeadVector(env)
    options = ppo.runner_config(vector, cfg)
    return (
        vector,
        OnPolicyRunner(vector, deepcopy(options), device="cpu"),
        ppo.resume_contract(env, cfg, options),
    )


def test_routing_model_initialization_and_strict_resume(tmp_path):
    legacy_cfg = ppo.settings()
    fixed_cfg = ppo.settings(full_mani=True)
    old = ppo.build_env(legacy_cfg, backend="mujoco", num_envs=4)
    new = ppo.build_env(fixed_cfg, backend="mujoco", num_envs=4)
    try:
        _, old_runner, legacy = cpu_runner(old, legacy_cfg)
        vector, new_runner, fixed = cpu_runner(new, fixed_cfg)
        # Make the source checkpoint carry stale course credit, and a learned std.
        old.task.success_count[old.task.mode] = 1
        old_runner.alg.actor.log_std_mani.data.sub_(0.6)
        ppo_climbing.save_checkpoint(
            tmp_path,
            ppo_climbing.checkpoint_payload(
                old, old_runner, legacy, legacy_cfg, 900, 11_000, {}, schema=ppo.SCHEMA
            ),
        )
        source = tmp_path / "checkpoint_000900.pt"
        origin = ppo.initialize_from_model(source, new_runner)
        assert origin["source_update"] == 900 and not new_runner.alg.optimizer.state
        assert not new.task.success_count.any()
        assert new_runner.alg.task_fixed and not old_runner.alg.task_fixed
        obs = vector.get_observations()
        assert torch.equal(obs["task_mode"], obs["active_head"])
        assert len(stratified_indices(obs, task_fixed=True)) == 2
        mask = obs["task_mode"].flatten()
        assert not obs["front_regions"][~mask].any() and not obs["task"][~mask, 3:].any()
        with torch.no_grad():
            torch.testing.assert_close(old_runner.alg.actor(obs), new_runner.alg.actor(obs))
            torch.testing.assert_close(old_runner.alg.critic(obs), new_runner.alg.critic(obs))
            torch.testing.assert_close(
                old_runner.alg.actor.exploration_std(), new_runner.alg.actor.exploration_std()
            )
            torch.testing.assert_close(
                old.task.targets.decode(old_runner.alg.actor(obs)),
                new.task.targets.decode(new_runner.alg.actor(obs)),
            )
        with pytest.raises(ValueError, match="Resume requires"):
            ppo_climbing.restore_training(new, new_runner, ppo.read_checkpoint(source), fixed)
        retained = ppo_climbing.checkpoint_payload(
            new, new_runner, fixed, fixed_cfg, 0, 0, origin, schema=ppo.SCHEMA
        )
        ppo_climbing.save_timed_checkpoint(tmp_path, retained, 0, (15,), numbered=True)
        new.task.success_count[new.task.mode] = 1
        ppo_climbing.restore_training(
            new, new_runner, ppo.read_checkpoint(tmp_path / "checkpoint.pt"), fixed
        )
        assert not new.task.success_count.any()
        assert (new.task.active_head == new.task.mode).all()
    finally:
        old.close()
        new.close()
