"""Go2 UniLab task contracts and CPU/device-resident physical acceptance."""

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("unilab")
pytest.importorskip("unisim")

import mujoco as mj

from supermimic.push_elevator.configuration_bank import ConfigurationBank, TaskKey
from supermimic.push_elevator.rewards import gait_reward_terms
from supermimic.push_elevator.scene import CONFIGS, SPEC, load_config
from supermimic.push_elevator.unilab.curriculum import ManipulationCurriculum, VelocityCurriculum
from supermimic.push_elevator.unilab.env import DEFAULT_BANK, TASK_NAME, RslGo2Env, make_env
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.unilab.model import build_model
from supermimic.push_elevator.unilab.train import CheckpointRunner, actor_contract, ppo_config
from supermimic.tasks.velocity_reward import velocity_reward_terms

CFG = yaml.safe_load((CONFIGS / "unilab.yaml").read_text())
SL = (30, 40, 50, 60, 70, 80, 90)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires free CUDA runtime")


def test_velocity_promotion_and_old_skill_sampling():
    cfg = CFG["loco"]
    curriculum = VelocityCurriculum(cfg, 0, False, "cpu")
    valid = [0, 0.02**2, 0, 0, 100, 0, 0, 0, 100, 0.3, 0.45, 0.0]
    static = [0, 0, 0, 0.04, 0, 0, 100, 0, 100, 0.3, 0, 0]
    failed = valid.copy()
    failed[7] = 1
    curriculum.consume([failed] * 128 + [static] * 128)
    assert curriculum.stage == 0 and "fall_rate" in curriculum.metrics["unmet"]
    good_a = [valid] * 240 + [static] * 16
    curriculum.consume(good_a)
    assert curriculum.stage == 0 and curriculum.streak == 1
    restored = VelocityCurriculum(cfg, 0, False, "cpu")
    restored.load_state_dict(curriculum.state_dict())
    restored.consume(good_a)
    assert restored.stage == 1
    generator = torch.Generator().manual_seed(12)
    commands, stages = restored.sample(10000, generator)
    assert abs(float((stages == 0).float().mean()) - 0.35) < 0.02
    assert torch.equal(commands[stages == 0, 1:], torch.zeros_like(commands[stages == 0, 1:]))
    good_b = []
    for vx, vy in ((0.6, 0.0), (-0.17, 0.0), (0.02, 0.14), (-0.02, -0.14)):
        good_b += [[1, 0.03**2, 0.04**2, 0, 100, 100, 0, 0, 100, 0.3, vx, vy]] * 64
    restored.consume(good_b * 2)
    assert restored.stage == 2
    commands, stages = restored.sample(10000, generator)
    assert abs(float((stages == 1).float().mean()) - 0.25) < 0.02
    assert abs(float((stages == 0).float().mean()) - 0.25) < 0.02
    assert commands[:, 0].min() < -0.39 and commands[:, 0].max() > 0.99
    assert commands[:, 1].min() < -0.29 and commands[:, 2].max() > 0.79


def test_manipulation_curriculum_only_counts_full_starts():
    curriculum = ManipulationCurriculum(CFG["mani"], SL, "brace", 0, False)
    row = [0, 2, 0, 1, 0, 0, 3, 1, 0.04, 5, 0.08, 0.27]
    curriculum.consume([row] * 512)
    assert not curriculum.evaluations and curriculum.level == 0
    assert curriculum.reset_success[0][2] == 512
    full = [0, 0, *row[2:]]
    failed = full.copy()
    failed[3] = 0
    curriculum.consume([failed] * 256)
    assert curriculum.metrics["unmet"] == ["success"]
    curriculum.consume([full] * 256)
    restored = ManipulationCurriculum(CFG["mani"], SL, "brace", 0, False)
    restored.load_state_dict(curriculum.state_dict())
    assert restored.level == 0 and restored.streak == 1
    restored.consume([full] * 256)
    assert restored.level == 1


def case(backend, phase="loco", key=None, **kwargs):
    return make_env(backend_type=backend, num_envs=4, phase=phase, fixed_key=key, **kwargs)


@pytest.mark.parametrize("backend", ["mujoco", pytest.param("mjwarp", marks=CUDA)])
def test_observation_and_reset_isolation(backend):
    env = case(backend, phase="brace", key=TaskKey(60, 1.0, 0.0, "FL"), force_mani=True)
    try:
        v = RslGo2Env(env)
        obs = v.get_observations()
        assert [obs[k].shape[-1] for k in ("proprio", "task", "privileged")] == [210, 12, 19]
        assert torch.all(obs["task"][:, :3] == 0)
        initial = env.get_student_observation()["task"].clone()
        assert len(env.get_student_observation()) == 2
        action = torch.zeros(4, 12, device=env.device)
        action[:, 1] = 0.6
        for _ in range(14):
            v.step(action)
        torch.testing.assert_close(initial, env.get_student_observation()["task"])
        assert torch.max((env.get_teacher_observation()["task"] - initial).abs()) > 0.001
        q0 = env.task.pose_state().clone()
        history = env.task.history.clone()
        env.reset(env.task.rows[:1])
        torch.testing.assert_close(q0[1:], env.task.pose_state()[1:])
        torch.testing.assert_close(history[1:], env.task.history[1:])
        assert torch.ne(env.task.initial_goal[0], initial[0, 4:11]).any()
        env.reset_goal_memory(env.task.rows[:1])
        assert torch.count_nonzero(env.task.initial_goal[0]) == 0
        fresh = torch.arange(7.0, device=env.device)[None]
        env.on_task_trigger(env.task.rows[:1], fresh)
        torch.testing.assert_close(env.get_student_observation()["task"][:1, 4:11], fresh)
        assert int(env.overflow) == 0
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco", pytest.param("mjwarp", marks=CUDA)])
def test_loco_reward_terms_and_history(backend):
    env = case(backend, fixed_command=(0.35, -0.05, 0.2), full_start=True)
    try:
        vector = RslGo2Env(env)
        vector.get_observations()
        clean = torch.linspace(-1.3, 1.3, 12, device=env.device).repeat(4, 1)
        prev = env.task.previous_action.clone()
        obs, reward, _, _ = vector.step(clean)
        t = env.task
        assert torch.all(obs["task"][:, 3:] == 0)
        torch.testing.assert_close(t.previous_action, clean)
        torch.testing.assert_close(t.executed_action, clean.clamp(-1, 1))
        params = t.velocity_params
        terms = velocity_reward_terms(
            t.prev_state,
            t.current_state,
            t.command,
            clean,
            prev,
            params,
            measured_torque=t.torque,
        )
        feet, velocities = go2_feet_world(t.current_state)
        terms.update(
            gait_reward_terms(
                feet, velocities, 0.022, t.command, load_config()["training"]["gait_reward"]
            )
        )
        absolute = {}
        for name, expected in terms.items():
            actual = t.last_terms[f"loco/{name}"]
            torch.testing.assert_close(expected * 0.02, actual)
            absolute[name] = float((expected * 0.02 - actual).abs().max())
        torch.testing.assert_close(reward, torch.stack(tuple(t.last_terms.values())).sum(0))
        assert set(absolute) == set(terms)
        assert float(t.previous_target.max()) < 2
        assert int(env.overflow) == 0
    finally:
        env.close()


@pytest.mark.parametrize("slope", [30, 60, 90])
def test_cpu_fixture_geometry(slope, tmp_path):
    config = load_config()
    key = TaskKey(slope, 1.0, 0.1, "FL")
    m, _ = build_model(config, tmp_path / "test.xml", key, dt=0.002, visual=False)
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    theta = np.radians(slope)
    normal = np.array([-np.sin(theta), 0, np.cos(theta)])
    np.testing.assert_allclose(d.xaxis[m.joint("button_0").id], -normal, atol=1e-7)
    box_n = d.geom_xmat[m.geom("support_surface").id].reshape(3, 3)[:, 2]
    np.testing.assert_allclose(box_n, normal, atol=1e-7)
    center = d.xpos[m.body("button_0").id] - 0.004 * normal
    assert center[2] == pytest.approx(np.sin(theta))
    assert center[1] == pytest.approx(0.1)


@CUDA
def test_mjwarp_mixed_world_geometry_and_reward_mask():
    env = make_env(num_envs=32, phase="brace", full_start=True, slope=90)
    try:
        vector = RslGo2Env(env)
        obs = vector.get_observations()
        task = env.task
        assert task.mode.any() and (~task.mode).any()
        assert task.key_index[task.mode].unique().numel() > 3
        assert (task.level[task.mode] == 6).any()
        assert (task.level[task.mode] < 6).any()
        assert torch.count_nonzero(obs["task"][task.mode, :3]) == 0
        assert torch.count_nonzero(obs["task"][~task.mode, 4:]) == 0
        ctl = task.bank.caps[task.key_index, 0]
        fixtures = task.fixture_rows
        bind = fixtures.bindings["body_pos"][:, fixtures.buttons[0]]
        torch.testing.assert_close(bind[task.mode], ctl[task.mode])
        assert (bind[~task.mode, 2] < -47).all()
        for _ in range(10):
            vector.step(torch.zeros(env.num_envs, 12, device=env.device))
        assert all(
            torch.count_nonzero(v[task.mode]) == 0
            for k, v in task.last_terms.items()
            if k.startswith("loco/")
        )
        assert all(
            torch.count_nonzero(v[~task.mode]) == 0
            for k, v in task.last_terms.items()
            if k.startswith("mani/")
        )
        assert torch.count_nonzero(task.contact_force[~task.mode, 1:]) == 0
        assert int(env.overflow) == 0
    finally:
        env.close()


@pytest.mark.parametrize("dt", [0.002, 0.005])
@pytest.mark.parametrize("backend", ["mujoco", pytest.param("mjwarp", marks=CUDA)])
def test_real_button_response(backend, dt):
    # A stage-two pose is diagnostic-only. This test does not produce any new
    # single-foot references or use one in the rollout/reset curriculum.
    key = TaskKey(90, 1.0, 0.0, "FL")
    bank = ConfigurationBank.load(DEFAULT_BANK.with_name("configuration_bank.json.gz"))
    candidate = bank.query(key)
    env = case(backend, phase="button", key=key, force_mani=True, full_start=True, sim_dt=dt)
    try:
        env.reset()
        task = env.task
        p, v = task.qstate()
        p, v = p.clone(), v.clone()
        p[0, :19] = torch.as_tensor(candidate.qpos[2], dtype=p.dtype, device=p.device)
        p[0, 19:] = 0
        v.zero_()
        env.backend.set_state_tensor(task.rows[:1], p[:1].contiguous(), v[:1].contiguous())
        target = task.default.expand(env.num_envs, 12).clone()
        target[0] = p[0, 7:19]
        ctrl = target[:, task.actuator_order].contiguous()
        positions, loads = [], []
        for _ in range(round(0.07 / dt)):
            env.backend.step_tensor(ctrl, 1)
            task.measure()
            positions.append(float(task.displacement[0, 0]))
            loads.append(float(task.button_force[0, 0]))
        print(
            f"button {backend} dt={dt}: peak={max(positions) * 1000:.3f} mm, "
            f"normal_force={max(loads):.3f} N"
        )
        assert max(positions) > 0.0025, (backend, dt, positions, loads)
        assert max(loads) > 0.10
        assert task.press_candidate[0]
        assert not task.press_candidate[1:].any()
        assert float(task.displacement[1:, 0].abs().max()) < 0.0001
    finally:
        env.close()


def test_same_actor_checkpoint_inheritance(tmp_path):
    loco = case("mujoco")
    mani = case("mujoco", phase="brace", force_mani=True)
    try:
        lv, mv = RslGo2Env(loco), RslGo2Env(mani)
        runner = CheckpointRunner(lv, ppo_config(lv, steps=1))
        old = runner.alg.get_policy()(lv.get_observations())
        p = tmp_path / "loco.pt"
        runner.save(p)
        same = CheckpointRunner(lv, ppo_config(lv, steps=1))
        same.restore(p)
        assert same.current_learning_iteration == 1
        handover = CheckpointRunner(mv, ppo_config(mv, steps=1))
        handover.restore(p, actor_only=True)
        torch.testing.assert_close(handover.alg.get_policy()(lv.get_observations()), old)
        assert handover.alg.get_policy()(mv.get_observations()).shape == (4, 12)
        with pytest.raises(ValueError, match="identical phase"):
            handover.restore(p)
        assert len(actor_contract()["joints"]) == len(SPEC.joint_names)
    finally:
        loco.close()
        mani.close()


@CUDA
@pytest.mark.parametrize("slope", [30, 60, 90])
def test_cpu_gpu_solved_pose_and_contact_alignment(slope):
    import warp as wp

    key = TaskKey(slope, 1.0, 0.0, "FL")
    cpu = case("mujoco", "brace", key, force_mani=True, reset_kind=2, full_start=True)
    gpu = case("mjwarp", "brace", key, force_mani=True, reset_kind=2, full_start=True)
    try:
        for env in (cpu, gpu):
            env.reset()
        torch.testing.assert_close(
            cpu.task.pose_state(), gpu.task.pose_state().cpu(), atol=2e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            cpu.get_observations()["obs"], gpu.get_observations()["obs"].cpu(), atol=2e-6, rtol=1e-6
        )
        for env in (cpu, gpu):
            task = env.task
            p, v = (x.clone() for x in task.qstate())
            # Load the front spheres by 1.5 mm for sensor verification. This
            # diagnostic is independent of warm-start stability under PD.
            p[:, :3] -= 0.0015 * task.bank.normals[0]
            p[:, 2] -= 0.0007
            env.backend.set_state_tensor(task.rows, p.contiguous(), v.contiguous())
            ctrl = task.previous_target[:, task.actuator_order].contiguous()
            env.backend.step_tensor(ctrl, 1)
            task.measure()
        model = gpu.render_model
        angle = wp.to_torch(gpu.backend._device_data.xaxis)[0, model.joint("button_0").id].cpu()
        normal = cpu.task.bank.normals[0]
        torch.testing.assert_close(angle, -normal, atol=2e-6, rtol=1e-6)
        wall = model.geom("support_surface").id
        wall_normal = wp.to_torch(gpu.backend._device_data.geom_xmat)[0, wall, :, 2].cpu()
        torch.testing.assert_close(wall_normal, normal, atol=2e-6, rtol=1e-6)
        p0 = cpu.task.pose_state()
        p1 = gpu.task.pose_state().cpu()
        torch.testing.assert_close(p0[:, :19], p1[:, :19], atol=0.008, rtol=0.002)
        assert (cpu.task.contact_force[:, 0, 2:, 2] > 0).any()
        assert (gpu.task.contact_force[:, 0, 2:, 2] > 0).any()
        assert (cpu.task.preferred_support_force > 0).any()
        assert (gpu.task.preferred_support_force > 0).any()
    finally:
        cpu.close()
        gpu.close()


def test_registered_unilab_entry():
    from unilab.base import registry

    env = registry.make(TASK_NAME, num_envs=2, sim_backend="mujoco")
    try:
        assert env.get_observations()["obs"].shape == (2, 241)
    finally:
        env.close()


def test_historical_reward_core_matches_frozen_source():
    import ast
    from supermimic.tasks import velocity_reward

    historical = CONFIGS.parents[1] / (
        "docs/group_meeting_20261106/data/source_snapshot/src/supermimic/tasks/velocity_reward.py"
    )
    current = ast.parse(open(velocity_reward.__file__).read())
    archived = ast.parse(historical.read_text())
    current = next(
        node
        for node in current.body
        if isinstance(node, ast.FunctionDef) and node.name == "velocity_reward_terms"
    )
    archived = next(
        node
        for node in archived.body
        if isinstance(node, ast.FunctionDef) and node.name == "velocity_reward_terms"
    )
    # The frozen version adds the gait rates in its common function. The
    # UniLab task calls the same gait equations separately on batched FK.
    assert (
        ast.unparse(archived.body[-2])
        == "terms.update(go2_gait_reward_terms(s_next, goal, params.cfg.gait))"
    )
    archived.body.pop(-2)
    assert ast.dump(current) == ast.dump(archived)


def test_button_curriculum_keeps_nominal_start_and_full_wall_grid():
    from supermimic.push_elevator.unilab.model import TrainingBank

    bank = TrainingBank(DEFAULT_BANK, load_config(), "cpu", button_curriculum=CFG["mani"])
    unit = (torch.arange(150, dtype=torch.float32) + 0.5) / 150

    def samples(level):
        return bank.sample_indices(torch.full((unit.numel(),), level, dtype=torch.long), unit)

    assert samples(0).unique().numel() == 1
    assert samples(2).unique().numel() == 9
    final = samples(6).unique()
    assert final.numel() == 15
    assert torch.isclose(bank.caps[final, 0, 2].min(), torch.tensor(0.90))
    assert torch.isclose(bank.caps[final, 0, 2].max(), torch.tensor(1.10))
