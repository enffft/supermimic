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
from supermimic.push_elevator.unilab.curriculum import (
    BACKWARD,
    COMMAND_TYPES,
    FORWARD,
    LATERAL,
    MIXED,
    STANDING,
    TURNING,
    VelocitySampler,
)
from supermimic.push_elevator.unilab.env import DEFAULT_BANK, TASK_NAME, RslGo2Env, make_env
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.unilab.model import build_model
from supermimic.push_elevator.unilab.train import (
    CheckpointRunner,
    TeacherProgress,
    actor_contract,
    ppo_config,
    train,
)
from supermimic.tasks.velocity_reward import velocity_reward_terms

CFG = yaml.safe_load((CONFIGS / "unilab.yaml").read_text())
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires free CUDA runtime")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_velocity_command_coverage(device):
    rng = torch.Generator(device=device).manual_seed(12)
    commands, category, low = VelocitySampler(CFG["loco"], device).sample(100_000, rng)
    expected = torch.tensor(list(CFG["loco"]["command_probabilities"].values()), device=device)
    torch.testing.assert_close(
        category.bincount(minlength=len(COMMAND_TYPES)) / len(commands),
        expected,
        atol=0.006,
        rtol=0,
    )
    assert (commands[category == FORWARD, 0] > 0).all()
    assert (commands[category == BACKWARD, 0] < 0).all()
    assert (commands[category == STANDING] == 0).all()
    for kind, axis in ((FORWARD, 0), (BACKWARD, 0), (LATERAL, 1), (TURNING, 2)):
        values = commands[category == kind]
        assert (values[:, axis] != 0).all()
        assert (values[:, [i for i in range(3) if i != axis]] == 0).all()
        assert 0.28 < low[category == kind].float().mean() < 0.32
        if axis > 0:
            assert 0.48 < (values[:, axis] > 0).float().mean() < 0.52
    assert (commands[category == MIXED].abs() > 0).all()
    speed = commands[low, :2].norm(dim=-1)
    assert ((speed >= 0.03 - 1e-6) | (category[low] == TURNING)).all()
    assert (speed <= 0.15 + 1e-6).all()
    assert commands[:, 0].min() < -0.49 and commands[:, 0].max() > 0.99


def test_fixed_time_teacher_actually_switches_without_evaluation(tmp_path):
    from argparse import Namespace

    created = []

    def build(phase):
        env = RslGo2Env(case("mujoco", phase))
        # Exercise the real upstream update with a tiny rollout.
        env.unilab.task.cfg["ppo"]["steps"] = 2
        created.append(phase)
        return env

    args = Namespace(
        log_dir=tmp_path,
        resume=None,
        init_actor=None,
        loco_pretrain_minutes=0.00001,
        total_training_minutes=0.00002,
    )
    status = train(args, build, CFG["teacher"])
    assert created == ["loco", "button"]
    assert status["loco_updates"] == status["mani_updates"] == 1
    stage1 = torch.load(tmp_path / "loco/latest.pt", weights_only=True)["infos"]
    assert stage1["teacher_progress"]["loco_seconds"] > 0
    stage2 = torch.load(tmp_path / "button/latest.pt", weights_only=True)["infos"]
    assert stage2["teacher_progress"]["loco_seconds"] == stage1["teacher_progress"]["loco_seconds"]
    assert (
        stage2["teacher_progress"]["active_seconds"] > stage1["teacher_progress"]["active_seconds"]
    )
    assert stage2["curriculum"]["mode"].any()
    assert TeacherProgress(**stage2["teacher_progress"]).next_phase() is None
    args.resume = tmp_path / "loco/latest.pt"
    args.log_dir = tmp_path / "resume"
    created.clear()
    resumed = train(args, build, CFG["teacher"])
    assert created == ["button"] and resumed["loco_updates"] == 1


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
def test_mjwarp_independent_promotion_and_reset_reward_isolation():
    env = make_env(num_envs=32, phase="button", full_start=True)
    try:
        vector = RslGo2Env(env)
        obs = vector.get_observations()
        task = env.task
        mode = task.mode.clone()
        assert mode.sum() == 22
        assert (task.terrain_level == 0).all()
        assert torch.count_nonzero(obs["task"][mode, :3]) == 0
        assert torch.count_nonzero(obs["task"][~mode, 4:]) == 0
        fixtures = task.fixture_rows
        bind = fixtures.bindings["body_pos"][:, fixtures.buttons[0]]
        assert (bind[~mode, 2] < -47).all()
        a, b, c, d, e = task.rows[mode][:5]

        def finish(row, *, pressed=True, reset_kind=0, recovered=False):
            task.mani_metrics[row, 1] = 10
            task.braced[row] = True
            task.pressed[row] = pressed
            task.recovered[row] = recovered
            task.reset_kind[row] = reset_kind
            task.finish_mani(row[None])

        finish(a)
        finish(a)  # Repeated reporting of a single episode.
        assert task.success_count[a] == 1
        env.reset(a[None])
        finish(a, pressed=False)
        assert task.success_count[a] == 1
        env.reset(a[None])
        finish(b)
        finish(c, reset_kind=2, recovered=True)
        top = len(task.slopes) - 1
        task.terrain_level[d] = top
        finish(d)
        finish(e)
        task.episode_settled[e] = False
        task.collision_latched[e] = True
        finish(e)
        assert task.success_count[b] == 1 and task.success_count[c] == 0
        assert task.terrain_level[d] == top and task.success_count[d] == 0
        assert task.success_count[e] == 1
        before = bind.clone()
        wall_before = fixtures.wall_xpos[:, fixtures.wall].clone()
        finish(a)
        assert task.terrain_level[a] == 1 and task.success_count[a] == 0
        assert task.terrain_level[b] == 0 and not task.recovered[a]
        torch.testing.assert_close(bind, before)  # No geometry write until reset.
        torch.testing.assert_close(fixtures.wall_xpos[:, fixtures.wall], wall_before)
        env.reset(a[None])
        assert task.mode.equal(mode)
        expected = task.bank.caps[task.key_index[a], 0]
        torch.testing.assert_close(bind[a], expected)
        other = task.rows != a
        torch.testing.assert_close(bind[other], before[other])
        torch.testing.assert_close(fixtures.wall_xpos[other, fixtures.wall], wall_before[other])
        torch.testing.assert_close(
            fixtures.wall_xpos[a, fixtures.wall], task.bank.wall[task.key_index[a]]
        )
        torch.testing.assert_close(
            fixtures.wall_xmat[a, fixtures.wall, :, 2], task.bank.normals[task.key_index[a]]
        )
        assert task.collect_metrics()[f"mani/{task.slopes[0]}deg/button_press_success_rate"] > 0
        assert task.metrics["mani/full_task_success_rate"] == 0
        for _ in range(5):
            vector.step(torch.zeros(env.num_envs, 12, device=env.device))
        assert all(
            torch.count_nonzero(v[mode]) == 0
            for k, v in task.last_terms.items()
            if k.startswith("loco/")
        )
        assert all(
            torch.count_nonzero(v[~mode]) == 0
            for k, v in task.last_terms.items()
            if k.startswith("mani/")
        )
        assert torch.count_nonzero(task.contact_force[~mode, 1:]) == 0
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


def test_checkpoint_restores_curriculum_timer_and_same_actor(tmp_path):
    loco = case("mujoco")
    mani = case("mujoco", phase="button", force_mani=True)
    second = case("mujoco", phase="button", force_mani=True)
    try:
        lv, mv, sv = RslGo2Env(loco), RslGo2Env(mani), RslGo2Env(second)
        runner = CheckpointRunner(lv, ppo_config(lv, steps=1))
        old = runner.alg.get_policy()(lv.get_observations())
        p = tmp_path / "loco.pt"
        runner.save(p)
        handover = CheckpointRunner(mv, ppo_config(mv, steps=1))
        handover.restore(p, actor_only=True)
        torch.testing.assert_close(handover.alg.get_policy()(lv.get_observations()), old)
        assert handover.alg.get_policy()(mv.get_observations()).shape == (4, 12)
        with pytest.raises(ValueError, match="identical phase"):
            handover.restore(p)
        mani.task.success_count[0] = 1
        mani.task.promotion_count.fill_(2)
        handover.teacher_progress = vars(TeacherProgress(30, 60, 31, 45, 10, 5))
        p = tmp_path / "button.pt"
        handover.save(p)
        restored = CheckpointRunner(sv, ppo_config(sv, steps=1))
        restored.restore(p)
        assert restored.current_learning_iteration == 1
        assert restored.teacher_progress == handover.teacher_progress
        torch.testing.assert_close(second.task.success_count, mani.task.success_count)
        torch.testing.assert_close(second.task.terrain_level, mani.task.terrain_level)
        torch.testing.assert_close(second.task.mode, mani.task.mode)
        torch.testing.assert_close(second.task.promotion_count, mani.task.promotion_count)
        assert len(actor_contract()["joints"]) == len(SPEC.joint_names)
        assert len(COMMAND_TYPES) == 6
    finally:
        loco.close()
        mani.close()
        second.close()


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
    from pathlib import Path

    from supermimic.tasks import velocity_reward

    historical = CONFIGS.parents[1] / (
        "docs/group_meeting_20261106/data/source_snapshot/src/supermimic/tasks/velocity_reward.py"
    )
    current = ast.parse(Path(velocity_reward.__file__).read_text())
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
    assert samples(load_config()["curriculum"]["slopes"].index(50)).unique().numel() == 9
    final = samples(len(load_config()["curriculum"]["slopes"]) - 1).unique()
    assert final.numel() == 15
    assert torch.isclose(bank.caps[final, 0, 2].min(), torch.tensor(0.90))
    assert torch.isclose(bank.caps[final, 0, 2].max(), torch.tensor(1.10))


@pytest.mark.parametrize("slope", [30, 60, 90])
@pytest.mark.parametrize("kind", [0, 1])
def test_standing_spawns_clear_wall_and_button(slope, kind):
    env = make_env(
        backend_type="mujoco",
        num_envs=16,
        phase="button",
        fixed_key=TaskKey(slope, 1.0, 0.1, "FL"),
        reset_kind=kind,
        force_mani=True,
    )
    try:
        env.reset()
        model = env.render_model
        data = mj.MjData(model)
        q, _ = env.task.qstate()
        assert (q[:, 1] - 0.1).abs().max() <= 0.150001
        assert (q[:, 1] - 0.1).abs().max() > 0.05
        fixture_names = ("support_surface", "cap_0", "cap_1")
        fixtures = {model.geom(name).id for name in fixture_names}
        for p in q.numpy():
            data.qpos[:] = p
            mj.mj_forward(model, data)
            assert all(not (set(contact.geom) & fixtures) for contact in data.contact)
    finally:
        env.close()


def test_command_resampling_period_and_control_action_semantics():
    env = case("mujoco", "button")
    try:
        vector = RslGo2Env(env)
        vector.get_observations()
        t = env.task
        initial = t.command.clone()
        goal = env.command_manager.get_term("goal")
        assert t.window_steps * env.step_dt == 5.0
        for _ in range(t.window_steps - 1):
            goal.compute(torch.full_like(t.timer, env.step_dt, dtype=torch.float32))
        torch.testing.assert_close(initial, t.command)
        goal.compute(torch.full_like(t.timer, env.step_dt, dtype=torch.float32))
        assert t.command[~t.mode].ne(initial[~t.mode]).any()
        assert not torch.count_nonzero(t.command[t.mode])
        anchor = t.previous_target.clone()
        action = torch.ones(4, 12) * 1.4
        vector.step(action)
        assert torch.count_nonzero(t.executed_action != 1) == 0
        assert (t.previous_action == action).all()
        assert (t.previous_target[t.mode] - anchor[t.mode]).abs().max() <= 0.1501
    finally:
        env.close()


def test_loco_low_speed_reward_has_directed_gradient_and_zero_baseline():
    env = case("mujoco", fixed_command=(0.0, 0.08, 0.12))
    try:
        env.reset()
        t = env.task
        state = t.pose_state().clone().requires_grad_(True)
        terms = velocity_reward_terms(
            state,
            state,
            t.command,
            t.action,
            t.previous_action,
            t.velocity_params,
            measured_torque=torch.zeros_like(t.action),
        )
        combined = terms["track_lin_vel_xy"] + terms["track_yaw_rate"]
        torch.testing.assert_close(combined, torch.zeros_like(combined))
        grad = torch.autograd.grad(combined.sum(), state)[0]
        assert (grad[:, 20] > 0).all()  # world and body axes agree at unchanged initial yaw
        assert (grad[:, 24] > 0).all()
        target = state.detach().clone()
        target[:, 20], target[:, 24] = 0.08, 0.12
        terms = velocity_reward_terms(
            state,
            target,
            t.command,
            t.action,
            t.previous_action,
            t.velocity_params,
            measured_torque=torch.zeros_like(t.action),
        )
        assert float(terms["track_lin_vel_xy"][0]) == pytest.approx(
            3 * (1 - np.exp(-(0.08**2) / 0.09))
        )
        assert float(terms["track_yaw_rate"][0]) == pytest.approx(
            1.2 * (1 - np.exp(-(0.12**2) / 0.09))
        )
    finally:
        env.close()


def test_reward_handover_and_press_event_once():
    env = case("mujoco", "button", TaskKey(90, 1.0, 0.0, "FL"), force_mani=True, reset_kind=2)
    try:
        env.reset()
        t = env.task
        s = t.pose_state()
        feet, speed = go2_feet_world(s)
        gravity = s.new_tensor([0, 0, -1]).expand(len(s), 3)
        t.contact_force[:, 0, 2:, 2] = 6
        t.contact_force[:, 1, :2] = t.bank.normals[0] * 6
        pre = t._manipulation(s, gravity, feet, speed)
        t.braced.fill_(True)
        t.braced_age.fill_(0.25)
        post = t._manipulation(s, gravity, feet, speed)
        for field in ("base_position", "support_foot_position", "support_contact"):
            assert (post["mani/mani_" + field] < pre["mani/mani_" + field]).all()
        assert (
            post["mani/mani_button_tangent_alignment"] > pre["mani/mani_button_tangent_alignment"]
        ).all()
        t.supported_press.fill_(True)
        pressed = t._manipulation(s, gravity, feet, speed)
        assert (pressed["mani/mani_button_success"] == 8).all()
        assert not (pressed["mani/mani_button_tangent_alignment"] != 0).any()
        assert not (pressed["mani/mani_support_foot_position"] != 0).any()
        assert not (t._manipulation(s, gravity, feet, speed)["mani/mani_button_success"] != 0).any()
    finally:
        env.close()
