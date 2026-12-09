"""Go2 terrain-grounded model calibration and data/gradient contracts."""

import math

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("unilab")

from supermimic.push_elevator.button_dynamics import integrate_button
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.contact import PROXY_GEOMS, bounded_contact, fk, point_jacobian, query
from supermimic.push_elevator.imagination import reward_step
from supermimic.push_elevator.replay import Replay
from supermimic.push_elevator.teacher import make_actor, task_command
from supermimic.push_elevator.terrain import TerrainContext, query_geometry, terrain_table
from supermimic.push_elevator.trainer import Learner
from supermimic.push_elevator.unilab.collector import Collector
from supermimic.push_elevator.unilab.env import make_env
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.world_model import ImpulseWorldModel, Prediction


def terrain_rows(env, *ids):
    idx = torch.tensor(ids, device=env.device)
    return TerrainContext(*(v[idx] for v in terrain_table(env)))


@pytest.mark.parametrize("angle", [None, 30, 60, 90])
def test_fk_geometry_jacobian_against_mujoco(angle):
    env = make_env(
        backend_type="mujoco",
        num_envs=1,
        phase="button" if angle else "loco",
        fixed_key=TaskKey(angle, 1.0, 0.0, "FL") if angle else None,
        reset_kind=2 if angle else None,
        force_mani=True,
        full_start=True,
    )
    try:
        env.reset()
        state = env.task.pose_state().double()
        model = env.render_model
        data = mujoco.MjData(model)
        data.qpos[:19] = state[0, :19]
        if angle:
            data.qpos[19] = 0.001
        data.qvel[:18] = torch.linspace(-0.45, 0.8, 18, dtype=torch.float64)
        state[:, 19:] = torch.as_tensor(data.qvel[:18])
        mujoco.mj_forward(model, data)
        kin = fk(state)
        actual = np.stack([data.geom(name).xpos for name in PROXY_GEOMS])
        torch.testing.assert_close(kin.centers[0, :, 1], torch.as_tensor(actual), atol=3e-7, rtol=0)
        j = point_jacobian(state, kin, kin.centers[:, None, :, 1])
        for k, name in enumerate(PROXY_GEOMS):
            position_jac = np.zeros((3, model.nv))
            angular_jac = np.zeros_like(position_jac)
            mujoco.mj_jacGeom(model, data, position_jac, angular_jac, model.geom(name).id)
            np.testing.assert_allclose(j[0, 0, k], position_jac[:, :18], atol=6e-7)
        torch.testing.assert_close(
            go2_feet_world(state)[1],
            torch.einsum("bcij,bj->bci", j[:, 0, :4], state[:, 19:]),
            atol=6e-7,
            rtol=0,
        )
        ctx = terrain_rows(env, int(angle is not None))
        if angle:
            face = ctx.wall_center + ctx.normal * ctx.half_size[:, 2:3]
            assert ctx.caps[0, 0, 2] == pytest.approx(
                math.sin(math.radians(angle)) + 0.004 * math.cos(math.radians(angle)), abs=1e-6
            )
            assert ctx.normal[0, 0] == pytest.approx(-math.sin(math.radians(angle)), abs=1e-6)
            outside = face + ctx.frame[:, :, 1] * (ctx.half_size[:, 1:2] + 0.1)
            pos = torch.stack((face + 0.03 * ctx.normal, outside + 0.03 * ctx.normal), 1)[
                :, :, None
            ]
            radius = torch.full((2, 1), 0.022)
            button = torch.tensor([[[0.001, 0.0], [0.0, 0.0]]])
            gap, normal, _, valid = query_geometry(pos, radius, ctx, button)
            assert gap[0, 1, 0] == pytest.approx(0.008, abs=1e-6)
            assert gap[0, 1, 1] > 0.08
            torch.testing.assert_close(normal[0, 1, 0], ctx.normal[0], atol=1e-6, rtol=0)
            assert valid[0, 2].all()
            current_cap = torch.as_tensor(data.geom("cap_0").xpos, dtype=torch.float32)
            expected = ctx.caps[0, 0] - (0.004 + 0.001) * ctx.normal[0]
            torch.testing.assert_close(current_cap, expected, atol=1e-6, rtol=0)
        else:
            assert ctx.valid.tolist() == [[True, False, False, False]]
    finally:
        env.close()


def test_cap_face_gradient_and_vertical_friction_cone():
    env = make_env(backend_type="mujoco", num_envs=1, phase="button", full_start=True)
    try:
        ctx = TerrainContext(
            *(v.double() if v.dtype.is_floating_point else v for v in terrain_rows(env, 1))
        )
        d = torch.tensor(0.001, dtype=torch.float64, requires_grad=True)

        def cap_distance(depth):
            center = ctx.caps[:, 0] + 0.021 * ctx.normal
            button = torch.stack((depth, d * 0, d * 0, d * 0)).view(1, 2, 2)
            return query_geometry(
                center[:, None, None], torch.tensor([[0.022]], dtype=d.dtype), ctx, button
            )[0][0, 2, 0]

        derivative = torch.autograd.grad(cap_distance(d), d)[0]
        numeric = (cap_distance(d + 1e-5) - cap_distance(d - 1e-5)) / 2e-5
        assert derivative == pytest.approx(1.0, abs=1e-7)
        torch.testing.assert_close(numeric, derivative, atol=1e-7, rtol=0)

        env.reset()
        state = env.task.pose_state().double()
        geom, _ = query(state, ctx, state.new_zeros(1, 2, 2))
        geom = geom._replace(gap=geom.gap * 0)
        raw = torch.full((*geom.gap.shape, 5), 8.0, dtype=d.dtype)
        _, force = bounded_contact(raw, geom)
        normal = (force * geom.normal).sum(-1)
        tangent = force - normal[..., None] * geom.normal
        assert (normal >= -1e-9).all()
        assert (tangent.norm(dim=-1) <= geom.friction * normal + 1e-8).all()
        assert tangent[:, 1, :, 2].abs().max() > 1
        _, far = bounded_contact(raw, geom._replace(gap=geom.gap + 1.0))
        assert far.abs().max() < 1e-8
    finally:
        env.close()


def test_slider_matches_mujoco_press_and_release():
    env = make_env(backend_type="mujoco", num_envs=1, phase="button", force_mani=True)
    try:
        model = env.render_model
        data = mujoco.MjData(model)
        data.qpos[0] = -10  # independent slider load diagnostic
        data.qpos[2] = 1.0
        ctx = terrain_rows(env, 1)
        state = torch.zeros(1, 2, 2)
        slider = int(model.joint("button_0").dofadr[0])
        step_errors, max_press = [], 0.0
        for push in [3.0] * 6 + [0.0] * 6 + [6.0] * 3 + [0.0] * 6:
            data.qfrc_applied[slider] = push
            mujoco.mj_step(model, data, nstep=10)
            force = torch.zeros(1, 4, 13, 3)
            force[:, 2, 0] = push * ctx.normal
            state, peak = integrate_button(state, force, ctx, 0.02)
            assert peak[0, 0] <= 0.0035
            assert state[0, 1, 0] == 0.0
            max_press = max(max_press, float(peak[0, 0]))
            step_errors.append(abs(float(state[0, 0, 0]) - data.qpos[19]))
        assert max_press > 0.0025
        assert state[0, 0, 0] < 0.00005
        assert np.mean(step_errors) < 0.00035
        disabled, _ = integrate_button(state, force, terrain_rows(env, 0), 0.02)
        assert not disabled.any()
    finally:
        env.close()


def test_real_replay_boundary_cuda_agnostic():
    env = make_env(
        backend_type="mujoco",
        num_envs=8,
        phase="loco",
        full_start=True,
        impulse_sensors=True,
        fixed_command=(0.5, 0.0, 0.0),
    )
    try:
        actor = make_actor()
        collector = Collector(env, actor, {"ou_env_fraction": 0.25})
        env.reset()
        replay = Replay(5, 8, env.device)
        zeros = torch.zeros(8, 12)
        for _ in range(2):
            replay.append(collector.step(noise=False, override_action=zeros))
        counts = env.episode_length_buf.clone()
        counts[1:] = env.max_episode_length - 1
        env.set_episode_length_buf(counts)
        ending = collector.step(noise=False, override_action=zeros)
        replay.append(ending)
        assert ending["truncated"][1:].all()
        assert not ending["terminated"][1:].any()
        following = collector.step(noise=False, override_action=zeros)
        replay.append(following)
        assert (following["episode"][1:] == ending["episode"][1:] + 1).all()
        assert (following["state"][1:, 2] > ending["next_state"][1:, 2]).all()
        torch.testing.assert_close(following["state"][0], ending["next_state"][0])
        window = replay.sample(40, 4, stratify=False)
        assert window["mask"].tolist() == [[True, True, True, False]] * 40
        heldout = replay.sample(4, 4, validation=True)
        assert heldout["mask"].all()
    finally:
        env.close()


def test_reward_gradients_and_frozen_world_model():
    env = make_env(
        backend_type="mujoco",
        num_envs=2,
        phase="button",
        full_start=True,
        force_mani=True,
        impulse_sensors=True,
    )
    try:
        actor = make_actor()
        collector = Collector(env, actor, {"ou_env_fraction": 0.25})
        env.reset()
        be = collector.step(noise=False)
        ctx = terrain_rows(env, 0, 1)
        import yaml

        from supermimic.push_elevator.scene import CONFIGS

        cfg = yaml.safe_load((CONFIGS / "supermimic.yaml").read_text())
        cfg.update(imagination_horizon=4, actor_micro_batch=2, critic_epochs=1)
        wm = ImpulseWorldModel(env.device, env.step_dt, (32, 32), 2)
        learner = Learner(actor, wm, cfg, env.device)
        before = {k: v.clone() for k, v in wm.state_dict().items()}
        actor_before = next(actor.parameters()).detach().clone()
        data = dict(be, context=torch.tensor((0, 1)))
        data["command"][0, 0] = 0.5
        stats = learner.actor_update(data, collector.context, env.task)
        assert math.isfinite(stats["gradient_norm"]) and stats["gradient_norm"] > 0
        assert not torch.equal(next(actor.parameters()), actor_before)
        for k, v in wm.state_dict().items():
            assert torch.equal(v, before[k])
        assert all(p.grad is None for p in wm.parameters())

        # Locally probe the dense goals around a supported, partially pressed
        # stance. Full H32 parameter gradients are checked by the GPU short run.
        u = torch.tensor(0.12, requires_grad=True)
        state = ctx.base_goal.new_zeros(2, 37)
        state[:, :7] = ctx.base_goal
        state = state + u * torch.nn.functional.one_hot(torch.tensor(1), 37) * 0.13
        state = state + u * torch.nn.functional.one_hot(torch.tensor(19), 37)
        state = state + torch.nn.functional.pad(env.task.default.expand(2, -1), (7, 18))
        feet, _ = go2_feet_world(state)
        cap = (
            feet[:, :2].detach()
            - 0.022 * ctx.normal[:, None]
            + 0.012 * ctx.frame[:, :, 1:2].transpose(1, 2)
        )
        ctx = ctx._replace(caps=cap)
        prob = state.new_zeros(2, 4, 13)
        prob[:, 0, 2:4] = 1.0
        prob[:, 1, :2] = 0.9
        prob[:, 2, 0] = 0.9
        force = state.new_zeros(2, 4, 13, 3)
        force[:, 0, 2:4, 2] = 40.0
        force[:, 1, :2] = ctx.normal[:, None] * (3 + u)
        force[:, 2, 0] = ctx.normal * (2.5 + u)
        button, peak = integrate_button(be["button"] * 0, force, ctx, 0.02)
        prediction = Prediction(state, button, peak, prob, force, force * 0, prob * 0)
        progress = be["progress"] * 0
        progress[1, 1] = 1.0
        progress[1, 2] = 0.1
        terms, next_progress, _, _ = reward_step(
            be["state"],
            prediction,
            ctx,
            progress,
            data["command"],
            data["clean"],
            data["previous_clean"],
            data["target"],
            data["loading"],
            env.task.velocity_params,
            env.task.config,
            env.task.cfg,
            env.task.standing_z,
        )
        for key, row in (
            ("loco/track_lin_vel_xy", 0),
            ("mani/mani_base_position", 1),
            ("mani/mani_support_contact", 1),
            ("mani/mani_button_tangent_alignment", 1),
            ("mani/mani_button_displacement", 1),
        ):
            grad = torch.autograd.grad(terms[key][row], u, retain_graph=True)[0]
            assert torch.isfinite(grad) and grad.abs() > 1e-10, key
        grad = torch.autograd.grad(next_progress[1, 3], u)[0]
        assert torch.isfinite(grad) and grad.abs() > 1e-10
        assert all(v[0] == 0 for k, v in terms.items() if k.startswith("mani/"))
        assert all(v[1] == 0 for k, v in terms.items() if k.startswith("loco/"))
        first_goal = task_command(be["state"], ctx, data["command"])
        second_goal = task_command(state, ctx, data["command"])
        assert not torch.equal(first_goal[1, 4:11], second_goal[1, 4:11])
    finally:
        env.close()


def test_checkpoint_resume_counters_and_timer(tmp_path):
    from argparse import Namespace

    import yaml

    from supermimic.push_elevator.scene import CONFIGS
    from supermimic.push_elevator.terrain_training import OnlineTraining

    cfg = yaml.safe_load((CONFIGS / "supermimic.yaml").read_text())
    cfg["wm_widths"] = [32, 32]
    cfg["execution"]["randomization"] = False
    cfg["teacher"]["mani_action_ramp_minutes"] = 2
    args = Namespace(
        bank=None,
        backend="mujoco",
        envs=4,
        phase="mixed",
        slope=30,
        diagnostic_brace_reset=False,
        log_dir=tmp_path,
        historical_actor=None,
        actor_only=None,
        init_model=None,
        resume=None,
    )
    original = OnlineTraining(args, cfg)
    original.open()
    try:
        original.elapsed = 140.0
        original.loco_elapsed = 110.0
        original.mixed_elapsed = 30.0
        original.env.task.success_count[original.env.task.mode] = 1
        # CPU reference uses one fixed fixture. A GPU mixed interval is tested
        # independently with distinct per-world physical slopes.
        original.env.task.promotion_count.fill_(3)
        expected = original.env.task.curriculum_state()
        original.checkpoint()
    finally:
        original.close()
    args.resume = tmp_path / "checkpoint.pt"
    args.phase = "loco"
    restored = OnlineTraining(args, cfg)
    restored.open()
    try:
        assert restored.phase == "mixed"
        assert (restored.elapsed, restored.loco_elapsed, restored.mixed_elapsed) == (
            140.0,
            110.0,
            30.0,
        )
        assert restored.env.task.mani_action_alpha == pytest.approx(0.25)
        for name, tensor in restored.env.task.curriculum_state().items():
            torch.testing.assert_close(tensor, expected[name])
        assert restored.replay.count == 0
    finally:
        restored.close()
