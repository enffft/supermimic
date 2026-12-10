"""Shared guide, real transition semantics and the bracing action schedule."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("unilab")

from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.imagination import imagine, reward_step, transition_guidance
from supermimic.push_elevator.rewards import brace_errors, climbing_terms
from supermimic.push_elevator.scene import load_config
from supermimic.push_elevator.teacher import (
    approach_guidance,
    dual_front_support,
    joint_targets,
    make_actor,
    task_command,
)
from supermimic.push_elevator.terrain import terrain_table
from supermimic.push_elevator.terrain_training import OnlineTraining
from supermimic.push_elevator.unilab.collector import Collector, progress_tensor
from supermimic.push_elevator.unilab.env import make_env, read_settings
from supermimic.push_elevator.unilab.evaluate import PlaybackView
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS, go2_feet_world
from supermimic.push_elevator.world_model import ImpulseWorldModel, Prediction

SLOPES = load_config()["curriculum"]["slopes"]


@pytest.mark.parametrize("slope", [None, 15, 30, 60, 90])
def test_playback_brace_overlay_uses_bank_meshes_without_moving_robot(slope):
    key = (
        TaskKey(slope, 1.05, 0.10, "FL")
        if slope == 60
        else (TaskKey(slope, 1.0, 0.0, "FL") if slope is not None else None)
    )
    env = make_env(
        backend_type="mujoco",
        num_envs=1,
        phase="approach_brace" if key else "loco",
        fixed_key=key,
        force_mani=key is not None,
        full_start=True,
        visual=True,
    )
    try:
        env.reset()
        view = PlaybackView(env)
        initial = env.task.qstate()[0].clone()
        view.snapshot(*(value.cpu().numpy() for value in env.task.qstate()), 0)
        scene = mujoco.MjvScene(view.model, maxgeom=100)
        view.draw_brace_goal(scene)
        if not key:
            assert scene.ngeom == 0
            return

        reference = mujoco.MjData(view.model)
        reference.qpos[:19] = env.task.bank.qpos[env.task.key_index[0]].numpy()
        mujoco.mj_kinematics(view.model, reference)
        expected = {
            i
            for i in range(view.model.ngeom)
            if view.model.geom(i).name.startswith("robot/visual_")
        }
        geoms = scene.geoms[: scene.ngeom]
        assert expected and {geom.objid for geom in geoms} == expected
        for geom in geoms:
            assert geom.type == mujoco.mjtGeom.mjGEOM_MESH
            assert geom.transparent and geom.rgba[3] == pytest.approx(0.35)
            np.testing.assert_allclose(geom.pos, reference.geom_xpos[geom.objid], atol=1e-7)
        np.testing.assert_allclose(view.data.qpos, initial[0].numpy(), atol=0)
        view.draw_goal_markers(scene)
        markers = {geom.label: geom.pos.copy() for geom in scene.geoms[len(expected) : scene.ngeom]}
        assert {"A", "B", "FL", "FR", "Button"} <= markers.keys()
        np.testing.assert_allclose(markers["B"], reference.qpos[:3])
        np.testing.assert_allclose(markers["Button"], env.task.bank.caps[0, 0].numpy())
        np.testing.assert_allclose(markers["FL"], env.task.bank.support[0, 0].numpy())
        np.testing.assert_allclose(markers["FR"], env.task.bank.support[0, 1].numpy())
        assert view.reference_info()["Lateral offset"] == key.lateral
        torch.testing.assert_close(env.task.qstate()[0], initial)
    finally:
        env.close()


def test_guidance_uses_yaw_frame_and_retains_handover():
    cfg = read_settings()["approach"]
    state = torch.zeros(6, 37)
    state[:, 2] = 0.32
    state[:, 3] = 1.0
    yaw = math.pi / 2
    # Euler yaw followed by pitch. Both quaternions have the same heading.
    for index, pitch in ((4, 0.0), (5, 0.5)):
        c, s = math.cos(yaw / 2), math.sin(yaw / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        state[index, 3:7] = torch.tensor((c * cp, -s * sp, c * sp, s * cp))
    goal = torch.tensor(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (1.0, 0.3, 0.5),
            (1.0, -0.3, -0.5),
            (0.0, 1.0, yaw),
            (0.0, 1.0, yaw),
        )
    )
    state.requires_grad_()
    goal[2:4, 2] = torch.tensor((0.18, -0.18))
    base = torch.tensor(((0.7, 0.0, 0.30),)).expand_as(goal)

    def guide(state, goal, memory, load):
        return approach_guidance(
            state,
            goal,
            memory,
            cfg,
            base_goal=base[: len(goal)],
            dual_support=dual_front_support(load, 2.5),
        )

    g = guide(state, goal, torch.zeros(6), torch.zeros(6, 2))
    torch.testing.assert_close(g.velocity[0], torch.tensor((0.35, 0.0, 0.0)))
    torch.testing.assert_close(g.velocity[1], torch.tensor((-0.20, 0.0, 0.0)))
    assert g.velocity[2, 1] > 0 and g.velocity[3, 1] < 0
    torch.testing.assert_close(g.velocity[4], g.velocity[5], atol=2e-6, rtol=0)
    goal = goal[:3].clone()
    goal[:, :2] = torch.tensor(((0.08, 0), (0.20, 0), (0.45, 0)))
    goal[:, 2] = 0.0
    off = torch.zeros(3, 2)
    close = guide(state[:3], goal, torch.zeros(3), off)
    assert close.gate[0] == 1.0 and 0.0 < close.gate[1] < 1.0 and close.gate[2] == 0.0
    assert close.velocity[0, 0].item() == pytest.approx(0.12)
    off_yaw = goal.clone()
    off_yaw[:, 2] = 1.0
    misaligned = guide(state[:3], off_yaw, close.memory, off)
    forward = misaligned.velocity[0, :2] @ state.new_tensor((math.cos(1), math.sin(1)))
    assert forward.abs() < 1e-6 and misaligned.velocity[0, 2] > 0
    climbing = state[:1].detach().clone().expand(5, -1).clone()
    climbing[:, 0] = torch.tensor((0.2, 0.2, 0.2, 0.2, 0.71))
    pose = goal[:1].expand(5, -1)
    load = torch.tensor(((0.0, 0.0), (2.5, 1.25), (2.5, 2.5), (2.5, 0.0), (0.0, 0.0)))
    drive = guide(climbing, pose, torch.ones(5), load).velocity[:, 0]
    torch.testing.assert_close(drive, torch.tensor((0.12, 0.06, 0, 0.12, 0)))
    grad = torch.autograd.grad(g.distance.sum() + g.yaw_error.sum(), state)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0


@torch.no_grad()
def test_goal_clearance_and_real_reward_order():
    env = make_env(
        backend_type="mujoco",
        phase="approach_brace",
        num_envs=3,
        force_mani=True,
        full_start=True,
        seed=2026,
    )
    try:
        task = env.task
        env.reset()
        data = mujoco.MjData(env.render_model)
        init = task.pose_state()
        goal = task.approach_goals[0]
        wall = env.render_model.geom("support_surface").id
        ids = [
            i
            for i in range(env.render_model.ngeom)
            if env.render_model.geom(i).name.startswith("robot/")
            and env.render_model.geom_group[i] == 3
        ]
        gaps = []
        for y in (-0.15, 0.0, 0.15):
            for yaw in (-0.1745, 0.0, 0.1745):
                data.qpos[:19] = init[0, :19]
                data.qpos[:2] = [float(goal[0]), float(goal[1]) + y]
                data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                mujoco.mj_forward(env.render_model, data)
                gaps.extend(
                    mujoco.mj_geomDistance(env.render_model, data, wall, i, 1.0, None) for i in ids
                )
        assert min(gaps) > 0.12

        # Reproduce a true physical fall with a deliberately folded joint
        # target in one world. The normal guided contract never issues that
        # target from the far zone. Compare with a standing zero-control world.
        original = task.prepare_action
        torque = torch.tensor([0.0, 1.0, -1.0] * 4).expand(3, -1)
        wide_gate = torch.ones(3)

        def controlled_probe(actions):
            previous = task.previous_target.clone()
            original(actions)
            task.previous_target[2] = joint_targets(
                torque,
                previous,
                task.mode,
                1.0,
                task.velocity_params,
                task.limits,
                0.15,
                wide_gate,
            )[2]

        task.prepare_action = controlled_probe
        total = torch.zeros(3)
        alive = torch.ones(3, dtype=torch.bool)
        fall_events = torch.zeros(3)
        for _ in range(24):
            result = env.step(torch.zeros(3, 12))
            total += result.reward * alive
            fall_events += task.last_terms["mani/fall"] * alive
            alive &= ~(result.terminated | result.truncated)
        assert alive[:2].all() and not alive[2]
        assert fall_events.tolist() == [0.0, 0.0, -2.0]
        assert total[2] < total[0]
        assert set(task.last_terms).isdisjoint({"mani/mani_button_success", "mani/mani_recovery"})
    finally:
        env.close()


def test_real_action_and_h32_use_the_same_per_state_guide():
    torch.manual_seed(4)
    env = make_env(
        backend_type="mujoco",
        phase="approach_brace",
        num_envs=4,
        force_mani=True,
        full_start=True,
        impulse_sensors=True,
    )
    try:
        task = env.task
        actor = make_actor()
        collector = Collector(env, actor, {"ou_env_fraction": 0})
        env.reset()
        task.mani_action_alpha = 0.27
        with torch.no_grad():
            before = env.get_teacher_observation()
            trans = collector.step(noise=False)
        context = collector.context(trans["context"], trans["physical"])
        g = task.guidance(trans["state"])
        torch.testing.assert_close(
            before["task"], task_command(trans["state"], context, task.command, g.velocity)
        )
        torch.testing.assert_close(before["task"][:, :3], trans["virtual_command"])
        torch.testing.assert_close(
            trans["target"],
            joint_targets(
                trans["executed"],
                trans["previous_target"],
                task.mode,
                trans["alpha"],
                task.velocity_params,
                task.limits,
                task.cfg["mani"]["target_slew_rad_per_control_step"],
                g.gate,
            ),
        )
        # Positional gradients pass through the live guidance to the Actor.
        # The WM here stays frozen as it does in an actual Actor update.
        wm = ImpulseWorldModel(env.device, env.step_dt, hidden=[32, 32], rank=2)
        wm.requires_grad_(False)
        rollout = imagine(actor, wm, trans, context, task, horizon=32)
        assert rollout.rewards.shape == (32, 4)
        assert torch.isfinite(rollout.rewards).all()
        rollout.rewards.sum().backward()
        grad = actor.decoder.mlp.net[0].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert not any(p.grad is not None for p in wm.parameters())
    finally:
        env.close()


def test_action_range_never_advances_on_wall_clock_or_unsampled_safety():
    train = OnlineTraining.__new__(OnlineTraining)
    train.phase = "approach_brace"
    train.cfg = {
        "approach_brace": {
            "initial_alpha": 0.05,
            "ramp_actor_updates": 100,
            "min_completed_episodes": 32,
            "max_preapproach_fall_rate": 0.10,
            "max_climb_fall_rate": 0.20,
        }
    }
    train.env = SimpleNamespace(task=SimpleNamespace(guided=True))
    train.mixed_elapsed = 7200.0
    train.mani_actor_updates = train.ramp_updates = 0
    train.guide_counts, train.safe_to_expand = (0, 0, 0, 0), False

    def sample(episodes, early, climbed, climb_falls):
        train._check_approach_safety(
            {
                "mani/episodes_count": episodes,
                "mani/fall_before_approach_count": early,
                "mani/climb_episodes_count": climbed,
                "mani/climb_falls_count": climb_falls,
            }
        )

    sample(31, 0, 20, 0)
    assert not train.safe_to_expand and train.alpha() == 0.0
    sample(64, 0, 31, 0)
    assert not train.safe_to_expand
    sample(65, 0, 32, 0)
    assert train.safe_to_expand and train.alpha() == 0.0
    train.ramp_updates = 1
    assert train.alpha() == 0.05
    sample(129, 0, 64, 10)
    assert not train.safe_to_expand
    sample(193, 20, 96, 10)
    assert not train.safe_to_expand
    train.ramp_updates = 101
    assert train.alpha() == 1.0


@pytest.mark.parametrize("slope", SLOPES)
@torch.no_grad()
def test_nominal_approach_geometry_at_each_slope(slope):
    env = make_env(
        backend_type="mujoco",
        phase="approach_brace",
        slope=slope,
        num_envs=1,
        force_mani=True,
        full_start=True,
        reset_kind=1,
    )
    try:
        env.reset()
        task = env.task
        assert task.bank.keys[0].slope == slope
        goal = task.approach_goals[0]
        assert -0.6501 <= goal[0] <= -0.49
        assert abs(float(goal[2])) < 1e-5
        model = env.render_model
        data = mujoco.MjData(model)
        data.qpos[:] = task.qstate()[0][0]
        mujoco.mj_forward(model, data)
        wall = model.geom("support_surface").id
        ids = [
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith("robot/") and model.geom_group[i] == 3
        ]
        assert all(
            wall not in pair or not any(g in ids for g in pair) for pair in data.contact.geom
        )
        clear = data.geom_xpos[wall, 0] - abs(data.geom_xmat[wall, :3]) @ model.geom_size[wall]
        assert clear - (data.geom_xpos[ids, 0] + model.geom_rbound[ids]).max() > 0.1
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mjwarp requires CUDA")
@torch.no_grad()
def test_brace_curriculum_advances_only_repeated_clean_autonomous_successes(tmp_path):
    import warp as wp

    env = make_env(
        backend_type="mjwarp",
        phase="approach_brace",
        num_envs=4,
        force_mani=True,
        full_start=True,
        reset_kind=0,
    )
    try:
        env.reset()
        t = env.task
        assert list(t.slopes) == [15, 20, 30, 40, 50, 60, 70, 80, 90]
        assert t.terrain_level.tolist() == [0] * 4
        assert [key.distance for key in t.bank.keys] == [1.0] * len(SLOPES)
        required = t.successes_per_level
        assert required == 2

        def episode():
            t.mani_metrics[:, 1] = 5
            t.approached[:] = torch.tensor((True, False, True, True), device=t.device)
            t.braced.fill_(True)
            t.reset_kind[2] = 2
            t.collision_latched[3] = True
            t.finish_mani(t.rows)

        episode()
        assert t.success_count.tolist() == [1, 0, 0, 0]
        episode()  # The same terminal episode cannot count twice.
        assert t.success_count.tolist() == [1, 0, 0, 0]
        env.reset(t.rows)
        t.mani_metrics[:, 1] = 5
        t.episode_fall[0] = True
        t.finish_mani(t.rows)
        assert t.success_count.tolist() == [1, 0, 0, 0]
        for level, slope in enumerate(SLOPES[1:], start=1):
            for _ in range(1 if level == 1 else required):
                env.reset(t.rows)
                episode()
            assert t.terrain_level.tolist() == [level, 0, 0, 0]
            env.reset(t.rows)
            assert t.bank.keys[int(t.key_index[0])].slope == slope
            world_normals = wp.to_torch(env.backend._device_data.geom_xmat)
            wall = env.render_model.geom("support_surface").id
            torch.testing.assert_close(world_normals[:, wall, :, 2], t.bank.normals[t.key_index])
            if slope == 20:
                episode()  # Save with one of two successes already earned at 20°.
                checkpoint = tmp_path / "checkpoint.pt"
                torch.save({"curriculum": t.curriculum_state()}, checkpoint)
                t.terrain_level.zero_()
                t.success_count.zero_()
                t.restore_curriculum(torch.load(checkpoint, weights_only=True)["curriculum"])
                assert t.terrain_level.tolist() == [1, 0, 0, 0]
                assert t.success_count.tolist() == [1, 0, 0, 0]
                required = 1
            else:
                required = t.successes_per_level
        episode()
        assert int(t.promotion_count) == len(SLOPES) - 1
        assert t.success_count.tolist() == [0] * 4
    finally:
        env.close()


def test_climb_reward_order_and_predicted_contact_gradients():
    env = make_env(
        backend_type="mujoco",
        phase="approach_brace",
        num_envs=4,
        full_start=True,
        force_mani=True,
    )
    try:
        env.reset()
        t = env.task
        bank = t.bank
        idx = t.key_index
        state = t.pose_state()
        state[:, :19] = bank.qpos[idx]
        state[:, 19:] = 0
        t.approach_memory.fill_(1)
        context = terrain_table(env)
        ctx = context._make(x[idx + 1] for x in context)
        goal = t.approach_goals[idx]
        feet, velocity = go2_feet_world(state)
        gravity = t.up.expand(t.n, -1).neg()
        load = torch.tensor([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [5.0, 5.0]])
        t.contact_force[:, 1, :2] = ctx.normal[:, None] * load[:, :, None]
        t.contact_force[:, 0, 2:, 2] = 35
        t.fall[-1] = True
        guide = transition_guidance(state, goal, t.approach_memory, ctx, t.cfg, load)
        progress = progress_tensor(t)
        real = t._manipulation(state, gravity, feet, velocity, guide, {})
        total = torch.stack(tuple(real.values())).sum(0)
        assert total[0] < total[1] < total[2] and total[2] > total[3]
        assert real["mani/mani_base_orientation"][0] < real["mani/mani_base_orientation"][1]
        prob = torch.zeros(4, 4, 13)
        force = torch.zeros(4, 4, 13, 3)
        force[:, :2, :4] = t.contact_force[:, :2]
        button = torch.zeros(4, 2, 2)
        zero = torch.zeros_like(t.action)
        pred = Prediction(state, button, button[..., 0], prob, force, force * 0, prob * 0)
        imagined, *_ = reward_step(
            state,
            pred,
            ctx,
            progress,
            t.command,
            zero,
            zero,
            state[:, 7:19],
            t.prev_load,
            t.velocity_params,
            t.config,
            t.cfg,
            t.standing_z,
            guide_goal=goal,
            guide=guide,
        )
        for key in ("front_reach", "single_support", "dual_support", "mani_base_orientation"):
            torch.testing.assert_close(real[f"mani/{key}"], imagined[f"mani/{key}"])

        # Probe a foot transferring toward its finite target while the root is held fixed.
        apex, base_error, _ = brace_errors(
            state, feet, ctx.normal, ctx.base_goal, ctx.support_goals, GO2_FOOT_RADIUS
        )
        prelift = apex - apex.new_tensor((0.14, 0, 0.12))
        lifting = prelift.clone()
        lifting[1:, :, :] += apex.new_tensor((0.07, 0, 0.07))
        lift_velocity = torch.zeros_like(velocity)
        lift_velocity[1:, :2] = apex.new_tensor((0.20, 0, 0.20))
        lift_load = torch.full_like(load, 1.5, requires_grad=True)
        lift_guide = transition_guidance(state, goal, t.approach_memory, ctx, t.cfg, lift_load)
        shaping = climbing_terms(
            state,
            ctx.base_goal,
            base_error,
            lifting,
            ctx.support_goals,
            (lifting - ctx.support_goals).square().sum(-1),
            lift_velocity,
            lift_load,
            torch.ones(4, 4),
            torch.zeros(4, 4),
            lift_guide,
            t.mode,
            t.cfg["mani"],
            t.config["training"],
            t.dt,
        )
        assert shaping["mani/front_reach"][1] > shaping["mani/front_reach"][0]
        assert shaping["mani/front_lift"][1] > shaping["mani/front_lift"][0] == 0
        grad = torch.autograd.grad(shaping["mani/single_support"].sum(), lift_load)[0]
        assert torch.isfinite(grad).all() and (grad > 0).all()
    finally:
        env.close()
