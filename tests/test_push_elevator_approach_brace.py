"""Shared guide, real transition semantics and the bracing action schedule."""

import math
from types import SimpleNamespace

import mujoco
import pytest
import torch

pytest.importorskip("unilab")

from supermimic.push_elevator.imagination import imagine
from supermimic.push_elevator.teacher import (
    approach_guidance,
    joint_targets,
    make_actor,
    task_command,
)
from supermimic.push_elevator.terrain_training import OnlineTraining
from supermimic.push_elevator.unilab.collector import Collector
from supermimic.push_elevator.unilab.env import make_env, read_settings
from supermimic.push_elevator.world_model import ImpulseWorldModel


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
    g = approach_guidance(state, goal, torch.zeros(6), cfg)
    torch.testing.assert_close(
        g.velocity[:4],
        torch.tensor(((0.35, 0, 0), (-0.20, 0, 0), (0.35, 0.20, 0.50), (0.35, -0.20, -0.50))),
    )
    torch.testing.assert_close(g.velocity[4], g.velocity[5], atol=2e-6, rtol=0)
    goal = goal[:3].clone()
    goal[:, :2] = torch.tensor(((0.08, 0), (0.20, 0), (0.45, 0)))
    goal[:, 2] = 0.0
    close = approach_guidance(state[:3], goal, torch.zeros(3), cfg)
    assert close.gate[0] == 1.0 and 0.0 < close.gate[1] < 1.0 and close.gate[2] == 0.0
    assert close.velocity[0, 0] == 0.0
    off_yaw = goal.clone()
    off_yaw[:, 2] = 1.0
    assert approach_guidance(state[:3], off_yaw, torch.zeros(3), cfg).gate[0] == 0.0
    assert approach_guidance(state[:3], off_yaw, close.memory, cfg).gate[0] == 1.0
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
        }
    }
    train.env = SimpleNamespace(task=SimpleNamespace(guided=True))
    train.mixed_elapsed = 7200.0
    train.mani_actor_updates = train.ramp_updates = 0
    train.guide_counts, train.safe_to_expand = (0, 0), False
    train._check_approach_safety({"mani/episodes_count": 31, "mani/fall_before_approach_count": 0})
    assert not train.safe_to_expand and train.alpha() == 0.0
    train._check_approach_safety({"mani/episodes_count": 64, "mani/fall_before_approach_count": 0})
    assert train.safe_to_expand and train.alpha() == 0.0
    train.ramp_updates = 1
    assert train.alpha() == 0.05
    train._check_approach_safety(
        {"mani/episodes_count": 128, "mani/fall_before_approach_count": 30}
    )
    assert not train.safe_to_expand
    train.ramp_updates = 101
    assert train.alpha() == 1.0


@pytest.mark.parametrize("slope", [30, 40, 50, 60, 70, 80, 90])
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
def test_brace_curriculum_advances_only_repeated_clean_autonomous_successes():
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
        assert t.slopes == (30, 40, 50, 60, 70, 80, 90)
        assert [key.distance for key in t.bank.keys] == [1.0] * 7
        required = t.cfg["mani"]["successes_per_level"]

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
        for _ in range(6 * required - 1):
            env.reset(t.rows)
            episode()
        assert t.terrain_level.tolist() == [6, 0, 0, 0]
        assert t.success_count.tolist() == [0, 0, 0, 0]
        assert int(t.promotion_count) == 6
        env.reset(t.rows)
        world_normals = wp.to_torch(env.backend._device_data.geom_xmat)
        wall = env.render_model.geom("support_surface").id
        torch.testing.assert_close(world_normals[:, wall, :, 2], t.bank.normals[t.key_index])
        assert t.key_index.tolist() == [6, 0, 0, 0]
        episode()
        assert int(t.promotion_count) == 6
    finally:
        env.close()
