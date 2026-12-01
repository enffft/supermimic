"""Regression tests for M1 Planner/Tracker timing and PPO rollout contracts."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from supermimic.sugarv2.ball_manipulation import BallManipulation
from supermimic.sugarv2.ball_reference import (
    ReferenceClock,
    interpolate_quat,
    load_split,
    read_reference,
    stratified_split,
)
from supermimic.sugarv2.ball_reset import BallStatePool
from supermimic.sugarv2.ball_teacher import motor_envelope
from supermimic.sugarv2.ball_train import minibatch_loss, returns
from supermimic.sugarv2.hierarchical import (
    ACTIONS,
    PLANNER_SIZE,
    TRACKER_SIZE,
    CommandSpace,
    HierarchicalActor,
    command_errors,
    orthogonalize,
)


def test_load_full_approach_and_physical_commands(tmp_path):
    count = 100
    identity = np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
    base = np.zeros((count, 3))
    base[:, 2] = 0.4
    angle = np.pi / 2
    yaw = np.tile([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)], (count, 1))
    position = np.tile([0.0, 0.72, 0.25], (count, 1))
    tcp = np.column_stack((position, yaw))
    attached = np.zeros((count, 1), dtype=bool)
    attached[55:90] = True
    jaw = np.full((count, 2), 0.018)
    jaw[:50] = 0.05
    jaw[86:90] = np.linspace(0.018, 0.020, 4)[:, None]
    jaw[90:] = 0.05
    zeros = {
        key: np.zeros((count, width))
        for key, width in (
            ("leg_q", 12),
            ("leg_qd", 12),
            ("wheel_q", 4),
            ("wheel_qd", 4),
            ("arm_q", 6),
            ("arm_qd", 6),
            ("base_rpy", 3),
            ("base_ang_vel", 3),
        )
    }
    zeros["base_ang_vel"][:, 2] = 0.3
    path = tmp_path / "clip.npz"
    np.savez(
        path,
        **zeros,
        base_pos=base,
        base_quat=yaw,
        base_lin_vel=np.tile([0.0, 0.4, 0.0], (count, 1)),
        ee_pose_reference_world=tcp,
        ee_pose_actual_world=tcp,
        ball_reference_positions=position[:, None, :],
        object_attached_reference=attached,
        gripper_q=jaw,
    )
    row = {
        "episode_id": "independent",
        "dt": 0.02,
        "npz_path": path.name,
        "operations": [
            {
                "ball_id": 0,
                "prepare_start_frame": 30,
                "grasp_start_frame": 50,
                "grasp_end_frame": 55,
                "safe_lift_frame": 63,
                "carry_ready_frame": 75,
                "place_start_frame": 80,
                "release_frame": 90,
                "settled_frame": 95,
            }
        ],
    }
    scene = {"balls": [{"radius": 0.0275}], "basket_pose": [0.0, -4.0, 0.0, *identity[0]]}
    loaded = read_reference(tmp_path, row, scene)
    assert len(loaded.root) == count and loaded.grasp_frame == 50 and loaded.events["approach"] == 0
    assert loaded.events["attach"] == 55 and loaded.events["release_open"] == 86
    assert loaded.events["safe_lift"] == 63 and loaded.events["settled"] == 95
    np.testing.assert_allclose(
        loaded.command[55],
        [
            0.4,
            0.0,
            0.3,
            0.4,
            0.0,
            0.0,
            0.72,
            0.0,
            -0.15,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.018,
        ],
        atol=1e-6,
    )


def test_clock_waits_at_all_events_and_restarts_without_skipping():
    ref = SimpleNamespace(
        root=np.zeros((20, 13)),
        events={
            "prepare_start": 1,
            "grasp_end": 4,
            "safe_lift": 8,
            "carry_ready": 10,
            "place_start": 12,
            "release_open": 15,
        },
    )
    clip = torch.zeros(1, dtype=torch.long)
    clock = ReferenceClock([ref], 1, wait_seconds=0.08)
    fixed = ReferenceClock([ref], 1, adaptive=False)
    ready = torch.zeros(1, 3, dtype=torch.bool)
    for _ in range(5):
        clock.advance(clip, torch.tensor([0.0]), ready)
        fixed.advance(clip, torch.tensor([5.0]), ready)
    assert clock.elapsed.item() == fixed.elapsed.item() == 5
    assert clock.progress.item() == clock.target_frame(clip).item() == 4.0
    assert clock.rate.item() == 0.0 and fixed.progress.item() == 5.0
    for event, boundary in enumerate((4.0, 8.0, 15.0)):
        while clock.progress.item() < boundary:
            clock.advance(clip, torch.tensor([0.69]), ready)
        assert clock.progress.item() == clock.target_frame(clip).item() == boundary
        for _ in range(4):
            clock.advance(clip, torch.tensor([0.0]), ready)
        assert clock.event_timeout.item() and clock.rate.item() == 0.0
        ready[:, event] = True
        clock.advance(clip, torch.tensor([0.69]), ready)
        assert 0.25 < clock.rate.item() < 1.0 and clock.event.item() == event + 1
    for _ in range(20):
        clock.advance(clip, torch.tensor([0.0]), ready)
        fixed.advance(clip, torch.tensor([0.0]), ready)
    assert clock.progress.item() == fixed.progress.item() == 19
    assert clock.rate.item() == fixed.rate.item() == 0.0
    q = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    torch.testing.assert_close(interpolate_quat(q, -q, torch.tensor([[0.5]])), q)


def test_split_is_reproducible_and_stratified():
    groups = {str(i): (i % 8, (i // 8) % 2) for i in range(64)}
    split = stratified_split(groups, 42)
    assert split == stratified_split(groups, 42)
    for key, count in (("train", 52), ("validation", 6), ("test", 6)):
        strata = [groups[source] for source, tag in split.items() if tag == key]
        assert len(strata) == count and len({s[0] for s in strata}) >= 6
        assert {s[1] for s in strata} == {0, 1}


@pytest.mark.parametrize("latent_dim", [0, 8])
def test_actor_rollout_identity_and_gradient_routes(latent_dim):
    torch.manual_seed(11)
    space = CommandSpace(torch.zeros(16), torch.ones(16))
    space.center[9:15], space.scale[9:15] = 0.0, 1.0
    actor = HierarchicalActor(space, latent_dim)
    task = torch.randn(10, PLANNER_SIZE)
    proprio = torch.randn(10, TRACKER_SIZE)
    drift = torch.randn(10, 9) * 0.05
    with torch.no_grad():
        mean, clean, used, latent = actor(task, proprio, drift)
        assert mean.shape == (10, ACTIONS) and latent.shape == (10, latent_dim)
        torch.testing.assert_close(clean[:, 9:], used[:, 9:])
        assert used[:, :9].abs().max() <= 1.0 and clean[:, 15].abs().max() <= 1.0
        rotation = clean[:, 9:15].reshape(-1, 3, 2)
        torch.testing.assert_close(
            rotation.transpose(-2, -1) @ rotation, torch.eye(2).expand(10, -1, -1)
        )
        degenerate = orthogonalize(torch.zeros_like(clean[:, 9:15])).reshape(-1, 3, 2)
        torch.testing.assert_close(
            degenerate.transpose(-2, -1) @ degenerate, torch.eye(2).expand(10, -1, -1)
        )
        distribution = torch.distributions.Normal(mean, 0.3)
        raw = distribution.sample()
        logp = distribution.log_prob(raw).sum(-1)
    batch = {
        "planner": task,
        "tracker": proprio,
        "drift": drift,
        "raw": raw,
        "logp": logp,
        "target": clean + 0.1,
        "target_weight": torch.ones_like(logp),
    }
    loss, _, _, rebuilt, _, re_logp = minibatch_loss(actor, batch, torch.randn_like(logp), 0.3, 0.0)
    torch.testing.assert_close(re_logp, logp)
    torch.testing.assert_close(rebuilt, used)
    loss.backward()
    assert actor.planner.command_head.weight.grad.norm() > 0.0
    assert next(actor.tracker.parameters()).grad.norm() > 0.0
    if latent_dim:
        assert actor.planner.latent_head.weight.grad.norm() > 0.0
    assert all(parameter.grad.isfinite().all() for parameter in actor.parameters())
    actor.zero_grad(set_to_none=True)
    command_errors(actor(task, proprio, drift)[1], batch["target"]).mean().backward()
    assert actor.planner.command_head.weight.grad.norm() > 0.0
    assert next(actor.tracker.parameters()).grad is None


def test_timeout_bootstraps_before_reset_and_stops_gae():
    batch = {
        "reward": torch.tensor([[1.0, 1.0], [8.0, 8.0]]),
        "value": torch.tensor([[2.0, 2.0], [50.0, 50.0]]),
        "terminated": torch.tensor([[True, False], [True, True]]),
        "timeout": torch.tensor([[False, True], [False, False]]),
        "timeout_value": torch.tensor([[100.0, 3.0], [0.0, 0.0]]),
    }
    gae, target = returns(batch, torch.tensor([100.0, 100.0]))
    torch.testing.assert_close(gae, torch.tensor([[-1.0, 1.97], [-42.0, -42.0]]))
    torch.testing.assert_close(target, torch.tensor([[1.0, 3.97], [8.0, 8.0]]))


def test_pspi_pool_is_partitioned_and_excludes_evaluation_or_assist():
    pool = BallStatePool(capacity=2)
    rng = torch.Generator().manual_seed(21)
    with pytest.raises(ValueError, match="empty"):
        pool.sample(1, rng)
    fields = {"qpos": torch.arange(12).reshape(4, 3)}
    phase = torch.tensor([0, 1, 1, 1])
    mask = torch.ones(4, dtype=torch.bool)
    with pytest.raises(ValueError, match="unassisted"):
        pool.add(fields, phase, mask, training=True, assisted=True)
    with pytest.raises(ValueError, match="training"):
        pool.add(fields, phase, mask, training=False, assisted=False)
    pool.add(fields, phase, mask, training=True, assisted=False)
    assert pool.sizes.tolist() == [1, 2, 0, 0, 0]
    assert set(pool.sample(100, rng)["qpos"][:, 0].tolist()) == {0, 6, 9}


@pytest.fixture
def physical_inputs():
    dataset, xml = os.environ.get("M1_BALL_TEST_DATASET"), os.environ.get("M1_BALL_TEST_SCENE")
    if not dataset or not xml:
        pytest.skip(
            "Set M1_BALL_TEST_DATASET and M1_BALL_TEST_SCENE for the UniLab integration test"
        )
    pytest.importorskip("unilab")
    return Path(dataset), Path(xml)


def test_actual_contact_state_round_trip(physical_inputs):
    from supermimic.sugarv2.ball_diagnosis import Probe

    dataset, xml = physical_inputs
    refs, scene, manifest = load_split(dataset, "train")
    reference = refs[0]
    assert manifest["splits"][reference.episode] == "train"
    envelope = motor_envelope(refs)
    commands = CommandSpace.from_training(refs)
    cpu = min(os.sched_getaffinity(0))
    task = BallManipulation(
        refs[:1], scene, xml, commands, envelope, count=1, seed=42, cpu_ids=[cpu]
    )
    env = task.env
    try:
        env.reset()
        close = reference.events["grasp_end"]
        probe = Probe(xml)
        state = probe.aligned(reference, close, moving=False)
        qpos = torch.from_numpy(state.qpos).float()[None]
        qvel = torch.from_numpy(state.qvel).float()[None]
        env.backend.set_state_tensor(env.rows, qpos, qvel)
        env.refresh()
        task.clock.reset(env.rows, task.clip_id, torch.tensor([close]))
        joint = probe.reference_control(reference, envelope)[close]
        joint[[3, 7, 11, 15]] = 0.0
        action = torch.tensor(
            np.r_[
                (joint[:22] - np.asarray(envelope[0])) / envelope[1], joint[-1] * (2.0 / 0.05) - 1.0
            ],
            dtype=torch.float32,
        )[None]
        command = commands.project(
            commands.normalize(torch.from_numpy(reference.command[close]).float()[None])
        )
        for _ in range(24):
            task.step(action, command)
        assert task.pool.sizes[1] > 0
        task.pool.sizes[0] = 0
        threshold = 1.0 - 0.4 * min(1.0, len(task.pool) / 32.0)
        rng = torch.Generator()
        seed = next(
            i for i in range(1000) if torch.rand((), generator=rng.manual_seed(i)) >= threshold
        )
        task.rng.manual_seed(seed)
        samples = []

        def copy_selected(count, rng):
            snapshot = BallStatePool.sample(task.pool, count, rng)
            samples.append(snapshot)
            return snapshot

        with patch.object(task.pool, "sample", side_effect=copy_selected):
            env.reset()
        assert task.init_source.item() == 2 and len(samples) == 1
        snapshot = samples[0]
        for key, field in task.state_fields(env, capture=True).items():
            torch.testing.assert_close(field, snapshot[key])
        assert task.contact(env).item()
        for _ in range(10):
            task.step(action, command)
        assert task.flag["restored_stable"].item()
    finally:
        env.close()


def test_physical_release_and_settle(physical_inputs):
    import mujoco

    from supermimic.sugarv2.ball_diagnosis import Probe
    from supermimic.sugarv2.ball_task import JAW_TRAVEL
    from supermimic.sugarv2.control import TCP_OFFSET

    dataset, xml = physical_inputs
    refs, scene, _ = load_split(dataset, "train")
    ref = refs[0]
    envelope = motor_envelope(refs)
    commands = CommandSpace.from_training(refs)
    cpu = min(os.sched_getaffinity(0))
    task = BallManipulation(
        [ref],
        scene,
        xml,
        commands,
        envelope,
        count=1,
        seed=42,
        cpu_ids=[cpu],
        training=False,
        pickup=False,
    )
    env = task.env
    try:
        env.reset()
        probe = Probe(xml)
        release = ref.events["release_open"]
        fixture = probe.aligned(ref, release, moving=False)
        mujoco.mj_forward(probe.model, fixture)
        world_tcp = fixture.xpos[probe.tool] + fixture.xmat[probe.tool].reshape(3, 3) @ TCP_OFFSET
        ball = env.scene["ball"]
        fixture.qpos[ball.qadr : ball.qadr + 3] = world_tcp
        env.backend.set_state_tensor(
            env.rows,
            torch.tensor(fixture.qpos[None]).float(),
            torch.tensor(fixture.qvel[None]).float(),
        )
        env.refresh()
        task.clock.reset(env.rows, task.clip_id, torch.tensor([release]))
        task.clock.event.fill_(2)
        task.clock.rate.zero_()
        assert task.pool is None and task.release_region(task.measure(env).ball).item()
        target = task.target(task.clock.progress)
        for velocity in (target["command"][:, :3], target["root"][:, 7:], target["velocities"]):
            assert not velocity.any()

        closed = probe.reference_control(ref, envelope)[release]
        closed[[3, 7, 11, 15]] = 0.0
        action = torch.tensor(
            np.r_[
                (closed[:22] - np.asarray(envelope[0])) / envelope[1],
                closed[-1] * (2.0 / JAW_TRAVEL) - 1.0,
            ],
            dtype=torch.float32,
        )[None]
        command = commands.project(
            commands.normalize(torch.from_numpy(ref.command[release]).float()[None])
        )
        for _ in range(25):
            _, _, terminated, timeout, _ = task.step(action, command)
            assert not (terminated | timeout).item()
            if task.clock.event.item() == 3:
                break
        assert task.clock.event.item() == 3 and task.flag["ready"].item()

        open_jaw = action.clone()
        open_jaw[:, -1] = 1.0
        for _ in range(100):
            _, reward, terminated, timeout, info = task.step(open_jaw, command)
            assert not (timeout | info["dropped"]).item(), (
                task.measure(env).ball - task.basket,
                task.flag["release_intent"],
                task.flag["released"],
            )
            if terminated.item():
                break
        assert task.flag["released"].item() and info["success"].item() and reward.item() > 19.0
    finally:
        env.close()
