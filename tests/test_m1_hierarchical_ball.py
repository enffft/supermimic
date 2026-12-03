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
    StagedActor,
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
        torch.testing.assert_close(rotation.transpose(-2, -1) @ rotation, torch.eye(2).expand(10, -1, -1))
        degenerate = orthogonalize(torch.zeros_like(clean[:, 9:15])).reshape(-1, 3, 2)
        torch.testing.assert_close(degenerate.transpose(-2, -1) @ degenerate, torch.eye(2).expand(10, -1, -1))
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
        pytest.skip("Set M1_BALL_TEST_DATASET and M1_BALL_TEST_SCENE for the UniLab integration test")
    pytest.importorskip("unilab")
    return Path(dataset), Path(xml)


def test_follow_hold_qualification_release_and_reset(physical_inputs):
    from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES
    from supermimic.sugarv2.control import TCP_OFFSET

    dataset, xml = physical_inputs
    refs, scene, _ = load_split(dataset, "train")
    task = BallManipulation(
        refs[:1], scene, xml, CommandSpace.from_training(refs), motor_envelope(refs),
        count=2, seed=42, cpu_ids=[min(os.sched_getaffinity(0))], training=False,
        stage="tracker", contact_gait=True, follow_hold=True,
    )
    env = task.env
    try:
        env.reset()
        ball = env.scene["ball"]
        qpos = env.sim.data.qpos.clone()
        qpos[:, ball.qadr:ball.qadr + 3] = task.measure(env).tcp
        env.backend.set_state_tensor(env.rows, qpos, env.sim.data.qvel.clone())
        env.refresh()
        measure = task.measure

        def measured_contacts(env):
            state = measure(env)
            state.contacts[:] = contacts
            return state

        contacts = torch.tensor([[True, True], [False, False]])
        with patch.object(task, "measure", side_effect=measured_contacts):
            task.opening = torch.zeros(2, dtype=torch.bool)
            task.counter["hold"][:] = torch.tensor([GRASP_HOLD_FRAMES - 1, GRASP_HOLD_FRAMES])
            task.apply_follow_hold()
            assert not env.follow_active.any()

            task.counter["hold"][0] += 1
            task.flag["grasp"][0] = True
            local = measure(env).local[0].to(env.follow_anchor)
            anchor = local + local.new_tensor(TCP_OFFSET)
            task.apply_follow_hold()
            assert env.follow_active.tolist() == [True, False]
            torch.testing.assert_close(env.follow_anchor[0], anchor)

            contacts.zero_()
            command = task.observations()[3].clone()
            command[:, -1] = (0.020 - task.commands.center[-1]) / task.commands.scale[-1]
            action = env.action_manager.action.clone()
            action[:, -1] = 0.0
            for _ in range(6):
                _, _, _, _, info = task.step(action, command)
                assert env.follow_active[0] and not info["dropped"][0]
            assert task.counter["hold"][0] == 0 and task.counter["episode_hold"][0] > 0

            command[:, -1] = (0.040 - task.commands.center[-1]) / task.commands.scale[-1]
            task.step(action, command)
            assert not env.follow_active.any()
            assert task.history["assist_blocked"][0]

        env.reset(env.rows[:1])
        assert not env.follow_active.any()
        assert not task.flag["assisted"][0] and not task.history["assist_blocked"][0]
    finally:
        env.close()


@pytest.mark.parametrize("staged", [False, True])
def test_actual_contact_state_round_trip(physical_inputs, staged):
    from supermimic.sugarv2.ball_diagnosis import Probe

    dataset, xml = physical_inputs
    refs, scene, manifest = load_split(dataset, "train")
    reference = refs[0]
    assert manifest["splits"][reference.episode] == "train"
    envelope = motor_envelope(refs)
    commands = CommandSpace.from_training(refs)
    cpu = min(os.sched_getaffinity(0))
    task = BallManipulation(
        refs[:1],
        scene,
        xml,
        commands,
        envelope,
        count=1,
        seed=42,
        cpu_ids=[cpu],
        stage="tracker" if staged else None,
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
            np.r_[(joint[:22] - np.asarray(envelope[0])) / envelope[1], joint[-1] * (2.0 / 0.05) - 1.0],
            dtype=torch.float32,
        )[None]
        command = commands.project(
            commands.normalize(torch.from_numpy(reference.command[close]).float()[None])
        )
        for _ in range(24):
            task.step(action, command)
        assert task.pool.sizes[1] > 0
        task.pool.sizes[0] = 0
        threshold = 1.0 - (0.2 if staged else 0.4) * min(1.0, len(task.pool) / 32.0)
        rng = torch.Generator()
        seed = next(i for i in range(1000) if torch.rand((), generator=rng.manual_seed(i)) >= threshold)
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
        rebased = {
            "clock.deadline",
            "clock.elapsed",
            "start",
            "counter.episode_hold",
            "history.have_ball_history",
        }
        for key, field in task.state_fields(env, capture=True).items():
            if not staged or key not in rebased:
                torch.testing.assert_close(field, snapshot[key])
        if staged:
            assert task.counter["episode_hold"].item() == 0
            assert task.clock.elapsed.item() == 0
            assert (
                task.clock.deadline.item() <= (snapshot["clock.deadline"] - snapshot["clock.elapsed"]).item()
            )
        assert task.contact(env).item()
        for _ in range(10):
            task.step(action, command)
        assert task.flag["restored_stable"].item()
    finally:
        env.close()


@pytest.mark.parametrize("staged", [False, True])
def test_physical_release_and_settle(physical_inputs, staged):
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
        stage="tracker" if staged else None,
        assist_hold=staged,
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
        command = commands.project(commands.normalize(torch.from_numpy(ref.command[release]).float()[None]))
        for _ in range(25):
            _, _, terminated, timeout, _ = task.step(action, command)
            assert not (terminated | timeout).item()
            assert task.assist_force.item() == 0.0
            if task.clock.event.item() == 3:
                break
        assert task.clock.event.item() == 3 and task.flag["ready"].item()

        if staged:
            assert task.goal_mode().item()
            task.step(action, command)
            assert 0.0 < task.assist_force.item() <= 0.45001
        open_jaw = action.clone()
        open_jaw[:, -1] = 1.0
        for _ in range(100):
            _, reward, terminated, timeout, info = task.step(open_jaw, command)
            assert not (timeout | info["dropped"]).item(), (
                task.measure(env).ball - task.basket,
                task.flag["release_intent"],
                task.flag["released"],
            )
            assert task.assist_force.item() == 0.0
            if terminated.item():
                break
        assert task.flag["released"].item() and info["success"].item() and reward.item() > 19.0
    finally:
        env.close()


@pytest.mark.parametrize("latent_dim", [0, 8])
def test_staged_raw_action_contract_and_frozen_tracker_gradient(latent_dim):
    torch.manual_seed(42)
    space = CommandSpace(torch.full((16,), -1.0), torch.ones(16))
    tracker = StagedActor(space, latent_dim, "tracker")
    planner = StagedActor(space, latent_dim, "planner")
    planner.tracker.load_state_dict(tracker.tracker.state_dict())
    local, task = torch.randn(12, TRACKER_SIZE), torch.randn(12, PLANNER_SIZE + 1)
    reference = space.project(torch.randn(12, 16))
    for actor in (tracker, planner):
        with torch.no_grad():
            mean, _, used, latent = actor(task, local, reference=reference)
            distribution = torch.distributions.Normal(mean, 0.1)
            raw = distribution.sample()
            logp = distribution.log_prob(raw).sum(-1)
        batch = {
            "planner": task,
            "tracker": local,
            "target": reference,
            "raw": raw,
            "logp": logp,
            "drift": torch.zeros(12, 9),
            "target_weight": torch.ones(12),
        }
        loss, _, _, actual, _, recalculated = minibatch_loss(actor, batch, torch.randn(12), 0.1, 0.0)
        torch.testing.assert_close(recalculated, logp)
        torch.testing.assert_close(actual, used)
        assert torch.isfinite(loss)
        loss.backward()
        assert latent.shape == (12, latent_dim)
        if actor is tracker:
            torch.testing.assert_close(used, reference)
            torch.testing.assert_close(actor(task + 500.0, local, reference=reference)[0], mean)
            assert actor.planner is None
            assert any(p.grad.abs().max() > 0 for p in actor.tracker.network.parameters())
            if latent_dim:
                assert any(p.grad.abs().max() > 0 for p in actor.tracker.encoder.parameters())
        else:
            torch.testing.assert_close(actor(task, local, reference=reference + 50.0)[0], mean)
            assert all(p.grad is None for p in actor.tracker.parameters())
            assert actor.planner.command_head.weight.grad.abs().max() > 0
            loaded = StagedActor(space, latent_dim, "planner")
            loaded.load_state_dict(actor.state_dict())
            torch.testing.assert_close(loaded(task, local, reference=reference)[0], mean)


def test_event_only_reference_and_pickup_tail():
    ref = SimpleNamespace(
        root=np.zeros((120, 13)),
        events={
            "prepare_start": 5,
            "grasp_end": 10,
            "safe_lift": 14,
            "carry_ready": 30,
            "place_start": 50,
            "release_open": 80,
        },
    )
    clock = ReferenceClock([ref], 1, mode="events", pickup=True, wait_seconds=0.08)
    rows = torch.zeros(1, dtype=torch.long)
    clock.reset(rows, rows, torch.tensor([8]))
    ready = torch.zeros(1, 3, dtype=torch.bool)
    assert clock.deadline.item() == 33 + 8 + 100
    for _ in range(2):
        clock.advance(rows, torch.tensor([1000.0]), ready)
    assert clock.progress.item() == 10 and clock.rate.item() == 0.0
    assert clock.target_frame(rows).item() == 10
    for _ in range(4):
        clock.advance(rows, torch.tensor([1000.0]), ready)
    assert clock.event_timeout.item()
    ready[:, :2] = True
    for _ in range(45):
        clock.advance(rows, torch.tensor([1000.0]), ready)
    assert clock.event.item() == 2 and clock.progress.item() == 30 and clock.rate.item() == 0.0
    assert not clock.event_timeout.item() and clock.elapsed.item() < clock.deadline.item()


def test_staged_rsi_bands_and_locomotion_pool(physical_inputs):
    dataset, xml = physical_inputs
    refs, scene, _ = load_split(dataset, "train")
    ref = refs[0]
    task = BallManipulation(
        [ref],
        scene,
        xml,
        CommandSpace.from_training(refs),
        motor_envelope(refs),
        count=8,
        seed=43,
        cpu_ids=[min(os.sched_getaffinity(0))],
        stage="tracker",
    )
    env = task.env
    try:
        samples = []
        for _ in range(20):
            env.reset()
            samples.extend(task.start[task.init_source == 1].tolist())
        assert min(samples) < ref.grasp_frame * 0.25 < ref.grasp_frame * 0.75 < max(samples)
        assert not ref.attached[samples].any()
        env.reset()
        action = env.action_manager.action.clone()
        action[:, (3, 7, 11, 15)] = 0.20
        for _ in range(24):
            task.step(action, task.observations()[3])
        assert task.pool.phases == ("locomotion", "manipulation")
        assert task.pool.sizes[0] > 0
        stored = task.pool.storage["clock.progress"][0, : task.pool.sizes[0]]
        assert (stored < ref.grasp_frame * 0.8).any()
    finally:
        env.close()


def test_reference_velocity_uses_actual_heading_frame():
    space = CommandSpace(torch.full((16,), -1.0), torch.ones(16))
    task = SimpleNamespace(commands=space, stage="tracker")
    physical = torch.tensor(
        [[0.2, 0.0, 0.3, 0.4, 0.1, 0.0, 0.7, 0.0, -0.1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.02]]
    )
    motion = torch.zeros(1, 13)
    motion[:, 7] = 0.2
    target = {"command": physical, "root": motion}
    half_sqrt = 2**-0.5
    yaw = torch.tensor([[half_sqrt, 0.0, 0.0, half_sqrt]])
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    aligned = BallManipulation.reference_command(task, target, identity)
    turned = BallManipulation.reference_command(task, target, yaw)
    torch.testing.assert_close(aligned, physical)
    torch.testing.assert_close(turned[:, :2], torch.tensor([[0.0, -0.2]]))
    torch.testing.assert_close(turned[:, 2:], physical[:, 2:])
