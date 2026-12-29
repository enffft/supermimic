"""Small correctness probes for the pure-PD online Student, no training run."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from supermimic.sugarv2.command_latent import ObservationHistory
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE
from supermimic.sugarv2.student_dagger import (
    STUDENT_CONTRACT,
    DaggerReplay,
    LatentStudent,
    imitation_loss,
    load_teacher,
)
from supermimic.sugarv2.student_dagger_adaptive import RECOVERY, recovery_metric
from supermimic.sugarv2.student_dagger_train import (
    POOL_SCHEMA,
    PhysicalDagger,
    load_pool,
    open_lane,
    packed_inputs,
    paths_contract,
    physical_snapshot,
    query_teacher,
    safe_snapshot_rows,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import DifficultStarts, phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, valid_state

LOGS = Path("logs/m1_multiball")
CONTROLLER = LOGS / "ppo_b120.QMkruPLP/train/teacher_1300.pt"
CLEAN = LOGS / "student_bc.VE5O70DU/demos"
TEACHER = LOGS / "tracking_only_reward.yhbSXyol/C/final"


def test_adaptive_replay_keeps_teacher_execution_out_after_wrap():
    ring = DaggerReplay(16)
    labels = torch.arange(24)
    ring.add({
        "history": labels[:, None],
        "teacher_executed": labels % 5 == 0,
        "recoverable_window": labels % 7 != 0,
        "significant_deviation": labels % 2 == 0,
        "policy_version": labels // 8,
        "target": labels % 4,
    })
    batch = ring.sample_adaptive(1024, 8, torch.Generator().manual_seed(731), .5, 2)
    assert len(batch["history"]) == 1024
    assert not batch["teacher_executed"].any()
    assert batch["recoverable_window"].all()
    assert batch["history"].min() >= 8
    assert ring.last_sampling["recent_draws"] >= 512
    assert ring.last_sampling["deviation_fraction"] >= .5


def test_turn_entry_quota_keeps_low_error_rows_and_excludes_teacher_execution():
    ring = DaggerReplay(16)
    labels = torch.arange(16)
    ring.add({
        "history": labels[:, None],
        "teacher_executed": labels == 14,
        "recoverable_window": labels != 15,
        "significant_deviation": labels < 8,
        "policy_version": labels // 8,
        "target": labels % 4,
    })
    turn_entry = labels >= 13
    random = torch.Generator().manual_seed(731)
    batch = ring.sample_adaptive(100, 2, random, .5, 1, turn_entry=turn_entry, turn_fraction=.1)
    assert len(batch["history"]) == 100
    assert not batch["teacher_executed"].any()
    assert batch["recoverable_window"].all()
    assert (batch["history"][batch["turn_entry"]] == 13).all()
    assert ring.last_sampling["turn_entry_reserved"] == 10
    assert batch["turn_entry"].sum() >= 10


def test_gait_history_marks_only_the_current_environment_and_target():
    from supermimic.sugarv2.student_gait_recovery import EventHistory

    replay = DaggerReplay(32)
    history = EventHistory(2)
    valid = torch.tensor([True, True])
    for tick in range(6):
        if tick == 2:
            history.clear(torch.tensor([0]))
        event = history.detect(torch.tensor([tick >= 2, False]))
        replay.add({"history": torch.ones(2, 1), "gait_window": history.until >= history.tick})
        history.record(replay, valid, event)
    assert torch.equal(replay.data["gait_window"][:12].nonzero().flatten(), torch.tensor([4, 6, 8, 10]))


def test_gait_quota_selects_low_error_window_without_teacher_rows():
    ring = DaggerReplay(16)
    ids = torch.arange(16)
    ring.add({"history": ids[:, None], "teacher_executed": ids == 3,
              "recoverable_window": ids != 4, "significant_deviation": ids > 8,
              "policy_version": ids // 8, "target": ids % 4, "gait_window": ids < 7})
    batch = ring.sample_adaptive(10, 4, torch.Generator().manual_seed(8), .5, 2, gait_quota=6)
    assert int(batch["gait_sample"].sum()) == 5
    assert batch["gait_window"][batch["gait_sample"]].all()
    assert not batch["teacher_executed"].any()
    assert batch["recoverable_window"].all()


def test_adaptive_rsi_probability_stays_bounded_and_normalized():
    lane = SimpleNamespace(count=1, bank=SimpleNamespace(length=torch.tensor([5000])))
    starts = DifficultStarts(lane, None, None, (.3, 0., .7), decay=.995, uniform_fraction=.3)
    starts.groups[4].update(range(100))
    starts.recent_visits.fill_(100)
    starts.failures[23] = starts.recent_failures[23] = 100
    _, groups = starts.probabilities_by_group()
    _, probability = groups[4]
    torch.testing.assert_close(probability.sum(), torch.ones(()))
    assert probability.min() >= .3 / 100
    assert probability.max() <= 4 / 100
    assert probability[23] > probability[25]
    assert probability[22] > probability[25]


def test_adaptive_recovery_requires_consecutive_in_band_frames():
    count = RECOVERY["sustain"]
    errors = torch.zeros(2 * count + 1, 3)
    errors[count - 1, 1] = 1
    assert recovery_metric(errors[:count]) is None
    assert recovery_metric(errors) == count


@pytest.fixture
def native(tmp_path):
    if not (CONTROLLER.exists() and CLEAN.exists() and (TEACHER / "teacher.pt").exists()):
        pytest.skip("Requires audited local C Teacher and M1 motion assets")
    torch.set_num_threads(1)
    torch.manual_seed(731)
    args = SimpleNamespace(
        controller=CONTROLLER,
        clean=CLEAN,
        teacher=TEACHER,
        device="cpu",
        cpus=[0, 2],
        seed=731,
        output=tmp_path,
        severe_steps=20,
        severe_xy=0.35,
        severe_orientation=0.75,
        severe_tcp=0.30,
        teacher_probability=0.0,
        teacher_decay_steps=2000000,
        episode_limit=11100,
        online_pool=True,
    )
    original = assets(CONTROLLER)
    rows = balanced_layouts(CLEAN, "train", 1, 731)
    case = rows[0]
    lane = open_lane(args, original, [case], tmp_path / "scene.xml", 1)
    try:
        teacher, identity, saved = load_teacher(CONTROLLER, TEACHER, lane, "cpu")
        yield args, original, case, lane, teacher, identity, saved
    finally:
        lane.close()


def test_reference_free_and_action_gradient(native):
    _args, _original, _case, lane, teacher, _identity, saved = native
    student = LatentStudent(teacher)
    history = ObservationHistory(1)
    _state, clip, frame, gate, inputs = packed_inputs(lane, history, "cpu")
    h, t, c, f = inputs
    z, m = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
    raw = teacher(h, t, c, f)
    torch.testing.assert_close(
        student.decoder(h, t, c, z)[:, :22], teacher.decoder.motion(raw)[:, :22], rtol=0, atol=0
    )
    torch.testing.assert_close(m[:, -1:], lane.bank.reference_jaw(clip, frame, gate))
    first = student(h, t, c)
    f.zero_()
    frame.add_(20)
    second = student(h, t, c)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    batch = {"history": h, "task": t, "command": c, "teacher_latent": z, "teacher_motion": m}
    total, terms = imitation_loss(student, batch)
    action_grad = torch.autograd.grad(
        terms["action"], tuple(student.encoder.parameters()), retain_graph=True
    )
    assert sum(float(g.norm()) for g in action_grad) > 0
    total.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in student.decoder.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in student.gripper.parameters())
    assert (first[1] >= student.decoder.action_lower).all()
    assert (first[1] <= student.decoder.action_upper).all()
    for name, value in teacher.state_dict().items():
        torch.testing.assert_close(value, saved["actor"][name], rtol=0, atol=0)
    print(
        "action gradient norm",
        float(torch.stack([g.norm() for g in action_grad]).norm()),
        "teacher jaw",
        float(m[0, -1]),
        "student jaw",
        float(first[1][0, -1].detach()),
    )


def test_cvae_student_inherits_prior_and_uses_current_teacher_targets(native):
    from supermimic.sugarv2.student_dagger import CVAE_STUDENT_CONTRACT, warm_start_student
    from supermimic.sugarv2.student_dagger_alignment import evaluate_alignment
    from supermimic.sugarv2.student_dagger_train import load_student, save_student

    path = LOGS / "cvae_teacher_rl_20261226_143320/final/teacher.pt"
    if not path.exists():
        pytest.skip("Requires the local CVAE Final Teacher")
    args, original, case, lane, _, _, _ = native
    teacher, identity, _ = load_teacher(CONTROLLER, path, lane, "cpu")
    student = LatentStudent(teacher)
    assert student.contract == CVAE_STUDENT_CONTRACT
    for key, value in student.encoder.state_dict().items():
        torch.testing.assert_close(value, teacher.prior.state_dict()[key], rtol=0, atol=0)
    assert not any(p.requires_grad for p in teacher.parameters())
    assert all(p.requires_grad for p in student.encoder.parameters())
    _, clip, frame, gate, inputs = packed_inputs(lane, ObservationHistory(1), "cpu")
    history, task, command, reference = inputs
    expert_z, expert_motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
    _, _, posterior = teacher.encode_posterior(*inputs, sample=False)
    prior_mu, _ = teacher.encode_prior(history, task, command)
    student_z, student_motion, _ = student(history, task, command)
    torch.testing.assert_close(student_z, prior_mu.tanh(), rtol=0, atol=0)
    torch.testing.assert_close(expert_z, posterior, rtol=0, atol=0)
    torch.testing.assert_close(expert_motion[:, :22],
                               teacher.decoder.motion(teacher(*inputs))[:, :22], rtol=0, atol=0)
    torch.testing.assert_close(expert_motion[:, -1:], lane.bank.reference_jaw(clip, frame, gate))
    batch = {
        "history": history, "task": task, "command": command,
        "teacher_latent": expert_z, "teacher_motion": expert_motion, "phase": torch.tensor([1]),
    }
    loss, _ = imitation_loss(student, batch)
    metrics = evaluate_alignment(student, [batch], 1, "cpu")
    assert metrics["all"]["loss"] == pytest.approx(float(loss.detach()))
    assert metrics["turn"] == metrics["all"]
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.encoder.parameters())
    assert all(p.grad is None for p in student.decoder.parameters())
    args.checkpoint = args.output / "cvae_student.pt"
    save_student(args.checkpoint, student, identity)
    reloaded = load_student(args, original, case, args.output)
    torch.testing.assert_close(reloaded(history, task, command)[1], student_motion, rtol=0, atol=0)
    with pytest.raises(ValueError, match="same frozen Teacher"):
        warm_start_student(reloaded, args.checkpoint, identity | {"teacher_sha256": "different"})
    with torch.no_grad():
        next(reloaded.decoder.parameters()).add_(0.01)
    with pytest.raises(ValueError, match="decoder contract"):
        warm_start_student(reloaded, args.checkpoint, identity)


def test_native_online_collection_and_holding_restore(native):
    args, _original, _case, lane, teacher, identity, _saved = native
    history = ObservationHistory(1)
    reward = ReferenceTrackingReward(lane)
    starts = DifficultStarts(lane, history, reward, (0.3, 0.3, 0.4), decay=0.995)
    monitor = PhysicsMonitor(lane)
    # Frozen Teacher physical rollout until a valid lifted, connected state.
    for step in range(2200):
        _state, clip, frame, gate, inputs = packed_inputs(lane, history, "cpu")
        _, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
        before = monitor.before()
        following, _, done, _, _events, _ = lane.step(
            motion_to_motor23(motion, lane.bank.execution_spec)
        )
        warning, reset = monitor.after(before)
        assert not (warning | reset | ~valid_state(following, lane.qpos, lane.qvel)).any()
        assert not done.any()
        if lane.gate[0, ASSIST_ACTIVE] and lane.gate[0, PLACE]:
            break
    else:
        pytest.fail("Teacher did not produce a lifted CONNECT state")
    snap = physical_snapshot(lane, history, reward, lane.rows)
    assert safe_snapshot_rows(lane, lane.state(), torch.ones(1, dtype=torch.bool)).all()
    starts.add(snap, phases(lane.bank, lane.reference, lane.frame, lane.gate))
    starts.refresh_distribution()
    expected = lane.state().clone()

    # Advance a deterministic expert step then restore exactly and repeat.
    def next_step():
        _state, clip, frame, gate, inputs = packed_inputs(lane, history, "cpu")
        _, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
        return lane.step(motion_to_motor23(motion, lane.bank.execution_spec))[0]

    a = next_step().clone()
    restore(lane, lane.rows, snap, history=history)
    lane.controls.copy_(snap["controls"])
    lane.io.write_control(lane.controls)
    torch.testing.assert_close(lane.qpos, snap["qpos"], rtol=0, atol=1e-6)
    torch.testing.assert_close(lane.eq_data, snap["eq_data"], rtol=0, atol=0)
    torch.testing.assert_close(lane.eq_active, snap["eq_active"])
    torch.testing.assert_close(lane.state(), expected, rtol=0, atol=0.02)
    b = next_step()
    assert lane.gate[0, ASSIST_ACTIVE]
    torch.testing.assert_close(a, b, rtol=0, atol=0.08)
    print("held snapshot at", step, "max one step error", float((a - b).abs().max()))
    path = args.output / "pool.pt"
    torch.save(
        {
            "schema": POOL_SCHEMA,
            "contract": STUDENT_CONTRACT,
            "identity": identity,
            "references": paths_contract(lane.bank),
            "starts": starts.state_dict(),
        },
        path,
    )
    # Seed pool generation cardinality must not overwrite training lane arrays.
    new = DifficultStarts(
        SimpleNamespace(count=3, bank=lane.bank), None, None, (0.3, 0.3, 0.4), decay=0.995
    )
    load_pool(path, new, identity, paths_contract(lane.bank))
    assert new.signature.shape == (3,)
    assert len(new.pool) == 1
    replay = DaggerReplay(16)
    student = LatentStudent(teacher)
    collector = PhysicalDagger(
        args, lane, teacher, student, starts, replay, torch.Generator().manual_seed(7)
    )
    lane.reset(
        lane.rows,
        reference=torch.zeros(1, dtype=torch.long),
        frame=torch.zeros(1, dtype=torch.long),
        jitter=False,
    )
    history.reset(lane.rows)
    for _ in range(3):
        previous = lane.last.clone()
        result = collector.collect()
        assert result["valid"] == 1 and result["teacher_executed"] == 0
        slot = (replay.clock - 1) % replay.capacity
        stored = {k: v[slot : slot + 1] for k, v in replay.data.items()}
        with torch.no_grad():
            _, motion, _ = student(stored["history"], stored["task"], stored["command"])
            torch.testing.assert_close(
                stored["executed_motor"], motion_to_motor23(motion, lane.bank.execution_spec)
            )
        torch.testing.assert_close(stored["history"][:, -1, 51:74], previous)
        torch.testing.assert_close(lane.last, stored["executed_motor"])
    # Single optimizer-equivalence unit check, no sustained training.
    batch = replay.sample(4, 3, torch.Generator().manual_seed(4))
    loss, _ = imitation_loss(student, batch)
    loss.backward()
    assert all(p.grad is None for p in student.decoder.parameters())
    print("valid online labels", replay.clock, "loss", float(loss.detach()))


def test_ring_and_difficulty_decay():
    replay = DaggerReplay(3)
    replay.add({"history": torch.arange(5).float()[:, None]})
    assert replay.clock == 5 and replay.size == 3
    sampled = replay.sample(30, 1, torch.Generator().manual_seed(3), recent_fraction=1.0)
    assert sampled["history"].eq(4).all()
    restored = DaggerReplay(3)
    restored.load_state_dict(replay.state_dict())
    torch.testing.assert_close(restored.data["history"], replay.data["history"])
    lane = SimpleNamespace(
        count=2,
        bank=SimpleNamespace(length=torch.tensor([150, 150]), ball_count=torch.tensor([1, 2])),
    )
    starts = DifficultStarts(lane, None, None, (0.3, 0.3, 0.4), decay=0.5)
    starts.observe(torch.tensor([0, 1]), torch.tensor([110, 0]), torch.zeros(2))
    starts.fail(torch.tensor([0]), torch.tensor([110]))
    difficulty, weights = starts.weights()
    assert weights[0] > difficulty[0] and weights[1] > difficulty[1]
    torch.testing.assert_close(
        weights[3], difficulty[3] + 0.8 * difficulty[4] + 0.64 * difficulty[5]
    )
    old = starts.recent_failures.clone()
    starts.decay_statistics()
    torch.testing.assert_close(starts.recent_failures, old * 0.5)


def test_self_gripper_and_oracle_closed_loop_evaluation(native):
    args, original, case, _lane, teacher, _identity, _saved = native
    student = LatentStudent(teacher).eval()
    for oracle in (False, True):
        folder = args.output / str(oracle)
        folder.mkdir()
        result = physical_evaluate(
            original,
            student,
            None,
            [case],
            args.cpus,
            folder,
            8,
            reference_gripper=True,
            student_policy=True,
            oracle_gripper=oracle,
            traces=True,
        )[0]
        import numpy as np

        trace = np.load(folder / f"{case['episode_id']:04d}.npz")
        assert result["assist_hold"] and result["oracle_command"]
        assert result["gripper_control"] == (
            "reference_jaw_early_connect" if oracle else "student_position"
        )
        if oracle:
            assert trace["motion"][0, -1] == pytest.approx(0.05)
        else:
            assert 0.02 < trace["motion"][0, -1] < 0.03
        assert result["frames"] == 8
        assert result["rsi_start"] is False


def test_pool_and_checkpoint_entrypoints(native, monkeypatch):
    from supermimic.sugarv2 import student_dagger_train as runner

    args, _, _, _, _, _, _ = native
    args.per_count = 1
    args.envs = 2
    args.steps = 4
    args.output = args.output / "seed"
    runner.generate_pool(args)
    args.pool = args.output
    args.output = args.output.parent / "unit_run"
    args.resume = None
    args.lr = 3e-4
    args.replay_capacity = 16
    args.collect_steps = args.updates = 1
    args.batch = 2
    args.recent_fraction = 0.5
    args.max_minutes = 1.0
    args.eval_steps = 2
    args.eval_every_minutes = 5.0
    original_loss = runner.imitation_loss

    def one_update(student, batch, **kwargs):
        (args.output / "stop_requested").touch()
        return original_loss(student, batch, **kwargs)

    monkeypatch.setattr(runner, "imitation_loss", one_update)
    runner.train(args)
    saved = torch.load(args.output / "latest/state.pt", weights_only=True)
    assert saved["iteration"] == 1 and saved["replay"]["clock"] == 2
    assert len(saved["optimizer"]["state"]) > 0
    assert (args.output / "final.pt").is_file()
    args.resume = args.output / "latest"
    args.output = args.output.parent / "unit_resume"
    runner.train(args)
    resumed = torch.load(args.output / "latest/state.pt", weights_only=True)
    assert resumed["iteration"] == 2
    assert resumed["collector"]["steps"] == 4
    assert resumed["replay"]["clock"] == 4
    args.resume = args.output / "latest"
    args.output = args.output.parent / "unit_anchor"
    args.anchor_fraction = .5
    args.anchor_init_from_resume = True
    runner.train(args)
    anchored = torch.load(args.output / "latest/state.pt", weights_only=True)
    assert anchored["iteration"] == 3
    reference = anchored["anchor_reference"]
    args.resume = args.output / "latest"
    args.output = args.output.parent / "unit_anchor_resume"
    args.anchor_init_from_resume = False
    runner.train(args)
    continued = torch.load(args.output / "latest/state.pt", weights_only=True)
    assert continued["iteration"] == 4
    assert continued["anchor_reference"] == reference
    assert continued["collector"]["steps"] == 8
    assert not (args.output / "anchor_replay.pt").exists()


def test_sustained_severe_tracking_and_reset(native):
    from supermimic.sugarv2.student_dagger_train import SevereTracking

    _, _, _, lane, _, _, _ = native
    tracking = SevereTracking(lane, steps=3)
    state = lane.state()
    following = state.clone()
    following[:, 0] += 0.5
    no = torch.zeros(1, dtype=torch.bool)
    yes = ~no
    for expected in (False, False, True):
        stopped = tracking.observe(
            lane, state, following, lane.reference, lane.frame, lane.gate, no, no, yes
        )
        assert bool(stopped[0]) == expected
    tracking.reset(lane.rows)
    assert not tracking.observe(
        lane, state, following, lane.reference, lane.frame, lane.gate, no, no, yes
    ).any()
    assert not tracking.observe(
        lane, state, state, lane.reference, lane.frame, lane.gate, no, no, yes
    ).any()
    assert tracking.age.eq(0).all()


def test_student_rsi_restore_reproduces_native_teacher_labels(native, monkeypatch):
    from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT, StudentStarts, dynamic_snapshot

    _, _, _, lane, teacher, _, _ = native
    history = ObservationHistory(lane.count)
    reward = ReferenceTrackingReward(lane)
    starts = DifficultStarts(lane, history, reward, (.3, 0., .7), decay=.995)
    dynamic = StudentStarts(starts)
    monkeypatch.setitem(STUDENT_RSI_CONTRACT, "min_rows", 1)
    for _ in range(2):
        _, clip, frame, gate, inputs = packed_inputs(lane, history, "cpu")
        _, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
        lane.step(motion_to_motor23(motion, lane.bank.execution_spec))
    snap = dynamic_snapshot(lane, history, reward, lane.rows, history.window, history.ready)
    _, clip, frame, gate, inputs = packed_inputs(lane, history, "cpu")
    z, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
    job = dynamic._job(snap | {"phase": phases(lane.bank, clip, frame, gate), "first_z": z,
                              "first_motion": motion, "first_command": inputs[2],
                              "spin": torch.zeros_like(clip, dtype=torch.bool)}, "gait", 0)
    dynamic.teacher_result(job, True)
    lane.step(motion_to_motor23(motion, lane.bank.execution_spec))
    starts.source.fill_(3)
    dynamic.restore(lane.rows, starts.source.clone())
    assert torch.equal(lane.frame, frame)
    _, clip, frame, gate, restored = packed_inputs(lane, history, "cpu")
    first_z, first_motion = query_teacher(teacher, lane.bank, restored, clip, frame, gate)
    dynamic.first_labels(first_z, first_motion, restored[2])
    torch.testing.assert_close(restored[0], inputs[0], rtol=0, atol=1e-6)
    assert dynamic.verified_labels.tolist() == [0, 1]


def test_student_checkpoint_task_rank():
    from supermimic.sugarv2.student_dagger_train import student_rank

    poor_tracking = dict(success=True, placements=2, per_target=[{"lift": True}] * 2,
                         coverage_tracking_score=0.1, falls=0, drops=0)
    good_tracking = poor_tracking | dict(success=False, placements=1, coverage_tracking_score=0.99)
    assert student_rank([poor_tracking]) > student_rank([good_tracking])
    assert student_rank([poor_tracking | {"coverage_tracking_score": 0.2}]) > student_rank([poor_tracking])


def test_recovered_lane_and_final_valid_statistics(native):
    args, original, case, _, teacher, _, _ = native
    lane = open_lane(args, original, [case], args.output / "mixed.xml", 3)
    try:
        history = ObservationHistory(3)
        reward = ReferenceTrackingReward(lane)
        starts = DifficultStarts(lane, history, reward, (1., 0., 0.), decay=.995)
        replay = DaggerReplay(32)
        collector = PhysicalDagger(args, lane, teacher, LatentStudent(teacher), starts,
                                   replay, torch.Generator().manual_seed(17))
        collector.reset(lane.rows)
        collector.collect()
        history.window[0, -1, 0] = float("nan")
        lane.last[0, 0] = float("nan")
        before = lane.qpos[1:].clone()
        # Check the unaffected lanes at the actual recovery boundary.
        original_reset = collector.reset

        def checked_reset(ids):
            assert ids.tolist() == [0]
            original_reset(ids)
            torch.testing.assert_close(lane.qpos[1:], before, rtol=0, atol=0)

        collector.reset = checked_reset
        result = collector.collect()
        assert result["pre_invalid"] == 1
        assert result["valid_transitions"] == 3
        assert replay.clock == 6
        assert collector.length.tolist() == [1, 2, 2]
        assert (args.output / "first_pre_invalid.pt").exists()
        # Inject a native warning after the step. It must not enter either
        # the visit denominator or the task failure numerator.
        collector.reset = original_reset
        starts.signature.fill_(-1)
        visits, failures = starts.visits.sum().item(), starts.failures.sum().item()
        original_after = collector.monitor.after

        def invalid_after(before):
            warning, reset = original_after(before)
            warning[1] = True
            return warning, reset

        collector.monitor.after = invalid_after
        args.episode_limit = 1  # artificial truncation is not a task failure
        result = collector.collect()
        assert result["valid_transitions"] == 2
        assert result["numerical_failures"] == 1
        assert result["normal_task_failures"] == 0
        assert starts.visits.sum().item() == visits + 2
        assert starts.failures.sum().item() == failures
        assert replay.clock == 8
    finally:
        lane.close()


def test_phase_replay_migration_and_quota():
    replay = DaggerReplay(32)
    replay.add({"history": torch.arange(16).float()[:, None],
                "clip": torch.zeros(16, dtype=torch.long),
                "frame": torch.arange(16)})
    replay.migrate_metadata()
    assert not replay.data["grasp_window"].any()
    assert replay.data["phase"].eq(-1).all()
    batch = {key: value[:4].clone() for key, value in replay.data.items()}
    batch["phase"].fill_(2)
    batch["grasp_window"].fill_(True)
    batch["target"].zero_()
    replay.add(batch)
    result = replay.sample(20, 4, torch.Generator().manual_seed(731),
                           grasp_fraction=.5, lift_release_fraction=.1)
    assert len(result["history"]) == 20
    assert replay.last_sampling["grasp"]["count"] == 4
    assert replay.last_sampling["lift_release"]["count"] == 0
    assert result["grasp_window"][-4:].all()


def test_warm_start_keeps_destination_decoder(native):
    from supermimic.sugarv2.student_dagger import SCHEMA, warm_start_student

    args, _, _, _, teacher, identity, _ = native
    old = LatentStudent(teacher)
    new = LatentStudent(teacher)
    with torch.no_grad():
        next(new.decoder.parameters()).add_(0.01)
    expected = {k: v.clone() for k, v in new.decoder.state_dict().items()}
    path = args.output / "old_student.pt"
    torch.save({"schema": SCHEMA, "contract": STUDENT_CONTRACT,
                "identity": identity, "student": old.state_dict()}, path)
    new_identity = identity | {"teacher_sha256": "new"}
    warm_start_student(new, path, new_identity)
    for name, weights in old.learned_state().items():
        for key, value in weights.items():
            torch.testing.assert_close(new.learned_state()[name][key], value, rtol=0, atol=0)
    for key, value in expected.items():
        torch.testing.assert_close(new.decoder.state_dict()[key], value, rtol=0, atol=0)
    assert all(not p.requires_grad for p in new.decoder.parameters())
    with pytest.raises(ValueError, match="physical execution"):
        warm_start_student(new, path, new_identity | {"control": "different"})


def test_anchor_replay_fixed_copy_quotas_and_identity(tmp_path):
    from supermimic.sugarv2.student_dagger import AnchorReplay

    replay = DaggerReplay(2048)
    replay.add({"history": torch.arange(2048).float()[:, None],
                "clip": torch.zeros(2048, dtype=torch.long),
                "frame": torch.arange(2048)})
    replay.migrate_metadata()
    source = tmp_path / "source.pt"
    torch.save(replay.state_dict(), source)
    contract = {"identity": {"teacher_sha256": "teacher"}, "references": [("clip", "sha")],
                "pool": "pool"}
    anchor, reference = AnchorReplay.create(replay, tmp_path, source, 5220, contract)
    first, _ = anchor.sample(2048, torch.Generator().manual_seed(15))
    assert first["phase"].eq(-1).all() and not first["grasp_window"].any()
    for _ in range(3):
        batch = {key: value.clone() for key, value in replay.data.items()}
        batch["history"].add_(2048)
        batch["grasp_window"][:300] = True
        batch["lift_window"][300:500] = True
        replay.add(batch)
    rng = torch.Generator().manual_seed(731)
    state = rng.get_state()
    result = replay.sample(2048, 1024, rng, grasp_fraction=.1,
                           lift_release_fraction=.05, anchor=anchor, anchor_fraction=.2)
    stats = replay.last_sampling
    assert stats["anchor_sample_count"] == 410
    assert stats["grasp_sample_count"] == 205
    assert stats["lift_release_sample_count"] == 102
    assert stats["ordinary_count"] == 1331
    assert result["anchor_sample"].sum() == 410
    assert (result["history"][result["anchor_sample"]] < 2048).all()
    assert (result["history"][~result["anchor_sample"]] >= 2048).all()
    restored = AnchorReplay.load(reference, contract, replay)
    rng.set_state(state)
    again = replay.sample(2048, 1024, rng, grasp_fraction=.1,
                          lift_release_fraction=.05, anchor=restored, anchor_fraction=.2)
    for key in result:
        torch.testing.assert_close(result[key], again[key], rtol=0, atol=0)
    first["history"].zero_()
    after, _ = anchor.sample(2048, torch.Generator().manual_seed(15))
    assert after["history"].max() > 0
    replay.data["grasp_window"].zero_()
    replay.data["lift_window"].zero_()
    replay.sample(2048, 1024, rng, grasp_fraction=.1,
                  lift_release_fraction=.05, anchor=anchor, anchor_fraction=.2)
    assert replay.last_sampling["ordinary_count"] == 1638
    for bad in (contract | {"identity": {"teacher_sha256": "other"}},
                contract | {"references": [("other", "sha")]}):
        with pytest.raises(ValueError, match="Anchor .* mismatch"):
            AnchorReplay.load(reference, bad, replay)
    with (tmp_path / "anchor_replay.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="Anchor data hash mismatch"):
        AnchorReplay.load(reference, contract, replay)


def test_anchor_disabled_preserves_original_sampling():
    replay = DaggerReplay(32)
    replay.add({"history": torch.arange(32).float()[:, None]})
    a = torch.Generator().manual_seed(731)
    b = torch.Generator().manual_seed(731)
    sampled = replay.sample(20, 8, a, anchor_fraction=0.)
    expected = torch.cat((torch.randint(24, 32, (10,), generator=b),
                          torch.randint(0, 32, (10,), generator=b))).float()
    torch.testing.assert_close(sampled["history"][:, 0], expected, rtol=0, atol=0)
    assert torch.equal(a.get_state(), b.get_state())


def test_expert_replay_mixes_independent_rows_and_checks_identity(tmp_path, monkeypatch):
    from supermimic.sugarv2 import student_dagger_expert as module
    from supermimic.sugarv2.command_latent_data import digest
    from supermimic.sugarv2.learned_dynamics_data import write_json

    identity = {"teacher_sha256": "teacher"}
    train_refs = [("train", "record", "motion")]
    validation = tmp_path / "validation"
    validation.mkdir()
    for file in ("record.json", "episode.npz"):
        (validation / file).write_bytes(b"reference")
    monkeypatch.setattr(module, "balanced_layouts", lambda *args: [{"path": validation}])
    manifest = {"schema": module.EXPERT_SCHEMA, "identity": identity, "contract": STUDENT_CONTRACT}
    shapes = module.LABEL_SHAPES | {"clip": (), "frame": (), "target": (), "executed_motor": (23,)}
    for split, references in (
        ("train", train_refs), ("validation", [module.reference_contract(validation)])
    ):
        file = tmp_path / f"{split}.pt"
        torch.save({key: torch.ones((8, *shape)) for key, shape in shapes.items()}, file)
        manifest[split] = {"references": references, "shards": [
            {"file": file.name, "rows": 8, "sha256": digest(file)}
        ]}
    write_json(tmp_path / "manifest.json", manifest)
    args = (STUDENT_CONTRACT, train_refs, tmp_path, 731)
    expert = module.ExpertReplay(tmp_path, identity, *args)
    online = DaggerReplay(1024)
    online.add({key: torch.zeros((2048, *shape)) for key, shape in module.LABEL_SHAPES.items()})
    rng = torch.Generator().manual_seed(731)
    sampled = online.sample(1024, 256, rng)
    state = rng.get_state()
    batch = expert.mix(sampled, 1024, rng)
    assert batch["expert_sample"].sum() == 1024
    assert batch["history"][batch["expert_sample"]].eq(1).all()
    assert batch["history"][~batch["expert_sample"]].eq(0).all()
    batch["history"].zero_()
    rng.set_state(state)
    assert expert.sample(1024, rng)["history"].eq(1).all()
    with pytest.raises(ValueError, match="current CVAE Teacher"):
        module.ExpertReplay(tmp_path, {"teacher_sha256": "other"}, *args)
    with (tmp_path / "train.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="integrity check failed"):
        module.ExpertReplay(tmp_path, identity, *args)
