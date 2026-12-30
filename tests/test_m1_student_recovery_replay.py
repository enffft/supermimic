"""Persistent case supervision and physical RSI link regressions."""

from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from test_m1_student_rsi import job, labels, make_pools

from supermimic.sugarv2.student_dagger import AnchorReplay, DaggerReplay
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_gait_recovery import GaitRecovery
from supermimic.sugarv2.student_recovery_replay import RECOVERY_REPLAY_CONTRACT, RecoveryReplay

CATALOGUE = [{"episode_id": 730123, "split": "train"}, {"episode_id": 730456, "split": "train"}]
PASSED = {"completed": True, "first_swing_success": True}
FAILED = {"completed": False, "first_swing_success": False}


def source(case, source, n):
    data = {key: case.get({"teacher_latent": "first_z", "teacher_motion": "first_motion",
                           "command": "first_command"}.get(key, ""), torch.full((1, *shape), 6.))
            .expand(n, *shape).clone() for key, shape in LABEL_SHAPES.items()}
    return data | {
        "phase": torch.full((n,), case["phase"]),
        "ball_index": torch.full((n,), case["target"]),
        "reference_clip": torch.full((n,), case["clip"]),
        "reference_frame": torch.arange(case["frame"], case["frame"] + n),
        "snapshot_id": torch.full((n,), case["id"]),
        "source": torch.full((n,), source),
        "teacher_recoverable": torch.ones(n, dtype=torch.bool),
        "first_swing": torch.arange(n) < 4,
    }


def add(replay, rsi, frame, *, active=False, student=12):
    case = job(frame) | {"id": frame, "direction": 1, "turn_last": frame + 19}
    i = rsi.teacher_result(case, True)
    assert replay.add(i, rsi.entries[1][i], case, (source(case, 0, 20), source(case, 1, student)), active=active)
    return i, case


def test_physical_link_and_ring_independence():
    _, rsi = make_pools()
    store = RecoveryReplay(CATALOGUE, [], 41)
    i, case = add(store, rsi, 31, active=True)
    other = job(31) | {"id": 31, "direction": 1, "turn_last": 50}
    other["snapshot"]["qpos"][0, 0] = .001
    assert i == rsi.teacher_result(other, True)
    clean = RecoveryReplay(CATALOGUE, [], 41)
    assert not clean.add(i, rsi.entries[1][i], other, (source(other, 0, 20), source(other, 1, 12)))

    online = DaggerReplay(16)
    online.add(labels(32, 2))
    online.add(labels(32, 9))
    assert (online.data["history"] == 9).all()
    rsi.entries[1].pop(i)
    rows, tokens = store.sample()
    assert (rows["history"] == 6).all()
    assert store.report(rsi)["cases"][i]["rsi"] is None
    assert store.cases[i]["case"]["snapshot"] is case["snapshot"]
    assert not store.cases[i]["total_supervised_draws"]
    store.commit(tokens)
    assert store.cases[i]["total_supervised_draws"] == 256


def test_actual_six_source_batch_and_resumed_sampler(tmp_path):
    _, rsi = make_pools()
    store = RecoveryReplay(CATALOGUE, [], 43)
    for frame in range(10, 90, 10):
        add(store, rsi, frame, active=True)
    replay, old_pool = DaggerReplay(384), DaggerReplay(384)
    old_pool.add(labels(384, 4))
    online = labels(384, 2)
    # Real gait rows are sampled with replacement when the online ring has
    # fewer than 256 eligible window rows.
    online["gait_window"][81:] = False
    replay.add(online)
    anchor = AnchorReplay(labels(384, 5))
    def mix(count, generator, *, online, provenance):
        pieces = [labels(614, 0), labels(410, 1), online]
        return {key: torch.cat([part[key] for part in pieces]) for key in LABEL_SHAPES}

    gait = SimpleNamespace(pool=old_pool, recovery_replay=store, coverage=None)
    rng = torch.Generator().manual_seed(17)
    batch = GaitRecovery.mix(gait, SimpleNamespace(mix=mix), replay, 384, rng, rng, .5, 1,
                             anchor=anchor, anchor_count=128)
    assert replay.last_sampling["gait_pool_counts"] == RECOVERY_REPLAY_CONTRACT["batch_mix"]
    assert (batch["history"][batch["recovery_source"] == 4] == 6).all()
    assert int(batch["anchor_sample"].sum()) == 128
    exposure = store.commit(batch["recovery_tokens"])
    assert len(exposure) == 8
    assert all(x["teacher"] == x["student"] == 16 and x["first_swing"] >= 10
               for x in exposure.values())
    buffer = BytesIO()
    torch.save(store.state_dict(), buffer)
    buffer.seek(0)
    resumed = RecoveryReplay(CATALOGUE, [], 999)
    resumed.load_state_dict(torch.load(buffer, weights_only=True))
    assert resumed.report(rsi) == store.report(rsi)
    a, tokens_a = store.sample()
    b, tokens_b = resumed.sample()
    for field in a:
        torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
    assert store.commit(tokens_a) == resumed.commit(tokens_b)
    assert store.report(rsi) == resumed.report(rsi)


def test_case_mastery_and_capacity(monkeypatch):
    monkeypatch.setitem(RECOVERY_REPLAY_CONTRACT, "capacity", 3)
    monkeypatch.setitem(RECOVERY_REPLAY_CONTRACT, "active", 1)
    _, rsi = make_pools()
    store = RecoveryReplay(CATALOGUE, [], 43)
    i, _ = add(store, rsi, 25, active=True)
    store.panel.append(i)
    j, _ = add(store, rsi, 65)
    k, _ = add(store, rsi, 125)
    store.record_evaluations(1, {i: PASSED}, boundary=False)
    store.record_evaluations(2, {i: PASSED}, boundary=True)
    assert store.cases[i]["status"] == "active"
    store.record_evaluations(3, {i: PASSED}, boundary=True)
    assert store.cases[i]["status"] == "mastered"
    assert store.cases[j]["status"] == "active"
    _, tokens = store.sample()
    draws = store.commit(tokens)
    assert sum(draws[i][key] for key in ("teacher", "student")) == 32
    assert sum(draws[j][key] for key in ("teacher", "student")) == 224
    store.record_evaluations(4, {i: FAILED, j: FAILED}, boundary=True)
    assert store.cases[i]["status"] == "pending"
    new, _ = add(store, rsi, 185, student=0)
    assert k not in store.cases and store.cases[j]["recovery_attempts"] == 1
    assert new in store.cases and len(store.cases) == 3
    assert len(store.cases[i]["trajectories"][0]["history"]) == 20


def test_invalid_recovery_supervision_and_validation_layout_rejected(monkeypatch):
    _, rsi = make_pools()
    case = job(25) | {"id": 25, "direction": -1, "turn_last": 44}
    i = rsi.teacher_result(case, True)
    teachers, students = source(case, 0, 20), source(case, 1, 0)
    blocked = RecoveryReplay(CATALOGUE, [730456], 43)
    with pytest.raises(ValueError, match="training-only"):
        blocked.add(i, rsi.entries[1][i], case, (teachers, students))
    store = RecoveryReplay(CATALOGUE, [], 43)
    with pytest.raises(ValueError, match="complete"):
        store.add(i, rsi.entries[1][i], case, (source(case, 0, 0), students))
    teachers["teacher_motion"][3, 0] = torch.nan
    with pytest.raises(ValueError, match="provenance"):
        store.add(i, rsi.entries[1][i], case, (teachers, students))
    teachers = source(case, 0, 20)
    monkeypatch.setitem(RECOVERY_REPLAY_CONTRACT, "rows_per_case", 19)
    with pytest.raises(ValueError, match="budget"):
        store.add(i, rsi.entries[1][i], case, (teachers, students))
    assert not store.cases


def test_archived_failure_import_keeps_history_without_active_practice():
    _, rsi = make_pools()
    case = job(45) | {"starts": 12, "results": 10, "failures": 9, "invalid": 1, "takeovers": 1}
    i = rsi.import_failure(531, case)
    entry = rsi.entries[1][i]
    assert entry["source_failure_id"] == 531
    assert entry["historical_practice"]["failures"] == 9
    assert all(entry[key] == 0 for key in ("starts", "results", "failures", "invalid", "takeovers"))
    assert (rsi.origin < 0).all()
