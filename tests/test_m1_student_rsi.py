"""Dynamic Student RSI and fixed gait Anchor replay regressions."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from supermimic.sugarv2.dynamic_reference import TASK
from supermimic.sugarv2.student_dagger import AnchorReplay, DaggerReplay
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_gait_recovery import GaitRecovery
from supermimic.sugarv2.student_rsi import RecoveryWindow, StudentStarts, verify_labels
from supermimic.sugarv2.tracking_rsi import DifficultStarts


def make_pools():
    bank = SimpleNamespace(
        length=torch.tensor([400, 400]),
        ball_count=torch.tensor([1, 3]),
        paths=[Path("a"), Path("b")],
    )
    lane = SimpleNamespace(bank=bank, count=2, rng=torch.Generator().manual_seed(731))
    starts = DifficultStarts(lane, None, None, (0.3, 0.0, 0.7), decay=0.995, uniform_fraction=0.3)
    return starts, StudentStarts(starts)


def job(frame, *, clip=1, target=1, phase=4):
    gate = torch.zeros(1, TASK + 1, dtype=torch.long)
    gate[0, TASK] = target
    return {
        "clip": clip,
        "frame": frame,
        "target": target,
        "phase": phase,
        "spin": False,
        "snapshot": {
            "gate": gate,
            "reference": torch.tensor([clip]),
            "frame": torch.tensor([frame]),
        },
        "first_z": torch.full((1, 64), frame, dtype=torch.float32),
        "first_motion": torch.full((1, 23), frame, dtype=torch.float32),
        "first_command": torch.zeros(1, 6),
    }


def test_student_window_independent_of_full_reference_window_and_bounded():
    starts, dynamic = make_pools()
    teacher = {"reference": torch.ones(3, dtype=torch.long), "frame": torch.arange(3)}
    starts.add(teacher, torch.full((3,), 4), old=True)
    key = int(starts.key(torch.tensor(1), torch.tensor(0)))
    for frame in range(3, 30):
        dynamic.add(0, job(frame))
    assert len(starts.pool[key]) == 3
    assert [entry["frame"] for entry in dynamic.entries[0].values()] == [28, 29]
    assert int(dynamic.flow[0, 1, 12]) == 25
    assert len(dynamic.bins[0]) == 1
    assert dynamic.teacher_result(job(30), False) is None
    serial = dynamic.teacher_result(job(31), True)
    assert dynamic.entries[1][serial]["snapshot"]["frame"].tolist() == [31]
    assert dynamic.entries[1][serial]["snapshot"]["gate"][0, TASK] == 1
    assert dynamic.teacher_checks[:, 12].tolist() == [2, 1]


def test_student_weights_and_saved_sampling_are_reproducible(tmp_path):
    starts, dynamic = make_pools()
    entries = [dynamic.teacher_result(job(frame), True) for frame in (10, 25, 60)]
    failed, stable, untried = [dynamic.entries[1][serial] for serial in entries]
    failed.update(starts=10, results=10, failures=8)
    stable.update(starts=10, results=10, failures=0)
    assert untried["starts"] == 0
    neutral = torch.zeros_like(starts.error)
    probabilities = dynamic.probabilities(1, entries, neutral)
    assert probabilities[0] > probabilities[2] > probabilities[1] >= 0.30 / len(entries)
    starts.fail(torch.tensor([1]), torch.tensor([75]))
    _, weights = starts.weights()
    assert weights[int(starts.key(torch.tensor(1), torch.tensor(25)))] > neutral[0]
    dynamic.refresh()
    with torch.no_grad():
        path = tmp_path / "state.pt"
        torch.save(dynamic.state_dict(), path)
        _, restored = make_pools()
        restored.load_state_dict(torch.load(path, weights_only=True))
    a, b = (torch.Generator().manual_seed(37) for _ in range(2))
    assert restored.choose(1, 200, a) == dynamic.choose(1, 200, b)
    for pool in range(2):
        for serial, entry in dynamic.entries[pool].items():
            for key, value in entry["snapshot"].items():
                torch.testing.assert_close(restored.entries[pool][serial]["snapshot"][key], value)
    dynamic.entries[1][entries[0]]["clip"] = 2
    with pytest.raises(ValueError, match="outside the training catalogue"):
        restored.load_state_dict(dynamic.state_dict())


def test_same_state_teacher_label_contract_and_manipulation_recovery():
    entry = job(99)
    verify_labels(entry["first_z"], entry["first_motion"], entry["first_command"], [(0, entry)])
    with pytest.raises(AssertionError):
        verify_labels(
            entry["first_z"], entry["first_motion"] + 0.01, entry["first_command"], [(0, entry)]
        )
    window = RecoveryWindow(2)
    window.reset(torch.arange(2), torch.tensor([200, 200]), torch.tensor([False, True]))
    for _ in range(30):
        window.observe(
            torch.ones(2, dtype=torch.bool),
            torch.zeros(2, 6),
            torch.zeros(2),
            torch.ones(2, 4, dtype=torch.bool),
            torch.zeros(2, 3),
        )
    assert window.recovered(torch.tensor([230, 230])).tolist() == [True, False]


def labels(size, tag):
    data = {key: torch.full((size, *shape), float(tag)) for key, shape in LABEL_SHAPES.items()}
    data["target"] = torch.arange(size) % 4
    data["phase"] = torch.arange(size) % 8
    data["clip"] = torch.zeros(size, dtype=torch.long)
    data["frame"] = torch.arange(size)
    data["teacher_executed"] = torch.full((size,), tag == 4)
    data["recoverable_window"] = torch.ones(size, dtype=torch.bool)
    data["significant_deviation"] = torch.ones(size, dtype=torch.bool)
    data["gait_window"] = torch.ones(size, dtype=torch.bool)
    data["policy_version"] = torch.zeros(size, dtype=torch.long)
    return data


def test_gait_anchor_is_a_real_balanced_batch_source(tmp_path):
    replay, teacher = (DaggerReplay(1024) for _ in range(2))
    replay.add(labels(1024, 5) | {"tracking": torch.zeros(1024, 3)})
    replay.data["recoverable_window"][0] = False
    replay.data["teacher_latent"][1, 0] = torch.nan
    source = tmp_path / "source.pt"
    torch.save(replay.state_dict(), source)
    contract = {
        "identity": {"teacher_sha256": "teacher"},
        "references": [("a", "r", "m")],
        "pool": "pool",
        "gait_anchor": {"quota": 128},
    }
    bank = SimpleNamespace(ball_count=torch.tensor([4]), length=torch.tensor([1024]))
    anchor, reference = AnchorReplay.create(replay, tmp_path, source, 30499, contract, bank=bank)
    assert anchor.size == 1022
    replay.add(labels(1024, 2) | {"tracking": torch.zeros(1024, 3)})
    teacher.add(labels(1024, 4))
    anchor = AnchorReplay.load(reference, contract, replay)

    def mix(count, generator, *, online, provenance):
        assert count == 2048
        pieces = [labels(614, 0), labels(410, 1), online]
        return {key: torch.cat([part[key] for part in pieces]) for key in LABEL_SHAPES}

    gait = SimpleNamespace(pool=teacher, coverage=None)
    sampler, expert_rng = (torch.Generator().manual_seed(seed) for seed in (1, 2))
    batch = GaitRecovery.mix(
        gait,
        SimpleNamespace(mix=mix),
        replay,
        1024,
        sampler,
        expert_rng,
        0.5,
        1,
        anchor=anchor,
        anchor_count=128,
    )
    assert replay.last_sampling["gait_pool_counts"] == [614, 410, 384, 256, 256, 128]
    assert replay.last_sampling["anchor_by_target"] == [32] * 4
    assert batch["anchor_sample"].sum() == 128
    tags = {0: 0, 1: 1, 2: 2, 3: 2, 4: 4, 5: 5}
    for source_code, tag in tags.items():
        selected = batch["recovery_source"] == source_code
        assert selected.any()
        for key in ("history", "teacher_latent", "teacher_motion"):
            assert (batch[key][selected] == tag).all()
