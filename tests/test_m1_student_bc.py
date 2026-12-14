import json

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import BALL, CONTACT
from supermimic.sugarv2.dynamic_execution import ExecutionSpec, map_control
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, GATE_SIZE, TASK, TOOL
from supermimic.sugarv2.student_bc import OBS_DIM, RecurrentStudent, physical_observation
from supermimic.sugarv2.student_fit import Sequences
from supermimic.sugarv2.student_rollout import split_references


def test_physical_observation_history_and_projected_targets():
    state = torch.zeros((2, 79))
    state[:, 3] = 1
    state[:, TOOL.start] = 1
    state[:, BALL] = torch.tensor([0.3, 0.0, 0.08])
    state[1, CONTACT] = 1
    gate = torch.zeros((2, GATE_SIZE), dtype=torch.long)
    gate[1, [ASSIST_ACTIVE, TASK]] = 1
    obs, phases = physical_observation(
        state,
        torch.zeros((2, 23)),
        gate,
        torch.tensor([2.0, 0.0, 0.02]),
        torch.tensor([0.4, 0.3]),
        0.16,
        0.0,
        0.035,
        torch.tensor([2, 2]),
        torch.tensor([0.035, 0.035]),
    )
    assert obs.shape == (2, OBS_DIM)
    assert phases.tolist() == [0, 4]

    ones, zeros = torch.ones(22), torch.zeros(22)
    spec = ExecutionSpec(zeros, ones, -ones, ones, torch.ones(18), torch.ones(23), torch.ones(18))
    model = RecurrentStudent(
        torch.zeros(OBS_DIM), torch.ones(OBS_DIM), torch.zeros(41), torch.ones(41), spec
    )
    sequence = obs[None]
    prediction, _ = model(sequence)
    first, hidden = model(sequence[:, :1])
    next_step, _ = model(sequence[:, 1:], hidden)
    torch.testing.assert_close(prediction, torch.cat((first, next_step), dim=1))

    base = torch.zeros((2, 23))
    base[:, :22] = 0.99
    execution = map_control(
        base,
        torch.zeros_like(base),
        None,
        spec,
        table_torque=torch.ones((2, 18)) * 0.2,
        table_valid=torch.ones(2, dtype=torch.bool),
    )
    torch.testing.assert_close(model.execute(execution.exec41, spec), execution.motor23)


def test_training_windows_preserve_episode_and_handoff(tmp_path):
    rows = []
    for i, frames in enumerate((35, 66)):
        reset = np.zeros(frames, np.uint8)
        reset[0] = 1
        done = np.zeros(frames, np.uint8)
        done[-1] = 1
        obs = np.zeros((frames, OBS_DIM), np.float32)
        obs[:, 0] = i
        phase = np.zeros(frames, np.int8)
        phase[18:] = 4
        np.savez(
            tmp_path / f"{i:05d}.npz",
            obs=obs,
            reset=reset,
            done=done,
            phase=phase,
            exec41=np.zeros((frames, 41)),
            motor23=np.zeros((frames, 23)),
        )
        rows.append(
            {"episode_id": i, "frames": frames, "falls": 0, "drops": 0, "reference": str(i)}
        )
    dataset = Sequences(tmp_path, rows, 32, torch.device("cpu"))
    data, phase, mask, burn, continuation = dataset.batch(torch.arange(len(dataset.windows)))
    assert mask.sum(1).tolist() == [32, 3, 32, 32, 2]
    assert continuation.tolist() == [False, True, False, True, True]
    assert torch.all(data[:2, :, 0] == 0) and torch.all(data[2:, :, 0] == 1)
    assert torch.all(burn[:2, :, 0] == 0) and torch.all(burn[2:, :, 0] == 1)
    assert phase[0, 17:19].tolist() == [0, 4]


def test_layout_split_keeps_duplicates_together(tmp_path):
    paths = []
    for i in range(11):
        path = tmp_path / str(i)
        path.mkdir()
        scene = {
            "seed": i,
            "task_order": [0],
            "balls": [{"position": [float(i % 10), 0.0, 0.05], "radius": 0.05}],
        }
        (path / "record.json").write_text(json.dumps({"scene": scene}))
        paths.append(path)
    assignments = split_references(paths, 1300)
    assert assignments[str(paths[0])] == assignments[str(paths[-1])]
    assert {subset for subset, _ in assignments.values()} == {"train", "validation", "test"}


def test_disturbance_projected_execution_keeps_expert_and_jaw_intact():

    from supermimic.sugarv2.student_disturbance import PhysicalDisturbance, rng_for_layout

    disturbance = PhysicalDisturbance.__new__(PhysicalDisturbance)
    disturbance.rngs = [rng_for_layout(7, "layout")]
    disturbance.strength = 1.0
    disturbance.start = np.array([6])
    disturbance.duration = np.zeros(1, dtype=np.int64)
    disturbance.group = np.zeros(1, dtype=np.uint8)
    disturbance.amplitude = np.zeros((1, 23), dtype=np.float32)
    disturbance.low = torch.full((23,), -1.0)
    disturbance.high = torch.full((23,), 1.0)
    disturbance.units = torch.ones(23)
    expert = torch.full((1, 23), 0.995)
    labels = expert.clone()
    frames = []
    for tick in range(35):
        motor, record = disturbance(tick, torch.tensor([0]), expert)
        torch.testing.assert_close(expert, labels)
        torch.testing.assert_close(motor[:, -1], expert[:, -1])
        torch.testing.assert_close(record["perturbation"], motor - expert)
        assert (motor.abs() <= 1.0).all()
        if record["perturbation_active"][0]:
            frames.append(tick)
    assert 5 <= len(frames) <= 15
    assert frames == list(range(6, 6 + len(frames)))


def test_mapped_disturbance_uses_expert_targets_and_actual_history(tmp_path):
    from supermimic.sugarv2.student_augmented_fit import MappedSequences
    from supermimic.sugarv2.student_bc import LAST_ACTION

    frames = 66
    obs = np.zeros((frames, OBS_DIM), dtype=np.float32)
    expert = np.zeros((frames, 23), dtype=np.float32)
    actual = expert.copy()
    actual[25:29, 0] = 0.04
    obs[1:, LAST_ACTION] = actual[:-1]
    active = np.arange(frames) >= 25
    active &= np.arange(frames) < 29
    np.savez(
        tmp_path / "00000.npz",
        reset=np.arange(frames) == 0,
        done=np.arange(frames) == frames - 1,
        phase=np.zeros(frames, np.uint8),
        obs=obs,
        teacher_exec41=np.zeros((frames, 41)),
        teacher_motor23=expert,
        executed_motor23=actual,
        perturbation=actual - expert,
        perturbation_active=active,
    )
    row = {"episode_id": 0, "reference": "test", "frames": frames, "falls": 0, "drops": 0}
    packed = MappedSequences(tmp_path, [row], tmp_path / "packed", True, np.ones(23))
    data, _, valid, previous, continuing, event = packed.batch(np.array([0, 1, 2]))
    assert continuing.tolist() == [False, True, True]
    assert valid.sum(axis=1).tolist() == [32, 32, 2]
    assert event[0, 25:29].tolist() == [1] * 4
    assert event[1, :12].tolist() == [2] * 12
    np.testing.assert_array_equal(previous[1, 26:30, LAST_ACTION], actual[25:29])
    assert not data[..., OBS_DIM:].any()
