from types import SimpleNamespace

import pytest
import torch

from supermimic.kinematics.rotations import quat_apply, quat_from_yaw, quat_mul
from supermimic.sugarv2.dynamic_control import FIXED_PRIOR_RESIDUAL
from supermimic.sugarv2.dynamic_execution import ExecutionSpec
from supermimic.sugarv2.dynamic_priors import FLAG_INVALID, OFFSET_LIMIT_RAD
from supermimic.sugarv2.dynamic_reference import MotionBank
from supermimic.sugarv2.learned_dynamics import (
    ARMS,
    LEGS,
    PROPRIO_DIM,
    DynamicsNetwork,
    ProprioHistory,
    history_indices,
    physical_proprioception,
    proprioception,
)


def test_proprioception_joint_order_units_and_yaw_invariance():
    root = torch.tensor([[1.0, 2.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.2, 0.3, 0.4, -0.1, 0.2, -0.3]])
    joints = torch.arange(24, dtype=torch.float32).unsqueeze(0)
    speed = -joints
    obs = proprioception(root, joints, speed)
    assert obs.shape == (1, PROPRIO_DIM) == (1, 51)
    expected = torch.tensor([[0.0, 0.0, -1.0, 0.2, 0.3, 0.4, -0.1, 0.2, -0.3]])
    torch.testing.assert_close(obs[:, :9], expected)
    torch.testing.assert_close(obs[:, 9:21], joints[:, list(LEGS)])
    torch.testing.assert_close(obs[:, 21:33], speed[:, list(LEGS)])
    torch.testing.assert_close(obs[:, 33:37], speed[:, [3, 7, 11, 15]])
    torch.testing.assert_close(obs[:, 37:43], joints[:, list(ARMS)])
    torch.testing.assert_close(obs[:, 43:49], speed[:, list(ARMS)])
    torch.testing.assert_close(obs[:, 49:], torch.tensor([[22.5, -22.5]]))
    yaw = quat_from_yaw(torch.tensor([1.2]))
    rotated = root.clone()
    rotated[:, 3:7] = quat_mul(yaw, root[:, 3:7])
    rotated[:, 7:10] = quat_apply(yaw, root[:, 7:10])
    rotated[:, 10:13] = quat_apply(yaw, root[:, 10:13])
    torch.testing.assert_close(proprioception(rotated, joints, speed), obs)
    for unused in (torch.randn(1, 18), torch.rand(1, 18)):
        torch.testing.assert_close(
            physical_proprioception(torch.cat((root, joints, speed, unused), -1)), obs
        )


def test_history_keeps_prior_samples_and_resets_only_requested_episode():
    history = ProprioHistory(4)
    history.push(torch.tensor([[0.0], [10.0]]))
    history.push(torch.tensor([[1.0], [11.0]]))
    window = history.push(torch.tensor([[2.0], [20.0]]), torch.tensor([False, True]))
    torch.testing.assert_close(
        window[..., 0], torch.tensor([[0.0, 0.0, 1.0, 2.0], [20.0, 20.0, 20.0, 20.0]])
    )
    torch.testing.assert_close(
        history_indices(torch.tensor([0, 2, 4, 5, 9]), torch.tensor([0, 0, 4, 4, 4]), 4),
        torch.tensor([[0, 0, 0, 0], [0, 0, 1, 2], [4, 4, 4, 4], [4, 4, 4, 5], [6, 7, 8, 9]]),
    )


def test_frozen_checkpoint_and_table_equivalent_limit(tmp_path):
    kp = torch.tensor([250.0] * 12 + [32.0] * 6)
    net = DynamicsNetwork(4, torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM), torch.ones(18), kp)
    with torch.no_grad():
        net.head[-1].weight.zero_()
        net.head[-1].bias.fill_(0.4)
    net.save(tmp_path / "model.pt", {"ep": 1})
    frozen, metadata = DynamicsNetwork.load(tmp_path / "model.pt", kp=kp)
    assert metadata["ep"] == 1
    assert not frozen.training
    assert not any(value.requires_grad for value in frozen.parameters())
    predicted, clipped = frozen.limited(torch.zeros(2, 4, PROPRIO_DIM))
    torch.testing.assert_close(predicted, (kp * OFFSET_LIMIT_RAD).expand_as(predicted))
    assert clipped.all()
    with torch.no_grad():
        frozen.head[-1].bias.fill_(torch.inf)
    with pytest.raises(FloatingPointError):
        frozen.limited(torch.zeros(2, 4, PROPRIO_DIM))


def test_supplied_feedforward_matches_table_and_ignores_table_flags(monkeypatch):
    from supermimic.sugarv2 import dynamic_execution

    bank = MotionBank.__new__(MotionBank)
    bank.action_config = SimpleNamespace(mode=FIXED_PRIOR_RESIDUAL)
    bank.prior_source = "table_b"
    bank.offset = torch.tensor([0, 1])
    bank.prior_torque = torch.full((2, 18), 3.0)
    bank.prior_flags = torch.tensor([0, FLAG_INVALID], dtype=torch.uint8)
    bank.events = torch.zeros(2, 1, 6, dtype=torch.long)
    bank.basket_wait_steps = 0
    bank.command_frame = lambda clip, frame, gate: frame
    bank.at = lambda clip, frame: torch.zeros(2, 75)
    bank.execution_spec = ExecutionSpec(
        torch.zeros(22),
        torch.ones(22),
        torch.full((22,), -0.3),
        torch.full((22,), 0.3),
        torch.tensor([250.0] * 12 + [32.0] * 6),
        torch.ones(23),
        torch.ones(18),
    )
    monkeypatch.setattr(
        dynamic_execution, "nominal_control", lambda *a, **kw: (torch.zeros(2, 23), None)
    )
    clip, frame = torch.arange(2), torch.zeros(2, dtype=torch.long)
    state, gate = torch.zeros(2, 79), torch.zeros(2, 10, dtype=torch.long)
    logits = torch.zeros(2, 23)
    torque, valid = bank.fixed_feedforward(clip, frame)
    valid_torque = torch.where(valid[:, None], torque, 0.0)
    default = bank.execute(logits, clip, frame, state=state, gate=gate, return_exec=True)
    supplied = bank.execute(
        logits, clip, frame, state=state, gate=gate, return_exec=True, feedforward=valid_torque
    )
    for actual, expected in zip(supplied, default, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    del bank.prior_torque
    motor = bank.execute(logits, clip, frame, state=state, gate=gate, feedforward=torque)
    torch.testing.assert_close(motor[0], motor[1])
    assert torch.count_nonzero(motor[1, :22]) == 18
    assert torch.all(motor[:, :22].abs() <= 0.3)
