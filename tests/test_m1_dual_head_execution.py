"""Regression cases for the dual-head controller and its approximate prior cache."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.sugarv2.dynamic_execution import (
    ExecutionSpec, compose_motor23, map_control, nominal_control, prior_features,
)
from supermimic.sugarv2.dynamic_priors import (
    FLAG_NO_SUPPORT, VALID_MASK, PriorLabels, load_prior_cache, write_prior_cache,
)
from supermimic.sugarv2.dynamic_reference import (
    BASKET_WAIT, JOINTS, PLACE, REF_TCP, TASK, VELOCITIES, MotionBank,
)


def execution_spec():
    definition = dict(action_default_position=[0.] * 22, action_scale=[2.] * 22,
                      action_lower=[-1.] * 22, action_upper=[1.] * 22)
    return ExecutionSpec.from_action_definition(definition, [100.] * 18)


def test_command_clock_keeps_preview_at_grasp_and_lift_but_never_crosses_recover():
    # Rows freeze at grasp, at lift, at the basket, at a nonfinal segment
    # boundary, and at the last frame of the last ball.
    bank = SimpleNamespace(
        events=torch.tensor([[[10, 20, 28, 50, 60, 70], [80, 90, 100, 110, 120, 130]]]),
        ball_count=torch.tensor([2]), length=torch.tensor([140]), basket_wait_steps=250,
    )
    gate = torch.zeros(5, BASKET_WAIT + 1, dtype=torch.long)
    gate[2:, PLACE] = 1
    gate[2, BASKET_WAIT] = 1
    gate[4, TASK] = 1
    frames = torch.tensor([20, 40, 46, 70, 139])
    result = MotionBank.command_frame(bank, torch.zeros_like(frames), frames, gate)
    assert result.tolist() == [21, 41, 46, 70, 139]


def test_nominal_control_anchors_jaw_and_keeps_wait_wheel_speed_with_finite_gradient():
    reference = torch.zeros(2, 75)
    reference[:, 3] = 1.
    reference[:, REF_TCP.start] = .155
    reference[:, JOINTS.stop - 2:JOINTS.stop] = .05
    reference[:, VELOCITIES.start + 3] = 1.
    state = torch.nn.functional.pad(reference[:, :13], (0, 66)).requires_grad_(True)
    frame = torch.tensor([60, 60])
    base, diagnostic = nominal_control(state, reference, reference, frame, frame, execution_spec(),
                                       basket_wait=torch.tensor([False, True]))
    torch.testing.assert_close(base[:, 22], torch.full((2,), .04925))
    torch.testing.assert_close(base[:, 3], torch.tensor([1., 0.]))
    assert diagnostic[:, -1].bool().all()
    assert torch.isfinite(torch.autograd.grad(base.sum(), state)[0]).all()
    features = prior_features(reference, torch.tensor([5, 10]), torch.zeros(24), torch.ones(24))
    assert features.shape == (2, 46)
    assert features[:, -4:].tolist() == [[1, 0, 1, 0], [0, 1, 0, 1]]


def test_equivalent_position_and_projection_include_wheels_and_jaw():
    spec = execution_spec()
    base = torch.zeros(2, 23)
    base[:, 22] = .025
    residual = torch.zeros_like(base, requires_grad=True)
    torque = torch.zeros(2, 18, requires_grad=True)
    result = map_control(base, residual, torque, spec)
    change = result.exec41.detach().clone()
    change[:, 23] += 10.
    assert not torch.equal(compose_motor23(change, spec), result.motor23)
    change[:, 0] -= .10
    torch.testing.assert_close(compose_motor23(change, spec), result.motor23)
    grads = torch.autograd.grad(result.motor23.sum(), (residual, torque))
    assert all(torch.isfinite(value).all() and value.ne(0).all() for value in grads)

    base[:, 3] = 3.
    base[:, 22] = .06
    result = map_control(base, residual, torque, spec)
    assert result.projected[:, [3, 22]].all()
    assert not result.projected[:, 0].any()


def test_cache_rejects_shape_and_partial_valid_rows_and_keeps_no_support_feedforward(tmp_path):
    torque = np.full((2, 18), 2., np.float32)
    valid = np.array([VALID_MASK, 0], np.int32)
    support = np.array([15, 0], np.uint8)
    flags = np.array([0, FLAG_NO_SUPPORT], np.uint8)
    entry = tmp_path / "entry"
    kp = np.full(18, 100.)
    metadata = dict(reference_frames=2)
    with pytest.raises(ValueError, match="support_bits"):
        write_prior_cache(entry, PriorLabels(torque, valid, support[:1], flags), metadata, kp)
    with pytest.raises(ValueError, match="valid bits"):
        write_prior_cache(entry, PriorLabels(torque, valid & 1, support, flags), metadata, kp)
    write_prior_cache(entry, PriorLabels(torque, valid, support, flags), metadata, kp)
    loaded, _ = load_prior_cache(entry, metadata, kp)
    np.testing.assert_array_equal(loaded.tau_total_pre, torque)
    np.testing.assert_array_equal(loaded.valid_bits, valid)


def test_standing_torque_mapping_keeps_full_torque_and_legacy_table():
    from supermimic.sugarv2.dynamic_execution import STANDING_RESIDUAL_TORQUE, TORQUE_JOINT_NAMES

    legacy = execution_spec()
    spec = legacy.with_torque_calibration(
        dict(version=STANDING_RESIDUAL_TORQUE, control="test", joint_names=TORQUE_JOINT_NAMES,
             kp=legacy.kp.tolist(), torque_bound=legacy.torque_bound.tolist(),
             torque_default=[3.] * 18, torque_residual_scale=[8.] * 17 + [35.]), "test")
    base = torch.zeros(2, 23)
    base[:, -1] = .025
    torque = torch.zeros(2, 18, requires_grad=True)
    motion = torch.zeros_like(base, requires_grad=True)
    action = map_control(base, motion, torque, spec)
    torch.testing.assert_close(action.exec41[:, 23:], torch.full((2, 18), 3.))
    torch.testing.assert_close(action.motor23, compose_motor23(action.exec41, spec))
    assert all(grad.ne(0).all() for grad in torch.autograd.grad(action.motor23.sum(), (motion, torque)))
    saturated = map_control(base, motion, torch.full_like(torque, 10.), spec)
    assert (saturated.torque_pre.abs() <= spec.torque_bound).all()
    assert saturated.torque_saturated[:, -1].all()
    table = torch.full((2, 18), 2.)
    validity = torch.ones(2, dtype=torch.bool)
    old = map_control(base, motion, torque, legacy, table_torque=table, table_valid=validity)
    new = map_control(base, motion, torque, spec, table_torque=table, table_valid=validity)
    torch.testing.assert_close(new.motor23, old.motor23)
    assert map_control(base, motion, torque, legacy).torque_pre.count_nonzero() == 0
