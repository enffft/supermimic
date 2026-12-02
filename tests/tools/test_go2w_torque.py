"""CPU-only Go2W inverse dynamics and archive regression tests."""

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("osqp")
from tools.go2w_motion.bulk_generate import BULK_CONFIG, jobs, read_config
from tools.go2w_motion.contact_force import FAST, QP, RELAXED
from tools.go2w_motion.dynamics import backend
from tools.go2w_motion.quality_check import load_clip
from tools.go2w_motion.torque_annotator import Annotator


@pytest.fixture(scope="module")
def annotator():
    return Annotator("mujoco")


def test_world_contact_jacobian_and_backend_equivalence(annotator):
    try:
        pin = backend("pinocchio", annotator.robot)
    except ImportError as error:
        pytest.skip(str(error))
    r = annotator.robot
    quat = np.empty(4)
    cases = (
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0),
        ([0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [1.5, 0.0, 0.0], 0.2),
        ([0.2, -0.12, 0.6], [0.3, 0.2, 0.1], [2.0, -0.4, 0.2], 1.0),
    )
    for angles, linear, lin_acc, scale in cases:
        mujoco.mju_euler2Quat(quat, np.asarray(angles), "xyz")
        pos = np.array([0.12, -0.2, r.stand_height])
        q = np.r_[r.stand_q, scale * np.array([12.0, -7.0, 0.4, 21.0])]
        qd, qdd = scale * np.arange(16) / 10, scale * np.arange(16) * -0.3
        angular = scale * np.array([0.1, 0.3, 0.4])
        r.set_pose(pos, quat, q[:12], q[12:])
        args = (
            pos,
            quat,
            q,
            np.asarray(linear),
            angular,
            qd,
            np.asarray(lin_acc),
            scale * np.array([0.2, 0.6, 1.2]),
            qdd,
            r.contact_points(),
            np.ones(4, bool),
        )
        demand, jac, _ = annotator.backend.frame(*args)
        other, other_jac, _ = pin.frame(*args)
        np.testing.assert_allclose(demand, other, atol=1e-9)
        np.testing.assert_allclose(jac, other_jac, atol=1e-10)
        np.testing.assert_allclose(
            r.data.subtree_com[r.base], pin.pin.centerOfMass(pin.model, pin.data, pin.q), atol=1e-10
        )
        wheels = np.array(
            [
                pin.pin.updateFramePlacement(pin.model, pin.data, fid).translation
                for fid in pin.wheels
            ]
        )
        np.testing.assert_allclose(r.data.xpos[r.wheel_bodies], wheels, atol=1e-10)
        assert (np.linalg.norm(jac[np.arange(4), :, 18 + np.arange(4)], axis=1) > 0.07).all()

    # Integrate q only to finite-difference a fixed material point on the wheel.
    initial_q = r.data.qpos.copy()
    native_v = r.data.qvel.copy()
    wheel = r.wheel_bodies[0]
    offset = r.data.xmat[wheel].reshape(3, 3).T @ (args[-2][0] - r.data.xpos[wheel])
    step = 1e-6
    material = []
    for sign in (-1, 1):
        r.data.qpos[:] = initial_q
        mujoco.mj_integratePos(r.model, r.data.qpos, native_v, sign * step)
        mujoco.mj_kinematics(r.model, r.data)
        material.append(r.data.xpos[wheel] + r.data.xmat[wheel].reshape(3, 3) @ offset)
    np.testing.assert_allclose(
        (material[1] - material[0]) / (2 * step), jac[0] @ np.r_[linear, angular, qd], atol=1e-7
    )


def static_dynamics(annotator):
    r = annotator.robot
    pos, quat = np.array([0.0, 0.0, r.stand_height]), np.array([1.0, 0.0, 0.0, 0.0])
    wheel = np.zeros(4)
    r.set_pose(pos, quat, r.stand_q, wheel)
    contact = np.ones(4, bool)
    b, jac, _ = annotator.backend.frame(
        pos,
        quat,
        np.r_[r.stand_q, wheel],
        np.zeros(3),
        np.zeros(3),
        np.zeros(16),
        np.zeros(3),
        np.zeros(3),
        np.zeros(16),
        r.contact_points(),
        contact,
    )
    return b, jac, contact


def test_fast_path_qp_and_infeasible_effort(annotator):
    b, jac, contact = static_dynamics(annotator)
    solver = annotator.allocator
    solver.reset()
    direct = solver.solve(jac, b, annotator.effort, contact)
    solver.reset()
    qp = solver.solve(jac, b, annotator.effort, contact, force_qp=True)
    assert direct.status == FAST and qp.status == QP
    np.testing.assert_allclose(direct.force, qp.force, atol=0.015)
    assert direct.force[:, 2].sum() == pytest.approx(187.63, abs=0.15)
    assert np.linalg.norm(direct.force[:, :2].sum(axis=0)) < 0.02
    # The force-regularized solution permits small cancelling tangential forces.
    assert np.max(np.abs((b - jac.reshape(12, 22).T @ qp.force.ravel())[-4:])) < 0.15
    # Vertical demand is feasible, but these unrelated actuator constraints are impossible.
    demand = b.copy()
    demand[-1] = 1e4
    jac[:, :, -1] = 0
    limited = solver.solve(jac, demand, annotator.effort, contact)
    assert limited.status == RELAXED
    assert limited.force[:, 2].sum() > 100
    assert np.linalg.norm(demand[:6] - jac.reshape(12, 22).T[:6] @ limited.force.ravel()) < 0.5


def test_sample_schedule_deterministic_and_covered():
    config = read_config(BULK_CONFIG)
    a = list(jobs(config, 100, 42))
    b = list(jobs(config, 100, 42))
    assert [j[:4] for j in a] == [j[:4] for j in b]
    np.testing.assert_array_equal([j[5] for j in a], [j[5] for j in b])
    for _, category, _, frames, initial, final, _ in a:
        values = np.stack((initial, final))
        assert np.all(values <= np.array([1.00, 0.50, 1.20]))
        assert np.all(values >= np.array([-0.50, -0.50, -1.20]))
        assert 41 <= frames <= 101
        if category in ("rolling", "lateral", "yaw"):
            assert np.count_nonzero(final) == 1
    assert any(j[1] == "coupled" and np.count_nonzero(j[5]) == 3 for j in a)
    assert {j[1] for j in jobs(config, 8, 42)} == set(config["category_weights"])


def test_existing_motion_bank(annotator):
    configured = os.environ.get("GO2W_TEST_MOTION_BANK")
    if configured is None:
        pytest.skip("Set GO2W_TEST_MOTION_BANK to test the local 101-clip bank")
    bank = Path(configured)
    manifest = json.loads((bank / "manifest.json").read_text())
    by_name = {row["motion_id"]: row["file_path"] for row in manifest["motions"]}
    names = (
        "standing",
        "forward_vx_030",
        "backward_vx_020",
        "lateral_left_vy_010",
        "lateral_right_vy_010",
        "yaw_left_wz_030",
        "yaw_right_wz_030",
    )
    output = {}
    for name in names:
        clip = load_clip(bank / by_name[name])
        labels, *_ = annotator.annotate(clip)
        force = labels["contact_force"]
        assert np.all(force[~clip["contact_mask"]] == 0)
        assert np.all(force[..., 2] >= 0)
        assert labels["friction_violation"].max() < 1e-9
        assert labels["torque_valid"].mean() > 0.8
        output[name] = clip | labels
    assert abs(output["standing"]["contact_force"][150, :, 2].sum() - 187.63) < 0.15
    for name, sign in (("forward_vx_030", 1), ("backward_vx_020", -1)):
        data = output[name]
        assert np.all(sign * data["wheel_qd"][150] > 0)
        assert sign * data["contact_force"][25, :, 0].sum() > 0
        assert sign * data["contact_force"][-26, :, 0].sum() < 0
    order = np.r_[[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], [13, 12, 15, 14]]
    signs = np.array([-1, 1, 1] * 4 + [1] * 4)
    for left, right in ((names[3], names[4]), (names[5], names[6])):
        a, b = output[left], output[right]
        np.testing.assert_array_equal(a["contact_mask"][:, [1, 0, 3, 2]], b["contact_mask"])
        error = a["joint_torque"][:, order] * signs - b["joint_torque"]
        # Compare within 1% of the hip motor rating. The MJCF inertias and
        # mesh envelopes are only approximately mirror-symmetric.
        rms_error = np.sqrt(np.mean(error**2))
        print(f"{left}/{right} torque mirror RMS {rms_error:.5f} Nm")
        assert rms_error < 0.01 * annotator.effort[0, 1]
