"""Go2 geometry, static screening and unified task interface regressions."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from supermimic.push_elevator.configuration_bank import ConfigurationBank, TaskKey, scene_for
from supermimic.push_elevator.dynamics import ForceSolver
from supermimic.push_elevator.env import LocoManiEnv, TaskMode
from supermimic.push_elevator.physics import ButtonEvents
from supermimic.push_elevator.scene import load_config
from supermimic.push_elevator.workspace import solve


@pytest.fixture(scope="module")
def source():
    path = os.environ.get("GO2_ELEVATOR_ROBOT_XML")
    if not path or not Path(path).is_file():
        pytest.skip("Set GO2_ELEVATOR_ROBOT_XML to the native Go2 scene")
    return Path(path)


@pytest.fixture(scope="module")
def nominal(source):
    config = load_config()
    key = TaskKey(90, 1.0, 0.0, "FL")
    scene = scene_for(config, source, key)
    result = solve(scene)
    assert result.valid
    return config, key, ConfigurationBank(config["scene"], {key: result})


@pytest.mark.parametrize("slope", [30, 60, 90])
def test_surface_transform_button_orientation_and_return(source, slope):
    scene = scene_for(load_config(), source, TaskKey(slope, 1.0, 0.10, "FL"))
    s = scene.surface
    assert np.allclose(s.frame.T @ s.frame, np.eye(3))
    assert np.isclose(np.linalg.det(s.frame), 1.0)
    assert np.allclose(s.world_to_surface(s.surface_to_world(1.0, 0.10, 0.01)), (1.0, 0.1, 0.01))
    assert np.isclose(s.signed_distance(scene.button_center[0]), scene.button_geometry.protrusion)
    assert np.allclose(s.project_to_surface(scene.button_center[0]), scene.button_mount_center)
    assert np.isclose(scene.button_mount_center[2], np.sin(np.deg2rad(slope)))
    qpos = scene.model.qpos0[:19].copy()
    qpos[0] = -1.0
    scene.set_state(qpos, press=0.003)
    joint = scene.model.joint("button_0").id
    assert np.allclose(scene.data.xaxis[joint], -s.normal_world)
    expected = scene.button_center[0] - 0.003 * s.normal_world
    assert np.allclose(scene.data.body("button_0").xpos, expected)
    for _ in range(75):
        mj.mj_step(scene.model, scene.data)
    assert abs(scene.data.qpos[scene.button_qadr[0]]) < 0.0001


def test_three_poses_and_exact_bank_query(source, nominal, tmp_path):
    config, key, bank = nominal
    candidate = bank.query(key)
    assert candidate.qpos.shape == (3, 19)
    assert candidate.support_normal_force >= 5.0 - 1.0e-6
    assert candidate.torque_ratio < 0.9
    assert candidate.friction_margin >= 0.079
    assert 0.0 < candidate.reach_reserve
    assert not bank.query(TaskKey(90, 1.01, 0.0, "FL"))
    assert not bank.query(key, require_hold=True)
    path = tmp_path / "bank.json.gz"
    bank.save(path)
    assert np.array_equal(ConfigurationBank.load(path).query(key).qpos, candidate.qpos)
    scene = scene_for(config, source, key)
    for state, contact in enumerate(candidate.contact_types):
        scene.set_state(
            candidate.qpos[state], press=scene.button_geometry.trigger if state == 2 else 0.0
        )
        assert not scene.unexpected(contact)
        qp = ForceSolver(scene).evaluate(contact, 5.0, 2.5 if state == 2 else 0.0)
        assert qp.valid
        assert np.linalg.norm(qp.residual) < 1.0e-4
        for force, normal, kind in zip(
            qp.forces, candidate.contact_normals[state], contact, strict=True
        ):
            if kind:
                fn = force @ normal
                assert fn >= 0.0
                assert np.linalg.norm(force - fn * normal) <= scene.friction[kind] * fn + 1.0e-5
    mirror_key = TaskKey(90, 1.0, 0.0, "FR")
    mirror = solve(scene_for(config, source, mirror_key), mirror_key.leg).candidates[0]
    assert np.allclose(
        candidate.foot_centers[..., [1, 0, 3, 2], :] * [1, -1, 1], mirror.foot_centers, atol=1.0e-9
    )


def test_student_latches_task_trigger_frame_and_masks_modes(source, nominal):
    config, key, bank = nominal
    env = LocoManiEnv(config, source, bank, seed=1)
    loco, reward, _, _, info = env.step(np.zeros(12))
    assert loco["task"].shape == (12,)
    assert not loco["task"][3:].any()
    assert all(k.startswith(("loco/", "common/")) for k in info["reward_terms"])
    env.reset(TaskMode.MANIPULATION, key=key, reset_type="brace", trigger_goal=False)
    np.testing.assert_array_equal(env.get_student_observation()["task"][4:11], np.zeros(7))
    env.on_task_trigger()
    initial = env.get_student_observation()["task"].copy()
    predicted = env.get_teacher_observation()["task"].copy()
    assert np.array_equal(predicted, initial)
    pose = env.scene.data.qpos[:19].copy()
    pose[0] -= 0.10
    env.scene.set_state(pose)
    assert np.array_equal(initial, env.get_student_observation()["task"])
    assert not np.array_equal(predicted, env.get_teacher_observation()["task"])
    assert "privileged" not in env.get_student_observation()
    env.on_task_trigger()
    assert np.array_equal(
        env.get_teacher_observation()["task"], env.get_student_observation()["task"]
    )
    obs, reward, _, _, info = env.step(np.zeros(12))
    assert all(np.isfinite(x).all() for x in (*obs.values(), reward))
    assert {k: v.shape for k, v in obs.items()} == {k: v.shape for k, v in loco.items()}
    assert all(k.startswith(("mani/", "common/")) for k in info["reward_terms"])
    assert not obs["task"][:3].any()
    assert info["button_displacement"].shape == (2,)
    assert not info["button_event"].any()
    assert info["joint_target"].shape == (12,)
    env.reset()
    assert not env.goal_memory.initial_goal.any()
    assert not env.get_student_observation()["task"][3:].any()


def test_button_events_require_contact_and_latch_once(source):
    scene = scene_for(load_config(), source, TaskKey(90, 1.0, 0.0, "FL"))
    events = ButtonEvents(2)
    contacts = scene.sample_contacts()
    threshold = scene.button_geometry.trigger
    above = np.array([0.003, 0.003])
    assert not events.update(above, contacts, threshold, 0).any()
    contacts.button_forces[:] = 3.0
    contacts.button_feet[0, 1] = True
    assert events.update(above, contacts, threshold, 0).tolist() == [False, True]
    contacts.button_feet[0, 0] = True
    assert events.update(above, contacts, threshold, 0).tolist() == [True, False]
    events.update(np.zeros(2), contacts, threshold, 0)
    assert not events.update(above, contacts, threshold, 0).any()
    events.reset()
    assert events.update(above, contacts, threshold, 0).all()


def test_double_front_brace_does_not_require_an_interaction_pose(source):
    config = load_config()
    key = TaskKey(30, 1.10, 0.0, "FL")
    scene = scene_for(config, source, key)
    result = solve(scene, key.leg, brace_only=True)
    assert result.valid
    pose = result.candidates[0]
    assert pose.brace_only
    assert pose.qpos.shape == (1, 19)
    assert len(pose.estimated_contact_forces) == 1
    front_normal = pose.estimated_contact_forces[0, :2] @ scene.surface.normal_world
    assert np.min(front_normal) >= config["solver"]["support_normal_min"] - 1.0e-6
    bank = ConfigurationBank(config["scene"], {key: result}, brace_only=True)
    env = LocoManiEnv(config, source, bank)
    env.reset(TaskMode.MANIPULATION, key=key, reset_type="brace")
    _, _, _, _, info = env.step(np.zeros(12))
    assert info["reward_terms"]["mani/mani_button_success"] == 0.0
    assert "brace_hold_seconds" in info
    with pytest.raises(ValueError, match="Unknown manipulation reset"):
        env.reset(TaskMode.MANIPULATION, key=key, reset_type="prepress")
