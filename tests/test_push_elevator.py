"""Regression checks for the native Go2 elevator contact and reference contracts."""
from pathlib import Path

import numpy as np
import pytest

from supermimic.push_elevator.cli import take
from supermimic.push_elevator.kinematics import LegIK, orientation
from supermimic.push_elevator.motion import standing
from supermimic.push_elevator.physics import replay
from supermimic.push_elevator.scene import GROUND, SPEC, Scene, load_config, robot_path


@pytest.fixture(scope="module")
def lobby():
    try:
        asset = robot_path()
    except ValueError:
        pytest.skip("Set GO2_ELEVATOR_ROBOT_XML to test the native Go2 asset")
    return Scene(load_config("realistic"), asset)


def test_standing_leg_ik_roundtrip(lobby):
    pose = standing(lobby, [-1., .04, .33], yaw=7.)
    qpos, valid = LegIK(lobby).qpos(pose.position, orientation(yaw=7.), pose.feet)
    assert valid.all()
    lobby.set_state(qpos)
    np.testing.assert_allclose(lobby.data.geom_xpos[lobby.foot], pose.feet, atol=1e-9)
    assert not lobby.unexpected(np.full(4, GROUND))


def test_physics_does_not_trigger_from_reference(lobby):
    pose = standing(lobby, [-1.0, 0., .33])
    qpos, _ = LegIK(lobby).qpos(pose.position, pose.rotation, pose.feet)
    frames = 9
    reference = {
        "dt": .02, "task_phase": np.repeat("pressing", frames),
        "qpos": np.tile(qpos, (frames, 1)), "qvel": np.zeros((frames, 18)),
        "base_pos": np.tile(qpos[:3], (frames, 1)), "base_quat": np.tile(qpos[3:7], (frames, 1)),
        "joint_pos": np.tile(qpos[7:], (frames, 1)), "joint_vel": np.zeros((frames, 12)),
        "estimated_joint_torque": np.zeros((frames, 12)), "contact_type": np.full((frames, 4), GROUND),
        "button_press_reference": np.full(frames, lobby.travel), "manipulation_leg_id": 0,
    }
    logs, outcome = replay(lobby, reference, feedforward=False)
    assert not logs["button_trigger_event"].any()
    assert not logs["button_contact_force"].any()
    assert not outcome["physics_full_valid"]


def test_go2_reference_loader_and_physical_contact(lobby):
    import json

    from supermimic.envs.mdp.motion_library import MotionLibrary

    artifacts = Path(__file__).resolve().parents[1] / "results/push_elevator_stage1"
    name = "go2_elevator_demo_000"
    support = json.loads((artifacts / f"{name}.support.json").read_text())
    clip, quality = take(lobby, support)
    assert quality["kinematic_valid"]
    assert quality["support_speed_m_s"] < 1e-8
    assert quality["expected_button_trigger_count"] == 1
    logs, outcome = replay(lobby, clip, "press_segment")
    assert outcome["physics_segment_valid"]
    assert outcome["release_valid"]
    assert outcome["target_trigger_count"] == 1
    assert outcome["wrong_trigger_count"] == 0
    assert logs["button_contact_force"][:, 0].max() > 0.
    library = MotionLibrary(
        [artifacts / f"{name}.npz"], SPEC.tracked_body_names, SPEC.default_joint_pos,
        device="cpu", joint_names=SPEC.joint_names, root_body_name=SPEC.root_body_name,
    )
    assert library.ref_dim == 37
    assert library.num_frames == len(clip["qpos"])
