"""Regression checks for causal swing decisions and aligned approach segments."""

import numpy as np
from numpy.testing import assert_allclose

from tools.ball_collection.contact_planner import DIAGONALS, plan_contacts
from tools.ball_collection.dynamic_bank import ROOT, Generator
from tools.ball_collection.kinematics import LegIK, URDFModel
from tools.ball_collection.navigation import forward_runway


CONTACT = {
    "gait": "diagonal", "scheduler": "causal",
    "swing_s": .46, "clearance_m": .055, "preview_s": .35, "settle_s": .08,
    "trigger_m": .052, "lead_m": .063, "recenter": 2., "front_posture_lead_m": .044,
}


def trajectory(rate):
    dt = .02
    yaw = np.cumsum(rate) * dt
    base = np.tile([0., 0., .43], (len(yaw), 1))
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.repeat(np.eye(3)[None], len(yaw), axis=0)
    rotation[:, 0, 0] = rotation[:, 1, 1] = c
    rotation[:, 0, 1], rotation[:, 1, 0] = -s, s
    return base, rotation, yaw


def starts(clearance):
    swing = (clearance > 1e-9).any(-1)
    indices = np.flatnonzero(swing & ~np.r_[False, swing[:-1]])
    return [(i, tuple(np.flatnonzero(clearance[i] > 1e-9))) for i in indices]


def test_causal_swing_prefix_is_invariant_to_future_yaw_and_locks():
    leg = LegIK(URDFModel())
    prefix = np.r_[np.zeros(10), np.linspace(0, .35, 25), np.full(62, .35)]
    a = np.r_[prefix, np.linspace(.35, 0, 25), np.zeros(65)]
    b = np.r_[prefix, np.linspace(.35, -.30, 25), np.full(30, -.30), np.linspace(-.30, 0, 25), np.zeros(65)]
    lock = np.arange(len(b)) > len(prefix)
    first = plan_contacts(leg, *trajectory(a), 0., .02, CONTACT)
    second = plan_contacts(leg, *trajectory(b), 0., .02, CONTACT, locked=lock)
    assert starts(first[1]) and starts(second[1])
    for aa, bb in zip(first, second, strict=True):
        assert_allclose(aa[:len(prefix)], bb[:len(prefix)], atol=0, rtol=0)
    assert not first[1][-1].any() and not second[1][-1].any()


def test_mirrored_start_and_reset_between_turns():
    leg = LegIK(URDFModel())
    turn = np.r_[np.linspace(0, .35, 25), np.full(145, .35), np.linspace(.35, 0, 25)]
    rate = np.r_[np.zeros(10), turn, np.zeros(65), turn, np.zeros(65)]
    positive = starts(plan_contacts(leg, *trajectory(rate), 0., .02, CONTACT)[1])
    negative = starts(plan_contacts(leg, *trajectory(-rate), 0., .02, CONTACT)[1])
    assert positive[0][1] == DIAGONALS[0] and negative[0][1] == DIAGONALS[1]
    for sequence in (positive, negative):
        first_turn = [pair for frame, pair in sequence if frame < 205]
        second_turn = [pair for frame, pair in sequence if frame >= 270]
        assert len(first_turn) > 2
        assert all(a != b for a, b in zip(first_turn[:-1], first_turn[1:], strict=True))
        assert second_turn[0] == first_turn[0]


def test_causal_moving_grasp_keeps_knee_travel_and_floor_clearance():
    config = ROOT / "experiments/m1_motion_generation/20261228_causal_multiball/causal.yaml"
    generator = Generator(config)
    # Layout 427 previously failed leg IK during the moving pre-grasp.
    scene, parameters = generator.sample(410440, count=1)
    _, _, quality, _ = generator.generate_ball_task(scene, parameters)
    assert quality["min_joint_margin_rad"] > 0.
    assert not quality["collision_pairs"], quality["first_collision_frames"]
    assert quality["geometric_checks_passed"]


def test_direct_runway_must_be_ahead_and_aligned():
    assert forward_runway(np.zeros(2), [0., 1.], np.pi/2)
    assert not forward_runway(np.zeros(2), [1., 0.], np.pi/2)
    assert not forward_runway(np.zeros(2), [0., -1.], np.pi/2)
