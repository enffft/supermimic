import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator.contact_planning.configuration import ContactConfiguration
from supermimic.push_elevator.contact_planning.dataset import actual_events, planned_events
from supermimic.push_elevator.contact_planning.execution import Execution, validate_hold
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.transition import Transition

RESULTS = Path(__file__).resolve().parents[1] / "results/go2_contact_planning_v1"


@pytest.fixture(scope="module")
def scenario():
    document = json.loads((RESULTS / "contact_sequences/plan.json").read_text())
    env, plant = build_plant(seed=document["seed"])
    try:
        yield plant, document
    finally:
        env.close()


def test_contact_plan_schema_and_fixed_world_supports(scenario):
    plant, document = scenario
    assert document["reset_connected"]
    edges = [Transition.from_dict(data) for data in document["edges"]]
    np.testing.assert_allclose(plant.start, document["normal_reset_pose"], atol=1e-7)
    for i, edge in enumerate(edges):
        if i:
            np.testing.assert_allclose(edges[i - 1].end.pose, edge.start.pose, atol=1e-12)
        fixed = np.arange(4) != edge.swing_leg
        np.testing.assert_allclose(
            edge.start.contact_positions[fixed], edge.end.contact_positions[fixed]
        )
        np.testing.assert_allclose(
            edge.start.contact_normals[fixed], edge.end.contact_normals[fixed]
        )
        for phase in range(3):
            _, feet, _, _, _ = edge.reference(plant, phase, 0.35)
            surface = (
                edge.start.contact_positions
                + edge.start.contact_normals * (plant.radius - 0.001)[:, None]
            )
            np.testing.assert_allclose(feet[fixed], surface[fixed])
    events = planned_events(edges, plant.dt)
    walls = [e for e in events if e["target_valid"] and e["surface_normal_world"][0] < -0.9]
    assert {e["leg_id"] for e in walls} == {"FL", "FR"}
    assert all(abs(e["target_position_world"][0]) < 1e-6 for e in walls)
    assert all(e["contact_duration"] > 0.0 for e in events)


def test_live_execution_places_only_one_reset_and_exports_measured_contacts(scenario, monkeypatch):
    plant, document = scenario
    edges = [Transition.from_dict(data) for data in document["edges"]]
    calls = []
    original = plant.place

    def place(pose):
        calls.append(pose.copy())
        original(pose)

    monkeypatch.setattr(plant, "place", place)
    run = Execution(plant, edges)
    rows = [run.step() for _ in range(10)]
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], plant.start)
    np.testing.assert_allclose([row["time_s"] for row in rows], np.arange(1, 11) * plant.dt)
    assert np.any(np.asarray(rows[-1]["contact_force_world"]))
    assert any(e["target_valid"] for e in actual_events(plant, rows))


def test_native_feedforward_matches_offset_without_clipping(scenario):
    plant, document = scenario
    final = ContactConfiguration.from_dict(document["validated_wall"])
    explicit = validate_hold(plant, final, 0.2)
    offset = validate_hold(plant, final, 0.2, mode="offset")
    np.testing.assert_allclose(
        [r["pose"] for r in explicit], [r["pose"] for r in offset], atol=1e-11
    )
    assert np.max(np.abs([r["equivalent_target_clip_rad"] for r in offset])) == 0.0
    assert np.max(np.abs(plant.data.xfrc_applied)) == 0.0
    assert np.max(np.abs(plant.data.qfrc_applied)) == 0.0
