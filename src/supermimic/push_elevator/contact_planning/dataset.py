"""Export contact intervals and per-control-step state for offline tracking."""

from itertools import groupby

import numpy as np

from ..scene import LEGS
from .configuration import ContactEvent


def planned_frames(edges, dt, time_scale=1.0, hold_s=5.0):
    index = 0
    for edge in edges:
        for phase, seconds in enumerate(edge.seconds):
            state = edge.end if phase == 2 else edge.start
            valid = state.contact_mask.copy()
            if phase == 1 and edge.swing_leg >= 0:
                valid[edge.swing_leg] = False
            for _ in range(max(1, round(seconds * time_scale / dt))):
                yield (index * dt, state.contact_positions, state.contact_normals, valid)
                index += 1
    if edges:
        final = edges[-1].end
        for _ in range(round(hold_s / dt)):
            yield (index * dt, final.contact_positions, final.contact_normals, final.contact_mask)
            index += 1


def planned_events(edges, dt, time_scale=1.0, hold_s=5.0):
    frames = list(planned_frames(edges, dt, time_scale, hold_s))
    events = []
    for i, leg in enumerate(LEGS):

        def goal(frame, i=i):
            return (tuple(frame[1][i]), tuple(frame[2][i]), bool(frame[3][i]))

        for (point, axis, active), group in groupby(frames, key=goal):
            interval = list(group)
            events.append(
                ContactEvent(
                    leg, list(point), list(axis), active, interval[0][0], interval[-1][0] + dt
                ).to_dict()
            )
    return sorted(events, key=lambda event: (event["contact_start_time"], event["leg_id"]))


def actual_events(plant, rows):
    """Build intervals from measured loads, with first measured sole as contact anchor."""
    events = []
    for i, leg in enumerate(LEGS):

        def surface(row, i=i):
            if row["force_wall"][i] > 0.1:
                return "wall"
            if row["force_ground"][i] > 0.1:
                return "ground"
            return None

        for contact, group in groupby(rows, key=surface):
            interval = list(group)
            head = interval[0]
            axis = plant.normal if contact == "wall" else np.array([0, 0, 1])
            sole = np.asarray(head["feet"][i]) - plant.radius[i] * axis
            if contact == "wall":
                sole -= ((sole - plant.origin) @ axis) * axis
            elif contact == "ground":
                sole[2] = 0
            events.append(
                ContactEvent(
                    leg,
                    sole.tolist(),
                    axis.tolist(),
                    contact is not None,
                    head["time_s"] - plant.dt,
                    interval[-1]["time_s"],
                ).to_dict()
                | {"surface": contact}
            )
    return sorted(events, key=lambda event: (event["contact_start_time"], event["leg_id"]))


def add_contact_timing(rows, dt):
    """Backfill observed schedule changes and the next measured contact onset."""
    next_onset = [None] * len(LEGS)
    for index in reversed(range(len(rows))):
        row = rows[index]
        row["observed_time_to_next_contact_s"] = [
            None if time is None else max(0.0, time - row["time_s"]) for time in next_onset
        ]
        if index > 0:
            previous = rows[index - 1]["contact_actual"]
            for leg, active in enumerate(row["contact_actual"]):
                if active and not previous[leg]:
                    next_onset[leg] = row["time_s"]
    boundary = None
    last = None
    for row in reversed(rows):
        phase = row["edge_index"], row["phase_index"]
        if phase != last:
            boundary = None if last is None else row["time_s"] + dt
        row["observed_time_to_phase_change_s"] = (
            None if boundary is None else max(0.0, boundary - row["time_s"])
        )
        last = phase
