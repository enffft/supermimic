"""Opt-in physical rollout reference clock for the recovery experiment.

Only the audit constructs this wrapper. The normal reference bank, policy,
action mapping and physical interaction predicates are used unchanged.
"""

import torch

from supermimic.sugarv2.ball_teacher import ASSIST_OPENING_M, BALL
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    ATTACHED,
    JOINTS,
    LIFT,
    PLACE,
    RECOVER,
    REF_BALL,
    RELEASE,
    RELEASED,
    TASK,
)


def release_geometry(bank, ball):
    xy_margin = bank.half - (ball[..., :2] - bank.basket[:2]).abs() - bank.radius
    rim_margin = ball[..., 2] - bank.radius - bank.rim
    return xy_margin, rim_margin


def release_boundaries(bank, *, near_m=0.02):
    """Find the last held, closed reference pose before the first opening command."""
    boundaries = torch.full_like(bank.events[..., LIFT], -1)
    opening = boundaries.clone()
    records = []
    for clip, count in enumerate(bank.ball_count.tolist()):
        for task in range(count):
            marks = bank.events[clip, task]
            start = int(marks[LIFT])
            frames = torch.arange(start, int(marks[RECOVER]) + 1)
            clips = torch.full_like(frames, clip)
            gate = torch.zeros((len(frames), 11), dtype=torch.long)
            gate[:, TASK], gate[:, PLACE] = task, 1
            command = bank.reference_jaw(clips, frames, gate).squeeze(-1)
            open_rows = (command >= ASSIST_OPENING_M).nonzero().flatten()
            row = dict(
                clip=clip,
                task=task,
                release_event=int(marks[RELEASE]),
                turn_end=int(bank.basket_turn_ends[clip, task]),
            )
            if len(open_rows):
                first = int(open_rows[0])
                opening[clip, task] = frames[first]
                ref = bank.at(clips[: first + 1], frames[: first + 1])
                xy, rim = release_geometry(bank, ref[:, REF_BALL])
                # At first_open_control the current reference is still closed,
                # although the normal next-frame command is already open.
                safe = (
                    (ref[:, JOINTS][:, -2:].mean(-1) < ASSIST_OPENING_M)
                    & ref[:, ATTACHED].squeeze(-1).bool()
                    & (xy.min(-1).values >= -near_m)
                    & (rim > 0)
                    & (frames[: first + 1] > bank.basket_turn_ends[clip, task])
                )
                candidates = safe.nonzero().flatten()
                if len(candidates):
                    i = int(candidates[-1])
                    boundaries[clip, task] = frames[i]
                    row.update(
                        reference_xy_margin_m=xy[i].tolist(),
                        reference_rim_margin_m=float(rim[i]),
                        current_jaw_m=float(ref[i, JOINTS][-2:].mean()),
                        normal_command_jaw_m=float(command[i]),
                    )
            row.update(
                boundary=int(boundaries[clip, task]), first_open_control=int(opening[clip, task])
            )
            records.append(row)
    return boundaries, opening, records


class ReleaseWaitClock:
    """Adapt the PD Teacher's bank queries and frame advance for one physical batch."""

    def __init__(self, bank, boundaries, enabled, *, max_steps=250):
        self.bank = bank
        self.boundaries = boundaries
        self.enabled = enabled.clone()
        self.max_steps = max_steps
        self.wait_steps = torch.zeros_like(enabled, dtype=torch.long)
        self.previous_task = torch.full_like(self.wait_steps, -1)
        self.waiting = torch.zeros_like(enabled)
        self.cap = self.waiting.clone()
        self.boundary = self.wait_steps.clone()
        self.timeout = self.waiting.clone()

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def prepare(self, state, clip, frame, gate):
        task = gate[:, TASK]
        self.wait_steps.masked_fill_(task != self.previous_task, 0)
        self.previous_task = task.clone()
        self.boundary = self.boundaries[clip, task]
        xy, rim = release_geometry(self.bank, state[:, BALL])
        legal = (xy >= 0).all(-1) & (rim > 0) & gate[:, PLACE].bool()
        self.cap = (
            self.enabled
            & gate[:, PLACE].bool()
            & gate[:, ASSIST_ACTIVE].bool()
            & ~gate[:, RELEASED].bool()
            & (self.boundary >= 0)
            & (frame <= self.boundary)
            & ~legal
        )
        self.waiting = self.cap & (frame == self.boundary)
        self.timeout = self.waiting & (self.wait_steps >= self.max_steps)

    def future_end(self, clip, gate):
        end = self.bank.future_end(clip, gate)
        return torch.where(self.cap, end.minimum(self.boundary), end)

    def stationary(self, clip, frame, gate):
        original = self.bank.stationary(clip, frame, gate)
        return self.waiting if original is None else original | self.waiting

    def command_frame(self, clip, frame, gate):
        original = self.bank.command_frame(clip, frame, gate)
        return torch.where(self.cap, original.minimum(self.boundary), original)

    def reference_jaw(self, clip, frame, gate):
        command = self.command_frame(clip, frame, gate)
        return self.bank.at(clip, command)[..., JOINTS][..., -2:].mean(-1, keepdim=True)

    def interaction(self, state, action, clip, frame, gate, support=None, **kwargs):
        following, new_gate, done, switch, events = self.bank.interaction(
            state, action, clip, frame, gate, support, **kwargs
        )
        # The existing physical protocol evaluates motion and release normally.
        # Cap only this experiment's eligible pre-release reference progress.
        following = torch.where(
            self.cap, following.minimum(self.boundary).maximum(frame), following
        )
        self.wait_steps += self.waiting.long()
        return following, new_gate, done, switch, events
