"""Regression tests for references at physical handoff and replay boundaries."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from supermimic.sugarv2.ball_teacher import BALL, fit_model
from supermimic.sugarv2.dynamic_reference import (
    COMMAND, DYNAMIC_SIZE, FRAME_SIZE, GATE_SIZE, PLACE, REF_BALL, RELEASED, SETTLE, TASK, TCP,
    MotionBank, Reference,
)


def test_handoff_requires_retention_and_measured_clearance():
    record = dict(id="two", grasp_center_tool_m=[0., 0., .134], scene=dict(
        basket_pose=[0., 0., 0., 1., 0., 0., 0.], floor_height=0.,
        basket_inner_size=[.45, .35], basket_height=.18, basket_thickness=.015, ball_mass=.05,
        balls=[dict(radius=.0275, position=[2., 0., .0275]), dict(radius=.0275, position=[1., 0., .0275])],
    ))
    frames = np.zeros((90, FRAME_SIZE), np.float32)
    frames[:41, REF_BALL] = [1., 0., .0275]
    frames[41:, REF_BALL] = [2., 0., .0275]
    frames[:, COMMAND] = np.arange(len(frames))[:, None]
    ref = Reference(Path("."), record, frames, np.array([[10, 12, 15, 25, 30, 40], [50, 52, 55, 65, 70, 80]]),
                    np.array([1, 0]), np.array([[0., 0., .34], [.1, 0., .34]]))
    bank = MotionBank([ref], [0.] * 22, [1.] * 22, "cpu")
    clip, frame = torch.tensor([0]), torch.tensor([40])
    gate = torch.zeros(1, GATE_SIZE, dtype=torch.long)
    gate[0, [PLACE, RELEASED, SETTLE]] = torch.tensor([1, 1, 11])
    assert bank.target(clip, gate).item() == 1
    assert bank.get_future(clip, frame, gate)[0, :, COMMAND].eq(40).all()
    state = torch.zeros(1, DYNAMIC_SIZE)
    state[0, 2:4] = torch.tensor([.43, 1.])
    state[0, BALL] = torch.tensor([0., 0., .0425])
    state[0, TCP] = torch.tensor([0., 0., .10])
    action = torch.zeros(1, 23)
    following, _, done, switch, events = bank.interaction(state, action, clip, frame, gate, torch.tensor([True]))
    assert following.item() == 40 and not done.item() and not switch.item() and events[3].item()
    state[0, TCP] = torch.tensor([0., .35, .35])
    _, _, done, switch, _ = bank.interaction(state, action, clip, frame, gate, torch.tensor([False]))
    assert not done.item() and not switch.item()
    _, _, done, switch, _ = bank.interaction(state, action, clip, frame, gate, torch.tensor([True]))
    assert switch.item() and not done.item()
    gate.zero_()
    gate[0, TASK] = 1
    assert bank.target(clip, gate).item() == 0
    assert bank.get_future(clip, frame + 1, gate)[0, 0, REF_BALL.start].item() == 2.


def test_world_model_masks_target_switch_without_task_done():
    class IdentityModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = nn.Parameter(torch.tensor(0.))

        def forward(self, task, state, action):
            return state + self.delta

    class Task:
        device = "cpu"
        count = 1
        state_scale = torch.ones(DYNAMIC_SIZE)

    state = torch.zeros(5, 1, DYNAMIC_SIZE)
    following = state.clone()
    following[1:, :, BALL] = 100.
    model = IdentityModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    block = dict(state=state, next=following, action=torch.zeros(5, 1, 23),
                 done=torch.zeros((5, 1), dtype=torch.bool), model_valid=torch.tensor([[1], [0], [1], [1], [1]],
                                                                                      dtype=torch.bool))
    assert fit_model(Task(), model, optimizer, block, batch_size=1) == (0., 0.)
    block["model_valid"][:] = True
    assert fit_model(Task(), model, optimizer, block, batch_size=1)[0] > 0.
