"""Shared M1 tool-frame geometry and PPO advantage estimation."""

import torch

TCP_BODY = "piper_x_gripper_base"
# Calibrated pad midpoint in the gripper frame, rounded to 0.1 mm.
TCP_OFFSET = (0., -.016, .108)

def advantages(reward, values, done, final_value):
    carry = torch.zeros_like(final_value)
    result = torch.empty_like(reward)
    next_value = final_value
    for timestep in reversed(range(len(reward))):
        continuing = (~done[timestep]).to(reward.dtype)
        delta = reward[timestep] + .99 * continuing * next_value - values[timestep]
        carry = delta + .99 * .95 * continuing * carry
        result[timestep] = carry
        next_value = values[timestep]
    return result
