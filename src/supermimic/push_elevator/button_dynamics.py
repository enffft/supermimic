"""Differentiable spring–damper slide dynamics driven by robot reaction."""

import torch


def integrate_button(button, force, context, dt, substeps=10):
    """Backward Euler with inelastic projection onto the physical slide range.

    force is the same world-frame reaction applied to the robot. Its sum
    projected on the outward button axis equals the positive slider load.
    """
    enabled = context.valid[:, 2:]
    _, _, travel, _, spring, damping, mass = context.button.unbind(-1)
    displacement, velocity = button.unbind(-1)
    pressure = (force[:, 2:].sum(-2) * context.normal[:, None]).sum(-1).clamp_min(0)
    h = dt / substeps
    m, k, c = mass[:, None], spring[:, None], damping[:, None]
    maximum = travel[:, None]
    peak = displacement
    for _ in range(substeps):
        velocity = (m * velocity + h * (pressure - k * displacement)) / (m + h * c + h * h * k)
        candidate = displacement + h * velocity
        displacement = candidate.clamp_min(0).minimum(maximum)
        velocity = torch.where((candidate < 0) | (candidate > maximum), 0.0, velocity)
        peak = torch.maximum(peak, displacement)
    return torch.stack((displacement, velocity), -1) * enabled[..., None], peak * enabled
