from types import SimpleNamespace

import pytest
import torch

from supermimic.sugarv2.command_latent import ActionDecoder, motor_coordinates, motion_bounds
from supermimic.sugarv2.command_latent_cvae import (
    ARCHITECTURE_ID,
    CVAECommandLatentTeacher,
    cvae_losses,
    gaussian_kl,
    action_supervision_loss,
)


def actor():
    spec = SimpleNamespace(
        kp=torch.ones(18),
        motor_center=torch.zeros(22),
        motor_scale=torch.ones(22),
        motor_low=torch.full((22,), -2.0),
        motor_high=torch.full((22,), 2.0),
    )
    center, scale = motor_coordinates(spec)
    lower, upper = motion_bounds(spec)
    decoder = ActionDecoder(
        spec,
        torch.zeros(51),
        torch.ones(51),
        policy_bounds=(center, lower, upper),
    )
    return CVAECommandLatentTeacher(decoder, reference_birth=center)


def inputs(batch=3):
    return (
        torch.randn(batch, 10, 78),
        torch.randn(batch, 4),
        torch.randn(batch, 6),
        torch.randn(batch, 560),
    )


def test_cvae_contract_and_outputs_are_finite():
    model = actor()
    history, task, command, reference = inputs()
    raw = model(history, task, command, reference)
    posterior, prior = model.distributions(history, task, command, reference)
    assert model.architecture_id == ARCHITECTURE_ID
    assert raw.shape == (3, 23)
    assert posterior[0].shape == prior[0].shape == (3, 64)
    assert model.reconstruct_reference(posterior[2]).shape == (3, 560)
    assert torch.isfinite(raw).all()
    assert torch.isfinite(torch.cat((*posterior, *prior), -1)).all()


def test_kl_is_zero_for_equal_gaussians():
    mu = torch.randn(4, 64)
    log_std = torch.randn(4, 64).clamp(-5, 1)
    torch.testing.assert_close(gaussian_kl(mu, log_std, mu, log_std), torch.tensor(0.0), atol=1e-6, rtol=0)


def test_representation_loss_reaches_motion_decoder_and_encoder():
    model = actor()
    values = inputs()
    loss, terms = cvae_losses(model, *values, kl_weight=1e-3, sample=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.motion_decoder.net[0].weight.grad is not None
    assert model.posterior.net[0].weight.grad is not None
    assert model.prior.net[0].weight.grad is not None
    assert set(terms) >= {"motion", "kl", "motion_leg_position", "motion_relative_yaw"}


def test_action_supervision_uses_the_same_decoder_contract():
    model = actor()
    history, task, command, reference = inputs()
    target = torch.randn(3, 23)
    loss, terms = action_supervision_loss(model, history, task, command, reference, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert set(terms) == {"action_leg", "action_wheel", "action_arm", "action_jaw"}
    assert model.decoder.network.net[0].weight.grad is not None


def test_log_std_is_bounded_before_kl():
    model = actor()
    history, task, command, reference = inputs()
    posterior, prior = model.distributions(history, task, command, reference)
    assert posterior[1].amin() >= -5
    assert posterior[1].amax() <= 1
    assert prior[1].amin() >= -5
    assert prior[1].amax() <= 1
