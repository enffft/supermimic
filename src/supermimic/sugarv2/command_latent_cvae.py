"""CVAE motion representation for the M1 Command--Latent Teacher.

The deterministic Teacher remains in :mod:`command_latent`. This module owns
the new architecture and its checkpoint contract so old checkpoints cannot be
loaded into a probabilistic actor by accident.
"""

from __future__ import annotations

import torch
from torch import nn

from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    COMMAND_DIM,
    DECODER_HIDDEN,
    HISTORY_FRAMES,
    INPUT_CLIP,
    INPUT_CONTRACT,
    LATENT_DIM,
    OBSERVATION_DIM,
    REFERENCE_DIM,
    REFERENCE_FRAME_DIM,
    REFERENCE_OFFSETS,
    TASK_DIM,
    ActionDecoder,
    normalize_inputs,
)
from supermimic.world_model.dynamics import MLP

ARCHITECTURE_ID = "m1_cvae_command_latent_v1"
CHECKPOINT_SCHEMA = "m1_cvae_command_latent_teacher"
POSTERIOR_HIDDEN = (512, 256, 128)
PRIOR_HIDDEN = (512, 256, 128)
MOTION_DECODER_HIDDEN = (128, 256, 512)
CONDITION_DIM = HISTORY_FRAMES * OBSERVATION_DIM + TASK_DIM + COMMAND_DIM

NETWORK_CONTRACT = {
    "version": 1,
    "architecture_id": ARCHITECTURE_ID,
    "posterior_hidden": list(POSTERIOR_HIDDEN),
    "prior_hidden": list(PRIOR_HIDDEN),
    "motion_decoder_hidden": list(MOTION_DECODER_HIDDEN),
    "action_decoder_hidden": list(DECODER_HIDDEN),
    "latent_dim": LATENT_DIM,
    "latent_parameterization": "tanh_reparameterized_gaussian",
    "kl_space": "pre_tanh_gaussian",
    "reference_normalization": "fixed_per_frame",
    "input_clip": INPUT_CLIP,
}
INPUT_CONTRACT = INPUT_CONTRACT | {
    "architecture_id": ARCHITECTURE_ID,
    "latent_distribution_contract": "posterior_reference_plus_condition_prior",
}

REFERENCE_GROUPS = {
    "leg_position": (0, 12),
    "leg_velocity": (12, 24),
    "wheel_speed": (24, 28),
    "arm_position": (28, 34),
    "arm_velocity": (34, 40),
    "jaw": (40, 42),
    "projected_gravity": (42, 45),
    "heading_linear_velocity": (45, 48),
    "body_angular_velocity": (48, 51),
    "base_height": (51, 52),
    "heading_error": (52, 54),
    "relative_yaw": (54, 56),
}


def shared_condition_features(decoder: ActionDecoder, history, task, command):
    """Build the deployable condition shared by the prior and decoder."""
    if history.shape[-2:] != (HISTORY_FRAMES, OBSERVATION_DIM):
        raise ValueError("Expected ten ordered 78D observation frames")
    return torch.cat(
        (
            normalize_inputs(history, decoder.obs_center, decoder.obs_scale).flatten(-2),
            normalize_inputs(task, 0.0, decoder.task_scale),
            normalize_inputs(command, 0.0, decoder.command_scale),
        ),
        dim=-1,
    )


class CVAECommandLatentTeacher(nn.Module):
    """Reference-conditioned posterior with a deployable conditional prior."""

    architecture_id = ARCHITECTURE_ID
    checkpoint_schema = CHECKPOINT_SCHEMA
    input_contract = INPUT_CONTRACT
    network_contract = NETWORK_CONTRACT

    def __init__(self, decoder: ActionDecoder, *, reference_birth=None):
        super().__init__()
        self.decoder = decoder
        self.posterior = MLP(
            CONDITION_DIM + REFERENCE_DIM,
            POSTERIOR_HIDDEN,
            2 * LATENT_DIM,
            last_gain=0.035,
        )
        self.prior = MLP(CONDITION_DIM, PRIOR_HIDDEN, 2 * LATENT_DIM, last_gain=0.035)
        self.motion_decoder = MLP(
            LATENT_DIM,
            MOTION_DECODER_HIDDEN,
            REFERENCE_DIM,
            last_gain=0.035,
        )
        reference_center, reference_scale = self._reference_normalization(decoder, reference_birth)
        self.register_buffer("reference_center", reference_center)
        self.register_buffer("reference_scale", reference_scale)

    @staticmethod
    def _reference_normalization(decoder, reference_birth):
        birth = decoder.action_center if reference_birth is None else reference_birth
        center = birth.new_zeros(REFERENCE_FRAME_DIM)
        # The feature order is defined by command_latent.reference_features.
        from supermimic.sugarv2.learned_dynamics import ARMS, LEGS
        from supermimic.sugarv2.ball_task import JAW_TRAVEL

        center[:12] = birth[list(LEGS)]
        center[28:34] = birth[list(ARMS)]
        center[40] = JAW_TRAVEL / 2
        center[51] = 0.35
        scale = birth.new_tensor([
            *([1.0] * 12), *([5.0] * 12), *([9.0] * 4),
            *([1.0] * 6), *([4.0] * 6), JAW_TRAVEL / 2, 0.3,
            1.0, 1.0, 1.0, 0.6, 0.6, 0.45, 2.0, 2.0, 2.0,
            0.15, 0.5, 0.5, 1.0, 1.0,
        ])
        return center, scale

    def normalize_reference(self, reference_features):
        frames = reference_features.unflatten(-1, (len(REFERENCE_OFFSETS), REFERENCE_FRAME_DIM))
        return normalize_inputs(frames, self.reference_center, self.reference_scale).flatten(-2)

    def denormalize_reference(self, normalized_reference):
        frames = normalized_reference.unflatten(-1, (len(REFERENCE_OFFSETS), REFERENCE_FRAME_DIM))
        return (frames * self.reference_scale + self.reference_center).flatten(-2)

    def _split_distribution(self, values):
        mu, log_std = values.chunk(2, dim=-1)
        return mu, log_std.clamp(-5.0, 1.0)

    def encode_prior(self, history, task, command):
        condition = shared_condition_features(self.decoder, history, task, command)
        return self._split_distribution(self.prior(condition))

    def encode_posterior(self, history, task, command, reference, *, sample=False):
        condition = shared_condition_features(self.decoder, history, task, command)
        normalized = self.normalize_reference(reference)
        mu, log_std = self._split_distribution(self.posterior(torch.cat((condition, normalized), -1)))
        if sample:
            pre_tanh = mu + log_std.exp() * torch.randn_like(mu)
        else:
            pre_tanh = mu
        return mu, log_std, torch.tanh(pre_tanh)

    def encode(self, command, reference_features, *, history=None, task=None, sample=False):
        if history is None or task is None:
            raise ValueError("CVAE encode requires history and task for its conditional posterior")
        return self.encode_posterior(history, task, command, reference_features, sample=sample)

    def reconstruct_reference(self, latent, *, normalized=True):
        prediction = self.motion_decoder(latent)
        return prediction if normalized else self.denormalize_reference(prediction)

    def forward(self, observation_history, task, command, reference_features, *, sample=False):
        _, _, latent = self.encode_posterior(
            observation_history, task, command, reference_features, sample=sample
        )
        return self.decoder.logits(observation_history, task, command, latent)

    def distributions(self, history, task, command, reference):
        posterior = self.encode_posterior(history, task, command, reference, sample=False)
        prior = self.encode_prior(history, task, command)
        return posterior, prior


def gaussian_kl(posterior_mu, posterior_log_std, prior_mu, prior_log_std):
    """KL(q || p), averaged over latent dimensions and batch rows."""
    posterior_var = (2.0 * posterior_log_std).exp()
    prior_var = (2.0 * prior_log_std).exp()
    value = prior_log_std - posterior_log_std
    value = value + (posterior_var + (posterior_mu - prior_mu).square()) / (2.0 * prior_var) - 0.5
    return value.mean()


def reference_reconstruction_loss(predicted, target):
    """Equal-weight physical groups over all future reference offsets."""
    predicted = predicted.unflatten(-1, (len(REFERENCE_OFFSETS), REFERENCE_FRAME_DIM))
    target = target.unflatten(-1, (len(REFERENCE_OFFSETS), REFERENCE_FRAME_DIM))
    errors = {}
    for name, (start, end) in REFERENCE_GROUPS.items():
        errors[name] = (predicted[..., start:end] - target[..., start:end]).square().mean()
    return torch.stack(tuple(errors.values())).mean(), errors


def cvae_losses(actor, history, task, command, reference, *, kl_weight=1e-4, sample=True):
    normalized_target = actor.normalize_reference(reference)
    posterior_mu, posterior_log_std, latent = actor.encode_posterior(
        history, task, command, reference, sample=sample
    )
    prior_mu, prior_log_std = actor.encode_prior(history, task, command)
    reconstruction = actor.reconstruct_reference(latent)
    motion_loss, groups = reference_reconstruction_loss(reconstruction, normalized_target)
    kl = gaussian_kl(posterior_mu, posterior_log_std, prior_mu, prior_log_std)
    return motion_loss + kl_weight * kl, {
        "motion": motion_loss,
        "kl": kl,
        "total": motion_loss + kl_weight * kl,
        "posterior_log_std_min": posterior_log_std.detach().min(),
        "posterior_log_std_max": posterior_log_std.detach().max(),
        "prior_log_std_min": prior_log_std.detach().min(),
        "prior_log_std_max": prior_log_std.detach().max(),
        "posterior_latent_variance": posterior_mu.detach().tanh().var(dim=0, unbiased=False).mean(),
        "prior_latent_variance": prior_mu.detach().tanh().var(dim=0, unbiased=False).mean(),
        **{f"motion_{name}": value for name, value in groups.items()},
    }


def action_supervision_loss(actor, history, task, command, reference, target):
    """Equal-weight physical action-group loss for the second pretraining stage."""
    raw = actor(history, task, command, reference, sample=False)
    predicted = actor.decoder.motion(raw)
    scale = predicted.new_full((23,), 0.10)
    scale[list(ACTION_GROUPS["wheel"])] = 1.5
    scale[list(ACTION_GROUPS["jaw"])] = 0.005
    error = torch.nn.functional.smooth_l1_loss(
        predicted / scale, target / scale, reduction="none"
    )
    group_losses = torch.stack(tuple(error[:, indices].mean() for indices in ACTION_GROUPS.values()))
    return group_losses.mean(), {f"action_{name}": value for name, value in zip(ACTION_GROUPS, group_losses)}


def load_cvae_state(actor, payload):
    if payload.get("architecture_id") != ARCHITECTURE_ID:
        raise ValueError("Checkpoint architecture does not match the CVAE Teacher")
    if payload.get("input_contract") != INPUT_CONTRACT or payload.get("network_contract") != NETWORK_CONTRACT:
        raise ValueError("Checkpoint CVAE contract does not match the current implementation")
    state = payload.get("actor", payload.get("models", {}).get("actor"))
    if state is None:
        raise ValueError("CVAE checkpoint has no actor state")
    actor.load_state_dict(state)
    return payload
