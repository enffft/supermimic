from dataclasses import replace

import torch

from supermimic.sugarv2.command_latent import (
    COMMAND_DIM,
    LATENT_DIM,
    OBSERVATION_DIM,
    ActionDecoder,
    CommandLatentTeacher,
    explicit_command,
    exploration_std,
    inverse_motion,
    physical_observation,
)
from supermimic.sugarv2.command_latent_data import bc_losses
from supermimic.sugarv2.dynamic_execution import (
    ExecutionSpec,
    compose_motion,
    compose_motor23,
    map_control,
)
from supermimic.sugarv2.dynamic_ppo import PPOConfig, sample_action, update
from supermimic.sugarv2.learned_dynamics import (
    PROPRIO_DIM,
    DynamicsNetwork,
    physical_proprioception,
)


def spec():
    return ExecutionSpec(
        torch.zeros(22),
        torch.full((22,), 2.0),
        torch.full((22,), -0.8),
        torch.full((22,), 1.0),
        torch.tensor([250.0] * 12 + [32.0] * 6),
        torch.ones(23),
        torch.full((18,), 55.0),
    )


def test_reference_free_shared_decoder_and_frozen_dynamics():
    execution = spec()
    center, scale = torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)
    decoder = ActionDecoder(execution, center, scale)
    dynamics = (
        DynamicsNetwork(1, center, scale, torch.ones(18), execution.kp).eval().requires_grad_(False)
    )
    state = torch.zeros(4, 79)
    state[:, 3] = state[:, 72] = 1
    state[:, 2] = 0.35
    last = torch.randn(4, 23).clamp(-1, 1)
    observation = physical_observation(state, last, torch.zeros(3), torch.ones(2), 0.3, 0.0, 0.05)
    assert observation.shape == (4, OBSERVATION_DIM)
    torch.testing.assert_close(observation[:, 51:74], last)
    torque, _ = dynamics.limited(physical_proprioception(state)[:, None])
    action = decoder(observation, torch.zeros(4, COMMAND_DIM), torch.zeros(4, LATENT_DIM))
    motor, decomposition = compose_motion(action, torque, execution)
    torch.testing.assert_close(motor, compose_motor23(decomposition, execution))
    assert motor.shape == (4, 23) and (motor.abs() <= 1).all()
    motor.square().mean().backward()
    assert all(tensor.grad is None for tensor in dynamics.parameters())
    assert any(tensor.grad.abs().sum() > 0 for tensor in decoder.parameters())


def test_motion_inversion_closest_legal_and_legacy_projection():
    execution = spec()
    request = torch.zeros(2, 23)
    request[1, 0] = 0.5  # +1 rad, requiring an illegal increase when the torque is negative.
    torque = torch.full((2, 18), -10.0)
    motion, raw, _ = inverse_motion(request, torque, execution)
    motor, composed = compose_motion(motion, torque, execution)
    torch.testing.assert_close(motor[0], request[0])
    assert raw[1, 0] > motion[1, 0] == execution.motor_high[0]
    assert motor[1, 0] < request[1, 0]
    torch.testing.assert_close(motor[:, -1], request[:, -1])
    legacy = map_control(
        motion,
        torch.zeros_like(motion),
        None,
        execution,
        table_torque=torque,
        table_valid=torch.ones(2, dtype=torch.bool),
    )
    torch.testing.assert_close(composed, legacy.exec41)


def test_explicit_command_local_tcp_and_symmetric_aperture():
    ref = torch.zeros(1, 75)
    ref[:, :3] = torch.tensor([1.0, 2.0, 0.5])
    ref[:, 3] = ref[:, 64] = 1
    ref[:, 61:64] = torch.tensor([1.3, 2.1, 0.7])
    ref[:, 35:37] = torch.tensor([0.02, 0.04])
    ref[:, 72:75] = torch.tensor([0.2, 0.1, -0.3])
    command = explicit_command(ref, 0.1)
    assert command.shape == (1, COMMAND_DIM)
    torch.testing.assert_close(
        command[0, :10], torch.tensor([0.2, 0.1, -0.3, 0.4, 0.0, 0.0, -1.0, 0.3, 0.1, 0.2])
    )
    torch.testing.assert_close(command[0, -1], torch.tensor(0.03))


def test_joint_ppo_probabilities_gradients_and_timeout_bootstrap():
    torch.manual_seed(71)
    execution = spec()
    actor = CommandLatentTeacher(
        ActionDecoder(execution, torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM))
    )
    critic = torch.nn.Linear(3, 1)
    config = replace(PPOConfig(), envs=2, rollout_steps=2, epochs=1, minibatches=1)
    obs, cmd, ref = (
        torch.randn(2, 2, OBSERVATION_DIM),
        torch.randn(2, 2, COMMAND_DIM),
        torch.randn(2, 2, 252),
    )
    critic_input = torch.randn(2, 2, 3)
    rng = torch.Generator().manual_seed(31)
    with torch.no_grad():
        means = actor(obs, cmd, ref)
        std = exploration_std(actor.decoder, means.flatten(0, 1))
        raw, logp = sample_action(means, std, rng)
        value = critic(critic_input).squeeze(-1)
    reward = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    done = torch.tensor([[True, True], [True, True]])
    truncation_value = torch.tensor([[0.5, 0.0], [0.0, 0.0]])
    block = {
        "reward": reward,
        "value": value,
        "done": done,
        "truncation_value": truncation_value,
        "ppo": (obs, cmd, ref, critic_input, raw, logp),
    }
    result = update(
        actor,
        critic,
        torch.optim.AdamW(actor.parameters()),
        torch.optim.AdamW(critic.parameters()),
        block,
        torch.tensor([40.0, 40.0]),
        config,
        "cpu",
        rng,
        std=std,
    )
    assert result["initial_logp_max_error"] == 0
    assert result["encoder_grad_norm"] > 0 and result["decoder_grad_norm"] > 0
    assert (
        abs(result["mean_return"] - float((reward + config.gamma * truncation_value).mean())) < 1e-6
    )
    motion = torch.zeros(4, 23)
    motor, _ = compose_motion(motion, torch.zeros(4, 18), execution)
    loss, groups = bc_losses(
        actor,
        (
            obs.flatten(0, 1),
            cmd.flatten(0, 1),
            ref.flatten(0, 1),
            torch.zeros(4, 18),
            motion,
            motor,
        ),
        execution,
    )
    assert loss.isfinite() and groups.shape == (3, 4)
