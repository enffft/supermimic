from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.kinematics.rotations import quat_from_yaw
from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES
from supermimic.sugarv2.ball_teacher import BALL
from supermimic.sugarv2.command_latent import (
    COMMAND_DIM,
    DECODER_DIM,
    HISTORY_FRAMES,
    LATENT_DIM,
    OBSERVATION_DIM,
    REFERENCE_DIM,
    REFERENCE_FRAME_DIM,
    REFERENCE_OFFSETS,
    TASK_DIM,
    ActionDecoder,
    CommandLatentTeacher,
    ObservationHistory,
    explicit_command,
    exploration_std,
    future_reference,
    inverse_motion,
    physical_observation,
    reference_features,
    unified_task,
)
from supermimic.sugarv2.command_latent_data import (
    DATA_FIELDS,
    Batches,
    bc_losses,
    data_manifest,
    load_actor,
    open_shard,
    write_shard,
)
from supermimic.sugarv2.command_latent_train import publish
from supermimic.sugarv2.dynamic_control import TaskConfig
from supermimic.sugarv2.dynamic_execution import (
    ExecutionSpec,
    compose_motion,
    compose_motor23,
    map_control,
)
from supermimic.sugarv2.dynamic_ppo import PPOConfig, sample_action, update
from supermimic.sugarv2.dynamic_reference import (
    BASKET_WAIT,
    COMMAND,
    FRAME_SIZE,
    HOLD,
    PLACE,
    SETTLE,
    TASK,
    VELOCITIES,
    MotionBank,
    Reference,
)
from supermimic.sugarv2.learned_dynamics import (
    ARMS,
    LEGS,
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


def test_fixed_reference_normalization_and_checkpoint(tmp_path):
    execution = replace(spec(), motor_center=torch.linspace(-0.4, 0.6, 22))
    dynamics = SimpleNamespace(center=torch.zeros(PROPRIO_DIM), scale=torch.ones(PROPRIO_DIM))
    actor = CommandLatentTeacher(ActionDecoder(execution, dynamics.center, dynamics.scale))
    center = torch.zeros(REFERENCE_FRAME_DIM)
    center[:12] = execution.motor_center[list(LEGS)]
    center[28:34] = execution.motor_center[list(ARMS)]
    center[40], center[51] = 0.025, 0.35
    scale = torch.tensor(
        [1.] * 12 + [5.] * 12 + [9.] * 4 + [1.] * 6 + [4.] * 6 + [0.025, 0.3]
        + [1.] * 3 + [0.6, 0.6, 0.45] + [2.] * 3 + [0.15, 0.5, 0.5, 1., 1.]
    )
    expected = torch.arange(2 * REFERENCE_DIM).reshape(2, 10, 56).float().remainder(35) - 17
    # Include frozen/padded frames with zero raw velocity at several offsets.
    velocity = [*range(12, 28), *range(34, 40), 41, *range(45, 51)]
    expected[:, -3:, velocity] = 0
    reference = (center + expected * scale).flatten(1)
    normalized = expected.clamp(-15, 15).flatten(1)
    torch.testing.assert_close(actor.normalize_reference(reference), normalized)
    torch.testing.assert_close(actor.normalize_reference(reference[None])[0], normalized)

    history, task, command = torch.zeros(2, 10, 78), torch.zeros(2, 4), torch.zeros(2, 6)
    _, latent = actor.encode(command, reference)
    torch.testing.assert_close(latent, actor.encoder(normalized).tanh())
    torch.testing.assert_close(
        actor(history, task, command, reference), actor.decoder.logits(history, task, command, latent)
    )
    for network, widths in (
        (actor.encoder, [512, 256, 128, 64]),
        (actor.decoder.network, [512, 256, 128, 23]),
    ):
        assert [layer.out_features for layer in network.net if isinstance(layer, torch.nn.Linear)] == widths

    # Reload must restore persisted normalization rather than using constructor defaults.
    actor.reference_scale.mul_(2.0)
    identity = {"control": "test"}
    weights = tmp_path / "teacher.pt"
    publish(weights, actor, identity, "bc")
    reloaded, payload = load_actor(weights, execution, dynamics, identity, "cpu")
    for name in ("reference_center", "reference_scale"):
        torch.testing.assert_close(reloaded.get_buffer(name), actor.get_buffer(name))
    torch.testing.assert_close(
        actor(history, task, command, reference), reloaded(history, task, command, reference)
    )
    del payload["network_contract"]
    old_weights = tmp_path / "old_teacher.pt"
    torch.save(payload, old_weights)
    with pytest.raises(ValueError, match="incompatible network contract"):
        load_actor(old_weights, execution, dynamics, identity, "cpu")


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
    observation = physical_observation(state, last, 0.0)
    assert observation.shape == (4, OBSERVATION_DIM)
    torch.testing.assert_close(observation[:, 51:74], last)
    torque, _ = dynamics.limited(physical_proprioception(state)[:, None])
    torch.testing.assert_close(observation[:, :51], physical_proprioception(state))
    history = ObservationHistory(len(state)).push(observation)
    action = decoder(
        history, torch.zeros(4, TASK_DIM), torch.zeros(4, COMMAND_DIM), torch.zeros(4, LATENT_DIM)
    )
    assert (OBSERVATION_DIM, HISTORY_FRAMES, TASK_DIM, COMMAND_DIM, LATENT_DIM, DECODER_DIM) == (
        78,
        10,
        4,
        6,
        64,
        854,
    )
    assert decoder.network(torch.zeros(4, DECODER_DIM)).shape == (4, 23)
    assert torque.shape == (4, 18)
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


def test_command_and_reference_use_motion_fields_and_local_coordinates():
    state = torch.zeros(1, 79)
    state[:, :3] = torch.tensor([1.0, 2.0, 0.4])
    state[:, 3:7] = quat_from_yaw(torch.tensor([torch.pi / 2]))
    ref = torch.zeros(1, 75)
    ref[:, :3] = torch.tensor([2.0, 2.0, 0.5])
    ref[:, 3:7] = quat_from_yaw(torch.tensor([torch.pi]))
    ref[:, 7:13] = torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    ref[:, 61:64] = torch.tensor([1.7, 1.9, 0.7])
    ref[:, 35:37] = torch.tensor([0.02, 0.04])
    ref[:, VELOCITIES] = torch.arange(1.0, 25.0)
    ref[:, COMMAND] = torch.tensor([0.2, 0.1, -0.3])
    torch.testing.assert_close(
        explicit_command(ref), torch.tensor([[0.2, 0.1, -0.3, 0.3, 0.1, 0.2]])
    )
    features = reference_features(state, ref[:, None].expand(-1, 10, -1), 0.1)
    assert features.shape == (1, 10, 56) and features.flatten(1).shape[-1] == REFERENCE_DIM == 560
    value = features[0, 0]
    torch.testing.assert_close(
        value[12:24],
        torch.tensor([1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0]),
    )
    torch.testing.assert_close(value[24:28], torch.tensor([4.0, 8.0, 12.0, 16.0]))
    torch.testing.assert_close(value[34:40], torch.arange(17.0, 23.0))
    torch.testing.assert_close(
        value[40:],
        torch.tensor(
            [0.03, 23.5, 0.0, 0.0, -1.0, -2.0, -3.0, 4.0, -5.0, -6.0, 7.0, 0.4, 0.0, -1.0, 1.0, 0.0]
        ),
    )
    other = ref.clone()
    other[:, 13 + torch.tensor([3, 7, 11, 15])] = 555.0
    other[:, 61:72] = 789.0
    torch.testing.assert_close(reference_features(state, other[:, None], 0.1), features[:, :1])


def test_future_window_waits_and_unified_task_handoff(tmp_path):
    frames = np.zeros((140, FRAME_SIZE), dtype=np.float32)
    frames[:, 0] = np.arange(len(frames))
    frames[:, 3] = 1.0
    frames[[40, 100], 3:7] = [0.0, 0.0, 0.0, 1.0]
    frames[:, VELOCITIES] = 3.0
    frames[:, COMMAND] = 5.0
    record = {
        "id": "two",
        "grasp_center_tool_m": [0.0, 0.0, 0.134],
        "scene": {
            "basket_pose": [-5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "floor_height": 0.0,
            "basket_inner_size": [0.45, 0.35],
            "basket_height": 0.18,
            "basket_thickness": 0.015,
            "ball_mass": 0.05,
            "balls": [
                {"radius": 0.0275, "position": [2.0, 0.0, 0.0275]},
                {"radius": 0.0275, "position": [1.0, 0.0, 0.0275]},
            ],
        },
    }
    ref = Reference(
        tmp_path,
        record,
        frames,
        np.array([[10, 20, 30, 47, 53, 62], [78, 86, 89, 110, 115, 120]]),
        np.array([1, 0]),
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        basket_turn_ends=np.array([40, 100]),
    )
    bank = MotionBank(
        [ref],
        [0.0] * 22,
        [1.0] * 22,
        "cpu",
        task=TaskConfig(
            grasp_wait_seconds=1.0,
            basket_heading_gate=True,
        ),
    )
    clip = torch.zeros(1, dtype=torch.long)
    gate = torch.zeros(1, bank.gate_size, dtype=torch.long)
    state = torch.zeros(1, 79)
    state[:, 3] = 1.0
    state[:, BALL] = torch.tensor([7.0, 8.0, 9.0])

    def window(frame):
        return future_reference(bank, state, clip, torch.tensor([frame]), gate)[0]

    early = window(1)
    torch.testing.assert_close(
        early[:, 0], torch.tensor([min(1 + k, 20.0) for k in REFERENCE_OFFSETS])
    )
    assert early[-1, VELOCITIES].eq(0).all() and early[0, VELOCITIES].eq(3).all()
    assert window(20)[:, VELOCITIES].eq(0).all()
    assert window(20)[:, COMMAND].eq(0).all()
    gate[:, HOLD] = GRASP_HOLD_FRAMES
    assert window(20)[-1, 0] == 30 and window(30)[:, VELOCITIES].eq(0).all()
    state[:, 3:7] = quat_from_yaw(torch.tensor([torch.pi / 2]))
    torch.testing.assert_close(
        unified_task(bank, state, clip, gate), torch.tensor([[8.0, -7.0, 9.0, 0.0]])
    )
    gate[:, PLACE] = 1
    torch.testing.assert_close(
        unified_task(bank, state, clip, gate), torch.tensor([[2.0, -1.0, 3.0, 1.0]])
    )
    assert window(38)[-1, 0] == 40
    gate[:, BASKET_WAIT] = 1
    assert window(40)[:, 0].eq(40).all() and window(40)[:, VELOCITIES].eq(0).all()
    gate[:, BASKET_WAIT] = 0
    assert window(60)[-1, 0] == 62
    gate.zero_()
    gate[:, TASK] = 1
    assert window(63)[-1, 0] == 86
    gate[:, PLACE] = 1
    assert window(118)[-1, 0] == 120
    gate[:, SETTLE] = GRASP_HOLD_FRAMES
    assert window(134)[-1, 0] == 139
    assert window(139)[:, VELOCITIES].eq(0).all()


@pytest.mark.parametrize("sparse", [False, True])
def test_mmap_history_matches_live_control_and_snapshot_restore(tmp_path, sparse):
    lengths = [13, 12]
    windows = []
    observations = []
    history = ObservationHistory(2)
    histories = []
    for lane, length in enumerate(lengths):
        last = torch.zeros(1, 23)
        state = torch.zeros(1, 79)
        state[:, 3] = 1.0
        for t in range(length):
            state[:, 0] = lane * 10 + t
            state[:, 2] = lane + t * 0.1
            observation = physical_observation(state, last, 0.0)
            observations.append(observation[0])
            full_observation = torch.stack((observation[0], observation[0] + 30))
            windows.append(history.push(full_observation)[0])
            actual_motor = torch.full_like(last, 0.05 * (t + 1))
            last = actual_motor
        histories.append(history.capture(torch.tensor([0, 1])))
        prior = history.window[1].clone()
        history.reset(torch.tensor([0]))
        torch.testing.assert_close(history.window[1], prior)
    # A new target in either episode does not split the physical sequence.
    observations = torch.stack(observations)
    if sparse:
        index = np.array([0, 2, 9, 12, 13, 23, 24])
        args = {"observations": observations.numpy(), "history_rows": index}
    else:
        index, args = np.arange(len(observations)), {}
    labels = [observations[index]] + [
        torch.zeros(len(index), width) for _, width in DATA_FIELDS[1:]
    ]
    item = write_shard(tmp_path, "sample", labels, lengths, **args)
    sampled = np.arange(len(index) - 1, -1, -1)
    offline = Batches.tensors(*open_shard(tmp_path, item), sampled, "cpu")[0]
    torch.testing.assert_close(offline, torch.stack(windows)[index[sampled]], rtol=0.0, atol=0.0)
    torch.testing.assert_close(offline[-1, :, 51:74], torch.zeros(10, 23))
    snapshot = histories[-1]
    restored = ObservationHistory(2)
    restored.restore(torch.arange(2), snapshot)
    torch.testing.assert_close(restored.window, snapshot["observation_history"])
    filled = restored.push(torch.zeros(2, 78))
    torch.testing.assert_close(filled[:, :-1], snapshot["observation_history"][:, 1:])
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="incompatible input contract"):
        data_manifest(tmp_path)


def test_joint_ppo_probabilities_gradients_and_timeout_bootstrap():
    torch.manual_seed(71)
    execution = spec()
    actor = CommandLatentTeacher(
        ActionDecoder(execution, torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM))
    )
    critic = torch.nn.Linear(3, 1)
    config = replace(PPOConfig(), envs=2, rollout_steps=2, epochs=1, minibatches=1)
    obs, task, cmd, ref = (
        torch.randn(2, 2, HISTORY_FRAMES, OBSERVATION_DIM),
        torch.randn(2, 2, TASK_DIM),
        torch.randn(2, 2, COMMAND_DIM),
        torch.randn(2, 2, REFERENCE_DIM),
    )
    critic_input = torch.randn(2, 2, 3)
    rng = torch.Generator().manual_seed(31)
    with torch.no_grad():
        means = actor(obs, task, cmd, ref)
        std = exploration_std(actor.decoder, means.flatten(0, 1))
        raw, logp = sample_action(means, std, rng)
        value = critic(critic_input).squeeze(-1)
    reward = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    done = torch.tensor([[True, False], [True, True]])
    truncation_value = torch.tensor([[0.5, 0.0], [0.0, 0.0]])
    block = {
        "reward": reward,
        "value": value,
        "done": done,
        "truncation_value": truncation_value,
        "target_switch": torch.tensor([[False, True], [False, False]]),
        "ppo": (obs, task, cmd, ref, critic_input, raw, logp),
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
    expected = reward + config.gamma * truncation_value
    expected[0, 1] += config.gamma * (
        (1 - config.gae_lambda) * value[1, 1] + config.gae_lambda * reward[1, 1]
    )
    assert result["mean_return"] == pytest.approx(float(expected.mean()), abs=1e-6)
    motion = torch.zeros(4, 23)
    motor, _ = compose_motion(motion, torch.zeros(4, 18), execution)
    loss, groups = bc_losses(
        actor,
        (
            obs.flatten(0, 1),
            task.flatten(0, 1),
            cmd.flatten(0, 1),
            ref.flatten(0, 1),
            torch.zeros(4, 18),
            motion,
            motor,
        ),
        execution,
    )
    assert loss.isfinite() and groups.shape == (3, 4)
