"""Small CPU regressions for the V2 control and collision protocols."""

import math
from types import SimpleNamespace

import pytest
import torch
from tools.validate_go2w_tgi_collision import collision_scores, prior_corrected

from unisupermimic.rl.algos.supermimic.replay import ReplayBuffer
from unisupermimic.tasks.velocity.go2.command_sampler import command_modes
from unisupermimic.tasks.velocity.go2w.contract import (
    DEFAULT_Q,
    LAYOUT,
    MixedControlCfg,
    leg_position_target,
    mixed_torque,
    soft_limits,
    wheel_velocity_target,
)
from unisupermimic.tasks.velocity.go2w.manager_terms import Go2WMixedAction
from unisupermimic.tasks.velocity.go2w.tgi import NoiseSchedule, TerrainGroundingCfg
from unisupermimic.tasks.velocity.go2w.tgi_contacts import REPLAY_FIELDS, SEVERE_REPLAY_FIELDS
from unisupermimic.tasks.velocity.go2w.tgi_logging import (
    paired_perturbations,
    paired_trajectory_response,
    wm_auxiliary_loss,
)


def test_per_joint_targets_and_full_range_compatibility():
    home = torch.tensor(DEFAULT_Q)
    limits = soft_limits(fraction=.95)
    control = MixedControlCfg(leg_action_mode="per_joint_offset")
    a = torch.stack((torch.zeros(16), torch.ones(16), -torch.ones(16)))
    scales = torch.tensor([.25, .60, .80] * 4)
    expected = home + a[:, :12] * scales
    torch.testing.assert_close(
        leg_position_target(a, control, home, limits, clamp_target=False), expected
    )
    torch.testing.assert_close(
        leg_position_target(a, control, home, limits), expected.clamp(limits[:, 0], limits[:, 1])
    )
    torch.testing.assert_close(wheel_velocity_target(a, control), a[:, 12:] * 15)
    for old in (MixedControlCfg(full_leg_target_range=True), MixedControlCfg(leg_action_mode="full_range")):
        expected = torch.stack((home, limits[:, 1], limits[:, 0]))
        torch.testing.assert_close(leg_position_target(a, old, home, limits), expected)
    interior = torch.zeros(16, requires_grad=True)
    leg_position_target(interior, control, home, limits).sum().backward()
    torch.testing.assert_close(interior.grad[:12], scales)
    effort = mixed_torque(home + 1, torch.full((16,), -100.0), a[1], control, home, limits)
    torch.testing.assert_close(effort, torch.tensor(control.leg_effort_limits + control.wheel_effort_limits))


def test_exploration_is_per_environment_and_clipped_once(monkeypatch):
    term = object.__new__(Go2WMixedAction)
    term._env = SimpleNamespace(num_envs=2, device="cpu")
    term.grounding = TerrainGroundingCfg(hip_noise=.10, thigh_noise=.15, calf_noise=.20)
    term.collection_noise_std = 1.0
    term.noise_multiplier = NoiseSchedule(enabled=True, decay_iterations=2).multiplier(1)
    term.reference_mask = None
    term._raw = torch.zeros(2, 16)
    term.noise_state = torch.zeros_like(term._raw)
    term.noise_scale = torch.tensor(term.grounding.noise_by_joint)
    term.noisy_unclipped = torch.zeros_like(term._raw)
    term.executed_raw = torch.zeros_like(term._raw)
    term._target = torch.zeros_like(term._raw)
    innovation = torch.tensor([[1.] * 16, [-1.] * 16])
    monkeypatch.setattr(torch, "randn_like", lambda _: innovation)
    nominal = torch.full((2, 16), .99)
    term.process_actions(nominal)
    state = math.sqrt(1 - .95**2) * innovation
    torch.testing.assert_close(term.noise_state, state)
    raw = nominal + .75 * state * term.noise_scale
    torch.testing.assert_close(term.noisy_unclipped, raw)
    torch.testing.assert_close(term._env.velocity_executed_action, raw.clamp(-1, 1))
    term.reset(torch.tensor([0]))
    torch.testing.assert_close(term.noise_state, torch.stack((torch.zeros(16), state[1])))
    term.collection_noise_std = 0.0
    term.process_actions(nominal)
    torch.testing.assert_close(term.executed_raw, nominal)


def make_replay():
    return ReplayBuffer(
        32, 3, "cpu", state_layout=LAYOUT, context_dim=0, goal_dim=3,
        command_metadata=True, terrain_metadata=True, domain_count=8, level_count=6,
        history_capacity=32, history_window=8,
        contact_sampling=(.50, .20, .125, .075, .10), severe_archive_capacity=16,
        extra_fields=REPLAY_FIELDS | SEVERE_REPLAY_FIELDS | {
            "traversal": (10, torch.float32), "target_id": ((), torch.long),
            "success_peak": ((), torch.float32),
        },
    )


def test_severe_replay_masks_wrap_and_sample_sources():
    replay = make_replay()
    for i in range(48):
        row = {name: torch.zeros_like(data[0]) for name, data in replay.data.items()}
        row["ep_step"][:] = torch.tensor([i % 16, i % 3, i % 16])
        row["target_id"][:] = torch.tensor([i // 16, i // 3, i // 16])
        row["command_domain"][:] = torch.tensor([4, 5, 6])
        row["terrain_level"][:] = torch.tensor([0, 2, 0])
        row["g"][:, 0] = .3
        row["command_mode"] = command_modes(row["g"])
        row["traversal"][:, 3] = -1
        row["traversal"][:, 8] = 1
        row["s1"][:, 0] = 1 + i
        row["a"][:, 0] = i / 48
        row["contact_valid"][:2] = True
        row["contact_valid"][1] = i != 5
        row["done"][:] = torch.tensor([i % 16 == 15, i % 3 == 2, i % 16 == 15])
        row["term"][:2] = row["done"][:2]
        row["traversal_success"][2] = i % 16 == 15
        row["contact_event"][2] = i >= 8
        row["nonwheel_collision"][:, 1] = row["term"]
        row["nonwheel_peak_n"][:] = row["term"].float() * 123
        replay.add(row)
        if i == 7:
            replay.sample_windows(40, 8)
            assert replay.last_contact_mix_counts == [40, 0, 0, 0, 0]
    bank = replay.severe_history
    data = {key: value[:bank.size] for key, value in bank.data.items()}
    lengths = data["mask"].sum(1).long()
    assert {1, 3, 8}.issuperset(lengths.tolist())
    assert {3, 8}.issubset(lengths.tolist())
    assert (data["nonwheel_collision"][..., 1].sum(1) == 1).all()
    assert not (data["nonwheel_collision"][..., 1] & ~data["contact_valid"]).any()
    assert not (data["done"][:, :-1] & data["mask"][:, 1:].bool()).any()
    assert not ((data["ep_step"].diff(dim=1) != 1) & data["mask"][:, 1:].bool()).any()
    assert not ((data["s1"][..., 0] == 6) & data["nonwheel_collision"][..., 1]).any()
    terminal_rows = data["nonwheel_collision"][..., 1]
    torch.testing.assert_close(data["a"][..., 0][terminal_rows] * 48 + 1, data["s1"][..., 0][terminal_rows])
    windows = replay.sample_windows(40, 8)
    assert replay.last_contact_mix_counts == [20, 8, 5, 3, 4]
    assert windows["nonwheel_collision"][-4:, :, 1].sum().item() == 4
    starts, history = replay.successful_actor_starts(4, 5)
    assert (starts["command_domain"] == 6).all()
    assert history["s"].shape[:2] == (4, 5)
    restored = make_replay()
    restored.load_state_dict(replay.state_dict())
    assert restored.severe_history.size == bank.size
    assert restored._severe_pending_rows == replay._severe_pending_rows


def test_weighted_severe_loss_and_missing_recall():
    predicted = torch.tensor([[[0., 0.], [0., 0.], [float("nan"), float("nan")]]], requires_grad=True)
    batch = {
        "mask": torch.tensor([[1., 1., 0.]]),
        "contact_valid": torch.ones(1, 3, dtype=torch.bool),
        "nonwheel_collision": torch.tensor([[[False, True], [False, False], [True, True]]]),
    }
    cfg = TerrainGroundingCfg(collision_loss=1.0, severe_pos_weight=5.0)
    loss, metrics = wm_auxiliary_loss({"nonwheel_collision": predicted}, batch, cfg)
    loss.backward()
    assert loss.isfinite()
    torch.testing.assert_close(
        predicted.grad, torch.tensor([[[.125, -.625], [.125, .125], [0., 0.]]])
    )
    assert metrics["nonwheel_collision_light_recall"] is None
    assert metrics["nonwheel_collision_severe_recall"] == 0
    assert metrics["severe_collision_label_fraction"] == .5
    assert collision_scores(torch.tensor([.05, .1]), torch.zeros(2))["recall"] is None
    assert collision_scores(torch.tensor([.3, .3]), torch.tensor([True, False]))["pr_auc"] == .5
    torch.testing.assert_close(prior_corrected(torch.tensor([.25]), .01, .25, 1.), torch.tensor([.01]))


@pytest.mark.parametrize("prediction_sign", [1.0, -1.0])
def test_linear_action_response_detects_reversal_and_low_signal(prediction_sign):
    horizon = 32
    nominal, direction = torch.zeros(2, 16), torch.zeros(2, 16)
    direction[:, 1] = 1
    plus, minus, span, valid = paired_perturbations(nominal, direction, .03)
    torch.testing.assert_close(span, torch.full((2,), .06))
    assert valid.all()
    nominal[:, 1] = .99
    assert not paired_perturbations(nominal, direction, .03)[-1].any()

    def linear(action, sign):
        zero = torch.zeros(2, horizon, 3)
        rot = torch.eye(3).expand(2, horizon, 3, 3)
        vel = zero.clone()
        vel[0, :, 1] = sign * action[0, 1] * torch.arange(1, horizon + 1)
        return zero, rot, vel, zero, zero, zero

    results = paired_trajectory_response(
        linear(plus, prediction_sign), linear(minus, prediction_sign),
        linear(plus, 1), linear(minus, 1), torch.ones(2, horizon, dtype=torch.bool),
        span=span, signal_floor=.01,
    )
    for h in (1, 8, 16, 32):
        assert results[f"h{h}_low_signal_count"] == 1
        assert results[f"h{h}_measured"][0, 1].item() == pytest.approx(h)
        assert results[f"h{h}_response_cosine"].item() == pytest.approx(prediction_sign)
        assert results[f"h{h}_response_norm_ratio"].item() == pytest.approx(1)
        assert bool(results[f"h{h}_axis_sign_match"][0, 1]) == (prediction_sign > 0)
