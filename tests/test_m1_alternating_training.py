import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.sugarv2.dynamic_ppo import PPOConfig, sample_action
from supermimic.sugarv2.tracking_ppo import KLConfig, surrogate, update_tracking
from supermimic.sugarv2.tracking_rsi import DifficultStarts


def test_ppo_surrogate_clips_only_the_active_branch():
    log_ratio = torch.tensor([-14., 14., -14., 14.], requires_grad=True)
    advantage = torch.tensor([1., -1., -1., 1.])
    loss = surrogate(log_ratio, advantage, .2)
    expected = -torch.minimum(log_ratio.double().exp() * advantage,
                              log_ratio.double().exp().clamp(.8, 1.2) * advantage).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert log_ratio.grad[0] < 0
    assert log_ratio.grad[1] > 0
    assert not log_ratio.grad[2:].any()


def test_rejected_first_ppo_step_restores_parameters_and_adam_moments():
    torch.manual_seed(70)
    actor = torch.nn.Linear(5, 23)
    critic = torch.nn.Linear(2, 1)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=.03)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=.03)
    shape = (3, 4)
    x, input_value = torch.randn(*shape, 5), torch.randn(*shape, 2)
    actor(x).sum().backward()
    actor_opt.step()
    opt_start = copy.deepcopy(actor_opt.state_dict()["state"])
    saved = copy.deepcopy(actor.state_dict())
    critic_saved = copy.deepcopy(critic.state_dict())
    rng = torch.Generator().manual_seed(17)
    std = torch.full((23,), .02)
    with torch.no_grad():
        mean = actor(x)
        raw, logp = sample_action(mean, std, rng)
        values = critic(input_value).squeeze(-1)
    block = {"ppo": (x, input_value, raw, logp), "reward": torch.arange(12.).reshape(shape),
             "value": values, "done": torch.zeros(shape, dtype=torch.bool)}
    config = replace(PPOConfig(), envs=4, rollout_steps=3, epochs=1, minibatches=2, actor_learning_rate=.03)
    result = update_tracking(
        actor, critic, actor_opt, critic_opt, block, torch.zeros(4),
        config, KLConfig(1e-10, 2e-10, retries=1), torch.device("cpu"), rng, std=std, old_mean=mean,
    )
    assert result["accepted"] == 0 and result["rejected"] == 2
    assert result["trace"][0]["statistics"]["kl"] > 1
    assert result["kl"] < 1e-10
    assert result["lr"] is None
    assert [trial["lr"] for trial in result["trace"]] == pytest.approx([.03, .015])
    assert actor_opt.param_groups[0]["lr"] == pytest.approx(.03)
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, saved[name], atol=0, rtol=0)
    for index, values in actor_opt.state_dict()["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, opt_start[index][name], atol=0, rtol=0)
    assert any(not torch.equal(before, critic.state_dict()[name]) for name, before in critic_saved.items())


def test_failure_backtracks_without_crossing_references_or_counting_wait_twice():
    lane = SimpleNamespace(count=3, bank=SimpleNamespace(length=torch.tensor([160, 101])))
    sampler = DifficultStarts(lane, None, None, (.3, .3, .4))
    sampler.visits.fill_(10)
    previous = sampler.visits.clone()
    sampler.observe(torch.tensor([0, 1, 0]), torch.tensor([0, 50, 55]), torch.ones(3))
    sampler.observe(torch.tensor([0, 1, 0]), torch.tensor([5, 50, 56]), torch.ones(3))
    assert (sampler.visits - previous).tolist() == [1, 1, 0, 0, 0, 1, 0]
    # Failure in bin two raises it and the previous two bins only.
    _, before = sampler.weights()
    sampler.fail(torch.tensor([1]), torch.tensor([100]))
    change = (sampler.weights()[1] - before).numpy()
    np.testing.assert_allclose(change[:4], 0.)
    np.testing.assert_allclose(change[4:] / change[6], [.64, .8, 1.], rtol=1e-6)
    # Failure in the first bin never reaches the preceding reference.
    _, before = sampler.weights()
    sampler.fail(torch.tensor([1]), torch.tensor([15]))
    np.testing.assert_allclose((sampler.weights()[1] - before)[:4], 0.)


def test_recoverability_requires_persistent_motion_away_from_nearby_reference():
    from supermimic.sugarv2.ball_teacher import BALL
    from supermimic.sugarv2.dynamic_reference import FRAME_SIZE, REF_TCP
    from supermimic.sugarv2.tracking_rsi import Recoverability, RecoveryConfig

    class Bank:
        events = torch.tensor([[[100, 112, 135, 190, 225, 250]]])
        basket_turn_ends = torch.tensor([[160]])
        scene = torch.tensor([[[.3, 0., .1]]])
        release_points = torch.tensor([[[.5, .4, .6]]])

        def at(self, clip, frame):
            ref = torch.zeros(len(frame), FRAME_SIZE)
            ref[:, 3] = 1
            ref[:, REF_TCP.start:REF_TCP.start + 3] = self.scene[0, 0]
            return ref

        def target(self, clip, gate):
            return torch.zeros_like(clip)

        def task_target(self, state, clip, gate):
            return state[:, BALL], torch.zeros(len(state), 1)

    workspace = SimpleNamespace(distance=lambda points: points.new_ones(points.shape[:-1]))
    detector = Recoverability(3, workspace, RecoveryConfig(steps=3, worsening_m=.04))
    clip = torch.zeros(3, dtype=torch.long)
    gate = torch.zeros(3, 10, dtype=torch.long)
    previous = torch.zeros(3, 79)
    previous[:, 3:7] = torch.tensor([.7, 0, 0, .71414284])
    previous[:, BALL] = torch.tensor([.3, 0., .1])
    previous[:, 0], previous[:, 7] = -.6, -1.
    state = previous.clone()
    waiting = torch.tensor([False, True, False])
    for step in range(3):
        state[:, 0] -= .02
        # Lane 2 is moving back towards the target.
        state[2, 0] = previous[2, 0] + .02
        result = detector.observe(Bank(), previous, state, clip, torch.full_like(clip, 50 + step),
                                  gate, waiting, torch.zeros_like(waiting))
        previous.copy_(state)
        if step < 2:
            assert not result.any()
    assert result.tolist() == [True, False, False]
    assert detector.first.tolist() == [50, -1, -1]
    detector.reset(torch.tensor([0]))
    assert detector.first[0] == -1


def test_dynamics_rejects_closed_loop_regression_and_restores_adam_state():
    from supermimic.sugarv2.dynamic_execution import ExecutionSpec
    from supermimic.sugarv2.learned_dynamics import DynamicsNetwork
    from supermimic.sugarv2.tracking_dynamics import DynamicsUpdate, update_dynamics

    torch.manual_seed(25)
    kp = torch.tensor([250.] * 12 + [32.] * 6)
    model = DynamicsNetwork(1, torch.zeros(51), torch.ones(51), torch.full((18,), .05), kp)
    spec = ExecutionSpec(torch.zeros(22), torch.ones(22), -torch.ones(22), torch.ones(22), kp,
                         torch.ones(23), torch.ones(18))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    obs = torch.randn(16, 51)
    target = torch.zeros(16, 18)
    model(obs[:, None]).square().mean().backward()
    opt.step()
    model.eval().requires_grad_(False)
    start = copy.deepcopy(model.state_dict())
    moments = copy.deepcopy(opt.state_dict()["state"])
    data = (obs, target)
    replay = SimpleNamespace(history_val=data, online=lambda _, n: tuple(x[:n] for x in data),
                             historical=SimpleNamespace(draw=lambda n, _, rng: tuple(x[:n] for x in data)),
                             rng=np.random.default_rng(731))
    checks = iter([0, 1, 1, 0, 1, 1])

    def paired(_):
        return {"falls": next(checks), "drops": 0, "lifts": 0, "success": 0, "xy_rmse": 0., "tcp_rmse": 0.}

    for _ in range(2):
        report = update_dynamics(model, opt, replay, (obs, torch.zeros(16, 23)), spec,
                                 DynamicsUpdate(batch=16, updates=1), torch.device("cpu"), paired)
        assert report["attempts"] == 2 and not report["accepted"]
        assert all("paired_after" in trial for trial in report["trials"])
        assert [trial["lr"] for trial in report["trials"]] == pytest.approx([1e-5, 5e-6])
        assert all(trial["online"] == 4 and trial["online_fraction"] == .25 for trial in report["trials"])
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-5)
    assert not any(x.requires_grad for x in model.parameters())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, start[key], rtol=0, atol=0)
    for i, values in opt.state_dict()["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(value, moments[i][key], rtol=0, atol=0)


def test_formal_cli_defaults_budget_and_explicit_pilot_cap():
    from scripts.m1_alternating_training import parse_args
    from supermimic.sugarv2.tracking_train import training_stop_reason

    base = ["train", "--controller", "controller", "--dynamics", "dynamics", "--clean", "clean",
            "--output", "output", "--snapshots", "snapshots", "--labels", "labels"]
    args = parse_args(base)
    assert (args.envs, args.rollout_steps, args.epochs, args.minibatches) == (1024, 64, 3, 8)
    assert (args.actor_lr, args.dynamics_lr, args.online_fraction, args.aux_weight) == (8e-6, 2e-5, .25, 12.)
    assert args.max_minutes == 180 and not args.early_termination
    assert not training_stop_reason(args, 64, 4_194_304, 10_799)
    assert training_stop_reason(args, 64, 4_194_304, 10_800) == "wall_clock_budget"
    assert parse_args(base + ["--max-steps", "50000000"]).max_steps == 50_000_000
    assert parse_args(base + ["--pilot"]).blocks == 4
    with pytest.raises(SystemExit):
        parse_args(base + ["--pilot", "--blocks", "100"])


def test_motion_supervision_uses_equal_weight_physical_action_groups():
    from supermimic.sugarv2.command_latent import ACTION_GROUPS
    from supermimic.sugarv2.tracking_train import motion_imitation_loss

    target = torch.zeros(4, 23)
    for channels, physical_unit in zip(ACTION_GROUPS.values(), (.1, 1.5, .1, .005), strict=True):
        motion = torch.zeros_like(target)
        motion[:, channels] = physical_unit
        assert motion_imitation_loss(motion, target).item() == pytest.approx(.125)


def test_checkpoint_pair_is_atomic_and_only_three_full_generations_remain(tmp_path):
    from supermimic.sugarv2.command_latent_data import digest
    from supermimic.sugarv2.tracking_checkpoint import TrackingCheckpoints, read_checkpoint

    checkpoints = TrackingCheckpoints(tmp_path)
    marker = checkpoints.directory / "manual.pt"
    marker.write_text("manual")
    for i in range(1, 6):
        pair = {
            "teacher": {"identity": {"dynamics": "initial"}, "block": i, "actor": {"x": torch.tensor(i)}},
            "dynamics": {"state": {"x": torch.tensor(i)}},
        }
        checkpoints.save(i, {"blocks": i, "steps": i*64}, pair, lambda: 15.0)
        if i in (1, 5):
            checkpoints.best(pair)
        if i == 1:
            checkpoints.milestone(64, pair)
    assert len(list(checkpoints.directory.glob("block_*"))) == 3
    assert read_checkpoint(tmp_path / "latest")["elapsed_s"] == 15
    assert read_checkpoint(tmp_path / "latest")["blocks"] == 5
    assert marker.read_text() == "manual"
    assert (tmp_path / "steps_64/teacher.pt").is_file()
    for name in ("latest", "best", "steps_64"):
        actor = torch.load(tmp_path / name / "teacher.pt", weights_only=True)
        dynamics = tmp_path / name / "dynamics.pt"
        assert actor["identity"]["dynamics"] == digest(dynamics)
        assert actor["block"] == int(torch.load(dynamics, weights_only=True)["state"]["x"])


def test_rsi_packed_online_storage_restores_without_copying_seed_rows():
    lane = SimpleNamespace(count=2, bank=SimpleNamespace(
        length=torch.tensor([120, 75]), ball_count=torch.tensor([1, 2]),
    ))
    data = {"reference": torch.tensor([0, 1]), "frame": torch.tensor([10, 25]), "marker": torch.tensor([7., 9.])}
    stages = torch.tensor([0, 1])
    first = DifficultStarts(lane, None, None, (.3, .3, .4), capacity=2)
    first.add(data, stages, old=True)
    first.add(data | {"marker": torch.tensor([11., 13.])}, stages)
    first.add(data | {"marker": torch.tensor([12., 14.])}, stages)
    first.fail(data["reference"], data["frame"])
    first.refresh_distribution()
    saved = first.state_dict()
    second = DifficultStarts(lane, None, None, (.3, .3, .4), capacity=2)
    second.add(data, stages, old=True)
    second.load_state_dict(saved)
    assert second.pool == first.pool
    assert second.online_length == 2
    assert second.online_shards[0]["marker"][:2].tolist() == [12., 14.]
    assert "seed_shards" not in saved
    torch.testing.assert_close(second.failures, first.failures)
    for group, (keys, probabilities) in second.distribution.items():
        torch.testing.assert_close(keys, first.distribution[group][0])
        torch.testing.assert_close(probabilities, first.distribution[group][1])
