"""Pure torch optimizer guard tests; no simulator or RSL-RL required."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from supermimic.push_elevator.contact_tracker.health import guarded_update


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def distribution_parameters(self, obs):
        mean = self.bias.expand_as(obs)
        return mean, torch.full_like(mean, 0.03)

    def get_kl_divergence(self, old, new):
        return torch.distributions.kl_divergence(
            torch.distributions.Normal(*old), torch.distributions.Normal(*new)
        ).sum(-1)


class FakeAlgorithm:
    def __init__(self, catastrophic=False):
        self.actor = Actor()
        self.critic = nn.Linear(1, 1)
        self.optimizer = torch.optim.Adam(
            [*self.actor.parameters(), *self.critic.parameters()], lr=1e-4
        )
        self.learning_rate = 1e-4
        self.storage = SimpleNamespace(clear=lambda: None)
        self.catastrophic = catastrophic

    def save(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load(self, state, _, strict):
        self.actor.load_state_dict(state["actor"], strict=strict)
        self.critic.load_state_dict(state["critic"], strict=strict)
        self.optimizer.load_state_dict(state["optimizer"])
        self.learning_rate = self.optimizer.param_groups[0]["lr"]

    def update(self):
        for _ in range(3):
            self.learning_rate = 0.01
            self.optimizer.param_groups[0]["lr"] = self.learning_rate
            self.optimizer.zero_grad()
            (-self.actor.bias.sum() + self.critic(torch.ones(1, 1)).sum()).backward()
            self.optimizer.step()
            if self.catastrophic:
                # Simulate a bad Adam step that is finite but destroys the policy.
                with torch.no_grad():
                    self.actor.bias.fill_(1.0)
        return {"value": 0.0}


def test_lr_is_capped_before_every_step():
    alg = FakeAlgorithm()
    probe = torch.zeros(8, 1)
    old = tuple(x.detach().clone() for x in alg.actor.distribution_parameters(probe))
    losses, stats = guarded_update(alg, probe, old, max_lr=1e-4, mean_limit=0.5, max_limit=10)
    assert losses is not None and stats["ppo/rejected_update"] == 0
    assert stats["ppo/attempted_minibatches"] == 3
    assert stats["ppo/actual_lr_max"] == 1e-4
    assert stats["ppo/scheduler_requested_lr_max"] == 0.01
    assert alg.learning_rate == alg.optimizer.param_groups[0]["lr"] == 1e-4


def test_finite_catastrophic_update_restores_both_models_and_adam():
    alg = FakeAlgorithm()
    probe = torch.zeros(8, 1)
    old = tuple(x.detach().clone() for x in alg.actor.distribution_parameters(probe))
    guarded_update(alg, probe, old, max_lr=1e-4, mean_limit=0.5, max_limit=10)
    old = tuple(x.detach().clone() for x in alg.actor.distribution_parameters(probe))
    saved = deepcopy(alg.save())
    alg.catastrophic = True
    losses, stats = guarded_update(alg, probe, old, max_lr=1e-4, mean_limit=0.5, max_limit=10)
    assert losses is None and stats["ppo/rejected_update"] == 1
    assert stats["ppo/attempted_minibatches"] == 2
    for model in ("actor", "critic"):
        for key, value in alg.save()[model].items():
            torch.testing.assert_close(value, saved[model][key], atol=0, rtol=0)
    for key, state in alg.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value, saved["optimizer"]["state"][key][name], atol=0, rtol=0
            )


def test_kl_components_match_native_gaussian():
    from supermimic.push_elevator.contact_tracker.health import kl_components

    old = (torch.randn(8, 12), torch.rand(8, 12) + 0.01)
    new = (torch.randn(8, 12), torch.rand(8, 12) + 0.01)
    mean, std = kl_components(old, new)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Normal(*old), torch.distributions.Normal(*new)
    ).sum(-1)
    torch.testing.assert_close(mean + std, expected)


def test_rewind_metrics_archives_newer_and_partial_records(tmp_path):
    from supermimic.push_elevator.ppo_climbing import rewind_metrics

    path = tmp_path / "metrics.jsonl"
    original = b'{"update": 1}\n{"update": 2}\n{"update": 3'
    path.write_bytes(original)
    rewind_metrics(tmp_path, 1)
    assert path.read_bytes() == b'{"update": 1}\n'
    assert next(tmp_path.glob("metrics.interrupted.*.jsonl")).read_bytes() == original


def test_rollout_stops_after_first_overflow(monkeypatch):
    import yaml

    pytest.importorskip("unilab")
    pytest.importorskip("rsl_rl")
    from rsl_rl.runners import OnPolicyRunner

    from supermimic.push_elevator.contact_tracker import ppo
    from supermimic.push_elevator.ppo_climbing import ClimbingVector

    cfg = yaml.safe_load(ppo.SETTINGS.read_text())
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco")
    try:
        vector = ClimbingVector(env)
        runner = OnPolicyRunner(vector, deepcopy(ppo.runner_config(vector, cfg)), device="cpu")
        original = vector.step
        calls = 0

        def overflow(actions):
            nonlocal calls
            calls += 1
            result = original(actions)
            env.overflow.fill_(1)
            return result

        monkeypatch.setattr(vector, "step", overflow)
        with pytest.raises(RuntimeError, match="buffer overflow"):
            ppo.update(vector, runner, 32)
        assert calls == 1
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_native_rejected_update_preserves_checkpoint_count_and_blocks_promotion(
    tmp_path, monkeypatch, backend
):
    import json
    from pathlib import Path

    pytest.importorskip("unilab")
    pytest.importorskip("rsl_rl")
    if backend == "mjwarp" and not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    from supermimic.push_elevator.contact_tracker import ppo

    args = SimpleNamespace(
        config=ppo.SETTINGS,
        envs=8,
        minutes=10,
        backend=backend,
        resume=None,
        checkpoint_interval_minutes=1,
        log_dir=tmp_path,
        updates=1,
    )
    ppo.train(args)
    original = ppo.read_checkpoint(tmp_path / "checkpoint_000001.pt")
    healthy = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[0])
    assert healthy["ppo/scheduler_requested_lr_max"] > healthy["ppo/actual_lr_max"]
    assert healthy["ppo/actual_lr_max"] <= 1e-4
    assert healthy["ppo/accepted_minibatches"] == 5
    guard = ppo.guarded_update

    def inject(alg, *args, **kwargs):
        def bad_step(*_):
            with torch.no_grad():
                alg.actor.mean_head.bias.fill_(10.0)

        hook = alg.optimizer.register_step_post_hook(bad_step)
        try:
            return guard(alg, *args, **kwargs)
        finally:
            hook.remove()

    monkeypatch.setattr(ppo, "guarded_update", inject)
    args.resume = Path(tmp_path / "checkpoint.pt")
    args.updates = 5
    ppo.train(args)
    restored = ppo.read_checkpoint(args.resume)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "stopped" and status["update"] == 1
    assert status["attempted_updates"] == 2
    assert restored["update"] == 1 and restored["attempted_updates"] == 2
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 1
    error = json.loads((tmp_path / "rejected_attempt_000002.json").read_text())
    assert error["ppo/rejected_update"] == 1 and error["ppo/accepted_minibatches"] == 0
    torch.testing.assert_close(restored["rsl"], original["rsl"], rtol=0, atol=0)
    monkeypatch.setattr(ppo, "guarded_update", guard)
    args.updates = 1
    ppo.train(args)
    final = ppo.read_checkpoint(args.resume)
    assert final["update"] == 2 and final["attempted_updates"] == 3
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 2


def test_native_rollout_probability_storage_and_finite_horizon_gae():
    from copy import deepcopy

    import pytest
    import yaml

    pytest.importorskip("unilab")
    pytest.importorskip("rsl_rl")
    from rsl_rl.runners import OnPolicyRunner

    from supermimic.push_elevator.contact_tracker import ppo
    from supermimic.push_elevator.ppo_climbing import ClimbingVector

    cfg = yaml.safe_load(ppo.SETTINGS.read_text())
    cfg["ppo"]["rollout_steps"] = 4
    env = ppo.build_env(cfg, num_envs=4, backend="mujoco")
    try:
        vector = ClimbingVector(env)
        runner = OnPolicyRunner(
            vector, deepcopy(ppo.runner_config(vector, cfg)), device=str(vector.device)
        )
        alg = runner.alg
        with torch.inference_mode():
            # Produce raw Gaussian samples whose physical targets are clipped.
            alg.actor.mean_head.bias.fill_(4.0)
            obs = vector.get_observations()
            originals = []
            for _ in range(4):
                before = obs.clone()
                actions = alg.act(obs)
                old = tuple(p.clone() for p in alg.actor.output_distribution_params)
                log_prob = torch.distributions.Normal(*old).log_prob(actions).sum(-1)
                originals.append((before, actions.clone(), log_prob.clone(), old))
                obs, reward, done, extra = vector.step(actions)
                assert extra["terminal"] is None
                alg.process_env_step(obs, reward, done, {})
            alg.compute_returns(obs)
            st = alg.storage
            assert (st.actions.abs() > 0.5).any()
            for i, (before, actions, log_prob, old) in enumerate(originals):
                for key in ppo.OBS_GROUPS["critic"]:
                    torch.testing.assert_close(st.observations[i][key], before[key], atol=0, rtol=0)
                torch.testing.assert_close(st.actions[i], actions, atol=0, rtol=0)
                torch.testing.assert_close(st.actions_log_prob[i].flatten(), log_prob)
                for a, b in zip(st.distribution_params, old, strict=True):
                    torch.testing.assert_close(a[i], b)
                new = alg.actor.distribution_parameters(st.observations[i])
                ratio = (
                    torch.distributions.Normal(*new).log_prob(actions).sum(-1) - log_prob
                ).exp()
                torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=1e-5)
            last = alg.critic(obs)
            gae = torch.zeros_like(last)
            returns = torch.zeros_like(st.returns)
            for i in reversed(range(4)):
                mask = 1 - st.dones[i].float()
                delta = st.rewards[i] + alg.gamma * mask * last - st.values[i]
                gae = delta + alg.gamma * alg.lam * mask * gae
                returns[i] = gae + st.values[i]
                last = st.values[i]
            torch.testing.assert_close(returns, st.returns)
            advantages = returns - st.values
            torch.testing.assert_close(
                (advantages - advantages.mean()) / (advantages.std() + 1e-8), st.advantages
            )
    finally:
        env.close()
