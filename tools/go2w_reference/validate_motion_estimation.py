"""CPU verification of the materialized V9 implementation."""
import argparse
import json
from pathlib import Path
import sys

import torch
from reference_source import aligned_source, TOOL_DIR


def validate(config_path, checkpoint=None, pretrain=None, original=None):
    from go2w_supermimic.core.motion_estimator import (
        MotionEstimator, MotionReplay, actor_features, compose, error_step, exp,
        horizontal_velocity, inverse, latest_frame, load_config, log,
    )
    from go2w_supermimic.core.policy import Actor, frame, push_history
    from go2w_supermimic.core.replay import Replay
    from go2w_supermimic.core.precision_optimization import mirror_observation, symmetry_samples, load_config as load_precision
    from go2w_supermimic.core.train import Learner, parser
    from go2w_supermimic.core.imagine import frozen, rollout
    from go2w_supermimic.core.training_accumulation import observation_noise
    from go2w_supermimic.core.terrain_world_model import _yaw_rate

    torch.manual_seed(2026)
    cfg = load_config(config_path)
    cfg["compile_estimator"] = False
    settings = cfg["motion_error"]
    dt = cfg["dt"]
    checks = {}

    def close(a, b, atol=1e-6):
        torch.testing.assert_close(a, b, rtol=0, atol=atol)

    zero = torch.zeros(1, 3)
    active = torch.ones(1, 1, dtype=torch.bool)
    cmd = torch.tensor([[.02, 0., 0.]])
    close(error_step(zero, zero, zero, zero, active, dt, settings), zero)
    close(error_step(zero, exp(cmd*dt), cmd, cmd, active, dt, settings), zero)
    error = zero
    for _ in range(1500):
        error = error_step(error, zero, cmd, cmd, active, dt, settings)
    alpha = torch.exp(torch.tensor(-dt/3))
    expected = cmd*dt*(1-alpha**1500)/(1-alpha)
    close(error, expected, atol=3e-6)
    checks["constant_bias_steady_error_m"] = error[0, 0].item()
    huge = torch.tensor([[1., 1., 1.]])
    clipped = error_step(huge, zero, cmd, cmd, active, dt, settings)
    close(clipped[:, :2].norm(dim=-1), torch.tensor([.1]))
    close(clipped[:, 2], torch.tensor([.2]))
    spin = torch.tensor([[0., 0., .7]])
    e = torch.tensor([[.06, .02, 0.]])
    # Same actual and commanded pure rotation: old translation rotates back.
    rotated = error_step(e, spin, spin/dt, spin/dt, active, dt, settings)
    close(rotated, compose(inverse(spin), compose(e*alpha, spin)))
    x = torch.tensor([[.13, -.07, .4], [.02, -.01, 0.]], requires_grad=True)
    close(log(exp(x)), x)
    close(compose(exp(x), inverse(exp(x))), torch.zeros_like(x))
    compose(exp(x), exp(x)).sum().backward()
    assert torch.isfinite(x.grad).all()
    close(error_step(e, zero, cmd, zero, active, dt, settings), zero)
    close(error_step(e, zero, zero, cmd, active, dt, settings), zero)
    # A changed current command cannot change the just-completed interval.
    close(error_step(e, zero, cmd, cmd, active, dt, settings),
          error_step(e, zero, cmd, torch.tensor([[.8, -.3, .5]]), active, dt, settings))
    # Analytic constant-attitude tilted-frame velocity and Euler yaw rate.
    r, p = .4, -.3
    cr, sr, cp, sp = torch.cos(torch.tensor(r)), torch.sin(torch.tensor(r)), torch.cos(torch.tensor(p)), torch.sin(torch.tensor(p))
    rotation = torch.tensor([[cp, sp*sr, sp*cr], [0., cr, -sr], [-sp, cp*sr, cp*cr]])
    state = torch.zeros(1, 38)
    state[:, 1:4] = rotation.T @ torch.tensor([0., 0., -1.])
    state[:, 4:7] = rotation.T @ torch.tensor([.4, -.2, .3])
    close(horizontal_velocity(state), torch.tensor([[.4, -.2]]))
    gyro = rotation.T @ torch.tensor([0., 0., .6])
    close(_yaw_rate(state[:, 1:4], gyro[None]), torch.tensor([.6]))
    checks["se2_and_time_alignment"] = "pass"

    estimator = MotionEstimator(cfg)
    physical = torch.zeros(2, 38)
    physical[:, 3] = -1.
    current = frame(physical, torch.zeros(2, 16), cmd.expand(2, 3), torch.zeros(2, 12),
                    actor_wheel_vel=True)
    reset = torch.ones(2, dtype=torch.bool)
    rec, delta, residual = estimator(current, estimator.initial(current), reset)
    assert rec.shape == (2, 74) and delta.shape == residual.shape == (2, 3)
    close(delta, torch.zeros_like(delta))
    close(residual, torch.zeros_like(residual))
    rec2, delta2, residual2 = estimator(current, rec, ~reset)
    midpoint = torch.cat(((rec[:, 64:66]+rec2[:, 64:66])*.5*dt, torch.zeros(2, 1)), -1)
    close(delta2, exp(midpoint))
    stopped = current.clone()
    stopped[:, -3:] = 0
    stop_rec, _, _ = estimator(stopped, rec2, ~reset)
    close(stop_rec[:, 67:70], torch.zeros(2, 3))
    assert not torch.equal(rec2[:, :64], stop_rec[:, :64])
    restart, _, _ = estimator(current, stop_rec, ~reset)
    close(restart[:, 67:70], torch.zeros(2, 3))
    partial, _, _ = estimator(current, rec, torch.tensor([True, False]))
    close(partial[0], rec[0])
    close(partial[1], rec2[1])
    hist = torch.zeros(2, 265)
    hist = push_history(hist, current, 5, actor_wheel_vel=True)
    close(latest_frame(hist), current)
    features = actor_features(hist, rec)
    close(mirror_observation(mirror_observation(features)), features)
    actor = Actor(5, (512, 256, 128), True, motion_estimation=True)
    assert actor(features).shape == (2, 16)
    lateral_command = torch.tensor([[0., .2, 0.], [0., 0., -.4]])
    symmetry, eligible = symmetry_samples(actor, features.detach(), lateral_command,
                                          torch.zeros(2, 5),
                                          load_precision(str(TOOL_DIR / "precision_optimization_config.json")))
    assert eligible.all()
    gradient = torch.autograd.grad(symmetry.mean(), tuple(actor.parameters()))
    assert all(torch.isfinite(g).all() for g in gradient)
    checks["symmetry_gradient_norm"] = sum(g.square().sum() for g in gradient).sqrt().item()
    assert checks["symmetry_gradient_norm"] > 0
    # Privileged state changes leave the blind observation and action invariant.
    altered = physical.clone()
    altered[:, 0] = 9.
    altered[:, 4:7] = 11.
    alt = frame(altered, torch.zeros(2, 16), cmd.expand(2, 3), torch.zeros(2, 12), actor_wheel_vel=True)
    close(alt, current)
    alt_rec, _, _ = estimator(alt, rec, ~reset)
    close(actor(actor_features(hist, rec2)), actor(actor_features(hist, alt_rec)))
    checks["blind_observation_mirror_reset"] = "pass"

    # Exercise ring wrap, episode masking, burn-in, and real sequence loss code.
    small = {**cfg, "burn_in": 3, "sequence_length": 5, "batch": 6}
    replay = Replay(10, 2, "cpu")
    motion = MotionReplay(replay, small)
    replay.motion = motion
    online = estimator.initial(current)
    for t in range(17):
        episode = torch.tensor([int(t >= 13), 0])
        ended = torch.tensor([t in (0, 13), t == 0])
        obs = current.clone()
        obs[:, 30:34] = .2
        label_v = torch.tensor([[.15, -.03], [.15, -.03]])
        label_delta = exp(torch.cat((label_v*dt, torch.zeros(2, 1)), -1))
        motion.add(obs, label_v, label_delta, zero.expand(2, 3), episode, ended, online, 0)
        with torch.no_grad():
            online, _, _ = estimator(obs, online, ended)
        replay.add(**{k: torch.zeros_like(v[0]) for k, v in replay.data.items()})
    indices, valid = motion.indices(torch.tensor([4, 4]), torch.tensor([0, 1]), 5)
    assert valid[0].tolist() == [False, False, False, True, True]
    assert valid[1].all()
    assert indices[1].tolist() == [0, 1, 2, 3, 4]
    assert motion.seed(estimator, torch.tensor([4, 4]), torch.tensor([0, 1])).shape == (2, 74)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=.003)
    losses = []
    head_gradients = {}
    for step in range(25):
        torch.manual_seed(100)
        terms = motion.loss(estimator)
        loss = (terms*terms.new_tensor(cfg["loss_weights"])).sum()
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        if step == 1:
            for name in ("gru", "velocity", "residual"):
                g = torch.cat([p.grad.flatten() for p in getattr(estimator, name).parameters()])
                assert torch.isfinite(g).all() and g.norm() > 0
                head_gradients[name] = g.norm().item()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    checks["synthetic_sequence_fit"] = {"initial_loss": losses[0], "final_loss": losses[-1],
                                         "head_gradient_norms": head_gradients}

    # Full H32 graph and micro-batch equivalence with the same noise draws.
    args = parser().parse_args(["--device", "cpu", "--motion-estimation-config", str(config_path),
                                "--actor-observe-wheel-velocity", "--actor-hidden", "512", "256", "128",
                                "--wm-hidden", "32", "32", "--critic-hidden", "32", "16",
                                "--horizon", "32", "--imag-micro-batch", "1",
                                "--critic-epochs", "1", "--critic-minibatches", "1"])
    learner = Learner(args)
    learner.estimator_step = learner.estimator
    hist = hist.clone()
    seed = dict(state=physical, previous=torch.zeros(2, 16), history=hist,
                command=cmd.expand(2, 3), context=torch.zeros(2, 7),
                bias=torch.zeros(2, 12), recurrent=rec.detach())
    constants = dict(kp=torch.ones(12)*20, kd=torch.ones(12), effort=torch.ones(12)*45,
                     default_q=torch.zeros(12), limits=torch.tensor([[-3., 3.]]).expand(12, 2))
    weights = dict(track_linear_velocity=1., track_angular_velocity=1., upright=.5,
                   leg_posture=-.01, standstill=-.01, action_rate_l2=-.01,
                   joint_torques_l2=-.0001, dof_pos_limits=-.1, terminated=-1.)
    draws = observation_noise(physical, 32, wheel_noise=True)
    def compute(part, noise):
        return rollout(learner.model, learner.actor, learner.target, part, constants, weights,
                       list(range(16)), horizon=32, noise_draws=noise, estimator=learner.estimator)[0]
    saved = {k: v.clone() for k, v in learner.estimator.state_dict().items()}
    with frozen(learner.model, learner.target, learner.estimator):
        full = compute(seed, draws)
        full_grad = torch.autograd.grad(full, tuple(learner.actor.parameters()))
        halves = []
        for i in range(2):
            loss = compute({k: v[i:i+1] for k, v in seed.items()}, tuple(v[:, i:i+1] for v in draws))
            halves.append(torch.autograd.grad(loss/2, tuple(learner.actor.parameters())))
        for g, a, b in zip(full_grad, *halves):
            torch.testing.assert_close(g, a+b, atol=1e-5, rtol=1e-4)
        action = learner.actor(features.detach())
        predicted, _ = learner.model(physical, action, seed["previous"], seed["context"])
        predicted_frame = frame(predicted, action, seed["command"], seed["bias"], actor_wheel_vel=True)
        next_rec, _, _ = learner.estimator(predicted_frame, rec.detach(), ~reset)
        derivative = torch.autograd.grad(next_rec[:, 64:70].sum(), action)[0]
        assert torch.isfinite(derivative).all() and derivative.norm() > 0
    actor_loss, critic_loss = learner.improve(seed, constants, weights, list(range(16)), dt)
    assert actor_loss is not None and critic_loss is not None
    for k, v in learner.estimator.state_dict().items():
        close(v, saved[k], atol=0)
    checks["h32"] = {"loss": float(full.detach()), "actor_loss": float(actor_loss),
                     "critic_loss": float(critic_loss), "action_to_estimator_gradient_norm": derivative.norm().item(),
                     "microbatch_gradient_equivalence": True, "estimator_weights_unchanged": True}
    if checkpoint:
        from go2w_supermimic.core.policy import StatefulActor
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        a, b = StatefulActor(ckpt, "cpu"), StatefulActor(ckpt, "cpu")
        with torch.no_grad():
            for t in range(8):
                close(a(hist), b(hist), atol=0)
                if t == 3:
                    a.reset(torch.tensor([True, False]))
                    b.reset(torch.tensor([True, False]))
        checks["checkpoint_recurrent_reload"] = "pass"
    if pretrain and original:
        trained = torch.load(pretrain, map_location="cpu", weights_only=True)
        source = torch.load(original, map_location="cpu", weights_only=True)
        for k, v in trained["actor"].items():
            close(v, source["actor"][k], atol=0)
        assert trained["optimizer_steps"] == {"world_model": 0, "actor": 0, "critic": 0}
        assert trained["motion_estimator_updates"] > 0
        checks["legacy_145k_actor_and_normalizer_frozen"] = "pass"
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pretrain", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = TOOL_DIR / "motion_estimation_config.json"
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_optimization_config.json",
                        motion_estimation_config=config) as source:
        sys.path.insert(0, str(source))
        results = validate(config, args.checkpoint, args.pretrain, args.original)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
