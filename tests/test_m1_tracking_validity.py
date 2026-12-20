"""Policy workspace and numerical boundaries in the native tracking pipeline."""
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from supermimic.sugarv2.command_latent import motor_coordinates
from supermimic.sugarv2.tracking_control import DEFAULT_MOTION, explored_motor, new_pd_actor
from supermimic.sugarv2.tracking_model_replay import TrackingReplay
from supermimic.sugarv2.tracking_model_learning import optimizer_step
from supermimic.sugarv2.tracking_validity import PhysicsMonitor
from supermimic.sugarv2.tracking_world_model import world_model_loss

from test_m1_supermimic_tracking import fixture, wm_batch


def realistic_spec():
    imagination, _ = fixture()
    spec = imagination.spec
    return replace(spec, motor_low=torch.tensor([-4., -4., -4., -9.] * 4 + [-4.] * 6),
                   motor_high=torch.tensor([4., 4., 4., 9.] * 4 + [4.] * 6),
                   motor_center=torch.tensor(DEFAULT_MOTION[:22]),
                   motor_scale=torch.tensor([5., 5., 5., 9.] * 4 + [8.] * 6))


def test_default_workspace_and_noisy_extreme_commands():
    spec = realistic_spec()
    actor = new_pd_actor(spec, "cpu")
    torch.testing.assert_close(actor.decoder.motion(torch.zeros(1, 23))[0], torch.tensor(DEFAULT_MOTION))
    raw = torch.randn(10000, 23) * 100
    raw[0] = torch.inf
    raw[1] = -torch.inf
    bank = SimpleNamespace(execution_spec=spec, reference_jaw=lambda *args: torch.full((len(raw), 1), .0275))
    center, scale = motor_coordinates(spec)
    for mode in (True, False):
        motor = explored_motor(actor, bank, raw, torch.randn_like(raw) * 50,
                               None, None, None, in_motion_units=mode)
        motion = center + scale * motor
        assert (motion[:, [2, 6]] < 0).all()
        assert (motion[:, [10, 14]] > 0).all()
        assert (motion[:, 21] >= 2.60 - 1e-6).all()
        torch.testing.assert_close(motion[:, -1], torch.full((len(raw),), .0275))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA action mapping parity")
def test_stance_mapping_inductor_and_cpu_gradient_agree():
    spec = realistic_spec()
    actor = new_pd_actor(spec, "cpu")
    raw = torch.linspace(-3., 3., 1024 * 23).reshape(1024, 23).requires_grad_()
    motion = actor.decoder.motion(raw)
    expected = torch.autograd.grad(motion.square().mean(), raw)[0]
    gpu = actor.cuda()
    fn = torch.compile(gpu.decoder.motion, fullgraph=True, dynamic=False)
    inputs = raw.detach().cuda().requires_grad_()
    compiled = fn(inputs)
    measured = torch.autograd.grad(compiled.square().mean(), inputs)[0]
    torch.testing.assert_close(compiled.cpu(), motion, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(measured.cpu(), expected, atol=1e-8, rtol=1e-5)


def test_native_bad_velocity_warning_is_lane_local():
    import mjbatch
    model = mujoco.MjModel.from_xml_string('<mujoco><option timestep=".005"/><worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>')
    pool = mjbatch.Batch(model, 2, num_threads=1, forward=True)
    time = pool.bind("time", np.float32)
    lane = SimpleNamespace(backend=SimpleNamespace(_pool=pool, _time_view=time), model=model, decimation=4)
    monitor = PhysicsMonitor(lane)
    qvel = pool.bind("qvel")
    pool.step(nstep=4)
    before = monitor.before()
    qvel[0, 0] = 1e20
    pool.step(nstep=4)
    warning, reset = monitor.after(before)
    assert warning.tolist() == [True, False]
    assert reset.tolist() == [True, False]


def test_finite_gradient_diagnostic_preserves_the_same_optimizer_update():
    parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
    control = torch.nn.Parameter(parameter.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=1e-3)
    baseline = torch.optim.Adam([control], lr=1e-3)
    parameter.grad = torch.tensor([2e6, -3e6])
    control.grad = parameter.grad.clone()
    captured = []
    norm = optimizer_step(optimizer, [parameter], .1,
                          diagnostic=lambda value: captured.append((value, parameter.grad.clone())))
    expected = optimizer_step(baseline, [control], .1)
    torch.testing.assert_close(parameter, control)
    torch.testing.assert_close(norm, expected)
    assert captured[0][0] > 1e6
    torch.testing.assert_close(captured[0][1], torch.tensor([2e6, -3e6]))


def test_nonfinite_norm_can_be_overflow_of_finite_gradients():
    parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
    parameter.grad = torch.tensor([1e30, -1e30])
    assert torch.isfinite(parameter.grad).all()
    assert torch.isfinite(parameter.grad.double().norm())
    optimizer = torch.optim.Adam([parameter], lr=1e-3)
    with pytest.raises(RuntimeError, match="non-finite"):
        optimizer_step(optimizer, [parameter])
    assert not optimizer.state
    torch.testing.assert_close(parameter.detach(), torch.tensor([1., 2.]))


def test_invalid_window_break_and_history_recovery():
    imagination, seed = fixture(rows=2)
    replay = TrackingReplay(20, 2, *motor_coordinates(imagination.spec), 0.0)
    row = {key: value for key, value in seed.items() if key != "history"}
    row |= {"next": seed["state"], "motor": seed["previous"], "next_contacts": seed["contacts"],
            "connected": torch.zeros(2, dtype=torch.bool), "done": torch.zeros(2, dtype=torch.bool),
            "timeout": torch.zeros(2, dtype=torch.bool), "switch": torch.zeros(2, dtype=torch.bool),
            "reward": torch.zeros(2)}
    for t in range(20):
        state = seed["state"].clone()
        state[:, 0] = t
        valid = torch.tensor([t != 10, True])
        if t == 10:
            state[0] = float("nan")
        replay.add(row | {"state": state, "physics_valid": valid, "event_valid": valid})
    candidates = replay.actor_candidates()
    assert candidates[candidates[:, 1] == 0].tolist() == [[9, 0]]
    batch, indices = replay.sample_world_model(1000, 8, torch.Generator().manual_seed(7), indices=True)
    found = (indices[:, 0] == 8) & (indices[:, 1] == 0)
    assert found.any()
    assert batch["valid"][found][0].tolist() == [True, True] + [False] * 6


def test_invalid_h8_nan_rows_produce_same_finite_gradient_as_removed_rows():
    imagination, seed = fixture()
    batch = {key: value.clone() for key, value in wm_batch(imagination, seed).items()}
    model = imagination.model.requires_grad_(True)
    clean = {key: value[:1].clone() for key, value in batch.items()}
    expected = world_model_loss(model, clean)
    gradient = torch.autograd.grad(sum(v.sum() for v in expected), tuple(model.parameters()))
    for key, value in batch.items():
        if value.is_floating_point():
            value[1:] = float("nan")
        else:
            value[1:] = False
    actual = world_model_loss(model, batch)
    measured = torch.autograd.grad(sum(v.sum() for v in actual), tuple(model.parameters()))
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for a, b in zip(gradient, measured):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_actual_collector_recovers_native_reset_and_excludes_statistics(tmp_path):
    from pathlib import Path
    from unittest.mock import patch
    from supermimic.sugarv2.command_latent import INPUT_CLIP, ObservationHistory, conditions
    from supermimic.sugarv2.command_latent_data import assets
    from supermimic.sugarv2.command_latent_rollout import balanced_layouts
    from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
    from supermimic.sugarv2.tracking_model_train import PhysicalTracking
    from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
    from supermimic.sugarv2.tracking_rsi import DifficultStarts
    from supermimic.sugarv2.tracking_world_model import TrackingWorldModel

    logs = Path("logs/m1_multiball")
    controller = logs / "ppo_b120.QMkruPLP/train/teacher_1300.pt"
    clean = logs / "student_bc.VE5O70DU/demos"
    if not (controller.exists() and clean.exists()):
        pytest.skip("Requires the audited local M1 assets")
    catalog = balanced_layouts(clean, "train", 1, 731)
    lane = assets(controller).open([Path(row["path"]) for row in catalog], tmp_path / "scene.xml",
                                   [0, 2], with_tables=False, evaluation=False)
    try:
        lane.bank.reference_gripper = True
        lane.reset(lane.rows, frame=torch.zeros_like(lane.rows), jitter=False)
        actor = new_pd_actor(lane.bank.execution_spec, "cpu")
        reward = ReferenceTrackingReward(lane)
        starts = DifficultStarts(lane, ObservationHistory(lane.count), reward, (0.3, 0.3, 0.4))
        args = SimpleNamespace(noise_si=[.045, 1.35, .045, 0.], noise_correlation=.95,
                               episode_limit=11100, output=tmp_path)
        physical = PhysicalTracking(lane, actor, reward, starts, args)
        replay = TrackingReplay(10, lane.count, *motor_coordinates(lane.bank.execution_spec), lane.floor)
        original = lane.io.step

        def inject(*args, **kwargs):
            lane.backend._qvel_view[0, 0] = 1e20
            return original(*args, **kwargs)

        def observations_at_clip_boundary(*args, **kwargs):
            obs, *remaining = conditions(*args, **kwargs)
            obs[:, 0] = actor.decoder.obs_center[0] + 12 * actor.decoder.obs_scale[0]
            obs[:, 1] = actor.decoder.obs_center[1] + 16 * actor.decoder.obs_scale[1]
            return obs, *remaining

        with (patch.object(lane.io, "step", inject),
              patch("supermimic.sugarv2.tracking_model_train.conditions", observations_at_clip_boundary)):
            pairs, _, _ = physical.collect(replay, torch.Generator().manual_seed(7))
        assert physical.last_metrics["observation_clip_threshold"] == INPUT_CLIP
        assert physical.last_metrics["observation_clip_fraction"][:2] == [0., 1.]
        assert replay.data["physics_valid"][0].tolist() == [False, True, True, True]
        assert physical.last_metrics["native_warning"] == 1
        assert lane.elapsed[0] == 0 and (lane.elapsed[1:] == 1).all()
        assert not physical.history.ready[0] and not physical.noise[0].any()
        model = TrackingWorldModel(lane.bank.execution_spec, lane.floor, TcpKinematics(lane, "cpu"))
        model.update_stats(*pairs)
        assert model.state_norm.count == model.delta_norm.count == 3
        model.update_stats(*(value[:0] for value in pairs))
        assert model.state_norm.count == model.delta_norm.count == 3
        assert (tmp_path / "first_invalid_physics.pt").exists()
    finally:
        lane.close()
