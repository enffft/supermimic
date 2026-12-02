"""CPU regressions for the Go2W action prior and PPO commands."""

import hashlib

import torch

from unisupermimic.tasks.velocity.go2w.apt_control import AptSampler, make_apt_env
from unisupermimic.tasks.velocity.go2w.apt_model import TorqueDecoder
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.contract import JOINTS, MODEL


def test_flat_sampler_covers_signed_axes_and_low_speed():
    cfg = load_config("apt_motion_prior").commands["velocity"].curriculum
    sampler = AptSampler(cfg, "cpu")
    flat = torch.zeros(4096, dtype=torch.long)
    command, mode, _, _ = sampler.sample(flat, flat)
    assert torch.equal(mode == 0, (command == 0).all(-1))
    assert (command[command != 0].abs() >= 0.01).all()
    single = (command != 0).sum(-1) == 1
    for axis in command[single].T:
        assert (axis >= 0.01).sum() > 400
        assert (axis <= -0.01).sum() > 400
        assert ((axis.abs() >= 0.01) & (axis.abs() < 0.03)).any()
    assert ((command != 0).sum(-1) == 2).any()
    assert ((command != 0).sum(-1) == 3).any()


def test_actual_and_imagined_actions_agree_and_prior_has_input_gradient(tmp_path):
    decoder = TorqueDecoder()
    bundle = tmp_path / "motion_prior_bundle.pt"
    torch.save(
        {
            "joint_names": JOINTS,
            "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            "latent_dim": 16,
            "latent_radius": 3.0,
            "torque_decoder": decoder.state_dict(),
            "tau_mean": torch.zeros(16),
            "tau_std": torch.ones(16),
            "stand_latent": torch.zeros(16),
        },
        bundle,
    )
    env = make_apt_env(load_config("apt_motion_prior"), bundle, 2)
    try:
        env.reset()
        env.set_collection_exploration(0.0)
        action = torch.full((2, 32), 0.1, requires_grad=True)
        term = env.action_manager.get_term("mixed")
        term.process_actions(action.detach())
        imagined = env.supermimic_mdp.effective_action(action)
        torch.testing.assert_close(imagined, env.velocity_executed_action)
        term.apply_actions()
        model = env.get_playback_model(0)
        native = [model.actuator(name).id for name in JOINTS]
        torch.testing.assert_close(term._entity.data.control_buffer[:, native], term.tensor_target)
        prior = env.supermimic_mdp.prior
        imagined[..., :16].square().sum().backward()
        assert action.grad[:, :16].abs().sum() > 0
        assert all(
            not parameter.requires_grad and parameter.grad is None
            for parameter in prior.parameters()
        )
    finally:
        env.close()
        env.backend.close()
