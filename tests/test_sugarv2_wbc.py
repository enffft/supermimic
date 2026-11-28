import torch

from supermimic.sugarv2.online import advantages
from supermimic.sugarv2.wbc import COMMAND_FIELDS, command_window, relative_tcp_velocity, spec_for_wbc


def test_tcp_relative_velocity_cancels_base_motion():
    root = torch.tensor([[1., 2., .4]])
    quat = torch.tensor([[1., 0., 0., 0.]])
    linear = torch.tensor([[.1, .2, 0.]])
    angular = torch.tensor([[0., 0., 1.]])
    tcp = root + torch.tensor([[.7, 0., .1]])
    inherited = linear + torch.cross(angular, tcp - root, dim=-1)
    relative = relative_tcp_velocity(root, quat, linear, angular, tcp, inherited)
    torch.testing.assert_close(relative, torch.zeros_like(relative))


def test_command_window_does_not_cross_clip_end():
    commands = torch.arange(3, dtype=torch.float32)[:, None].expand(-1, len(COMMAND_FIELDS))
    window = command_window(commands, torch.tensor([1]))
    torch.testing.assert_close(window.reshape(5, -1)[:, 0], torch.tensor([1., 2., 2., 2., 2.]))


def test_advantages_ignore_reset_state_for_terminated_step():
    rewards = torch.tensor([[1.], [4.]])
    done = torch.tensor([[True], [False]])
    result = advantages(rewards, torch.zeros_like(rewards), done, torch.tensor([10.]))
    torch.testing.assert_close(result, torch.tensor([[1.], [13.9]]))


def test_new_contract_contains_nominal_joint_positions():
    spec = spec_for_wbc()
    for name, default, (low, high) in zip(spec.joint_names, spec.default_joint_pos, spec.position_target_bounds):
        if name not in spec.wheel_joint_names:
            assert low < default < high
