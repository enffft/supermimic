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


def test_sampled_standing_command_and_tcp_velocity():
    from supermimic.sugarv2.sampled_wbc import Sampler

    sampler = Sampler([.4, 0., .3], [[.45, .02, .28]], 2, "cpu", 4)
    sampler.reset(torch.ones(2, dtype=torch.bool), 1., force_motion=False)
    sampler.age[:] = .48
    start = sampler.command()
    sampler.age += .0001
    end = sampler.command()
    torch.testing.assert_close(start[:, :3], torch.zeros(2, 3))
    torch.testing.assert_close((end[:, 3:6] - start[:, 3:6]) / .0001,
                               start[:, 6:9], atol=.001, rtol=0.)


def test_sampled_targets_fit_compact_standing_workspace():
    import numpy as np

    from supermimic.sugarv2.sampled_wbc import STAND_HEIGHT, reachable_targets

    nominal, targets = reachable_targets(seed=42, count=24)
    assert np.linalg.norm(targets - nominal, axis=1).max() <= .115 + 1e-8
    assert (targets[:, 2] + STAND_HEIGHT >= .16).all()
    assert np.ptp(targets, axis=0).min() > .02


def test_ground_prior_has_shoulder_headroom_at_lift_height():
    import numpy as np

    from supermimic.sugarv2 import ground_wbc

    _, _, prior = ground_wbc.reachable_targets(seed=42, count=96, fit_prior=True)
    targets_world = np.array([[.72, 0., .035], [.72, 0., .140]])
    targets_body = ground_wbc.BASE_ROTATION.inv().apply(
        targets_world - (0., 0., ground_wbc.HEIGHT_REFERENCE),
    )
    command = torch.zeros((2, 9))
    command[:, 3:6] = torch.as_tensor(targets_body)
    shoulder_action = prior(command).tanh()[:, -5]
    assert -.94 < shoulder_action[1] < shoulder_action[0] - .2


def test_sampled_twist_uses_heading_xy_and_world_yaw():
    from supermimic.sugarv2.sampled_wbc import base_twist

    half_sqrt = 2. ** -.5
    quat = torch.tensor([[half_sqrt, 0., 0., half_sqrt]])
    result = base_twist(quat, torch.tensor([[.05, .2, .3]]), torch.tensor([[.4, .5, -.12]]))
    torch.testing.assert_close(result, torch.tensor([[.2, -.05, -.12]]))


def test_sampled_twist_reward_distinguishes_partial_response_from_standing():
    from supermimic.sugarv2.sampled_wbc import TWIST_SCALES, TWIST_WEIGHTS, twist_reward

    # The yaw target is +.20. Over- and underspeed with the same error cost the same.
    err = torch.tensor([[0., 0., yaw] for yaw in (0., -.10, -.20, -.40, .20, -.60)])
    scales = torch.tensor(TWIST_SCALES)
    weights = torch.tensor(TWIST_WEIGHTS)
    ideal, half_speed, stationary, wrong_direction, overspeed, larger_error = twist_reward(err, scales, weights)
    assert ideal > half_speed > stationary > wrong_direction > larger_error
    torch.testing.assert_close(stationary, overspeed)
    torch.testing.assert_close(wrong_direction - larger_error, weights[2] * .20 / scales[2])
    assert ideal - stationary > 1.


def test_multi_ball_teacher_transfer_keeps_reference_and_ball_features(tmp_path):
    from supermimic.sugarv2.ball_actor import Actor, initialize_multi_actor

    common, teacher_only = 48, 17
    torch.manual_seed(5)
    old = Actor(common + 9 + teacher_only, teacher=True, reference_residual=True)
    with torch.no_grad():
        old.net[-1].weight.normal_(std=.1)
    path = tmp_path / "teacher.pt"
    torch.save({"window": "local_full", "ball_count": 2, "teacher": True,
                "reference_residual": True, "actor": old.state_dict()}, path)
    new = Actor(common + 17 + teacher_only, teacher=True, reference_residual=True)
    initialize_multi_actor(new, path, ball_count=4)

    live, balls, placed, retreat, reference = (
        torch.randn(3, width) for width in (common, 6, 2, 1, teacher_only)
    )
    new_balls = torch.cat((balls, torch.randn_like(balls)), dim=1)
    new_placed = torch.cat((placed, torch.randn_like(placed)), dim=1)
    old_obs = torch.cat((live, balls, placed, retreat, reference), dim=1)
    new_obs = torch.cat((live, new_balls, new_placed, retreat, reference), dim=1)
    baseline = torch.zeros(3, 10)
    torch.testing.assert_close(new(new_obs, baseline), old(old_obs, baseline))


def test_prior_wbc_scores_signed_motion_over_standing_on_each_axis():
    from supermimic.sugarv2.prior_wbc import locomotion_reward

    commands = torch.diag(torch.tensor([.2, .07, .20]))
    commands = torch.cat((commands, -commands, torch.tensor([[.18, -.06, .18]])))
    stand = torch.zeros_like(commands)
    torch.testing.assert_close(locomotion_reward(stand, commands), torch.zeros(len(commands)))
    assert (locomotion_reward(commands, commands) > locomotion_reward(.5 * commands, commands)).all()
    assert (locomotion_reward(.5 * commands, commands) > 0.).all()
    assert (locomotion_reward(-commands, commands) < 0.).all()
    assert (locomotion_reward(commands, stand) < 0.).all()


def test_prior_wbc_balanced_tasks_isolate_base_and_tcp_commands():
    from types import SimpleNamespace

    from supermimic.sugarv2.prior_wbc import CommandSampler

    env = SimpleNamespace(num_envs=20, device="cpu", episode_length_buf=torch.zeros(20, dtype=torch.long))
    nominal = torch.tensor([.4, 0., .25])
    target = nominal + torch.tensor([.04, .03, -.04])
    prior = {"twist": torch.zeros(1, 2, 3)}
    labels = torch.zeros(1, 2, 22)
    sampler = CommandSampler(env, nominal, target[None], prior, labels, seed=13, balanced_tasks=True)
    sampler.sample(torch.ones(20, dtype=torch.bool), 1.)
    sampler.age.fill_(.6)
    commands, _ = sampler.command()
    base, arm, combined = sampler.task_masks.T
    assert (int(base.sum()), int(arm.sum()), int(combined.sum())) == (8, 5, 7)
    torch.testing.assert_close(commands[base, 3:6], nominal.expand(8, 3))
    torch.testing.assert_close(commands[base, 6:9], torch.zeros(8, 3))
    torch.testing.assert_close(commands[arm, :3], torch.zeros(5, 3))
    assert (commands[arm | combined, 6:9].norm(dim=1) > 0).all()
    assert (commands[combined, :3].norm(dim=1) > 0).all()
    assert not sampler.imitation[arm | combined].any()
