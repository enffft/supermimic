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


def test_teacher_critic_update_leaves_actor_for_imagination():
    from types import SimpleNamespace

    from supermimic.sugarv2.ball_teacher import update_from_rollout

    task = SimpleNamespace(device="cpu", normalize=torch.nn.Identity())
    actor = torch.nn.Linear(1, 1)
    critic = torch.nn.Linear(3, 1)
    torch.nn.init.zeros_(critic.weight)
    torch.nn.init.zeros_(critic.bias)
    actor_before = {key: value.clone() for key, value in actor.state_dict().items()}
    field = torch.ones(2, 2, 1)
    block = dict(state=field, goal=field, last=field, reward=torch.ones(2, 2),
                 value=torch.zeros(2, 2), done=torch.zeros(2, 2, dtype=torch.bool))
    update_from_rollout(task, actor, critic, torch.optim.AdamW(actor.parameters()),
                        torch.optim.AdamW(critic.parameters()), block, torch.zeros(2),
                        torch.ones(1), update_actor=False)

    assert critic.bias.item() > 0.
    for key, value in actor.state_dict().items():
        torch.testing.assert_close(value, actor_before[key], rtol=0., atol=0.)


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


def test_diagonal_reward_observes_both_wheels_and_requires_alternation():
    from supermimic.sugarv2.contact_gait import DiagonalTransitions, diagonal_support

    load = torch.tensor([[160., 0., 0., 160.], [0., 160., 160., 0.],
                         [80., 80., 80., 80.], [160., 0., 0., 0.]])
    score, confirmed = diagonal_support(load)
    assert confirmed.tolist() == [[True, False], [False, True], [False, False], [False, False]]
    torch.testing.assert_close(score[:2], torch.eye(2))
    transitions = DiagonalTransitions(2, "cpu", .02)
    active = torch.ones(2, dtype=torch.bool)
    for _ in range(12):
        _, swaps = transitions.update(confirmed[:2], active)
        assert not swaps.any()
    for _ in range(2):
        stable, swaps = transitions.update(confirmed[:2].flip(0), active)
        assert not stable.any() and not swaps.any()
    stable, swaps = transitions.update(confirmed[:2].flip(0), active)
    assert stable.all() and swaps.all()
    _, swaps = transitions.update(confirmed[:2].flip(0), active)
    assert not swaps.any()
    transitions.reset(active)
    assert (transitions.last_pair == -1).all() and not transitions.count.any()


def test_wbc_rsi_filters_interior_and_keeps_sampled_command_aligned():
    from types import SimpleNamespace

    from supermimic.sugarv2.prior_wbc import CommandSampler
    from supermimic.sugarv2.wbc_reset import WbcReset, diagonal_reference_frames

    n = 20
    contact = torch.ones(1, 12, 4, dtype=torch.bool)
    contact[:, 1:10, 1:3] = False
    twist = torch.tensor([.10, -.07, .17]).expand(1, 12, 3)
    clip, frame = diagonal_reference_frames(contact, twist)
    assert clip.tolist() == [0, 0, 0] and frame.tolist() == [4, 5, 6]
    prior = dict(contact_mask=contact, twist=twist,
                 root_pos_w=torch.tensor([2., -3., .43]).expand(1, 12, 3),
                 root_quat_w=torch.tensor([1., 0., 0., 0.]).expand(1, 12, 4),
                 root_lin_vel_w=torch.zeros(1, 12, 3), root_ang_vel_w=torch.zeros(1, 12, 3),
                 joint_pos=torch.zeros(1, 12, 22), joint_vel=torch.zeros(1, 12, 22))
    nominal = torch.tensor([.4, 0., .25])
    state_reset = WbcReset(prior, nominal, n, probability=1., seed=5,
                           balanced_tasks=True, use_pool=True)
    writes = {}
    robot = SimpleNamespace(
        find_joints=lambda names, preserve_order: (list(range(22)), names),
        write_root_state_to_sim=lambda root, ids: writes.update(root=root, ids=ids),
        write_joint_state_to_sim=lambda *args, **kwargs: None,
    )

    class Scene(dict):
        env_origins = torch.arange(n, dtype=torch.float32)[:, None] * torch.tensor([[.1, .2, 0.]])

    env = SimpleNamespace(num_envs=n, device="cpu", episode_length_buf=torch.zeros(n, dtype=torch.long),
                          scene=Scene(robot=robot))
    state_reset.reset(env, torch.arange(n))
    expected = state_reset.eligible
    torch.testing.assert_close(state_reset.kind, expected.long())
    torch.testing.assert_close(writes["root"][:, :2], env.scene.env_origins[expected, :2])
    assert state_reset.reset_counts.tolist() == [5, 15, 0]
    sampler = CommandSampler(env, nominal, nominal[None], prior, prior["joint_pos"],
                             seed=17, balanced_tasks=True, contact_gait=True, state_reset=state_reset)
    sampler.sample(torch.ones(n, dtype=torch.bool), 1.)
    command, _ = sampler.command()
    torch.testing.assert_close(command[expected, :3], twist[0, 0].expand_as(command[expected, :3]))
    torch.testing.assert_close(command[~expected, :3], torch.zeros(5, 3))
    assert not sampler.imitation.any()


def test_physical_reset_pool_checks_provenance(tmp_path):
    import json

    import numpy as np
    import pytest

    from supermimic.sugarv2.student import file_sha256
    from supermimic.sugarv2.wbc_reset import ROW_WIDTH, load_physical_states

    state = np.zeros((3, ROW_WIDTH), dtype=np.float32)
    state[:, 3] = 1.
    file = tmp_path / "states.npz"
    np.savez_compressed(file, states=state)
    manifest = dict(prior_sha256="audited", pool_sha256=file_sha256(file), states=len(state))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    pool, sha = load_physical_states(file, "audited", "cpu")
    torch.testing.assert_close(pool, torch.from_numpy(state))
    assert sha == manifest["pool_sha256"]
    with pytest.raises(ValueError, match="does not match"):
        load_physical_states(file, "different", "cpu")


def test_first_unload_and_new_support_keep_their_reward():
    from supermimic.sugarv2.contact_gait import DiagonalTransitions, diagonal_support

    gait = DiagonalTransitions(1, "cpu", .02)
    active = torch.ones(1, dtype=torch.bool)
    score, confirmed = diagonal_support(torch.tensor([[160., 120., 120., 160.],
                                                     [160., 100., 100., 160.]]))
    assert not confirmed.any()
    assert score[1, 0] > score[0, 0] > 0.
    for _ in range(60):
        gait.update(confirmed[:1], active)
    assert gait.age.item() == 0.
    torch.testing.assert_close(gait.support_score(score[:1]), score[:1].amax(dim=1))

    pair = torch.tensor([[True, False]])
    for _ in range(60):
        gait.update(pair, active)
    assert gait.last_pair.item() == 0
    torch.testing.assert_close(gait.support_score(torch.tensor([[1., .3]])), torch.tensor([.3]))
    gait.update(pair, ~active)
    assert gait.age.item() == 0. and gait.last_pair.item() == -1


def test_validation_excludes_post_fall_frames_and_ranks_falls_first():
    from supermimic.sugarv2.prior_wbc import mean_before_fall, validation_rank

    samples = torch.tensor([[[2.], [4.]], [[8.], [6.]], [[float("nan")], [10.]]])
    alive = torch.tensor([[True, True], [False, True], [False, True]])
    average = mean_before_fall(samples.unbind(0), alive.unbind(0), start_frame=1)
    torch.testing.assert_close(average, torch.tensor([[2.], [8.]]))
    assert validation_rank(dict(evaluation_falls=0, selection_score=2.)) < validation_rank(
        dict(evaluation_falls=1, selection_score=1.),
    )


def test_teacher_drop_requires_sustained_loss_after_grasp_and_allows_release():
    from supermimic.sugarv2.ball_teacher import DROP_FRAMES, count_ball_loss

    grasped = torch.tensor([True, True, False, True])
    contact = torch.zeros(4, dtype=torch.bool)
    release = torch.tensor([False, True, False, False])
    placed = torch.tensor([False, False, False, True])
    loss = torch.zeros(4, dtype=torch.long)
    for _ in range(DROP_FRAMES - 1):
        loss = count_ball_loss(loss, grasped, contact, release, placed)
    assert not (loss >= DROP_FRAMES).any()
    torch.testing.assert_close(count_ball_loss(loss, grasped, contact, release, placed),
                               torch.tensor([DROP_FRAMES, 0, 0, 0]))
    assert not count_ball_loss(loss, grasped, ~contact, release, placed).any()


def test_assisted_hold_only_detaches_after_sustained_opening():
    from supermimic.sugarv2.ball_teacher import ASSIST_OPENING_M, DROP_FRAMES, assisted_release

    held = torch.tensor([True, True, True, False])
    over_rim = torch.tensor([False, True, False, False])
    jaw = torch.tensor([ASSIST_OPENING_M + .001, ASSIST_OPENING_M + .001,
                        ASSIST_OPENING_M - .001, ASSIST_OPENING_M + .001])
    count, drop, release = assisted_release(torch.full((4,), DROP_FRAMES - 2), held, jaw, over_rim)
    assert not (drop | release).any()
    count, drop, release = assisted_release(count, held, jaw, over_rim)
    torch.testing.assert_close(count, torch.tensor([DROP_FRAMES, DROP_FRAMES, 0, 0]))
    torch.testing.assert_close(drop, torch.tensor([True, False, False, False]))
    torch.testing.assert_close(release, torch.tensor([False, True, False, False]))


def test_teacher_final_placement_requires_a_released_ball_supported_inside():
    from types import SimpleNamespace

    from supermimic.sugarv2.ball_teacher import TeacherTask

    task = TeacherTask.__new__(TeacherTask)
    task.basket = torch.tensor([0., -4., 0.])
    task.half = torch.tensor([.22, .17])
    task.radius, task.top, task.assist_eq = .0275, .18, 0
    task.basket_touched = torch.ones(6, dtype=torch.bool)
    positions = torch.tensor([[0., 0., .0425], [.20, 0., .0425], [0., 0., .0425],
                              [0., 0., .0425], [0., 0., .0425], [0., 0., .16]])

    def contacts(data):
        return SimpleNamespace(data=SimpleNamespace(found=torch.tensor(data)))

    env = SimpleNamespace(scene={
        "ball": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=positions + task.basket,
                                                     root_link_lin_vel_w=torch.ones_like(positions))),
        "basket_support": contacts([[1], [1], [0], [1], [1], [1]]),
        "grasp_contacts": contacts([[0, 0], [0, 0], [0, 0], [1, 0], [0, 0], [0, 0]]),
    }, sim=SimpleNamespace(data=SimpleNamespace(eq_active=torch.tensor([[False], [False], [False],
                                                                         [False], [True], [False]]))))
    torch.testing.assert_close(task.ball_in_basket(env), torch.tensor([True, False, False, False, False, False]))


def test_teacher_carry_credits_signed_progress_only_while_holding():
    from supermimic.sugarv2.ball_teacher import carry_terms

    BALL_AT_START = [2., 0., .2]
    before = torch.tensor([BALL_AT_START] * 5)
    ball = torch.tensor([[1.99, 0., .2], [2.01, 0., .2], [1.99, 0., .2],
                         [1.99, 0., .2], BALL_AT_START])
    held = torch.tensor([1., 1., 0., 1., 1.])
    required = torch.tensor([1., 1., 1., 0., 1.])
    displacement = before[:, :2].norm(dim=-1) - ball[:, :2].norm(dim=-1)
    reward, tracking_weight, progress = carry_terms(displacement, held, torch.ones(5), required, .02)
    torch.testing.assert_close(progress, torch.tensor([1., -1., 0., 0., 0.]))
    assert reward[0] > reward[4] > reward[1]
    assert tracking_weight[2] < tracking_weight[0]
    assert tracking_weight[3] == 1.



def test_teacher_carry_route_credits_required_retreat_and_ignores_post_release_path():
    from types import SimpleNamespace

    from supermimic.sugarv2.ball_teacher import TeacherTask, reference_travel_directions

    path = torch.tensor([[[1.00, 0.], [1.01, 0.], [1.02, 0.], [0., 0.]]])
    release = torch.tensor([3])
    directions = reference_travel_directions(path, release)
    torch.testing.assert_close(directions[0, 1], torch.tensor([1., 0.]))
    torch.testing.assert_close(reference_travel_directions(path * 0., release), torch.zeros_like(path))
    task = SimpleNamespace(carry_direction=directions, release_frame=release)
    previous_ball = torch.tensor([[1., 0., .2], [1., 0., .2]])
    ball = torch.tensor([[1.01, 0., .2], [.99, 0., .2]])
    distance = TeacherTask.carry_displacement(task, ball, previous_ball, ball[:, :2],
                                               previous_ball[:, :2], torch.tensor([0, 0]),
                                               torch.tensor([1, 3]))
    torch.testing.assert_close(distance, torch.tensor([.01, .01]))
