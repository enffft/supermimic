"""CPU checks for effective batches, BPTT and the M1 actuator/replay contracts."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation
from torch import nn

from supermimic.kinematics.rotations import quat_apply, quat_from_yaw, quat_mul
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, CONTACT, TCP, WHEELS, Q
from supermimic.sugarv2.dynamic_actions import (
    action_definition,
    action_report,
    incompatibility,
    initialize_jaw_residual,
)
from supermimic.sugarv2.dynamic_control import (
    TaskConfig,
    heading_velocity,
    jaw_slide,
    root_pose_errors,
)
from supermimic.sugarv2.dynamic_exploration import ExplorationNoise, exploration_metrics
from supermimic.sugarv2.dynamic_learning import (
    ActorConfig,
    CriticConfig,
    ExplorationConfig,
    Replay,
    ReplaySchedule,
    TrainingConfig,
    actor_update,
    critic_features,
    fit_critic,
    gae,
    imagine_rollout,
    model_errors,
    model_update,
    rollout_model,
    validate_model,
    value_limit,
)
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    ASSIST_OPEN,
    ATTACHED,
    COMMAND,
    DYNAMIC_SIZE,
    FRAME_SIZE,
    GATE_SIZE,
    GRASP_END,
    HOLD,
    JOINTS,
    PLACE,
    POSITION_JOINTS,
    REF_BALL,
    REF_TCP,
    RELEASED,
    SETTLE,
    TCP_VEL,
    TOOL,
    VELOCITIES,
    WAIT,
    CommandTeacher,
    MotionBank,
    Reference,
    SingleBallWorldModel,
    soft_fall,
)
from supermimic.sugarv2.dynamic_train import (
    INTERACTION_REWARD_VERSION,
    LEGACY,
    LEGACY_REWARD_VERSION,
    REWARD_VERSION,
    SCHEMA,
    STABILITY_REWARD_VERSION,
    WM_ACTION_NORMALIZATION,
    WM_REPRESENTATION,
    checkpoint,
    policy_contract,
    real_critic_data,
    resolve_training_config,
)
from supermimic.sugarv2.dynamic_wheels import (
    LEG_INDICES,
    WHEEL_LINKS,
    wheel_contact_kinematics,
    wheel_position_fk,
    wheel_soft_contact,
    wheel_tread,
)
from tools.ball_collection.robot_description import robot_description
from tools.motion_generation.m1_kinematics import URDFModel


@pytest.fixture
def reference():
    num = 256
    frames = np.zeros((num, FRAME_SIZE), np.float32)
    frames[:, 2:4] = [.43, 1.]
    frames[:, REF_TCP.start + 3] = 1.
    frames[:, JOINTS.stop - 2:JOINTS.stop] = .05
    record = dict(id="alignment", grasp_center_tool_m=[0., 0., .134], scene=dict(
        basket_pose=[0., 0., 0., 1., 0., 0., 0.], floor_height=0.,
        basket_inner_size=[.45, .35], basket_height=.18, basket_thickness=.015, ball_mass=.05,
        balls=[dict(radius=.0275, position=[2., 0., .0275]), dict(radius=.0275, position=[1., 0., .0275])],
    ))
    return Reference(Path("."), record, frames, np.array([[10, 12, 15, 25, 30, 40], [50, 52, 55, 65, 70, 80]]),
                     np.array([1, 0]), np.array([[0., 0., .34], [.1, 0., .34]]))


@pytest.fixture
def bank(reference):
    return MotionBank([reference], [0.] * 22, [1.] * 22, "cpu")


def starting_batch(size):
    state = torch.zeros(size, DYNAMIC_SIZE)
    state[:, 2:4] = torch.tensor([.43, 1.])
    state[:, TOOL.start] = 1.
    state[:, BALL] = torch.tensor([1., 0., .0275])
    state[:, TCP] = torch.tensor([.25, .0, .35])
    return (state, torch.zeros(size, 23), torch.zeros(size, dtype=torch.long),
            torch.zeros(size, dtype=torch.long), torch.zeros(size, GATE_SIZE, dtype=torch.long))


def test_birth_pose_and_action_envelope(reference, tmp_path):
    # Minimal sensor-independent model using the same actuator ordering.
    joints = "".join(f'<body><joint name="robot/{name}" range="-2 2"/><geom size=".01"/></body>' for name in M1_JOINTS)
    drives = "".join(f'<motor joint="robot/{name}"/>' for name in M1_JOINTS)
    scene = tmp_path / "robot.xml"
    scene.write_text(f'<mujoco><compiler angle="radian"/><worldbody>{joints}</worldbody><actuator>{drives}</actuator></mujoco>')
    mujoco.MjModel.from_xml_path(str(scene))
    for joint in POSITION_JOINTS:
        reference.frames[:, JOINTS.start + joint] = .5
        reference.frames[1:, JOINTS.start + joint] = 1.4
    meta = action_definition([reference], scene)
    report = action_report([reference], meta)
    assert np.allclose(np.asarray(meta["action_default_position"])[list(POSITION_JOINTS)], .5)
    assert np.allclose(np.asarray(meta["action_default_position"])[list(WHEELS)], 0.)
    assert all(row["coverage"] == 1 and row["old_default"] != row["q_default"] for row in report["joints"])
    assert report["zero_jaw_m"] == .025
    frames = reference.frames.copy()
    frames[-1, JOINTS.start] = 1.9
    new_ref = replace(reference, frames=frames)
    assert "position action envelope" in incompatibility(new_ref, meta)
    frames[0, JOINTS.start] = .9
    with pytest.raises(ValueError, match="Birth poses differ"):
        action_definition([reference, new_ref], scene)


def test_replay_ratio_fractional_and_official_budget():
    fractional = ReplaySchedule(10, 1.5)
    completed = 0
    for _ in range(10):
        fractional.add(3)
        while fractional.credit >= 1.:
            fractional.consume()
            completed += 1
    assert completed == 4
    assert fractional.credit == pytest.approx(.5)
    official = ReplaySchedule(10 * 2048 * 8, 16)
    for _ in range(5):
        official.add(2048 * 24)
    assert official.credit == pytest.approx(24.)


def test_replay_wrap_and_masks():
    replay = Replay(6, 1, "cpu")
    def block(start):
        data = {key: torch.zeros(3, 2) for key in replay.FIELDS}
        data["state"][:] = torch.arange(start, start + 3)[:, None]
        data["model_valid"] = torch.ones(3, 2, dtype=torch.bool)
        data["done"] = torch.zeros_like(data["model_valid"])
        data["target_switch"] = torch.zeros_like(data["done"])
        return data
    replay.append(block(0))
    middle = block(3)
    middle["done"][2, 0] = True
    middle["model_valid"][1, 1] = False
    middle["target_switch"][1, 1] = True
    replay.append(middle)
    replay.append(block(6))
    assert set(replay.starts(100)[0].tolist()) == set(range(3, 9))
    assert replay.nbytes > 0
    assert replay.indices(10)[1].eq(0).all()
    assert replay.indices(10, validation=True)[1].eq(1).all()
    replay.indices = lambda *args, **kwargs: (torch.tensor([3, 3]), torch.tensor([0, 1]))
    _, _, _, mask = replay.windows(2, 5)
    assert mask[:, 0].tolist() == [True, True, True, False, False]
    assert mask[:, 1].tolist() == [True, False, False, False, False]


def test_eight_autoregressive_steps_and_quaternion_sign(bank):
    class Integrator(nn.Module):
        def forward(self, bank, state, action):
            return state + action
    actions = torch.ones(8, 1, 2, requires_grad=True)
    prediction = rollout_model(bank, Integrator(), torch.zeros(1, 2), actions)
    assert prediction[:, 0, 0].tolist() == list(range(1, 9))
    last_step_gradient = torch.autograd.grad(prediction[-1].sum(), actions)[0]
    assert last_step_gradient.eq(1.).all()
    state = starting_batch(2)[0]
    flipped = state.clone()
    flipped[:, 3:7] *= -1
    flipped[:, TOOL] *= -1
    assert model_errors(state, flipped).eq(0.).all()


def test_model_equivariance_and_initial_wheel_positions(bank):
    torch.manual_seed(11)
    model = SingleBallWorldModel((12, 12), canonical=True)
    with torch.no_grad():
        model.dynamics.mlp.net[-1].weight.normal_(std=.2)
    state, actions, *_ = starting_batch(2)
    yaw = quat_from_yaw(torch.tensor([.6, -1.4]))
    shift = torch.tensor([3., -2., 0.])
    def transform(value):
        result = value.clone()
        for key in (slice(0, 3), TCP, BALL):
            result[:, key] = quat_apply(yaw, value[:, key]) + shift
        for key in (slice(3, 7), TOOL):
            result[:, key] = quat_mul(yaw, value[:, key])
        for key in (slice(7, 10), slice(10, 13), BALL_VEL, TCP_VEL):
            result[:, key] = quat_apply(yaw, value[:, key])
        return result
    following = model(bank, state, actions)
    assert following[:, [Q.start + i for i in WHEELS]].eq(0.).all()
    assert torch.allclose(model(bank, transform(state), actions), transform(following), atol=1e-6)


def assert_update_agrees(first, second):
    for p, q in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad, atol=3e-6, rtol=3e-5)
        assert torch.allclose(p, q, atol=3e-6, rtol=3e-5)


def test_wm_micro_batch_valid_count_weighting(bank):
    torch.manual_seed(12)
    full = SingleBallWorldModel((12, 12), canonical=True)
    micro = deepcopy(full)
    start, *_ = starting_batch(5)
    action = torch.randn(8, 5, 23).tanh()
    target = start.expand(8, -1, -1).clone()
    target[..., 2] += torch.rand(8, 5) * .02
    mask = torch.arange(8)[:, None] < torch.tensor([8, 8, 1, 2, 7])
    batch = (start, action, target, mask)
    a_opt, b_opt = (torch.optim.SGD(net.parameters(), lr=.1) for net in (full, micro))
    a = model_update(bank, full, a_opt, batch, 5)
    b = model_update(bank, micro, b_opt, batch, 2)
    assert a["model_loss"] == pytest.approx(b["model_loss"], rel=1e-5)
    assert b["world_model_valid_transitions"] == 26
    assert b["world_model_optimizer_steps"] == 1
    assert_update_agrees(full, micro)


def test_soft_risk_gradient_and_gae_handoff():
    state = starting_batch(3)[0]
    state[:, 2] = torch.tensor([.43, .18, .03])
    state.requires_grad_()
    risk = soft_fall(state, 0., .025, .035)
    assert risk[0] < .001 and risk[1] == .5 and risk[2] > .99
    survival = (1 - risk).square()
    grad = torch.autograd.grad(survival.sum(), state)[0]
    assert grad[1, 2] > 0.
    state = starting_batch(1)[0]
    angle = torch.tensor([.78], requires_grad=True)
    tilt = torch.stack(((angle / 2).cos(), (angle / 2).sin(), angle * 0., angle * 0.), dim=1)
    tilted = torch.cat((state[:, :3], tilt, state[:, 7:]), dim=1)
    assert torch.autograd.grad(soft_fall(tilted, 0., .025, .035).sum(), angle)[0].item() > 0.
    values, next_values, rewards = (torch.tensor(row) for row in ([0., 0., 0.], [5., 10., 20.], [1., 2., 3.]))
    result = gae(values, next_values, rewards, torch.tensor([.5, 1., 0.]), torch.tensor([1., 0., 0.]), .9, .95)
    assert result.tolist() == pytest.approx([1. + .9 * .5 * 5 + .9 * .95 * .5 * 11, 11., 3.])


def test_mixed_critic_bootstrap_blocks_the_action_features_only(bank):
    state, last, clip, frame, gate = starting_batch(2)
    state.requires_grad_()
    last.requires_grad_()
    critic = nn.Linear(363, 1)
    critic.task_conditioned = True
    normal = critic_features(critic, bank, state, last, clip, frame, gate)
    bootstrap = critic_features(critic, bank, state, last, clip, frame, gate, bootstrap=True)
    torch.testing.assert_close(bootstrap, normal)
    state_grad, action_grad = torch.autograd.grad(critic(bootstrap).sum(), (state, last), allow_unused=True)
    assert state_grad.norm() > 0 and action_grad is None
    assert torch.autograd.grad(critic(normal).sum(), last)[0].norm() > 0


def test_mixed_critic_uses_physical_successors_and_twenty_steps(bank):
    state, last, clip, frame, gate = starting_batch(2)
    cfg = TrainingConfig(critic=CriticConfig(training_mode="mixed_gae"))
    cfg = replace(cfg, learning=replace(cfg.learning, validation_envs=0, gamma=.9, gae_lambda=1.))
    critic = nn.Linear(363, 1)
    critic.task_conditioned = True
    block = {key: value.unsqueeze(0).repeat(2, *([1] * value.ndim))
             for key, value in zip(Replay.CONDITION, (state, last, clip, frame, gate), strict=True)}
    block.update(value=torch.tensor([[50., 51.], [6., 7.]]), reward=torch.tensor([[1., 2.], [3., 4.]]),
                 done=torch.tensor([[False, True], [False, True]]), target_switch=torch.tensor([[True, False], [False, False]]))
    real = real_critic_data(bank, block, torch.tensor([8., 99.]), cfg, critic=critic)
    torch.testing.assert_close(real[1], torch.tensor([1. + .9 * (3. + .9 * 8.), 2., 3. + .9 * 8., 4.]))
    imagined = real[0], torch.zeros_like(real[1])
    optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.critic.learning_rate)
    result = fit_critic(critic, optimizer, imagined, cfg.critic, real=real)
    assert result["critic_optimizer_steps"] == 20
    assert optimizer.state[critic.weight]["step"] == 20
    assert not real[0].requires_grad and not real[1].requires_grad


def test_actor_32_steps_micro_batch_and_frozen_parameters(bank):
    torch.manual_seed(13)
    actor = CommandTeacher()
    micro = deepcopy(actor)
    critic = nn.Sequential(nn.Linear(352, 12), nn.Tanh(), nn.Linear(12, 1))
    model = SingleBallWorldModel((12, 12), canonical=True)
    with torch.no_grad():
        model.dynamics.mlp.net[-1].weight.normal_(std=.03)
    starts = starting_batch(5)
    cfg = TrainingConfig(actor=ActorConfig(horizon=32, effective_batch_size=5, micro_batch_size=5))
    a_opt, b_opt = (torch.optim.SGD(net.parameters(), lr=.1) for net in (actor, micro))
    a, a_data = actor_update(bank, actor, critic, model, a_opt, starts, cfg)
    b, b_data = actor_update(bank, micro, critic, model, b_opt, starts,
                             replace(cfg, actor=replace(cfg.actor, micro_batch_size=2)))
    assert a["actor_loss"] == pytest.approx(b["actor_loss"], rel=1e-5)
    assert b["actor_imagined_transitions"] == b["actor_valid_imagined_transitions"] == 160
    assert a["encoder_grad"] > 0 and a["actor_grad"] > 0
    assert torch.allclose(a_data[1], b_data[1], atol=1e-5)
    assert all(p.grad is None and p.requires_grad for net in (critic, model) for p in net.parameters())
    assert_update_agrees(actor, micro)


def test_handoff_bootstraps_and_masks_imagination(bank):
    class IdentityModel(nn.Module):
        def forward(self, bank, state, action):
            return state

    starts = starting_batch(1)
    state, _, _, frame, gate = starts
    state[:, BALL] = torch.tensor([0., .00, .0425])
    state[:, TCP] = torch.tensor([0., .4, .4])
    state[:, CONTACT] = 0.
    gate[:, [PLACE, RELEASED, SETTLE]] = torch.tensor([1, 1, 11])
    frame[:] = 39
    cfg = TrainingConfig(actor=ActorConfig(horizon=3))
    critic = nn.Linear(352, 1)
    critic.weight.data.zero_()
    critic.bias.data.fill_(2.)
    value, (_, rewards, survival, trace, valid, _) = imagine_rollout(bank, CommandTeacher(), critic, IdentityModel(), starts, cfg)
    assert trace[0].item() is False
    assert valid[:, 0].tolist() == [True, False, False]
    assert value.item() == pytest.approx(rewards[0].item() + .99 * survival[0].item() * 2.)


def test_validation_reports_false_negative_and_stops_at_mask(bank):
    start = starting_batch(2)[0]
    target = start.expand(32, -1, -1).clone()
    target[0, 0, 2] = .16
    mask = torch.ones(32, 2, dtype=torch.bool)
    mask[1:, 0] = False
    action = torch.zeros(32, 2, 23)
    row = validate_model(bank, SingleBallWorldModel((12,), canonical=True), (start, action, target, mask))
    assert row["1"]["fall_fn"] == 1 and row["1"]["miss_rate"] == 1.
    assert row["1"]["false_positive_rate"] == 0.
    assert row["32"]["samples"] == 1


def test_legacy_checkpoints_allow_metadata_but_reject_resume(tmp_path):
    checkpoint_path = tmp_path / "teacher.pt"
    for schema in (*LEGACY, SCHEMA):
        torch.save(dict(schema=schema, metadata={"references": ["bank"]}, teacher={"weight": torch.ones(1)}),
                   checkpoint_path)
        assert checkpoint(checkpoint_path, metadata_only=True)["references"] == ["bank"]
        if schema in LEGACY:
            with pytest.raises(ValueError, match="incompatible"):
                checkpoint(checkpoint_path, training=True)
        else:
            assert checkpoint(checkpoint_path, training=True)["schema"] == SCHEMA


def test_executed_action_normalization_and_tracking_gradient(bank):
    # Two raw commands above the same physical stop must present the same inputs to the model.
    bank.set_action_bounds({
        "action_default_position": [0.] * 22, "action_scale": [1.] * 22,
        "action_lower": [-1.] * 22, "action_upper": [.25] + [1.] * 21,
    })
    model = SingleBallWorldModel((12,), canonical=True)
    with torch.no_grad():
        model.dynamics.mlp.net[-1].weight.normal_(std=.2)
    state, action, clip, frame, gate = starting_batch(1)
    command = action.clone()
    command[0, 0] = .3
    saturated = command.clone()
    saturated[0, 0] = .8
    assert torch.allclose(model(bank, state, command), model(bank, state, saturated))

    # The current Gaussian loses almost all TCP gradient at a 0.4 m error.
    # The optional Cauchy kernel preserves a signal at the same distance.
    state[0, TCP] = torch.tensor([.4, 0., 0.])
    state[0, Q.stop - 2:Q.stop] = .025
    state.requires_grad_()
    events = [torch.tensor([False])] * 5
    def gradients(kernel):
        reward = bank.dense_reward(state, clip, frame, gate, action, action, events,
                                   jaw_weight=.35, tcp_kernel=kernel)
        return torch.autograd.grad(reward.sum(), state)[0]
    gaussian, cauchy = gradients("exponential"), gradients("cauchy")
    assert gaussian[:, TCP].norm().item() < 1e-5
    assert cauchy[:, TCP].norm().item() > .1
    assert (gaussian[:, Q.stop - 2:Q.stop] > 0).all()


def test_root_pose_follows_integrated_twist(bank):
    state, action, *_ = starting_batch(1)
    state[:, 7:10] = torch.tensor([1., 2., 0.])
    state[:, 10:13] = torch.tensor([0., 0., 3.])
    state.requires_grad_()
    model = SingleBallWorldModel((12,), canonical=True)
    result = model(bank, state, action)
    assert torch.allclose(result[:, :3], state[:, :3] + torch.tensor([.02, .04, 0.]))
    assert torch.allclose(result[:, 3:7], quat_from_yaw(torch.tensor([.06])), atol=1e-6)
    assert torch.autograd.grad(result[0, 6], state)[0][0, 12] > 0.


def test_actor_bptt_gets_gradient_from_survival_alone(bank):
    class LiftActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lift = nn.Parameter(torch.zeros(()))

        def forward(self, observation, goal, command, future):
            return self.lift.expand(len(observation), 23)

    class LiftDynamics(nn.Module):
        def forward(self, bank, state, action):
            # Action affects only height. Rewards and bootstrap have zero
            # direct derivatives, so the gradient must flow through survival.
            height = state[:, 2:3] + .025 * action[:, :1]
            return torch.cat((state[:, :2], height, state[:, 3:]), dim=-1)

    bank.dense_reward = lambda state, *args, **kwargs: state.new_ones(len(state))
    start = starting_batch(1)
    start[0][:, 2] = .18
    actor = LiftActor()
    critic = nn.Linear(352, 1)
    with torch.no_grad():
        critic.weight.zero_()
        critic.bias.zero_()
    ret, _ = imagine_rollout(bank, actor, critic, LiftDynamics(), start, TrainingConfig())
    assert ret.item() > 1.
    assert torch.autograd.grad(ret.sum(), actor.lift)[0] > 0.


def test_assist_requires_a_physical_grasp_and_releases_only_at_rim(bank):
    bank.assist_hold = True
    state, action, clip, frame, gate = starting_batch(2)
    action[:, -1] = .10  # 27.5 mm per finger, below the assist open threshold.
    gate[:, HOLD] = 11
    frame[:] = 15
    state[:, BALL] = state[:, TCP]
    state[0, CONTACT] = 1.
    _, picked, _, _, events = bank.interaction(state, action, clip, frame, gate)
    assert events[1].tolist() == [True, False]
    assert picked[:, ASSIST_ACTIVE].tolist() == [1, 0]

    picked[1] = picked[0]
    picked[:, ASSIST_OPEN] = 1
    state[0, BALL] = torch.tensor([0., 0., .23])
    state[1, BALL] = torch.tensor([.40, 0., .23])
    action[:, -1] = 1.
    still_held, dropped, released = bank.assist_control(state, action, picked)
    assert still_held[:, ASSIST_ACTIVE].tolist() == [1, 1]
    assert not dropped.any() and not released.any()
    free, dropped, released = bank.assist_control(state, action, still_held)
    assert not free[:, ASSIST_ACTIVE].any()
    assert dropped.tolist() == [False, True]
    assert released.tolist() == [True, False]
    assert free[:, RELEASED].tolist() == [1, 0]


def test_assisted_model_retains_tool_offset_through_autoregression(bank):
    class ToolLift(nn.Module):
        def forward(self, bank, state, action):
            following = state.clone()
            following[:, TCP] += action[:, :3]
            return following

    state, action, *_ = starting_batch(2)
    state[:, BALL] = state[:, TCP] + torch.tensor([.01, .0, -.02])
    actions = action.repeat(3, 1, 1)
    actions[:, :, 2] = .01
    actions.requires_grad_()
    active = torch.tensor([[True, False], [True, False], [False, False]])
    predicted = rollout_model(bank, ToolLift(), state, actions, active)
    assert predicted[:, 0, BALL.stop - 1].tolist() == pytest.approx([.34, .35, .35])
    assert predicted[:, 1, BALL.stop - 1].tolist() == pytest.approx([.33, .33, .33])
    assert torch.equal(predicted[0, :, CONTACT], state[:, CONTACT])
    derivative = torch.autograd.grad(predicted[-1, 0, BALL.stop - 1], actions)[0]
    assert derivative[:, 0, 2].tolist() == pytest.approx([1., 1., 0.])


def test_wheel_fk_matches_urdf_and_gradients():
    spec = robot_description()
    urdf = URDFModel(spec.urdf)
    low, high = urdf.joint_limits(spec.leg_joints)
    rng = np.random.default_rng(47)
    poses = np.vstack((spec.home_leg, rng.uniform(low, high, (23, 12)))).reshape(2, 12, 12)
    expected = []
    for q in poses.reshape(-1, 12):
        joints = dict(zip(spec.leg_joints, q, strict=True))
        expected.append([urdf.link_position(link, joints) for link in spec.wheel_links])
    q = torch.tensor(poses, requires_grad=True)
    actual = wheel_position_fk(q)
    np.testing.assert_allclose(actual.detach().numpy(), np.asarray(expected).reshape(2, 12, 4, 3), atol=1e-6)
    assert torch.autograd.gradcheck(wheel_position_fk, q[0, :1])
    if torch.cuda.is_available():
        gpu = q.detach().float().cuda().requires_grad_()
        torch.testing.assert_close(wheel_position_fk(gpu).cpu(), actual.float(), atol=1e-6, rtol=0)
        gpu_grad = torch.autograd.grad(wheel_position_fk(gpu).square().sum(), gpu)[0]
        cpu_grad = torch.autograd.grad(actual.square().sum(), q)[0]
        torch.testing.assert_close(gpu_grad.cpu(), cpu_grad.float(), atol=1e-6, rtol=0)


def test_wheel_fk_matches_runtime_model_and_exported_reference():
    root = Path("logs/m1_multiball")
    xml = root / "teacher_aligned_2048_assist_resume_20261210_140123/scene.xml"
    index = root / "eval_1/index.json"
    if not xml.is_file() or not index.is_file():
        pytest.skip("The previously trained MuJoCo scene and audited reference bank are local assets")
    from json import loads

    ref_path = index.parent / loads(index.read_text())[0] / "episode.npz"
    m = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(m)
    wheels = [m.body(f"robot/{link}").id for link in WHEEL_LINKS]
    base = m.body("robot/BASE_LINK").id
    leg = [m.joint(f"robot/{M1_JOINTS[i]}").qposadr.item() for i in LEG_INDICES]
    wheel = [m.joint(f"robot/{M1_JOINTS[i]}").qposadr.item() for i in WHEELS]
    rng = np.random.default_rng(13)
    with np.load(ref_path) as ref:
        command = ref["base_command_body"]
        rolling = np.argmax(np.linalg.norm(command[:, :2], axis=-1) * ref["contact_mask"].all(axis=-1))
        turning = np.argmax(np.abs(command[:, 2]) * ref["wheel_clearance"].max(axis=-1))
        squat = int(ref["base_pos"][:, 2].argmin())
        frames = np.r_[0, rolling, turning, squat, rng.integers(ref["leg_q"].shape[0], size=24)]
        poses = ref["leg_q"][frames]
        actual, packed, geom_clearance = [], [], []
        for i, frame in enumerate(frames):
            data.qpos[:7] = np.r_[ref["base_pos"][frame], ref["base_quat"][frame]]
            data.qpos[leg] = poses[i]
            data.qpos[wheel] = rng.uniform(-40., 40., 4)
            mujoco.mj_kinematics(m, data)
            rotation = data.xmat[base].reshape(3, 3)
            actual.append((data.xpos[wheels] - data.xpos[base]) @ rotation)
            packed.append((ref["wheel_center_fk"][frame] - data.xpos[base]) @ rotation)
            geom_ids = [m.geom(f"robot/{link}_collision").id for link in WHEEL_LINKS]
            vertical = data.geom_xmat[geom_ids].reshape(-1, 3, 3)[:, 2, 2]
            radius, half_width = m.geom_size[geom_ids, :2].T
            geom_clearance.append(data.geom_xpos[geom_ids, 2] - radius * np.sqrt(1 - vertical**2)
                                  - half_width * np.abs(vertical) - m.geom("terrain").pos[2])
        from types import SimpleNamespace

        from supermimic.sugarv2.dynamic_policy_trace import PolicyTrace

        trace = PolicyTrace(SimpleNamespace(model=m, floor=m.geom("terrain").pos[2]), [])
        roots = torch.tensor(np.c_[ref["base_pos"][frames], ref["base_quat"][frames]])
        _, clearance = trace._wheel_geometry(roots, torch.tensor(poses))
    measured = wheel_position_fk(torch.tensor(poses, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(measured, actual, atol=.001)
    np.testing.assert_allclose(measured, packed, atol=.001)
    np.testing.assert_allclose(clearance.numpy(), geom_clearance, atol=1e-6)


def test_wheel_reward_per_foot_and_world_model_bptt(bank):
    torch.manual_seed(17)
    state, action, clip, frame, gate = starting_batch(3)
    ref_legs = state.new_tensor(robot_description().home_leg)
    bank.frames[:, JOINTS.start + bank.legs] = ref_legs
    state[:, Q.start + bank.legs] = ref_legs
    # Relative wheel position stays valid with a different root pose or wheel spin.
    state[0, Q.start + bank.wheels] = 50.
    state[1, Q.start + bank.legs[2]] -= .27
    state[2, Q.start + bank.legs[5]] -= .27
    state.requires_grad_()
    events = [torch.zeros(3, dtype=torch.bool)] * 5
    cfg = TrainingConfig()
    enabled = replace(cfg, reward=replace(cfg.reward, wheel_position_weight=1.))
    assert value_limit(cfg) == pytest.approx(2170.)
    assert value_limit(enabled) == pytest.approx(2270.)

    def score(config, **kwargs):
        return bank.dense_reward(state, clip, frame, gate, action, action, events,
                                 **config.reward.dense_kwargs(), **kwargs)

    legacy = bank.dense_reward(state, clip, frame, gate, action, action, events, jaw_weight=.35)
    diagnostics = []
    torch.testing.assert_close(score(cfg, wheel_metrics=diagnostics), legacy, atol=0, rtol=0)
    wheel = score(enabled) - legacy
    assert wheel[0].item() == pytest.approx(1.)
    assert ((wheel[1:] > .75) & (wheel[1:] < .9)).all()
    legs_gradient = torch.autograd.grad(wheel.sum(), state)[0][:, Q.start + bank.legs]
    assert legs_gradient[0].abs().max() < 1e-6
    assert legs_gradient[1, :3].norm() > .01 and legs_gradient[1, 3:].abs().sum() == 0

    # Simulate a reference lift of one wheel and score the corresponding frame.
    bank.frames[1, JOINTS.start + bank.legs[2]] -= .27
    frame[0] = 1
    assert (score(enabled) - score(cfg))[0].item() < .9
    frame[0] = 0
    actor = CommandTeacher()
    wm = SingleBallWorldModel((16,), canonical=True)
    with torch.no_grad():
        wm.dynamics.mlp.net[-1].weight.normal_(std=.003)
    wm.requires_grad_(False)
    critic = nn.Linear(352, 1).requires_grad_(False)
    imagined_state = state.detach().clone()
    imagined_state[:, Q.start + bank.wheels] = 0.
    start = (imagined_state, action, clip, frame, gate)
    before, data_before = imagine_rollout(bank, actor, critic, wm, start, replace(cfg, actor=ActorConfig(horizon=4)))
    after, data_after = imagine_rollout(bank, actor, critic, wm, start, replace(enabled, actor=ActorConfig(horizon=4)))
    assert (data_after[1] - data_before[1]).min() > 0.
    grad = torch.autograd.grad((after - before).sum(), actor.actor.net[-1].weight)[0]
    assert grad.isfinite().all() and grad.norm() > 1e-4


def test_ar1_statistics_resets_iid_and_no_rng_for_zero():
    with torch.random.fork_rng():
        torch.manual_seed(53)
        mean = torch.zeros(16, 23)
        noise = ExplorationNoise(ExplorationConfig())
        # Collection block boundaries carry the last noise, including handoff
        # (only true done rows are assigned fresh noise).
        seq = torch.stack([noise.sample(mean) for _ in range(4096)])
        assert seq.mean().item() == pytest.approx(0., abs=.002)
        assert seq.std().item() == pytest.approx(.12, abs=.002)
        samples = seq.flatten(1)
        assert torch.corrcoef(torch.stack((samples[:-1].flatten(), samples[1:].flatten())))[0, 1].item() == pytest.approx(.95, abs=.003)
        assert abs(torch.corrcoef(torch.stack((seq[:, 0, 0], seq[:, 1, 0])))[0, 1]) < .12
        assert abs(torch.corrcoef(seq[:, 0, :2].T)[0, 1]) < .12
        previous = noise.state
        noise.reset(torch.tensor([1, 9]))
        assert torch.equal(previous[noise.valid], noise.state[noise.valid])
        assert not torch.equal(previous[~noise.valid], noise.state[~noise.valid])
        previous, valid = noise.state, noise.valid.clone()
        rng = torch.get_rng_state()
        sampled = noise.sample(mean)
        torch.set_rng_state(rng)
        torch.testing.assert_close(sampled, .95 * previous + .12 * (1 - .95**2)**.5 * torch.randn_like(mean))
        stats = exploration_metrics([sampled], torch.zeros(1, 16, dtype=torch.bool), previous, valid)
        assert stats["exploration_noise_lag1_pairs"] == 14 * 23
        iid = ExplorationNoise(ExplorationConfig(mode="iid"))
        rng = torch.get_rng_state()
        independent = iid.sample(mean)
        torch.set_rng_state(rng)
        assert torch.equal(independent, .12 * torch.randn_like(mean))
        rng = torch.get_rng_state()
        assert ExplorationNoise(ExplorationConfig(std=0.)).sample(mean).eq(0).all()
        assert torch.equal(rng, torch.get_rng_state())


def test_reward_exploration_migration_is_explicit_and_bounded():
    raw = asdict(TrainingConfig())
    del raw["exploration"]
    del raw["reward"]["wheel_position_weight"], raw["reward"]["wheel_position_sigma_m"]
    meta = dict(learning_config=raw, configuration=dict(std=.10), reward_version=LEGACY_REWARD_VERSION,
                wm_state_normalization=WM_REPRESENTATION, wm_action_normalization=WM_ACTION_NORMALIZATION)
    old, version, source, movement = resolve_training_config(None, meta, None, False)
    assert old.exploration.mode == "iid" and old.exploration.std == .10
    assert not old.reward.wheel_position_weight and version == LEGACY_REWARD_VERSION and source == "checkpoint"
    assert movement is None
    wanted = asdict(replace(TrainingConfig(), reward=replace(old.reward, wheel_position_weight=1.)))
    with pytest.raises(ValueError, match="allow-reward-exploration-migration"):
        resolve_training_config(wanted, meta, None, False)
    updated, version, source, movement = resolve_training_config(wanted, meta, .07, True)
    assert updated.exploration == ExplorationConfig(std=.07)
    assert version == REWARD_VERSION and source == "cli"
    assert movement["before"]["exploration"]["mode"] == "iid"
    assert movement["after"]["wheel_position_weight"] == 1.
    new_meta = {**meta, "learning_config": asdict(updated), "reward_version": version}
    assert resolve_training_config(None, new_meta, None, False) == (updated, version, "checkpoint", None)
    for section, key, value in (("world_model", "horizon", 9), ("actor", "learning_rate", .0001),
                                ("reward", "jaw_tracking_weight", .1)):
        invalid = deepcopy(wanted)
        invalid[section][key] = value
        with pytest.raises(ValueError, match="compatible learning"):
            resolve_training_config(invalid, meta, None, True)


@pytest.fixture
def interaction_config():
    path = Path(__file__).resolve().parents[1] / "configs/m1_supermimic_interaction_aligned.yaml"
    return TrainingConfig.from_dict(yaml.safe_load(path.read_text()))


@pytest.fixture
def interaction_bank(reference, interaction_config):
    return MotionBank([reference], [0.] * 22, [1.] * 22, "cpu", assist_hold=True,
                      action=interaction_config.action, task=interaction_config.task)


def test_heading_velocity_uses_euler_yaw_derivative(reference):
    root = torch.zeros(2, 13, dtype=torch.float64)
    local_v = np.array([.6, -.18])
    euler_rate = np.array([.82, -.63, .35])
    for i, yaw in enumerate((-.9, 2.3)):
        angles = np.array([yaw, .31, -.18])
        rotation = Rotation.from_euler("ZYX", angles)
        prev = Rotation.from_euler("ZYX", angles - 1e-5 * euler_rate)
        after = Rotation.from_euler("ZYX", angles + 1e-5 * euler_rate)
        root[i, 3:7] = torch.as_tensor(np.roll(rotation.as_quat(), 1))
        root[i, 7:10] = torch.as_tensor(Rotation.from_euler("z", yaw).apply([*local_v, .23]))
        root[i, 10:13] = torch.as_tensor((after * prev.inv()).as_rotvec() / 2e-5)
    assert not torch.allclose(root[:, 12], root.new_full((2,), euler_rate[0]))
    expected = root.new_tensor([*local_v, euler_rate[0]]).expand(2, -1)
    torch.testing.assert_close(heading_velocity(root), expected, rtol=0, atol=1e-9)
    reference.frames[:2, :13] = root.numpy()
    reference.frames[:2, COMMAND] = 9.
    legacy = MotionBank([reference], [0.] * 22, [1.] * 22, "cpu")
    final = MotionBank([reference], [0.] * 22, [1.] * 22, "cpu", task=TaskConfig("heading_trajectory"))
    assert legacy.frames[:2, COMMAND].eq(9.).all()
    torch.testing.assert_close(final.frames[:2, COMMAND], expected.float(), atol=2e-7, rtol=0)
    incoming = replace(reference, record={**reference.record, "id": "online"})
    assert final.add([incoming]) == 1
    _, _, command, _ = final.condition(starting_batch(2)[0], torch.zeros(2, 23),
                                        torch.tensor([1, 1]), torch.arange(2), torch.zeros(2, GATE_SIZE, dtype=torch.long))
    torch.testing.assert_close(command, expected.float(), atol=2e-7, rtol=0)


def test_interaction_rewards_use_own_tool_poses_and_contact_window(interaction_bank, interaction_config):
    bank = interaction_bank
    state, action, clip, _, gate = starting_batch(4)
    frames = torch.tensor([2, 12, 13, 25])
    local = torch.tensor([.03, 0., 0.]).expand(4, -1)
    actual_rot = quat_from_yaw(torch.full((4,), .7))
    ref_rot = quat_from_yaw(torch.full((4,), -.8))
    state[:, TOOL] = actual_rot
    state[:, BALL] = state[:, TCP] + quat_apply(actual_rot, local)
    state[:, CONTACT] = 1.
    bank.frames[frames, REF_TCP.start + 3:REF_TCP.stop] = ref_rot
    bank.frames[frames, REF_BALL] = quat_apply(ref_rot, local)
    bank.frames[frames, ATTACHED] = 0.  # An older reference can omit attachment at grasp_end.
    released = torch.tensor([False, False, True, False])
    diagnostics = []
    state.requires_grad_()
    terms = interaction_config.reward.dense_kwargs()
    events = [torch.zeros(4, dtype=torch.bool)] * 5
    bank.dense_reward(state, clip, frames, gate, action, action, events, **terms, released=released,
                      interaction_metrics=diagnostics)
    metrics = diagnostics[0]
    torch.testing.assert_close(metrics[:, :3], torch.tensor([.7, .5, 1.]).expand(4, -1))
    assert metrics[1, 3].item() == pytest.approx(2. * np.exp(-(.03 / .045)**2), abs=1e-6)
    torch.testing.assert_close(metrics[:, 4], torch.tensor([0., 3., 0., 0.]))
    assert metrics[:, 6].abs().max() < 1e-6
    # Use a known tool-local error and check a gradient through the actual ball pose, not the reference.
    changed = state.detach().clone()
    changed[:, BALL] += changed.new_tensor([.04, .01, 0.])
    changed.requires_grad_()
    diagnostics.clear()
    bank.dense_reward(changed, clip, frames, gate, action, action, events, **terms,
                      interaction_metrics=diagnostics)
    value = diagnostics[0][:, 2]
    assert (value < .9).all()
    assert torch.autograd.grad(value.sum(), changed)[0][:, BALL].norm() > .1
    assert value_limit(interaction_config) == pytest.approx(2680.)


def test_grasp_clock_freezes_and_resumes_without_early_grasp(interaction_bank):
    bank = interaction_bank
    state, action, clip, frame, gate = starting_batch(1)
    state[:, TCP] = state[:, BALL]
    end = bank.events[clip, 0, GRASP_END]
    bank.frames[:, 7:13] = .3
    bank.frames[:, COMMAND] = .4
    bank.frames[:, VELOCITIES.start + bank.wheels] = 1.
    frame = end - 2

    def advance(frame, gate):
        following, new_gate, done, switch, events = bank.interaction(state, action, clip, frame, gate)
        assert not switch.item()
        return following, new_gate, done.item(), events

    first, gate, done, _ = advance(frame, gate)
    assert first.item() == end.item() - 1 and not done
    assert bank.get_future(clip, first, gate)[0, -1, COMMAND].eq(.4).all()
    frame, gate, done, _ = advance(first, gate)
    assert torch.equal(frame, end) and not done and gate[0, WAIT] == 0
    future = bank.get_future(clip, frame, gate)
    assert future[..., COMMAND].eq(0.).all() and future[..., 7:13].eq(0.).all()
    assert future[..., VELOCITIES.start + bank.wheels].eq(0.).all()
    assert torch.equal(future[0, 0, JOINTS], future[0, -1, JOINTS])
    state[:, CONTACT.start] = 1.
    frame, gate, _, events = advance(frame, gate)
    assert frame.item() == end.item() and gate[0, HOLD] == 0 and gate[0, WAIT] == 1
    state[:, CONTACT] = 1.
    for n in range(1, 12):
        frame, gate, done, events = advance(frame, gate)
        assert frame.item() == end.item() and gate[0, HOLD] == n and not done
        assert not events[1].item() and gate[0, ASSIST_ACTIVE] == 0
    frame, gate, done, events = advance(frame, gate)
    assert frame.item() == end.item() + 1 and gate[0, WAIT] == 0 and gate[0, HOLD] == 12
    assert not events[1].item() and not done
    assert bank.get_future(clip, frame, gate)[0, -1, COMMAND].eq(.4).all()

    # The clock advances even if there is a subsequent contact dropout.
    before_lift_gate = gate.clone()
    state[:, CONTACT] = 0
    stepped, _, done, _ = advance(frame, gate)
    assert stepped.item() == end.item() + 2 and not done
    state[:, CONTACT] = 1
    state[:, BALL.stop - 1] += .036
    state[:, TCP] = state[:, BALL]
    action[:, -1] = -.2
    _, gate, done, events = advance(frame, before_lift_gate)
    assert events[1].item() and gate[0, PLACE] and gate[0, ASSIST_ACTIVE] and not done


def test_grasp_clock_timeout_fall_and_safe_lift_handoff(interaction_bank):
    bank = interaction_bank
    state, action, clip, frame, gate = starting_batch(1)
    end = bank.events[clip, 0, GRASP_END]
    frame = end.clone()
    for n in range(1, 151):
        frame, gate, done, switched, events = bank.interaction(state, action, clip, frame, gate)
        assert torch.equal(frame, end) and gate[0, WAIT] == n
        assert done.item() == (n == 150) and not switched.item() and not events[1].item()
    gate.zero_()
    state[:, 2] = .1
    _, _, done, _, events = bank.interaction(state, action, clip, end, gate)
    assert done.item() and events[0].item()
    state[:, 2] = .43
    state[:, TCP] = state[:, BALL]
    gate[0, HOLD] = 11
    gate[0, WAIT] = 149
    state[:, CONTACT] = 1.
    following, new_gate, done, _, events = bank.interaction(state, action, clip, end, gate)
    assert following.item() == end.item() + 1 and new_gate[0, WAIT] == 0 and not done.item()
    assert not events[1].item()
    # Later safe_lift keeps its separate 50-step deadline.
    new_gate[0, HOLD] = 0
    new_gate[0, WAIT] = 49
    at_lift = bank.events[clip, 0, 2]
    _, _, done, _, _ = bank.interaction(state, action, clip, at_lift, new_gate)
    assert done.item()
    gate.zero_()
    gate[0, PLACE] = gate[0, RELEASED] = 1
    gate[0, SETTLE] = 11
    state[:, TCP] = torch.tensor([0., .35, .35])
    state[:, BALL] = torch.tensor([0., 0., .0425])
    state[:, CONTACT] = 0.
    recover = bank.events[clip, 0, -1]
    _, _, done, switched, _ = bank.interaction(state, action, clip, recover, gate, support=torch.tensor([True]))
    assert switched.item() and not done.item()


def test_imagination_does_not_cross_grasp_end_before_contact(interaction_bank, interaction_config):
    state, action, clip, frame, gate = starting_batch(1)
    bank = interaction_bank
    frame[:] = bank.events[clip, 0, GRASP_END]
    cfg = replace(interaction_config, actor=ActorConfig(horizon=2))
    bank.frames[:, COMMAND] = .2
    bank.frames[frame, JOINTS.stop - 2:JOINTS.stop] = .0275
    records = []

    class RecordModel(nn.Module):
        def forward(self, task, state, action):
            records.append((state.clone(), action.clone()))
            following = state.clone()
            following[:, CONTACT] = 1.
            return following

    state[:, TCP] = state[:, BALL]
    gate[:, HOLD] = 11
    actor = CommandTeacher()
    with torch.no_grad():
        actor.actor.net[-1].weight.zero_()
        actor.actor.net[-1].bias.zero_()
    result, data = imagine_rollout(bank, actor, nn.Linear(352, 1), RecordModel(), (state, action, clip, frame, gate), cfg)
    assert result.isfinite().all()
    assert data[0][0, 0, 97:100].eq(0.).all()
    assert data[0][1, 0, 97:100].eq(.2).all()
    assert jaw_slide(records[0][1][0, -1]).item() == pytest.approx(.0275)
    assert jaw_slide(records[1][1][0, -1]).item() == pytest.approx(.05)


def test_executed_jaw_and_interaction_rewards_backpropagate(interaction_bank, interaction_config):
    bank = interaction_bank
    bank.frames[:, JOINTS.stop - 2:JOINTS.stop] = .025
    state, _, clip, frame, gate = starting_batch(3)
    logits = torch.zeros(3, 23)
    logits[:, -1] = torch.tensor([0., 1., -1.])
    jaw = []
    executed = bank.execute(logits, clip, frame, jaw)
    assert torch.equal(executed[:, :-1], logits[:, :-1].tanh())
    torch.testing.assert_close(jaw_slide(executed[:, -1]), .025 + .015 * logits[:, -1].tanh())
    bank.frames[1, JOINTS.stop - 2:JOINTS.stop] = 0.
    bank.frames[2, JOINTS.stop - 2:JOINTS.stop] = .05
    frame[:] = torch.tensor([0, 2, 1])
    assert torch.equal(jaw_slide(bank.execute(logits, clip, frame)[:, -1]), torch.tensor([.025, .05, 0.]))

    # Isolate the gradients from each new reward through an actual canonical
    # World Model with known command response and frozen parameters.
    wm = SingleBallWorldModel((), canonical=True)
    with torch.no_grad():
        lin = wm.dynamics.mlp.net[-1]
        for field, actuator in ((7, 0), (12, 1), (BALL.start, 2), (Q.stop - 2, 22), (Q.stop - 1, 22)):
            lin.weight[field - wm.prediction_start, DYNAMIC_SIZE + actuator] = .2
    wm.requires_grad_(False)
    actor = CommandTeacher()
    critic = nn.Linear(352, 1).requires_grad_(False)
    with torch.no_grad():
        actor.actor.net[-1].weight.zero_()
        actor.actor.net[-1].bias.fill_(.2)
        critic.weight.zero_()
        critic.bias.zero_()
    state[:, Q.stop - 2:Q.stop] = .015
    state[:, 7] = .15
    state[:, 12] = .12
    state[:, BALL] = torch.tensor([.29, 0., .35])
    frame.fill_(3)
    start = (state, torch.zeros_like(logits), clip, frame, gate)
    cfg = replace(interaction_config, actor=ActorConfig(horizon=3))
    active, _ = imagine_rollout(bank, actor, critic, wm, start, cfg)
    for field, index in (("linear_velocity_weight", 0), ("yaw_rate_weight", 1),
                         ("relative_position_weight", 2), ("jaw_tracking_weight", 22)):
        inactive = replace(cfg, reward=replace(cfg.reward, **{field: 0.}))
        control, _ = imagine_rollout(bank, actor, critic, wm, start, inactive)
        grad = torch.autograd.grad((active - control).sum(), actor.actor.net[-1].bias, retain_graph=True)[0]
        assert grad.isfinite().all() and abs(grad[index].item()) > 1e-4


def test_interaction_migration_only_changes_jaw_row_and_new_fields(interaction_config):
    legacy = asdict(TrainingConfig())
    legacy["reward"]["wheel_position_weight"] = 1.
    legacy.pop("task")
    legacy.pop("action")
    legacy["reward"] = {k: v for k, v in legacy["reward"].items()
                        if k in ("jaw_tracking_weight", "tcp_kernel", "wheel_position_weight", "wheel_position_sigma_m")}
    meta = dict(learning_config=legacy, reward_version=REWARD_VERSION, wm_state_normalization=WM_REPRESENTATION,
                wm_action_normalization=WM_ACTION_NORMALIZATION)
    wanted = asdict(interaction_config)
    with pytest.raises(ValueError, match="allow-interaction-migration"):
        resolve_training_config(wanted, meta, None, True)
    migrated, version, _, audit = resolve_training_config(wanted, meta, None, False, True)
    assert migrated == interaction_config and version == INTERACTION_REWARD_VERSION and audit["reset_jaw_output"]
    updated = dict(meta, learning_config=wanted, reward_version=version, policy_contract=policy_contract(migrated))
    assert resolve_training_config(None, updated, None, False)[-1] is None
    for section, key, value in (("actor", "learning_rate", .001), ("reward", "wheel_position_weight", 0.),
                                ("exploration", "rho", .90)):
        invalid = deepcopy(wanted)
        invalid[section][key] = value
        with pytest.raises(ValueError, match="Resume requires|--allow-reward-exploration-migration"):
            resolve_training_config(invalid, meta, None, False, True)

    actor = CommandTeacher()
    optimizer = torch.optim.Adam(actor.parameters())
    sum(param.sum() for param in actor.parameters()).backward()
    optimizer.step()
    before, original_opt = deepcopy(actor.state_dict()), deepcopy(optimizer.state_dict())
    condition = tuple(torch.randn(4, width) for width in (93, 4, 3, 252))
    with torch.no_grad():
        output = actor(*condition)
    initialize_jaw_residual(actor, optimizer)
    with torch.no_grad():
        after = actor(*condition)
    assert torch.equal(output[:, :-1], after[:, :-1]) and after[:, -1].eq(0.).all()
    for (name, tensor), original in zip(actor.state_dict().items(), before.values(), strict=True):
        if name.startswith("actor.net.6."):
            assert torch.equal(tensor[:-1], original[:-1]) and tensor[-1].eq(0.).all()
        else:
            assert torch.equal(tensor, original)
    slots = optimizer.state_dict()["state"]
    for i, (old, new) in enumerate(zip(original_opt["state"].values(), slots.values(), strict=True)):
        for key in old:
            if i >= len(slots) - 2 and key != "step":
                assert torch.equal(old[key][:-1], new[key][:-1]) and new[key][-1].eq(0.).all()
            else:
                assert torch.equal(old[key], new[key])


@pytest.fixture
def stability_config():
    path = Path(__file__).resolve().parents[1] / "configs/m1_supermimic_stability_aligned.yaml"
    return TrainingConfig.from_dict(yaml.safe_load(path.read_text()))


def test_split_root_reward_independent_terms_and_wrap(interaction_bank, stability_config):
    bank = interaction_bank
    state, action, clip, frame, gate = starting_batch(5)
    poses = Rotation.from_euler("xyz", [[.22, -.26, np.pi - .02], [.22, -.26, -np.pi + .02]])
    q, wrapped = torch.tensor(poses.as_quat(scalar_first=True), dtype=torch.float32)
    state[:, 3:7] = bank.frames[0, 3:7] = q
    state[1, 0] = .12
    state[2, 2] += .05
    state[3, 3:7] = wrapped
    state[4, 3:7] = torch.tensor([1., 0., 0., 0.])
    state.requires_grad_()
    xy, z, tilt, yaw = root_pose_errors(state, bank.at(clip, frame))
    assert xy[1] > 0 and z[1] == 0 and xy[2] == 0 and z[2] > 0
    assert tilt[3] < 1e-12 and yaw[3].item() == pytest.approx(.04**2, abs=1e-7)
    assert tilt[4] > .1
    bank.tread = torch.tensor([[.0975]*4, [.0235]*4, [-.007, .007, -.007, .007]])
    diag = []
    events = [torch.zeros(5, dtype=torch.bool)] * 5
    reward = bank.dense_reward(state, clip, frame, gate, action, action, events, stability_metrics=diag,
                               **stability_config.reward.dense_kwargs())
    terms = diag[0][0]
    torch.testing.assert_close(terms[:4, 0], torch.tensor([1., 1., 1., .6]))
    assert terms[0, 1] < 1. and terms[1, 1] == 1. and terms[0, 2] == 1. and terms[1, 2] < 1.
    assert terms[2, 3].item() == pytest.approx(1., abs=1e-6) and terms[3, 3] < .6
    assert torch.autograd.grad(reward.sum(), state)[0].isfinite().all()
    assert value_limit(stability_config) == pytest.approx(2880.)


def test_wheel_lateral_against_physics_jacobian_and_generator():
    from json import loads

    from tools.ball_collection.contact_planner import wheel_rates
    from tools.ball_collection.kinematics import LegIK

    p = Path("logs/m1_multiball")
    scene = p / "teacher_aligned_interaction_residual_60min/scene.xml"
    index = p / "eval_3/index.json"
    if not scene.is_file() or not index.is_file():
        pytest.skip("Local M1 XML and audited references are required")
    ref = Reference.load(index.parent / loads(index.read_text())[0])
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    tread = wheel_tread(model)
    spec = robot_description()
    ik = LegIK(URDFModel(spec.urdf), spec)
    leg = [model.joint("robot/" + name).id for name in spec.leg_joints]
    wheel = [model.joint("robot/" + name).id for name in spec.wheel_joints]
    geom = [model.geom("robot/" + name + "_collision").id for name in WHEEL_LINKS]
    bodies = model.geom_bodyid[geom]
    grasp = ref.frames[ref.events[0, GRASP_END]]
    qidx = JOINTS.start + np.asarray(LEG_INDICES)
    roots = np.tile(ref.frames[0, :13], (8, 1)).astype(float)
    roots[:, 3:7] = [1, 0, 0, 0]
    roots[:, 7:13] = 0.
    roots[1, 7], roots[2, 8], roots[3, 12] = .4, .18, .63
    roots[4, 3:7] = Rotation.from_euler("xyz", [.21, .29, -.38]).as_quat(scalar_first=True)
    roots[4, 7:13] = [.31, .16, -.05, .35, -.22, .39]
    roots[6] = grasp[:13]
    qs = np.tile(ref.frames[0, qidx], (8, 1)).astype(float)
    qs[4, ::3] += [.08, -.14, .03, -.11]
    qs[5, 2] -= .27
    qs[6] = grasp[qidx]
    speeds = np.zeros_like(qs)
    speeds[[4, 5, 7]] = np.random.default_rng(4).uniform(-1., 1., (3, 12))
    floor = model.geom("terrain").pos[2]
    inputs = tuple(torch.as_tensor(x) for x in (roots, qs, speeds))
    _, height, slip = wheel_contact_kinematics(*inputs, tread, floor)
    mujoco_speed, generator_speed, height_mj = [], [], []
    for i, root in enumerate(roots):
        rot = Rotation.from_quat(root[3:7], scalar_first=True).as_matrix()
        data.qpos[:7] = root[:7]
        data.qpos[model.jnt_qposadr[leg]] = qs[i]
        data.qpos[model.jnt_qposadr[wheel]] = [.17, 1.59, 3.2, 5.]
        data.qvel[:3] = root[7:10]
        data.qvel[3:6] = rot.T @ root[10:13]
        data.qvel[model.jnt_dofadr[leg]] = speeds[i]
        data.qvel[model.jnt_dofadr[wheel]] = [4.1, -6.8, 7.2, -4.5] if i != 1 else .4 / .0975
        mujoco.mj_forward(model, data)
        axis = data.xaxis[wheel]
        lateral = axis[:, :2] / np.linalg.norm(axis[:, :2], axis=-1, keepdims=True)
        arm = ik.arm_to_contact(axis)
        columns, center = [], []
        jac = np.zeros((3, model.nv))
        for pos, body, n, offset in zip(data.xpos[bodies], bodies, lateral, arm, strict=True):
            mujoco.mj_jac(model, data, jac, None, pos + offset, int(body))
            columns.append((jac @ data.qvel)[:2] @ n)
            mujoco.mj_jac(model, data, jac, None, pos, int(body))
            center.append(jac @ data.qvel)
        mujoco_speed.append(columns)
        carrier = root[10:13] + speeds[i, ::3, None] * rot[:, 0] + axis * (
            speeds[i, 1::3] + speeds[i, 2::3])[:, None]
        generator_speed.append(wheel_rates(np.asarray(center), carrier, axis, arm)[2])
        az = data.geom_xmat[geom].reshape(-1, 3, 3)[:, 2, 2]
        height_mj.append(data.geom_xpos[geom, 2] - model.geom_size[geom, 0] * np.sqrt(1-az**2)
                         - model.geom_size[geom, 1] * np.abs(az) - floor)
    max_error = [float(np.max(np.abs(x-y))) for x, y in (
        (slip.numpy(), mujoco_speed), (slip.numpy(), generator_speed), (height.numpy(), height_mj))]
    print("wheel_geometry_max_errors", max_error)
    assert max(max_error) < 1e-6
    torch.testing.assert_close(slip[:2], torch.zeros_like(slip[:2]), atol=1e-6, rtol=0.)
    torch.testing.assert_close(slip[2], torch.full_like(slip[2], .18), atol=1e-6, rtol=0.)
    assert (slip[3].abs() > .1).all()
    assert wheel_soft_contact(height[5], .003, .003)[0] < .01
    assert (wheel_soft_contact(height[6], .003, .003) > .5).all()
    if torch.cuda.is_available():
        cuda = wheel_contact_kinematics(*(x.float().cuda() for x in inputs), tread.float().cuda(), floor)
        for a, b in zip(cuda[-2:], (height, slip), strict=True):
            torch.testing.assert_close(a.cpu(), b.float(), atol=1e-6, rtol=0)


def test_slip_stop_gradient_and_bptt(interaction_bank, stability_config):
    bank = interaction_bank
    bank.tread = torch.tensor([[.0975]*4, [.0235]*4, [-.007, .007, -.007, .007]])
    state, action, clip, frame, gate = starting_batch(2)
    state[:, 8] = .30
    state[:, 2] = torch.tensor([.4, 1.])
    state.requires_grad_()
    diag = []
    bank.dense_reward(state, clip, frame, gate, action, action, [torch.zeros(2, dtype=torch.bool)]*5,
                      **stability_config.reward.dense_kwargs(), stability_metrics=diag)
    slip = diag[0][0][4]
    assert slip[0].item() == pytest.approx(-2., abs=1e-5) and abs(slip[1]) < 1e-6
    d = torch.autograd.grad(slip.sum(), state)[0]
    assert d.isfinite().all() and d[:, 2].eq(0.).all() and abs(d[0, 8]) > 1.
    wm = SingleBallWorldModel((), canonical=True).requires_grad_(False)
    with torch.no_grad():
        wm.dynamics.mlp.net[-1].weight[1, DYNAMIC_SIZE] = .2
    actor = CommandTeacher()
    critic = nn.Linear(352, 1).requires_grad_(False)
    cfg = replace(stability_config, actor=ActorConfig(horizon=3))
    batch = (state.detach(), action, clip, frame, gate)
    observed, _ = imagine_rollout(bank, actor, critic, wm, batch, cfg)
    baseline, _ = imagine_rollout(bank, actor, critic, wm, batch,
                                  replace(cfg, reward=replace(cfg.reward, wheel_lateral_slip_weight=0.)))
    grad = torch.autograd.grad((observed - baseline).sum(), actor.actor.net[-1].bias)[0]
    assert grad.isfinite().all() and abs(grad[0]) > 1e-3


def test_five_second_wait_penalty_and_last_step_release(reference, stability_config):
    bank = MotionBank([reference], [0.] * 22, [1.] * 22, "cpu", task=stability_config.task)
    state, action, clip, _, gate = starting_batch(1)
    end = bank.events[clip, 0, GRASP_END]
    state[:, TCP] = state[:, BALL]
    kwargs = replace(stability_config.reward, wheel_lateral_slip_weight=0.).dense_kwargs()

    def step(frame, gate):
        scored, updated, done, _, events = bank.interaction(state, action, clip, frame, gate)
        common = dict(stationary=bank.grasp_waiting(clip, scored, updated), wait_count=updated[:, WAIT])
        with_cost = bank.dense_reward(state, clip, scored, gate, action, action, events, **common, **kwargs)
        without = bank.dense_reward(state, clip, scored, gate, action, action, events,
                                    **common, **{**kwargs, "grasp_wait_penalty_per_second": 0.})
        return scored, updated, done.item(), (with_cost - without).item()

    frame, gate, done, penalty = step(end - 1, gate)
    assert frame.item() == end.item() and penalty == 0. and not done
    for n in range(1, 251):
        frame, gate, done, penalty = step(frame, gate)
        assert gate[0, WAIT] == n and done == (n == 250)
        assert penalty == pytest.approx(-n * .01, abs=1e-6)
    gate[0, WAIT], gate[0, HOLD] = 249, 11
    state[:, CONTACT] = 1.
    frame, gate, done, penalty = step(frame, gate)
    assert frame.item() > end.item() and penalty == 0. and not done
    gate[0, WAIT] = 49
    _, _, done, penalty = step(bank.events[clip, 0, 2], gate)
    assert penalty == 0. and done


def test_stability_checkpoint_migration_is_restricted(interaction_config, stability_config):
    legacy = asdict(interaction_config)
    legacy["reward"] = {k:v for k,v in legacy["reward"].items()
                        if not k.startswith(("root_", "wheel_lateral_", "wheel_contact_", "grasp_wait_"))}
    meta = dict(learning_config=legacy, reward_version=INTERACTION_REWARD_VERSION,
                policy_contract=policy_contract(interaction_config),
                wm_action_normalization=WM_ACTION_NORMALIZATION, wm_state_normalization=WM_REPRESENTATION)
    raw = asdict(stability_config)
    with pytest.raises(ValueError, match="allow-stability-migration"):
        resolve_training_config(raw, meta, None, False)
    cfg, version, _, audit = resolve_training_config(raw, meta, None, False, allow_stability=True)
    assert cfg == stability_config and version == STABILITY_REWARD_VERSION and not audit.get("reset_jaw_output")
    assert audit["before"]["grasp_wait_seconds"] == 3. and audit["after"]["grasp_wait_seconds"] == 5.
    resumed = dict(meta, learning_config=raw, reward_version=version, policy_contract=policy_contract(cfg))
    assert resolve_training_config(None, resumed, None, False)[-1] is None
    for section, key, value in (("action", "jaw_residual_scale_m", .012), ("reward", "yaw_rate_weight", 0.),
                                ("reward", "wheel_position_weight", 0.), ("actor", "horizon", 8)):
        wrong = deepcopy(raw)
        wrong[section][key] = value
        with pytest.raises(ValueError):
            resolve_training_config(wrong, meta, None, True, True, True)


@pytest.fixture
def residual_bank(reference):
    from supermimic.sugarv2.dynamic_actions import residual_action_definition
    cfg = TrainingConfig.from_dict(yaml.safe_load(Path("configs/m1_supermimic_full_residual.yaml").read_text()))
    reference.basket_turn_ends = np.array([20, 60])
    reference.frames[:, 0] = -1.
    reference.frames[:, JOINTS.start:JOINTS.start + 22] = np.arange(22) / 100
    reference.frames[:, JOINTS.start + np.asarray(WHEELS)] = 88.
    reference.frames[:, VELOCITIES.start + np.asarray(WHEELS)] = [1., -2., 3., -4.]
    reference.frames[:, JOINTS.stop - 2:JOINTS.stop] = .024
    bank = MotionBank([reference], [0.] * 22, [1.] * 22, "cpu", action=cfg.action, task=cfg.task)
    bank.set_action_bounds(residual_action_definition(dict(action_default_position=[0.] * 22,
        action_scale=[.1] * 22, action_lower=[-9. if i in WHEELS else -.5 for i in range(22)],
        action_upper=[9. if i in WHEELS else .5 for i in range(22)])))
    return bank, cfg


def test_full_reference_residual_matches_physical_coordinates_and_bptt(residual_bank):
    from supermimic.sugarv2.dynamic_reference import BASKET_WAIT
    bank, cfg = residual_bank
    state, last, clip, _, _ = starting_batch(2)
    frame = torch.full_like(clip, 20)
    gate = torch.zeros(2, bank.gate_size, dtype=torch.long)
    gate[:, PLACE] = 1
    gate[1, BASKET_WAIT] = 1
    logits = torch.zeros(2, 23, requires_grad=True)
    action = bank.execute(logits, clip, frame, gate=gate)
    commands = action[:, :-1] * bank.motor_scale + bank.motor_center
    torch.testing.assert_close(commands[0, bank.wheels], torch.tensor([1., -2., 3., -4.]))
    torch.testing.assert_close(commands[1, bank.wheels], torch.zeros(4))
    torch.testing.assert_close(commands[:, bank.positions], torch.arange(22)[bank.positions].expand(2, -1) / 100)
    torch.testing.assert_close(jaw_slide(action[:, -1]), torch.full((2,), .024))
    action.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().min() > 0
    act = bank.execute(torch.full_like(logits, 10.), clip, frame, gate=gate)
    assert (act[:, bank.positions] <= 1).all() and (act[:, bank.positions] == 1).any()

    cfg = replace(cfg, actor=replace(cfg.actor, horizon=2), reward=replace(cfg.reward, wheel_lateral_slip_weight=0.))
    torch.manual_seed(6)
    actor = CommandTeacher()
    wm = SingleBallWorldModel((32, 32), canonical=True)
    from supermimic.sugarv2.dynamic_reference import CONTEXT_SIZE
    from supermimic.sugarv2.ball_teacher import GOAL_SIZE
    critic = nn.Linear(CONTEXT_SIZE + GOAL_SIZE, 1)
    wm.requires_grad_(False)
    result, _ = imagine_rollout(bank, actor, critic, wm, (state, last, clip, frame, gate), cfg)
    result.mean().backward()
    head = actor.actor.net[-1].weight.grad
    assert torch.isfinite(head).all() and head[bank.legs].abs().sum() > 0
    assert head[bank.wheels].abs().sum() > 0 and head[bank.arms].abs().sum() > 0 and head[-1].abs().sum() > 0


def test_basket_gate_is_post_turn_wraps_and_does_not_rearm(residual_bank):
    from supermimic.sugarv2.dynamic_reference import BASKET_WAIT
    bank, _ = residual_bank
    state, action, clip, _, _ = starting_batch(1)
    gate = torch.zeros(1, bank.gate_size, dtype=torch.long)
    state[:, 0] = -1.
    state[:, 3:7] = quat_from_yaw(torch.tensor([1.]))
    state[:, CONTACT] = 1.
    state[:, TCP] = state[:, BALL]
    state[:, BALL.stop - 1] = state[:, TCP.stop - 1] = .12
    gate[:, PLACE] = 1
    boundary = bank.basket_turn_ends[:, 0]
    def step(frame, bookkeeping):
        return bank.interaction(state, action, clip, frame, bookkeeping)
    frame, gate, done, *_ = step(boundary - 2, gate)
    assert frame == boundary - 1 and not gate[:, BASKET_WAIT].any() and not done.any()
    frame, gate, done, *_ = step(frame, gate)
    assert frame == boundary and gate[:, BASKET_WAIT] == 1 and not done.any()
    assert bank.get_future(clip, frame, gate)[..., COMMAND].eq(0).all()
    for n in range(1, 251):
        frame, gate, done, *_ = step(frame, gate)
        assert frame == boundary and gate[:, BASKET_WAIT] == n + 1 and done.item() == (n == 250)
    gate[:, BASKET_WAIT] = 250
    state[:, :2] = torch.tensor([[1., -.01]])
    state[:, 3:7] = quat_from_yaw(torch.tensor([-np.pi + .08]))
    frame, gate, done, *_ = step(frame, gate)
    assert frame == boundary + 1 and not gate[:, BASKET_WAIT].any() and not done.any()
    state[:, 3:7] = quat_from_yaw(torch.tensor([1.]))
    frame, gate, done, *_ = step(frame, gate)
    assert frame == boundary + 2 and not gate[:, BASKET_WAIT].any() and not done.any()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dynamic_bank_preserves_live_and_replay_references(device, reference, tmp_path):
    from types import SimpleNamespace
    from supermimic.sugarv2.dynamic_curriculum import DynamicCurriculum
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def make(n, count):
        record = deepcopy(reference.record)
        record.update(id=str(n), seed=n)
        record["scene"]["balls"] = [record["scene"]["balls"][0]] * count
        return replace(reference, path=tmp_path, record=record, frames=reference.frames.copy() + n,
                       events=np.tile(reference.events[:1], (count, 1)), order=np.arange(count),
                       release_points=np.zeros((count, 3)))

    refs = [make(i, i % 4 + 1) for i in range(8)]
    probabilities = [.25] * 4
    cpu = MotionBank(refs, [0.] * 22, [1.] * 22, "cpu", probabilities)
    learner = cpu if device == "cpu" else MotionBank(refs, [0.] * 22, [1.] * 22, device, probabilities)
    tracker = DynamicCurriculum(cpu, 8)
    lane = SimpleNamespace(reference=torch.tensor([0, 1, 7]))
    replay = Replay(4, 0, device)
    rows = {key: torch.zeros(4, 3) for key in replay.FIELDS}
    rows["clip"] = lane.reference.expand(4, -1).clone()
    replay.append(rows)
    for _ in range(7):
        tracker.stats["0"].finish(False, True, False, 1, 1, False, False)
        tracker.stats["0"].finish(True, False, False, 1, 0, False, False)
    tracker.stats["0"].finish(True, True, True, 1, 1, False, False)
    assert tracker.candidate() is None
    for _ in range(3):
        tracker.stats["0"].finish(True, True, True, 1, 1, False, False)
    assert tracker.candidate() == "0" and tracker.stats["0"].unassisted_success_count == 0
    tracker.verified("0", True)
    tracker.retire(cpu, learner)
    assert not cpu.retiring  # Retain a mastered rehearsal reference.
    tracker.verified("4", True)
    tracker.retire(cpu, learner)
    assert cpu.retiring == {"0"}
    assert not cpu.sample(300, torch.Generator().manual_seed(9)).eq(0).any()
    tracker.reclaim(cpu, learner, lane, replay)
    assert len(cpu.ids) == 8
    lane.reference[0] = 4
    tracker.reclaim(cpu, learner, lane, replay)
    assert len(cpu.ids) == 8  # The last replay block still used the old handle.
    rows["clip"] = lane.reference.expand(4, -1).clone()
    replay.append(rows)
    tracker.reclaim(cpu, learner, lane, replay)
    assert len(cpu.ids) == 7 and tracker.stats["0"].status == "reclaimed"
    assert lane.reference.tolist() == [3, 0, 6]
    assert replay.reference_handles().cpu().tolist() == [[3, 0, 6]] * 4
    torch.testing.assert_close(cpu.at(lane.reference, torch.zeros_like(lane.reference)),
                               torch.stack([torch.from_numpy(refs[i].frames[0]) for i in (4, 1, 7)]))
    for new_id in range(8, 20):
        fresh = make(new_id, 1)
        for target in (cpu,) if learner is cpu else (cpu, learner):
            target.add([fresh])
        tracker.admit([fresh.record], new_id)
        tracker.verified(str(new_id), True)
        tracker.stats[str(new_id)].sample_count = 100
        tracker.retire(cpu, learner)
        assert cpu.retiring == {str(new_id)}
        tracker.reclaim(cpu, learner, lane, replay)
        assert len(cpu.ids) == 7 and cpu.used == 7 * len(reference.frames)
        assert cpu.frames.size(0) == 8 * len(reference.frames)
        torch.testing.assert_close(cpu.frames[:cpu.used], learner.frames[:learner.used].cpu())
    restored = DynamicCurriculum(cpu, 8, tracker.snapshot(cpu))
    assert restored.snapshot(cpu) == tracker.snapshot(cpu)
