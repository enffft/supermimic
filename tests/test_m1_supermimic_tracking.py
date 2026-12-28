"""M1 SuperMimic replay, integration and optimizer equivalence."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.kinematics.rotations import quat_apply, quat_from_yaw, quat_mul
from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, QD, TCP, Q
from supermimic.sugarv2.command_latent import (
    motor_coordinates,
    physical_observation,
)
from supermimic.sugarv2.dynamic_execution import ExecutionSpec, compose_motion, motion_to_motor23
from supermimic.sugarv2.dynamic_ppo_reward import RewardContext
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    DYNAMIC_SIZE,
    FRAME_SIZE,
    JOINTS,
    PLACE,
    REF_TCP,
    TCP_VEL,
    TOOL,
    VELOCITIES,
    MotionBank,
    Reference,
)
from supermimic.sugarv2.dynamic_wheels import wheel_geometry
from supermimic.sugarv2.tracking_control import explored_motor, new_pd_actor
from supermimic.sugarv2.tracking_imagination import (
    TrackingImagination,
    execute_teacher,
    lambda_returns,
)
from supermimic.sugarv2.tracking_model_learning import (
    LearningClock,
    TrackingLearner,
    actor_rate,
    fit_world_model,
)
from supermimic.sugarv2.tracking_model_replay import TrackingReplay
from supermimic.sugarv2.tracking_reward import (
    REWARD_CONFIG,
    ReferenceTrackingReward,
    joint_tracking,
)
from supermimic.sugarv2.tracking_world_model import STATE_DIM, TrackingWorldModel, world_model_loss


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(6)
    yield
    torch.set_num_threads(before)


def state(rows):
    packed = torch.zeros(rows, DYNAMIC_SIZE)
    packed[:, 2:4] = torch.tensor([0.36, 1])
    packed[:, BALL] = torch.tensor([0.35, 0.0, 0.0275])
    packed[:, TOOL.start] = 1.0
    packed[:, Q.stop - 2 : Q.stop] = 0.025
    return packed


def fixture(rows=5):
    spec = ExecutionSpec(
        torch.zeros(22),
        torch.ones(22),
        torch.full((22,), -1.0),
        torch.ones(22),
        torch.full((18,), 50.0),
        torch.ones(23),
        torch.ones(18),
    )

    def kinematics(position, orientation, linear, angular, joints, speeds):
        offset = torch.stack(
            (0.35 + 0.05 * joints[:, 16], joints[:, 17] * 0.05, joints[:, 18] * 0.05), -1
        )
        shift = quat_apply(orientation, offset)
        return (
            position + shift,
            orientation,
            linear + torch.cross(angular, shift, dim=-1) + 0.05 * speeds[:, 16:19],
        )

    packed = state(rows)
    pose, quat, speed = kinematics(
        packed[:, :3],
        packed[:, 3:7],
        packed[:, 7:10],
        packed[:, 10:13],
        packed[:, Q],
        packed[:, QD],
    )
    packed[:, TCP], packed[:, TOOL], packed[:, TCP_VEL] = pose, quat, speed
    record = {
        "id": "trajectory",
        "grasp_center_tool_m": [0.0, 0.0, 0.134],
        "scene": {
            "basket_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "floor_height": 0.0,
            "basket_inner_size": [0.45, 0.35],
            "basket_height": 0.18,
            "basket_thickness": 0.015,
            "ball_mass": 0.05,
            "balls": [{"radius": 0.0275, "position": [0.35, 0.0, 0.0275]}],
        },
    }
    frames = np.zeros((200, FRAME_SIZE), np.float32)
    frames[:, 0] = np.arange(200) * 0.002
    frames[:, 2:4] = [0.36, 1.0]
    frames[:, REF_TCP] = [0.4, 0.0, 0.36, 1.0, 0.0, 0.0, 0.0]
    reference = Reference(
        Path("."),
        record,
        frames,
        np.array([[90, 95, 105, 130, 145, 170]]),
        np.array([0]),
        np.array([[0.0, 0.0, 0.34]]),
    )
    bank = MotionBank([reference], [0.0] * 22, [1.0] * 22, "cpu", assist_hold=True)
    bank.execution_spec = spec
    bank.tread = torch.tensor([[0.06] * 4, [0.01] * 4, [0.0] * 4])
    bank.wheel_coefficients = tuple(tensor.to(packed) for tensor in wheel_geometry())
    actor = new_pd_actor(spec, "cpu", historical=True)
    model = TrackingWorldModel(spec, 0.0, kinematics, hidden=(32, 32, 32))
    model.requires_grad_(False)
    reward = ReferenceTrackingReward(SimpleNamespace(count=rows, bank=bank))
    seed = {
        "state": packed,
        "previous": torch.zeros(rows, 23),
        "contacts": torch.zeros(rows, 6),
        "clip": torch.zeros(rows, dtype=torch.long),
        "frame": torch.arange(rows),
        "gate": torch.zeros(rows, bank.gate_size, dtype=torch.long),
        "cleared": torch.zeros(rows, dtype=torch.bool),
        "touched": torch.zeros(rows, dtype=torch.bool),
    }
    seed["history"] = physical_observation(packed, seed["previous"], 0.0)[:, None].repeat(1, 10, 1)
    return TrackingImagination(bank, actor, model, reward), seed


def gradients(module):
    return torch.cat([parameter.grad.flatten() for parameter in module.parameters()])


def compare_optimizers(module_a, module_b, opt_a, opt_b, count):
    for left, right in zip(module_a.parameters(), module_b.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
        for name in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                opt_a.state[left][name], opt_b.state[right][name], atol=2e-8, rtol=2e-4
            )
        assert opt_a.state[left]["step"] == count


def wm_batch(imagination, seed):
    steps = 8
    model = imagination.model
    state = seed["state"]
    motor = torch.randn(len(state), steps, 23) * 0.15
    action = motor[:, 0]
    connected = torch.zeros(len(state), dtype=torch.bool)
    nxt = model(state, action, seed["previous"], seed["contacts"], connected).state
    valid = torch.arange(steps)[None] < torch.tensor([8, 2, 1, 6, 0])[:, None]
    event_valid = valid.clone()
    event_valid[1:3] = False
    return {
        "state": state[:, None].repeat(1, steps, 1).masked_fill(~valid[..., None], float("nan")),
        "next": nxt[:, None].repeat(1, steps, 1).masked_fill(~valid[..., None], float("nan")),
        "contacts": seed["contacts"][:, None].repeat(1, steps, 1),
        "next_contacts": torch.rand(len(state), steps, 6).masked_fill(
            ~event_valid[..., None], float("nan")
        ),
        "motor": motor,
        "previous": motor.roll(1, 1),
        "connected": connected[:, None].expand(-1, steps),
        "valid": valid,
        "event_valid": event_valid,
    }


@pytest.mark.parametrize("no_events", [False, True])
def test_masked_h8_full_batch_and_micro_adam(no_events):
    imagination, seed = fixture()
    batch = wm_batch(imagination, seed)
    if no_events:
        batch["event_valid"].fill_(False)
    model = imagination.model.requires_grad_(True)
    copy_model = copy.deepcopy(model)
    full, micro = [torch.optim.Adam(m.parameters(), lr=2e-4) for m in (model, copy_model)]
    all_loss, all_norm = fit_world_model(model, full, batch, 5)
    split_loss, split_norm = fit_world_model(copy_model, micro, batch, 2)
    torch.testing.assert_close(all_loss, split_loss, atol=5e-7, rtol=1e-5)
    torch.testing.assert_close(all_norm, split_norm)
    torch.testing.assert_close(gradients(model), gradients(copy_model))
    compare_optimizers(model, copy_model, full, micro, 1)


def test_h8_recursion_does_not_read_future_true_states():
    imagination, seed = fixture()
    batch = wm_batch(imagination, seed)
    baseline = world_model_loss(imagination.model, batch)
    batch["state"][:, 1:] = float("nan")
    replaced = world_model_loss(imagination.model, batch)
    for left, right in zip(baseline, replaced, strict=True):
        torch.testing.assert_close(left, right, atol=0.0, rtol=0.0)


def test_actor_full_h32_and_equivalent_critic_targets():
    imagination, seed = fixture()
    args = SimpleNamespace(actor_lr=6e-5, actor_micro=5, actor_ramp=1, actor_hold=0, actor_decay=0)
    learner = TrackingLearner(imagination, args, torch.device("cpu"))
    trace = []
    result = imagination.rollout(seed, learner.target, 32, 0.99, 0.95, trace=trace)
    first_motor = trace[0][0]
    late_reward = torch.autograd.grad(trace[-1][1].sum(), first_motor, retain_graph=True)[0]
    terminal = torch.autograd.grad(result[1], first_motor, retain_graph=True)[0]
    assert late_reward.norm() > 1e-6
    assert terminal.norm() > 1e-7
    assert not result[2].requires_grad and not result[3].requires_grad
    modules = [learner.model, learner.target]
    frozen = [copy.deepcopy(module.state_dict()) for module in modules]
    sliced = copy.deepcopy(learner)
    sliced.args = replace_like(args, actor_micro=2)
    full, all_metrics = learner.actor_update(seed, gradient_diagnostics=True)
    micro, split_metrics = sliced.actor_update(seed)
    for a, b in zip(full, micro, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    for name in ("process_return", "terminal_bootstrap", "gradient_norm"):
        assert all_metrics[name] == pytest.approx(split_metrics[name], rel=2e-5)
    assert (
        all_metrics["reward_gradient_norm"] > 0.0 and all_metrics["bootstrap_gradient_norm"] > 0.0
    )
    assert all(p.grad is not None for p in learner.actor.encoder.parameters())
    assert all(p.grad is not None for p in learner.actor.decoder.parameters())
    torch.testing.assert_close(
        gradients(learner.actor), gradients(sliced.actor), atol=1e-6, rtol=2e-5
    )
    compare_optimizers(
        learner.actor, sliced.actor, learner.optimizers["actor"], sliced.optimizers["actor"], 1
    )
    for module, values in zip(modules, frozen, strict=True):
        assert all(p.grad is None for p in module.parameters())
        assert all(torch.equal(values[name], value) for name, value in module.state_dict().items())
    learner.fit_critic(full)
    for name, target in learner.target.named_parameters():
        expected = frozen[1][name].lerp(dict(learner.critic.named_parameters())[name], 0.02)
        torch.testing.assert_close(target, expected, atol=0.0, rtol=0.0)
    assert (
        learner.clock.actor_updates,
        learner.clock.critic_updates,
        learner.clock.target_updates,
    ) == (1, 20, 1)


def replace_like(namespace, **values):
    return SimpleNamespace(**(vars(namespace) | values))


def test_state_contract_equivariance_and_jaw_order():
    imagination, seed = fixture()
    model = imagination.model
    packed, contacts = seed["state"], seed["contacts"]
    packed[:, QD] = torch.arange(24) * 0.01
    moved = packed.clone()
    yaw = quat_from_yaw(torch.full((len(packed),), 0.8))
    for field in (slice(0, 3), BALL, TCP):
        moved[:, field] = quat_apply(yaw, packed[:, field]) + torch.tensor([1.0, 2.0, 0.0])
    for field in (slice(7, 10), slice(10, 13), BALL_VEL, TCP_VEL):
        moved[:, field] = quat_apply(yaw, packed[:, field])
    for field in (slice(3, 7), TOOL):
        moved[:, field] = -quat_mul(yaw, packed[:, field])
    local = model.local_state(packed, contacts)
    assert local.shape == (len(packed), STATE_DIM)
    torch.testing.assert_close(local, model.local_state(moved, contacts), atol=1e-6, rtol=1e-6)
    motor = seed["previous"]
    next_real = model(packed, motor, motor, contacts, seed["cleared"]).state
    next_moved = model(moved, motor, motor, contacts, seed["cleared"]).state
    torch.testing.assert_close(next_real[:, Q], next_moved[:, Q])
    torch.testing.assert_close(next_real[:, QD], next_moved[:, QD])
    torch.testing.assert_close(next_real[:, Q.stop - 2], next_real[:, Q.stop - 1])
    for field in (slice(0, 3), BALL, TCP):
        torch.testing.assert_close(
            quat_apply(yaw, next_real[:, field]) + torch.tensor([1.0, 2.0, 0.0]),
            next_moved[:, field],
            atol=1e-6,
            rtol=1e-6,
        )


def test_ring_replay_keeps_terminal_label_and_cross_target_history():
    imagination, seed = fixture(rows=1)
    replay = TrackingReplay(14, 1, *motor_coordinates(imagination.spec), 0.0)
    row = {name: value for name, value in seed.items() if name != "history"}
    row = row | {
        "next": row["state"],
        "next_contacts": row["contacts"],
        "motor": row["previous"],
        "connected": torch.zeros(1, dtype=torch.bool),
        "reward": torch.zeros(1),
    }

    def append(t, timeout=9, switch=20):
        state_at_t = row["state"].clone()
        state_at_t[:, 2] = float(t)
        replay.add(
            row
            | {
                "state": state_at_t,
                "done": torch.zeros(1, dtype=torch.bool),
                "timeout": torch.tensor([t == timeout]),
                "switch": torch.tensor([t == switch]),
            }
        )

    for time in range(23):
        append(time)
    candidates = replay.actor_candidates()
    assert candidates.tolist() == [[19, 0], [20, 0], [21, 0], [22, 0]]
    rng = torch.Generator().manual_seed(40)
    window = replay.sample_world_model(100, 8, rng)
    starts = window["state"][:, 0, 2]
    sample = starts == 15
    assert sample.any()
    assert window["valid"][sample][0].tolist() == [True] * 6 + [False] * 2
    assert torch.equal(window["event_valid"], window["valid"])
    latest = replay.sample_actor(1, candidates[-1:], rng)
    assert latest["history"][0, :, 74].tolist() == list(map(float, range(13, 23)))
    new = TrackingReplay(14, 1, replay.center, replay.scale, 0.0)
    new.load_state_dict(replay.state_dict())
    torch.testing.assert_close(new.actor_candidates(), candidates)


def test_td_lambda_and_real_learning_budget():
    reward = torch.tensor([[1.0], [2.0], [300.0]])
    survival = torch.tensor([[1.0], [0.0], [1.0]])
    values = torch.tensor([[4.0], [6.0], [2.0]])
    out = lambda_returns(reward, survival, values, 0.9, 0.8)
    assert out[:, 0].tolist() == pytest.approx([1 + 0.9 * (0.2 * 4 + 0.8 * 2), 2.0, 301.8])
    clock = LearningClock()
    clock.real += 1000
    assert clock.owed == 0
    clock.real += 1048
    assert clock.owed == 1
    clock.cycles += 1
    clock.real += 4 * 2048 + 139
    assert clock.owed == 4
    assert actor_rate(0) == pytest.approx(6e-8)
    assert actor_rate(999) == pytest.approx(6e-5)
    assert actor_rate(1050, hold=1000, decay=50) == pytest.approx(1.2e-5)


def test_pure_pd_matches_zero_feedforward_across_asymmetric_limits():
    imagination, _ = fixture()
    spec = imagination.spec
    motion = torch.randn(100, 23)
    direct = motion_to_motor23(motion, spec)
    zero_feedforward, _ = compose_motion(motion, torch.zeros(100, 18), spec)
    torch.testing.assert_close(direct, zero_feedforward, atol=0, rtol=0)
    assert torch.count_nonzero(direct[:, -1].abs() == 1) > 50


def test_pd_reward_event_additivity_and_continuous_tcp_gradient():
    imagination, seed = fixture(rows=3)
    reward = imagination.reward
    frame, gate = seed["frame"], seed["gate"]
    following = seed["state"].clone().requires_grad_()
    motor = seed["previous"]
    off = torch.zeros(3, dtype=torch.bool)
    on = ~off
    events = (off, off, off, off, off)
    context = RewardContext(gate, off, off, off, off, off)
    args = (following, seed["clip"], frame, gate, motor, motor)
    base, terms, _, _ = reward.evaluate(*args, events, off, off, context, stationary=off)
    dropped, drop_terms, _, _ = reward.evaluate(
        *args,
        events,
        on,
        off,
        context._replace(assist_drop=on),
        stationary=off,
    )
    torch.testing.assert_close(dropped, base - 15)
    torch.testing.assert_close(terms["base_position"], drop_terms["base_position"])
    delta = torch.autograd.grad(terms["tcp_coarse"].sum(), following)[0]
    assert delta[:, TCP].norm() > 0
    reward.lane.gate = gate
    reward.lane.assist_step = torch.zeros(3, 4, dtype=torch.bool)
    reward.lane.robot_basket_contact = off
    real, actual_terms = reward(*args, events, off, off, stationary=off)
    torch.testing.assert_close(real, base, atol=0, rtol=0)
    assert all(torch.equal(actual_terms[name], term) for name, term in terms.items())


def test_reference_gripper_capture_precedes_lift_and_releases_after_three_frames():
    imagination, seed = fixture(rows=3)
    bank = imagination.bank
    bank.reference_gripper = True
    bank.freeze_at_grasp_end, bank.grasp_wait_steps = True, 250
    bank.frames[:, JOINTS.stop - 2:JOINTS.stop] = 0.0275
    state, gate, clip = seed["state"], seed["gate"], seed["clip"]
    frame = torch.full_like(seed["frame"], 95)
    state[:, TCP] = state[:, BALL] + torch.tensor([[0., 0., .01], [0., 0., .05], [.04, 0., 0.]])
    raw = torch.randn(3, 23, requires_grad=True)
    motor = execute_teacher(imagination.actor, bank, raw, clip, frame, gate)
    noisy = explored_motor(
        imagination.actor, bank, raw, torch.ones_like(raw), clip, frame, gate, in_motion_units=True
    )
    torch.testing.assert_close(motor[:, -1], torch.full((3,), 0.1))
    torch.testing.assert_close(noisy[:, -1], motor[:, -1])
    assert torch.autograd.grad(motor.sum(), raw)[0][:, -1].count_nonzero() == 0
    controlled, drops, releases = bank.assist_control(state, motor, gate)
    assert controlled[:, ASSIST_ACTIVE].tolist() == [1, 0, 0]
    assert not (drops | releases).any()
    assert bank.grasp_waiting(clip, frame, controlled).tolist() == [False, True, True]
    following, _, done, _, events = bank.interaction(state, motor, clip, frame, controlled)
    assert following.tolist() == [96, 95, 95]
    assert not (events[1] | events[2] | done).any()

    # The same opening is a legal release only over the basket and in place mode.
    controlled[:, ASSIST_ACTIVE] = 1
    controlled[:2, PLACE] = 1
    state[:2, BALL] = bank.basket + torch.tensor([0., 0., .3])
    state[1, BALL] += torch.tensor([1., 0., 0.])
    state[2, BALL] = state[0, BALL]
    motor = motor.detach()
    motor[:, -1] = 1.0
    for _ in range(2):
        controlled, drops, releases = bank.assist_control(state, motor, controlled)
        assert controlled[:, ASSIST_ACTIVE].all() and not (drops | releases).any()
    controlled, drops, releases = bank.assist_control(state, motor, controlled)
    assert drops.tolist() == [False, True, True]
    assert releases.tolist() == [True, False, False]
    assert not controlled[:, ASSIST_ACTIVE].any()


def test_large_joint_error_retains_its_gradient_without_removing_other_rewards():
    error = torch.zeros(1, 12)
    error[0, 2] = 5.29
    error.requires_grad_()
    value = joint_tracking(error, REWARD_CONFIG.leg)
    gradient = torch.autograd.grad(value, error)[0]
    assert value.item() == pytest.approx(.2062, abs=.001)
    assert gradient[0, 2].item() == pytest.approx(-.033185, abs=1e-5)
    assert gradient.count_nonzero() == 1


def test_hard_terminal_keeps_reward_and_absorbs_subsequent_imagination():
    imagination, seed = fixture(rows=2)
    seed["state"][0, 2] = .17
    learner = TrackingLearner(imagination, SimpleNamespace(actor_lr=6e-5), torch.device("cpu"))
    trace, details = [], []
    process, terminal, _, targets, survival = imagination.rollout(
        seed, learner.target, 32, .99, .95, trace=trace, details=details
    )
    assert details[0]["done"][0]
    assert survival[0, 0] == 1 and not survival[1:, 0].any()
    torch.testing.assert_close(targets[0, 0], trace[0][1][0])
    assert not targets[1:, 0].any()
    for _, reward, state in trace[1:]:
        assert reward[0] == 0
        torch.testing.assert_close(state[0], seed["state"][0])
    (process + terminal).backward()
    assert torch.isfinite(gradients(imagination.actor)).all() and survival[-1, 1] > 0


def test_world_model_projects_limited_joints_and_preserves_inward_velocity():
    imagination, seed = fixture(rows=2)
    model = TrackingWorldModel(
        imagination.spec, 0.0, imagination.model.kinematics, hidden=(8,), joint_limits=True
    )
    state = seed["state"].clone()
    knee = int(imagination.bank.legs[2])
    state[:, Q.start + knee] = 1.0
    state[:, QD.start + knee] = torch.tensor([40., -40.])
    state[:, Q.stop - 2:Q.stop] = 0.05
    state[:, QD.stop - 2:QD.stop] = torch.tensor([[2.0], [-2.0]])
    with torch.no_grad():
        model.network.net[-1].weight.zero_()
        motor = seed["previous"]
        prediction = model(state, motor, motor, seed["contacts"], torch.zeros(2, dtype=torch.bool))
    assert prediction.state[:, Q.start + knee].tolist() == pytest.approx([1.0, .2])
    assert prediction.state[:, QD.start + knee].tolist() == pytest.approx([0.0, -40.0])
    assert prediction.state[:, Q.stop - 1].tolist() == pytest.approx([.05, .01])
    assert prediction.state[:, QD.stop - 1].tolist() == pytest.approx([0.0, -2.0])


def test_dynamo_tcp_chain_keeps_mujoco_hinge_branches():
    import mujoco

    from supermimic.kinematics.g1_fk import G1Kinematics

    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body>
              <freejoint/>
              <geom size=".05" mass="1"/>
              <body pos=".2 0 0">
                <joint type="hinge" axis="0 0 1"/>
                <geom size=".03" mass="1"/>
                <body name="tcp" pos=".2 0 0"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
    """)
    fk = G1Kinematics(model, target_body="tcp")
    pos = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8]], requires_grad=True)
    vel = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7]], requires_grad=True)
    expected = fk(pos, vel)
    actual = torch.compile(fk.forward, backend="eager", fullgraph=True)(pos, vel)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert torch.autograd.grad(actual["pos"][0, -1, 1], pos)[0][0, -1].abs() > 0.1
    assert torch.autograd.grad(actual["lin_vel"][0, -1, 1], vel)[0][0, -1].abs() > 0.1


def test_tracking_only_reference_maximum_shared_reward_and_geodesic():
    from supermimic.sugarv2.tracking_reward import (
        REWARD_CONFIGS,
        pseudo_huber_tracking,
        return_upper_bound,
        rotation_error_squared,
    )

    imagination, seed = fixture(rows=3)
    reward = ReferenceTrackingReward(imagination.reward.lane, REWARD_CONFIGS["tracking_only_v1"])
    bank = imagination.bank
    ref = bank.at(seed["clip"], seed["frame"])
    following = seed["state"].clone()
    following[:, :13] = ref[:, :13]
    following[:, Q] = ref[:, JOINTS]
    following[:, QD] = ref[:, VELOCITIES]
    following[:, TCP] = ref[:, REF_TCP][:, :3]
    following[1, 3:7] *= -1
    following.requires_grad_()
    off = torch.zeros(3, dtype=torch.bool)
    events = (off, off, off, off, off)
    context = RewardContext(seed["gate"], off, off, off, off, off)
    args = (following, seed["clip"], seed["frame"], seed["gate"], seed["previous"], seed["previous"])
    value, terms, _, _ = reward.evaluate(*args, events, off, off, context, stationary=off)
    torch.testing.assert_close(value, torch.full_like(value, 7.45))
    assert return_upper_bound(REWARD_CONFIGS["tracking_only_v1"]) == pytest.approx(745.)
    assert return_upper_bound(REWARD_CONFIGS["baseline"]) == pytest.approx(646.)
    gradients = torch.autograd.grad(value.sum(), following)[0]
    assert gradients.isfinite().all()
    torch.testing.assert_close(gradients, torch.zeros_like(gradients))
    reward.lane.gate = seed["gate"]
    reward.lane.assist_step = torch.zeros(3, 4, dtype=torch.bool)
    reward.lane.robot_basket_contact = off
    real, actual = reward(*args, events, off, off, stationary=off)
    torch.testing.assert_close(real, value, atol=0, rtol=0)
    assert all(torch.equal(actual[k], v) for k, v in terms.items())
    assert all(terms[k].eq(0).all() for k in ("jaw_position", "approach", "grasp", "placement", "slip", "drop", "tcp_fine"))
    errors = torch.tensor([0., .05, .25, 1., 5.29], requires_grad=True)
    robust = pseudo_huber_tracking(errors.square(), (2., .25))
    grad = torch.autograd.grad(robust.sum(), errors)[0]
    assert robust[0] == 2 and grad[0] == 0
    assert (grad[1:] < 0).all() and grad[-1] < -7.
    angle = torch.tensor([0., .1, .5, 2.], requires_grad=True)
    q = torch.stack((torch.cos(angle/2), torch.sin(angle/2), angle*0, angle*0), -1)
    identity = torch.zeros_like(q)
    identity[:, 0] = 1
    squared = rotation_error_squared(q, identity)
    torch.testing.assert_close(squared, angle.square())
    torch.testing.assert_close(rotation_error_squared(-q, identity), squared)
    torch.testing.assert_close(torch.autograd.grad(squared.sum(), angle)[0], 2*angle)


def test_process_only_actor_keeps_critic_targets_and_ignores_bootstrap_gradient():
    from supermimic.sugarv2.tracking_reward import REWARD_CONFIGS

    imagination, seed = fixture()
    imagination.reward.config = REWARD_CONFIGS["tracking_only_v1"]
    args = SimpleNamespace(actor_lr=6e-5, actor_micro=5, actor_ramp=1, actor_hold=0, actor_decay=0,
                           actor_bootstrap_weight=0.)
    learner = TrackingLearner(imagination, args, torch.device("cpu"))
    params = list(learner.actor.parameters())
    process, terminal, features, targets, _ = imagination.rollout(seed, learner.target, 32, .99, .95)
    expected = torch.autograd.grad(-process, params)
    norm = torch.stack([g.norm() for g in expected]).norm()
    expected_clipped = torch.cat([g.flatten() for g in expected]) * (1/(norm+1e-6)).clamp_max(1.)
    result, metrics = learner.actor_update(seed)
    torch.testing.assert_close(result[0], features.flatten(0,1))
    torch.testing.assert_close(result[1], targets.flatten())
    torch.testing.assert_close(gradients(learner.actor), expected_clipped.clamp(-.1,.1), atol=1e-6, rtol=1e-4)
    assert metrics["actor_bootstrap_weight"] == 0.
    assert metrics["terminal_bootstrap"] == pytest.approx(float(terminal.detach()))


def test_cvae_joint_actor_update_keeps_full_batch_weights_and_other_models_frozen():
    from supermimic.sugarv2.command_latent_cvae import CVAECommandLatentTeacher

    imagination, seed = fixture()
    imagination.actor = CVAECommandLatentTeacher(imagination.actor.decoder)
    args = SimpleNamespace(actor_lr=6e-5, actor_ramp=1, actor_hold=0, actor_decay=0,
                           actor_micro=5, actor_bootstrap_weight=0.,
                           cvae_auxiliary=dict(reconstruction=.25, kl_start=.0001, kl_end=.001,
                                               kl_warmup_updates=2000))
    full = TrackingLearner(imagination, args, torch.device("cpu"))
    micro = copy.deepcopy(full)
    micro.args.actor_micro = 2
    before = {name: copy.deepcopy(module.state_dict()) for name, module in full.models.items() if name != "actor"}
    _, reported = full.actor_update(seed, gradient_diagnostics=True)
    _, split = micro.actor_update(seed)
    for key in ("motion", "kl", "weighted_reconstruction", "weighted_kl"):
        assert reported["cvae"][key] == pytest.approx(split["cvae"][key], abs=1e-6)
    torch.testing.assert_close(gradients(full.actor), gradients(micro.actor), atol=2e-6, rtol=4e-5)
    assert all(value > 0 for value in reported["cvae_parameter_update_norm"].values())
    for name, values in before.items():
        assert all(p.grad is None for p in full.models[name].parameters())
        assert all(torch.equal(tensor, full.models[name].state_dict()[key]) for key, tensor in values.items())


def test_reference_coverage_penalizes_stalled_and_terminated_prefix(tmp_path):
    from supermimic.sugarv2.command_latent_rollout import reference_coverage_metrics

    np.savez(tmp_path / "episode.npz", contact_mask=np.ones((10, 4), dtype=bool))

    def metrics(frames):
        n = len(frames)
        ep = {
            "control_frame": np.asarray(frames),
            "reference_errors": np.zeros((n, 8)),
            "orientation_error_rad": np.zeros(n),
            "action_near_bound": np.zeros((n, 22)),
            "raw_logits": np.zeros((n, 23)),
            "actual_obs_clip": np.zeros((n, 78)),
            "phase": np.zeros(n),
            "pre_wheel_contact": np.ones((n, 4), dtype=bool),
        }
        return reference_coverage_metrics(ep, {"path": str(tmp_path)})

    full = metrics(np.arange(10))
    stalled = metrics(np.zeros(100, dtype=int))
    prefix = metrics(np.arange(3))
    assert full["coverage_tracking_score"] == 1.
    assert stalled["coverage_tracking_score"] == .1
    assert prefix["coverage_tracking_score"] == .3
    assert stalled["wait_seconds"] == pytest.approx(1.98)
    assert full["wheel_contact_agreement"] == 1.
