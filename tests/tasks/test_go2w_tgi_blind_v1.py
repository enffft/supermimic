"""Small CPU-only checks of the V1 data and geometry contracts."""

from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch

from unisupermimic.rl.algos.supermimic.geometry import flatten_state
from unisupermimic.rl.algos.supermimic.learner import SuperMimicLearner
from unisupermimic.rl.algos.supermimic.networks import Policy, WorldModel
from unisupermimic.rl.algos.supermimic.replay import ReplayBuffer
from unisupermimic.tasks.velocity.go2.heightfield import TerrainHeightField
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.contract import DEFAULT_Q, LAYOUT
from unisupermimic.tasks.velocity.go2w.mdp import Go2WVelocityMdp
from unisupermimic.tasks.velocity.go2w.tgi import (
    TerrainGroundingCfg,
    adaptive_reward,
    ou_noise,
    terrain_query,
)
from unisupermimic.tasks.velocity.go2w.tgi_atlas import GroundedHeightField, write_stairs
from unisupermimic.tasks.velocity.go2w.tgi_contacts import REPLAY_FIELDS, contact_labels
from unisupermimic.tasks.velocity.go2w.tgi_curriculum import (
    GroundedCurriculum,
    GroundedSampler,
    physical_success,
)
from unisupermimic.tasks.velocity.go2w.tgi_logging import paired_action_response, wm_auxiliary_loss


def pose(n=1, height=0.42):
    position = torch.zeros(n, 3)
    position[:, 2] = height
    rotation = torch.eye(3).expand(n, 3, 3).clone()
    return (
        position,
        rotation,
        torch.zeros(n, 3),
        torch.zeros(n, 3),
        torch.tensor(DEFAULT_Q).repeat(n, 1),
        torch.zeros(n, 16),
    )


def test_hydra_and_blind_actor():
    cfg = load_config("go2w_tgi_blind_v1")
    command = cfg.commands["velocity"]
    assert cfg.max_episode_seconds == 35 and command.terrain_max_level == 5
    mdp = Go2WVelocityMdp(terrain=TerrainHeightField.flat(), grounding=command.grounding)
    policy = Policy(
        50, 3, hist=5, hidden=(8,), num_joints=16, goal_mode="direct", direct_spec=mdp.policy_spec
    )
    assert policy.dec[0].in_features == 253
    s = pose()
    action = torch.zeros(1, 16)
    obs = mdp.obs(s, action, torch.zeros(1, 0), torch.zeros(1))
    spy = (s[0] + 3, s[1], s[2] + 10, *s[3:])
    torch.testing.assert_close(obs, mdp.obs(spy, action, torch.zeros(1, 0), torch.zeros(1)))
    assert policy(obs[:, None].expand(-1, 5, -1), torch.zeros(1, 3)).shape == (1, 16)
    assert not hasattr(policy, "enc")
    assert mdp.terrain_feature_dim == 281
    assert (
        TerrainGroundingCfg(scan_resolution=(11, 7), wheel_local_features=False).terrain_dim == 77
    )


def test_severe_collision_is_a_shared_terminal_event_cost_and_keeps_reward_gradient():
    grounding = TerrainGroundingCfg(enabled=True, severe_collision_event_cost=0.20)
    mdp = Go2WVelocityMdp(terrain=TerrainHeightField.flat(), grounding=grounding)
    state = pose()
    action = torch.zeros(1, 16)
    command = torch.zeros(1, 3)
    collision = torch.tensor([0.75], requires_grad=True)
    reward = mdp.reward_transition(state, state, command, action, action)
    penalized = mdp.reward_transition(
        state, state, command, action, action, severe_collision=collision
    )
    torch.testing.assert_close(penalized - reward, torch.tensor([-0.15]))
    derivative, = torch.autograd.grad(penalized.sum(), collision)
    torch.testing.assert_close(derivative, torch.tensor([-0.20]))


def test_imagination_and_environment_share_cutoffs_for_each_domain():
    from unisupermimic.tasks.velocity.go2w.tgi_atlas import (
        last_riser_offset,
        terrain_domain_boundary,
    )

    grounding = TerrainGroundingCfg(enabled=True)
    mdp = Go2WVelocityMdp(grounding=grounding)
    domain = torch.arange(8)
    origin = torch.tensor([[0.0, -28.0], *[[10.6, y] for y in range(-20, 32, 8)]])
    traversal = torch.zeros(8, 10)
    traversal[:, 3] = origin[:, 0] + last_riser_offset(domain, grounding.tread)
    traversal[:, 4] = origin[:, 1]
    position = torch.cat((origin.repeat(2, 1), torch.zeros(16, 1)), -1)
    position[8:, 1] += 3.6
    expected = terrain_domain_boundary(position, domain.repeat(2), origin.repeat(2, 1))
    actual = mdp.imagination_boundary(position, dict(command_domain=domain, traversal=traversal), 2)
    assert not expected[:8].any()
    assert expected[8:].all()
    torch.testing.assert_close(actual, expected)


def test_exact_steps_scan_slope_and_gradient(tmp_path):
    cfg = TerrainGroundingCfg(enabled=True)
    xml = tmp_path / "stairs.xml"
    write_stairs(xml, cfg)
    root = ET.parse(xml).getroot()
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    base = TerrainHeightField(torch.zeros(2, 2), (0, 0, 0), (26, 34))
    field = GroundedHeightField.from_model(base, model, 6)
    x = 16 + 1.4
    # Last row, multi-stair up and down. Offsets straddle an exact vertical face.
    xs = torch.tensor([x - 0.001, x + 0.001, x + 0.301, x + 0.601, x + 0.901])
    up = torch.stack((xs, torch.full_like(xs, 20)), -1)
    down = torch.stack((xs, torch.full_like(xs, 28)), -1)
    torch.testing.assert_close(field.ground_height(up), torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8]))
    torch.testing.assert_close(field.ground_height(down), torch.tensor([0.8, 0.6, 0.4, 0.2, 0.0]))
    assert not field.contains(torch.tensor([[30.0, 0.0]])).item()
    slope = TerrainHeightField(torch.tensor([[0.0, 1.0], [0.0, 1.0]]), (0, 0, 0), (2, 2))
    s = pose()
    s[0].requires_grad_()
    features = terrain_query(s, slope, cfg, features_only=True)
    features[0, 0].backward()
    torch.testing.assert_close(s[0].grad, torch.tensor([[-0.25, 0.0, 1.0]]))
    normal, relief, valid, clearance, valid_wheels = terrain_query(
        s, slope, TerrainGroundingCfg(relief_mode="plane_residual")
    )
    assert normal[0, 0] < -0.2 and relief.item() < 1e-5
    assert valid.item() and valid_wheels.all() and clearance.shape == (1, 4)
    yaw90 = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    rotated = (s[0], yaw90, *s[2:])
    torch.testing.assert_close(
        terrain_query(rotated, slope, cfg)[0],
        normal,
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    "command",
    [(0.5, 0.0, 0.0), (0.0, 0.35, 0.0), (0.0, 0.0, 0.6), (0.3, -0.25, 0.5), (0.0, 0.0, 0.0)],
)
def test_adaptive_rewards(command):
    cfg = TerrainGroundingCfg()
    flat = TerrainHeightField.flat()
    s = pose(3, height=0.52)
    goals = torch.tensor(command).repeat(3, 1)
    s[2][0, :2] = goals[0, :2]
    s[3][0, 2] = goals[0, 2]
    s[2][2, :2] = goals[0, :2] * 1.5 + torch.tensor([0.0, 0.1])
    s[3][2, 2] = goals[0, 2] * 1.5 + 0.1
    s[2].requires_grad_()
    query = terrain_query(s, flat, cfg)
    values, _, gate = adaptive_reward(
        s, goals, s[4][0], query, torch.tensor([0.0, 0.0, 1.0]), cfg, 0.35, 2.5
    )
    tracking = values["track_xy"] + values["track_yaw"]
    assert tracking[0] >= tracking[1] and tracking[0] > tracking[2]
    assert values["nonwheel_collision"][2] < 0
    assert values["unnecessary_wheel_lift"].max() < 0
    assert gate[0] == pytest.approx(
        float(torch.exp(-goals[0, 1].square() / 0.25**2 - goals[0, 2].square()))
    )
    sum(values.values()).sum().backward()
    assert s[2].grad.isfinite().all()


def test_signed_obstacle_progress_and_release():
    cfg = TerrainGroundingCfg()
    s = pose(3)
    s[2][:, 0] = torch.tensor([0.4, -0.4, 0.0])
    goals = torch.tensor([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.4]])
    field = TerrainHeightField.flat()
    normal, relief, valid, clearance, valid_wheels = terrain_query(s, field, cfg)
    values, _, gate = adaptive_reward(
        s,
        goals,
        s[4][0],
        (normal, relief + 0.12, valid, clearance, valid_wheels),
        torch.zeros(3),
        cfg,
        0.35,
        2.5,
    )
    torch.testing.assert_close(values["obstacle_progress"], torch.tensor([0.5, -0.5, 0.0]))
    assert not gate.any()
    assert not values["unnecessary_wheel_lift"].any()


def test_contact_force_labels_and_noise():
    cfg = TerrainGroundingCfg()
    samples = torch.zeros(3, 5, 4)
    samples[:, 0] = torch.tensor([1.0, 3.0, 4.0, 20.0])
    samples[0, 4] = torch.tensor([1.0, 20.0, 0.0, 0.0])
    samples[1, 4] = torch.tensor([1.0, 0.0, 90.0, 0.0])
    samples[2, 4, 0] = torch.nan
    labels = contact_labels(
        samples,
        pose(3)[1],
        torch.zeros(3, 4, dtype=torch.bool),
        torch.tensor([False, True, False]),
        torch.zeros(3),
        cfg,
    )
    assert labels["wheel_contact"][:, 0].tolist() == [True, True, True]
    assert labels["nonwheel_collision"].tolist() == [[True, False], [False, True], [False, False]]
    assert labels["contact_valid"].tolist() == [True, True, False]
    assert labels["wheel_force"].isfinite().all()
    torch.testing.assert_close(labels["wheel_force"][0, :3].sinh() * 100, samples[0, 0, 1:])
    noise = ou_noise(torch.ones(2, 16), torch.zeros(2, 16), 0.95)
    torch.testing.assert_close(noise, torch.full((2, 16), 0.95))


@pytest.mark.parametrize("horizon", [8, 16, 32])
def test_small_world_model_rollout_heads_and_terminal_mask(horizon):
    cfg = TerrainGroundingCfg(enabled=True, scan_resolution=(11, 7), wheel_local_features=False)
    learner = object.__new__(SuperMimicLearner)
    learner.state_layout = LAYOUT
    learner.cfg = SimpleNamespace(terrain_conditioning=True, terrain_sensor_grad=True)
    learner.mdp = Go2WVelocityMdp(terrain=TerrainHeightField.flat(), grounding=cfg)
    learner.wm = WorldModel(
        hidden=(8, 8),
        state_layout=LAYOUT,
        terrain_dim=77,
        context_dim=0,
        structured=True,
        auxiliary_dims=cfg.auxiliary_dims,
    )
    s = pose(2)
    inputs = flatten_state(s)[:, None].expand(-1, horizon, -1)
    action = torch.zeros(2, horizon, 16, requires_grad=True)
    context = torch.zeros(2, horizon, 0)
    prediction, heads = learner._rollout_predictions(inputs, action, context, auxiliary=True)
    assert [value.shape[-1] for value in heads.values()] == [4, 12, 2]
    assert prediction[2].shape == (2, horizon, 3)
    mask = torch.ones(2, horizon)
    mask[0, 4:] = 0
    labels = {
        name: torch.zeros_like(head, dtype=torch.bool if name != "wheel_force" else torch.float)
        for name, head in heads.items()
    }
    labels["nonwheel_collision"][0, 3, 1] = True
    window = dict(labels, mask=mask, contact_valid=mask.bool())
    loss, metrics = wm_auxiliary_loss(heads, window, cfg)
    assert metrics["nonwheel_collision_severe_positives"] == 1
    loss.backward()
    assert action.grad.isfinite().all() and action.grad.abs().sum() > 0
    assert not action.grad[0, 4:].any()
    response = paired_action_response(
        learner, inputs, action, action, context, inputs, inputs, mask
    )
    assert response[f"h{horizon}_response_count"] == 0


def test_replay_fallback_history_proportions_and_reset():
    replay = ReplayBuffer(
        32,
        2,
        "cpu",
        state_layout=LAYOUT,
        context_dim=0,
        goal_dim=3,
        command_metadata=True,
        terrain_metadata=True,
        domain_count=8,
        level_count=6,
        history_capacity=32,
        history_window=8,
        contact_sampling=(0.5, 0.25, 0.125, 0.125),
        extra_fields=REPLAY_FIELDS
        | {
            "traversal": (10, torch.float32),
            "target_id": ((), torch.long),
            "success_peak": ((), torch.float32),
        },
    )
    for step in range(16):
        row = {name: torch.zeros_like(storage[0]) for name, storage in replay.data.items()}
        row["ep_step"][:] = step % 8
        row["target_id"][:] = step // 8
        row["command_domain"][:] = 4
        row["traversal"][:, 8] = 1
        row["done"][:] = step % 8 == 7
        row["contact_event"][:] = step >= 8
        row["nonwheel_collision"][:, 1] = step == 15
        row["traversal_success"][0] = step == 15
        replay.add(row)
        if step == 7:
            replay.sample_windows(16, 8)
            assert replay.contact_mix_counts == [16, 0, 0, 0]
    windows = replay.sample_windows(16, 8)
    assert replay.contact_mix_counts == [24, 4, 2, 2]
    assert windows["mask"].all() and not windows["done"][:, :-1].any()
    assert torch.all(windows["ep_step"].diff(dim=1) == 1)
    starts, history = replay.successful_actor_starts(2, 5)
    assert starts["g"].shape == (2, 3) and history["s"].shape == (2, 5, LAYOUT.state_dim)


def test_fixed_quotas_signed_commands_and_physical_promotion():
    c = load_config("go2w_tgi_blind_v1").commands["velocity"]
    sampler = GroundedSampler(c, "cpu")
    domain = torch.zeros(4096, dtype=torch.long)
    goal, mode, _, _ = sampler.sample(domain, torch.zeros(4096, 7, dtype=torch.long))
    y = goal[mode == 3, 1]
    assert (y > 0.2).sum() > 20 and (y < -0.2).sum() > 20
    assert abs(float((y > 0).float().mean()) - 0.5) < 0.05
    cur = GroundedCurriculum(100, np.zeros((6, 8, 3)), c.curriculum, domain[:100].clone(), "cpu")
    assert torch.bincount(cur.fixed_domain).tolist() == [20, 10, 5, 5, 15, 10, 25, 10]
    ids = ((cur.fixed_domain == 4) & (cur.coverage_level < 0)).nonzero().flatten()[:2]
    cur.episode_ended[ids] = True
    cur.steps[ids] = 100
    cur.max_safe_progress[ids] = 5
    cur.curriculum_crossed_obstacle[ids] = True
    cur.traversal_success[ids[1]] = True
    cur._mastery(ids)
    assert cur.mastery[ids].tolist() == [0, 1]
    command = SimpleNamespace(
        traversal=torch.tensor([[2.0, 0.0, 0.42, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0]]).expand(2, -1),
        curriculum=SimpleNamespace(
            in_channel=torch.ones(2, dtype=torch.bool),
            episode_fall=torch.zeros(2, dtype=torch.bool),
            episode_collision=torch.zeros(2, dtype=torch.bool),
        ),
        success_hold=torch.full((2,), 9, dtype=torch.long),
    )
    s = pose(2)
    s[0][:, 0] = 2.0
    contacts = {
        "contact_valid": torch.ones(2, dtype=torch.bool),
        "wheel_contact": torch.tensor([[True, True, True, True], [True, False, False, False]]),
        "nonwheel_collision": torch.zeros(2, 2, dtype=torch.bool),
    }
    assert physical_success(command, s, contacts, torch.zeros(2, dtype=torch.bool)).tolist() == [
        True,
        False,
    ]


@pytest.mark.parametrize("horizon", [8, 16, 32])
def test_shared_actor_critic_update_from_tiny_cpu_replay(tmp_path, horizon):
    from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig
    from unisupermimic.rl.contracts.supermimic import SUPERMIMIC_STATE_KEY

    grounding = TerrainGroundingCfg(
        enabled=True, scan_resolution=(11, 7), wheel_local_features=False
    )
    mdp = Go2WVelocityMdp(terrain=TerrainHeightField.flat(), unified=True, grounding=grounding)
    task = load_config("go2w_tgi_blind_v1")
    # Factory normally attaches the generated-terrain contract before learner init.
    from unisupermimic.tasks.velocity.go2w.terrain import unified_terrain

    task.scene.terrain = unified_terrain(grounded=True)
    term = SimpleNamespace(cfg=task.commands["velocity"])
    base_state = flatten_state(pose(2))
    env = SimpleNamespace(
        supermimic_mdp=mdp,
        device="cpu",
        num_envs=2,
        cfg=task,
        state=SimpleNamespace(
            info={
                SUPERMIMIC_STATE_KEY: {
                    "s": base_state,
                    "f": torch.zeros(2, dtype=torch.long),
                    "xi": torch.zeros(2, 0),
                }
            }
        ),
        command_manager=SimpleNamespace(get_term=lambda name: term),
    )
    cfg = SuperMimicConfig(
        compile=False,
        amp="none",
        pi_opt="adam",
        wm_opt="adam",
        goal_mode="direct",
        horizon=horizon,
        hist=5,
        goal_frames=1,
        wm_structured=True,
        checkpoint_replay=True,
        terrain_training=True,
        terrain_conditioning=True,
        critic_terrain_conditioning=True,
        pi_batch=2,
        wm_batch=2,
        buffer_steps=10,
        wm_window=8,
        strict_finite=True,
        critic_epochs=1,
        critic_minibatches=1,
        wm_hidden=(8,),
        policy_hidden=(8,),
        critic_hidden=(8,),
    )
    learner = SuperMimicLearner(env, cfg, tmp_path)
    hazard = torch.full((horizon * cfg.pi_batch,), 0.8, requires_grad=True)
    mdp.soft_termination = lambda state, frames: hazard
    for step in range(8):
        row = {name: torch.zeros_like(storage[0]) for name, storage in learner.buffer.data.items()}
        row.update(s=base_state, s1=base_state.clone())
        row["s1"][:, 7] = 0.01
        row["traversal"][:, 8] = 1.0
        row["command_mode"][:] = 1
        row["g"][:, 0] = 0.25
        row["ep_step"][:] = step
        row["contact_valid"][:] = True
        learner.buffer.add(row)
    loss, error = learner.wm_update()
    assert torch.stack((loss, error)).isfinite().all()
    losses = learner.policy_update()
    assert torch.stack(losses).isfinite().all()
    assert losses[3] > 0
    assert hazard.grad is None


def test_native_contact_sensor_world_force_orientation():
    # A single loaded sphere gives an analytic contact direction without stepping.
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><geom name="ground" type="plane" size="1 1 .1"/>
        <body name="wheel" pos="0 0 .095"><freejoint/>
        <geom name="wheel_geom" type="sphere" size=".1"/></body>
        </worldbody><sensor><contact name="load" body1="world" geom2="wheel_geom"
        data="found force" reduce="netforce"/></sensor></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    found, fx, fy, fz = data.sensor("load").data
    assert found == 1 and abs(fx) < 1e-8 and abs(fy) < 1e-8 and fz > 0.0


def test_contact_peak_preserves_prior_impact_and_final_wheel_state():
    cfg = TerrainGroundingCfg()
    final = torch.zeros(2, 5, 4)
    final[0, 0] = torch.tensor([1, 0, 0, 9])
    labels = contact_labels(
        final,
        pose(2)[1],
        torch.zeros(2, 4, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2),
        cfg,
        earlier=(torch.tensor([18.0, 80.0]), torch.ones(2, dtype=torch.bool)),
    )
    assert labels["nonwheel_collision"].tolist() == [[True, False], [False, True]]
    assert labels["wheel_contact"][:, 0].tolist() == [True, False]
    torch.testing.assert_close(labels["wheel_force"][0, 2].sinh() * 100, torch.tensor(9.0))


def test_flat_strip_boundary_and_signed_tracking_mastery():
    from unisupermimic.tasks.velocity.go2w.tgi_atlas import flat_atlas_boundary
    from unisupermimic.tasks.velocity.go2w.tgi_curriculum import pure_skill

    points = torch.tensor([[7.5, -28.0, 0.4], [0.0, -24.44, 0.4], [23.6, -28.0, 0.4]])
    assert flat_atlas_boundary(points).tolist() == [False, True, True]
    c = load_config("go2w_tgi_blind_v1").commands["velocity"]
    cur = GroundedCurriculum(
        20, np.zeros((6, 8, 3)), c.curriculum, torch.zeros(20, dtype=torch.long), "cpu"
    )
    cur.fixed_domain.zero_()
    cur.coverage_level.fill_(-1)
    command = torch.tensor([[0.0, 0.2, 0.0], [0.0, -0.2, 0.0], [0.0, 0.2, 0.0], [0.2, 0.2, 0.0]])
    assert pure_skill(command).tolist() == [3, 4, 3, -1]
    command = command.repeat(5, 1)
    state = pose(20)
    state[2][:, :2] = command[:, :2]
    state[2][1, 1] = -0.6
    state[2][2, 0] = 0.25
    for _ in range(55):
        cur.observe(state, command, torch.zeros(20, dtype=torch.bool))
    cur.episode_ended[:] = True
    cur._mastery(torch.arange(20))
    assert cur.flat_levels[:4].amax(1).tolist() == [1, 0, 0, 0]
