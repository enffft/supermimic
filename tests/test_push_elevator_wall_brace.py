"""Wall-only training uses no pre-braced reset, press controller or simulated assist."""

import pytest
import torch

pytest.importorskip("unilab")
pytest.importorskip("rsl_rl")

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.unilab.feet import go2_feet_world
from supermimic.push_elevator.wall_brace import WallBraceTask, configure_wall_brace


@pytest.fixture
def wall():
    cfg = configure_wall_brace(ppo.settings(full_mani=True))
    env = ppo.build_env(cfg, num_envs=18, backend="mujoco", key=TaskKey(90, 0.75, 0, "FL"))
    try:
        yield env
    finally:
        env.close()


def test_standing_start_and_unmodified_actions(wall):
    t = wall.task
    assert isinstance(t, WallBraceTask)
    state = t.pose_state()
    geo = t.switch_geometry(state, go2_feet_world(state)[0])
    expected = t.climbing["wall_brace"]["setback"]
    torch.testing.assert_close(geo.toe_setback, torch.full_like(geo.toe_setback, expected))
    torch.testing.assert_close(state[:, 7:19], t.default.expand(t.n, 12))
    assert t.mode.all() and not t.active_head.any() and not t.reset_kind.any()
    assert not t.allow_foot_cap_contact
    action = torch.rand_like(t.previous_action) - 0.5
    t.prepare_action(action)
    torch.testing.assert_close(t.previous_target, t.targets.decode(action))
    t.substep_collision[0] = True
    assert t.fallen()[0] and not t.fall[0]
    t.compute_reward()
    assert t.last_terms["wall/invalid"][0] < 0
    assert t.last_terms["wall/progress"][0] == 0


def test_final_hold_and_promotion_are_stricter_than_ever_braced(wall):
    t = wall.task
    t.braced[:] = True
    t.hold[:] = t.finish_steps
    t.hold[0] -= 1
    t.collision_latched[1] = True
    t.wrong[2] = True
    outcomes = t.episode_outcomes()
    assert outcomes[0, t.OUTCOMES.index("brace_success")]
    final = outcomes[:, t.OUTCOMES.index("finish_stable")]
    assert not final[:3].any() and final[3:].all()
    assert torch.equal(t.promotion_success(t.rows, t.braced), ~t.practice)
    t.hold.zero_()
    assert not t.promotion_success(t.rows, t.braced).any()
    t.best_reach.fill_(1)
    t.best_hold.fill_(1)
    wall.reset()
    assert not (t.best_hold.any() or t.best_reach.any() or t.braced.any())
