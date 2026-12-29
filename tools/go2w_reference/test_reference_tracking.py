"""Regression tests for the pinned V9 tracking reward and its H32 rollout."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from reference_source import TOOL_DIR, aligned_source

DT = .02


class ReferenceTrackingTest(unittest.TestCase):
    def setUp(self):
        from go2w_supermimic.core import reference_tracking

        self.tracking = reference_tracking
        self.config = json.loads((TOOL_DIR / "reference_tracking_config.json").read_text())
        self.default_q = torch.zeros(12)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = torch.tensor([0])

    def clip(self, heading=0., translation=(0., 0.), roll=0.):
        """Write a synthetic world-frame clip with known body-local quantities."""
        time = np.arange(96) * DT
        yaw = 2.5 + time * .9 + heading
        c, s = np.cos(yaw), np.sin(yaw)
        zero, one = np.zeros_like(c), np.ones_like(c)
        yaw_rotation = np.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)
        cr, sr = np.cos(roll), np.sin(roll)
        rotation = yaw_rotation @ np.array(((1, 0, 0), (0, cr, -sr), (0, sr, cr)))
        quat = np.stack((np.cos(yaw / 2) * np.cos(roll / 2),
                         np.cos(yaw / 2) * np.sin(roll / 2),
                         np.sin(yaw / 2) * np.sin(roll / 2),
                         np.sin(yaw / 2) * np.cos(roll / 2)), -1)
        start_rotation = np.array(((np.cos(heading), -np.sin(heading)),
                                   (np.sin(heading), np.cos(heading))))
        xy = np.stack((.07 * np.sin(time), .05 * time), -1) @ start_rotation.T + translation
        pos = np.column_stack((xy, np.full_like(time, .4)))
        lin_b = np.tile((.01, -.035, .012), (len(time), 1))
        ang_b = np.tile((.02, .03, .9), (len(time), 1))
        centers_b = np.array(((.1934, .142, -.4394), (.1934, -.142, -.4394),
                              (-.1934, .142, -.4394), (-.1934, -.142, -.4394)))
        contacts = np.tile((1., 0., 0., 1.), (len(time), 1))
        four_contacts = (time >= .2) & (time <= .6)
        contacts[four_contacts] = 1.
        wheel_rate = np.tile((.4, -.2, .3, -.1), (len(time), 1))
        np.savez(
            self.root / "clip.npz", time=time,
            command=np.tile((0., 0., .9), (len(time), 1)),
            base_pos=pos, base_quat=quat, base_lin_vel=np.einsum("tij,tj->ti", rotation, lin_b),
            base_ang_vel=np.einsum("tij,tj->ti", rotation, ang_b),
            leg_q=np.zeros((len(time), 12)), leg_qd=np.zeros((len(time), 12)),
            wheel_q=time[:, None] * wheel_rate, wheel_qd=wheel_rate,
            wheel_center_fk=centers_b @ rotation.transpose(0, 2, 1) + pos[:, None],
            contact_mask=contacts, wheel_rate_valid=contacts, motion_phase=2 * (1 - contacts))
        manifest = {"format": "synthetic", "generator_commit": "test", "dt": DT, "motions": [
            {"motion_id": "yaw", "nominal_command": [0., 0., .9], "motion_category": "yaw",
             "quality_status": "candidate", "file_path": "clip.npz"}]}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        state = np.column_stack((pos[:, 2], -rotation[:, 2], lin_b, ang_b,
                                 np.zeros((len(time), 24)), wheel_rate))
        pose = np.column_stack((xy, np.arctan2(s, c)))
        bank = self.tracking.ReferenceBank.load(self.root, self.default_q, "cpu")
        return bank, *map(lambda x: torch.as_tensor(x, dtype=torch.float32), (state, pose, contacts))

    def test_matching_state_has_full_reward(self):
        bank, state, pose, contacts = self.clip(roll=.18)
        index = torch.tensor([38])
        target = bank.frame(self.ids, index)
        torch.testing.assert_close(target[:, self.tracking.BASE_LIN], state[index, 4:7])
        torch.testing.assert_close(target[:, self.tracking.BASE_ANG], state[index, 7:10])
        reward, scores = self.tracking.tracking_reward(
            state[index], pose[index], pose[:1], target, self.default_q,
            contact_probability=contacts[index], config=self.config)
        torch.testing.assert_close(reward, torch.ones_like(reward))
        for score in scores.values():
            torch.testing.assert_close(score, torch.ones_like(score))

    def test_joint_world_translation_and_yaw_leave_reward_invariant(self):
        def score(heading, translation):
            bank, state, pose, contacts = self.clip(heading, translation, roll=.18)
            index = torch.tensor([38])
            state[index, 4] += .01
            pose[index, 0] += .02 * np.cos(heading)
            pose[index, 1] += .02 * np.sin(heading)
            return self.tracking.tracking_reward(
                state[index], pose[index], pose[:1], bank.frame(self.ids, index),
                self.default_q, contact_probability=contacts[index], config=self.config)[0]

        original = score(0., (0., 0.))
        self.assertLess(float(original), .99)
        torch.testing.assert_close(original, score(1.3, (6., -2.)))

    def test_h32_from_interior_frame_preserves_episode_origin(self):
        from go2w_supermimic.core.bridge import pose_delta
        from go2w_supermimic.core.imagine import make_imagined_step, rollout
        from go2w_supermimic.core.policy import Actor

        bank, state, pose, contacts = self.clip()
        start, horizon = 24, 32
        i = torch.tensor([start])
        # Verify RSI samples nonzero four-contact frames with room for H32.
        sampled = bank.sample_reset_frames(self.ids.repeat(32), horizon)
        self.assertTrue(bool((sampled > 0).all() and contacts[sampled].bool().all()))
        origin = bank.origin_pose(self.ids, i, pose[i])
        torch.testing.assert_close(origin, pose[:1])
        reference = bank.sequence(self.ids, i, horizon + 1)

        class Model:
            frame = start

            def forward_all(self, *_):
                t = self.frame
                self.frame += 1
                logits = torch.where(contacts[t + 1:t + 2] > 0, 30., -30.)
                return (state[t + 1:t + 2], pose_delta(pose[t:t + 1], pose[t + 1:t + 2]),
                        logits, torch.full((1, 1), -30.))

        class FlatField:
            def scan_with_base(self, state, pose):
                return state.new_zeros((len(state), 1)), state.new_zeros(len(state))

        constants = {"nonwheel_collision": True, "default_q": self.default_q,
                     "reference_tracking": {"weights": {"se2_motion": 1.}, "failure_weight": 0.}}
        seed = {"state": state[i], "previous": torch.zeros(1, 16), "history": torch.zeros(1, 245),
                "command": reference[:, 0, :3], "context": torch.zeros(1, 7), "bias": torch.zeros(1, 12),
                "world_pose": pose[i], "reference": reference, "reference_origin_pose": origin}
        actor, field, model = Actor(hidden=(8,)), FlatField(), Model()
        order = list(range(16))
        step = make_imagined_step(model, actor, constants, {}, order, noise=False, field=field)
        rewards = []

        def traced_step(*args, **kwargs):
            result = step(*args, **kwargs)
            rewards.append(result[6])
            return result

        rollout(model, actor, lambda x: torch.zeros_like(x[..., :1]), seed, constants, {}, order,
                horizon=horizon, dt=DT, noise=False, field=field, step_fn=traced_step)
        self.assertEqual(len(rewards), horizon)
        torch.testing.assert_close(torch.stack(rewards), torch.full((horizon, 1), DT))


    def test_huber_tracking_exploration_and_wrong_axis_gradients(self):
        cfg = json.loads((TOOL_DIR / "reference_tracking_huber_config.json").read_text())
        bank, state, pose, contact = self.clip(roll=.1)
        frame = torch.tensor([40])
        reference = bank.frame(self.ids, frame)
        target = reference.expand(6, -1).clone()
        target[:, self.tracking.BASE_LIN] = torch.tensor([0., .20, 0.])

        def reward_and_gradient(ref, axis, speeds):
            actual = torch.tensor(speeds, requires_grad=True)
            velocity = ref[:, self.tracking.BASE_LIN].clone()
            velocity[:, axis] = actual
            real = torch.cat((state[frame, :4].expand(len(actual), -1), velocity,
                              state[frame, 7:].expand(len(actual), -1)), -1)
            reward, terms = self.tracking.tracking_reward(
                real, None, None, ref, self.default_q, contact_probability=contact[frame].expand(len(actual), -1),
                reference_error=torch.zeros(len(actual), 3), config=cfg)
            return terms["base_linear_velocity"].detach(), torch.autograd.grad(reward.sum(), actual)[0]

        loss, gradient = reward_and_gradient(target, 1, [0., .02, .05, .10, .15, .20])
        self.assertTrue(bool((loss.diff() < 0).all() and (gradient[:-1] > 0).all()))
        self.assertEqual(float(gradient[-1]), 0.)
        target = target[:5].clone()
        target[:, self.tracking.BASE_LIN] = 0.
        loss, gradient = reward_and_gradient(target, 0, [0., -.05, -.20, -1., -2.])
        self.assertTrue(bool((loss.diff() > 0).all() and (gradient[1:] > 0).all()))
        torch.testing.assert_close(gradient[-2:], torch.tensor([.4, .4]))
        self.assertLess(float(torch.exp(torch.tensor(-(.2/.015)**2))), 1e-30)

    def test_bounded_h32_matches_real_se2_and_masks_after_completion(self):
        from go2w_supermimic.core.bridge import pose_delta
        from go2w_supermimic.core.imagine import make_imagined_step, rollout
        from go2w_supermimic.core.policy import Actor

        cfg = json.loads((TOOL_DIR / "reference_tracking_huber_config.json").read_text())
        cfg["regularization"] = dict.fromkeys(cfg["regularization"], 0.)
        bank, state, pose, contacts = self.clip()
        start, horizon, remaining = 50, 32, 9
        i = torch.tensor([start])
        reference = bank.sequence(self.ids, i, horizon + 1)
        # Check that resets select the correct remaining length for different
        # nominal durations and an interior RSI frame.
        bank.end_frame = torch.tensor([300, 600, 1000, 150])
        fixture_ids, starts = torch.arange(4), torch.tensor([0, 120, 395, 0])
        torch.testing.assert_close(bank.episode_steps(fixture_ids, starts), torch.tensor([301, 481, 606, 151]))

        class Model:
            frame = start

            def forward_all(self, *_):
                t = self.frame
                self.frame += 1
                logits = torch.where(contacts[t + 1:t + 2] > 0, 30., -30.)
                delta = pose_delta(pose[t:t + 1], pose[t + 1:t + 2])
                return state[t + 1:t + 2], delta, logits, torch.full((1, 1), -30.)

        class FlatField:
            def scan_with_base(self, state, pose):
                return state.new_zeros((len(state), 1)), state.new_zeros(len(state))

        constants = {"nonwheel_collision": True, "default_q": self.default_q,
                     "limits": torch.tensor([[-3., 3.]]).expand(12, -1),
                     "reference_gamma": .99, "reference_tracking": cfg}
        seed = {"state": state[i], "previous": torch.zeros(1, 16), "history": torch.zeros(1, 245),
                "command": reference[:, 0, :3], "context": torch.zeros(1, 7), "bias": torch.zeros(1, 12),
                "world_pose": pose[i], "reference": reference, "reference_origin_pose": pose[:1],
                "reference_error": torch.zeros(1, 3), "reference_remaining": torch.tensor([[remaining]])}
        field, model, actor = FlatField(), Model(), Actor(hidden=(8,))
        order = list(range(16))
        step = make_imagined_step(model, actor, constants, {}, order, noise=False, field=field)
        errors, rewards = [], []

        def traced_step(*args, **kwargs):
            result = step(*args, **kwargs)
            errors.append(result[-2])
            rewards.append(result[6])
            return result

        objective, _, targets = rollout(
            model, actor, lambda x: torch.full_like(x[..., :1], 2.), seed, constants, {}, order,
            horizon=horizon, dt=DT, noise=False, field=field, step_fn=traced_step)
        torch.testing.assert_close(torch.stack(errors), torch.zeros(horizon, 1, 3), atol=2e-6, rtol=0.)
        self.assertEqual(int(targets[..., 1].sum()), remaining - 1)
        torch.testing.assert_close(torch.stack(rewards[remaining - 1:]), torch.zeros(horizon-remaining+1, 1))
        torch.testing.assert_close(targets[remaining - 2, :, 0], rewards[remaining - 2])
        self.assertLess(float(objective.detach()), 0.)
        # Even the historical -2 m/s wrong-axis case is a better discounted
        # return than immediately failing in the same test window.
        future = torch.tensor([32])
        cost = self.tracking.failure_cost(cfg, future, .99) * DT
        bad_axis = .20 * self.tracking.dual_huber(torch.tensor(2.), [.015, .25, .25], .30) / 2.
        self.assertGreater(float(cost), float(bad_axis * DT * future))



class PhaseInvariantTrackingTest(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace

        from go2w_supermimic.core import reference_tracking as reference
        from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows

        self.ref = reference
        self.cfg = json.loads((TOOL_DIR / "reference_tracking_phase_invariant_config.json").read_text())
        data = torch.zeros(3, 180, reference.FEATURE_DIM)
        data[:, :, reference.WHEEL_VALID] = 1.
        commands = torch.tensor([[0., .05, 0.], [0., -.05, 0.], [0., 0., 0.]])
        data[..., reference.COMMAND] = commands[:, None]
        data[..., reference.BASE_LIN][..., :2] = commands[:, None, :2]
        time = torch.arange(180)
        # Two phase-coupled diagonal groups. Wheel speed encodes the same phase.
        q = data[0, :, reference.LEG_Q]
        q[:, :6] = .2 * torch.sin(time[:, None] * .22)
        q[:, 6:] = -.2 * torch.sin(time[:, None] * .22)
        data[0, :, reference.WHEEL_QD] = .5 * torch.sin(time[:, None] * .22)
        data[1, :, reference.LEG_Q] = q.flip(1)
        data[0, :17, reference.COMMAND] *= .5
        data[0, 147:, reference.COMMAND] = 0.
        self.bank = SimpleNamespace(data=data, commands=commands, lengths=torch.tensor([166, 180, 151]))
        self.matcher = PhaseWindows(self.bank, self.cfg, DT)
        self.weight = torch.ones(1, 32)
        self.ids = torch.tensor([0])
        self.anchor = torch.tensor([65])

    def prediction(self, start, ids=None):
        return self.matcher.targets(self.ids if ids is None else ids, torch.tensor([start]))[..., :16].clone()

    def test_one_contiguous_phase_for_all_coordinates(self):
        shifted = self.prediction(76)
        terms, phase = self.matcher.loss(shifted, self.ids, self.anchor, self.weight)
        self.assertEqual(phase.item(), 76)
        torch.testing.assert_close(terms, torch.zeros_like(terms))
        # Every frame is a legal bank frame in isolation. The reversed
        # sequence still cannot obtain a zero score.
        reverse = shifted.flip(1)
        wrong_groups = shifted.clone()
        wrong_groups[..., 6:12] = self.prediction(65)[..., 6:12]
        wrong_wheels = shifted.clone()
        wrong_wheels[..., 12:16] = self.prediction(65)[..., 12:16]
        for wrong in (reverse, wrong_groups, wrong_wheels):
            cost, selected = self.matcher.loss(wrong, self.ids, self.anchor, self.weight)
            self.assertGreater(float(cost.sum()), 1e-4)
            self.assertLessEqual(abs(int(selected - self.anchor)), 15)
        other_direction = self.prediction(76, torch.tensor([1]))
        wrong_cost, _ = self.matcher.loss(other_direction, self.ids, self.anchor, self.weight)
        self.assertGreater(float(wrong_cost.sum()), .01)

    def test_sparse_motion_cannot_match_stationary_window_during_swing(self):
        from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows

        self.bank.data[0, :, self.ref.LEG_Q] = 0.
        self.bank.data[0, :, self.ref.WHEEL_QD] = 0.
        self.bank.data[0, 65:70, 9] = torch.tensor([.12, .24, .32, .24, .12])
        self.matcher = PhaseWindows(self.bank, self.cfg, DT)
        stationary = torch.zeros(1, 32, 16)
        terms, phase = self.matcher.loss(stationary, self.ids, self.anchor, self.weight)
        self.assertGreater(float(terms[0, 1]), .01)
        self.assertGreater(float(self.matcher.activity[0, phase]), 0.)
        coast = torch.tensor([102])
        coast_terms, _ = self.matcher.loss(stationary, self.ids, coast, self.weight)
        torch.testing.assert_close(coast_terms, torch.zeros_like(coast_terms))
        next_anchor = self.anchor + 32
        _, later = self.matcher.loss(stationary, self.ids, next_anchor, self.weight)
        self.assertGreater(int(later), int(phase))

    def test_envelope_boundaries_and_validity(self):
        for frame, ids in ((4, self.ids), (136, self.ids), (160, self.ids), (90, torch.tensor([2]))):
            target = self.matcher.targets(ids, torch.tensor([frame]))[..., :16]
            losses, chosen = self.matcher.loss(target, ids, torch.tensor([frame]), self.weight)
            self.assertEqual(chosen.item(), frame)
            torch.testing.assert_close(losses, torch.zeros_like(losses))

        weight = self.weight.clone()
        weight[:, 8:] = 0.
        base = self.prediction(65)
        after_reset = base.clone()
        after_reset[:, 8:] = torch.nan
        cost, phase = self.matcher.loss(after_reset, self.ids, self.anchor, weight)
        self.assertEqual(phase.item(), int(self.anchor))
        torch.testing.assert_close(cost, torch.zeros_like(cost))

    def test_relative_motion_and_non_target_axis(self):
        from go2w_supermimic.core.phase_invariant_tracking import body_losses

        target = self.bank.data[0, 65].expand(5, -1).clone()
        state = torch.zeros(5, 38)
        state[:, 3] = -1.
        state[:, 5] = torch.linspace(0., .05, 5)
        state.requires_grad_()
        losses, _ = body_losses(state, target, torch.zeros(5, 3), self.cfg)
        linear = losses["base_linear_velocity"]
        self.assertTrue(bool((linear.diff() < 0.).all()))
        gradient = torch.autograd.grad(linear.sum(), state)[0]
        self.assertTrue(bool((gradient[:-1, 5] < 0.).all()))
        torch.testing.assert_close(linear[-1], torch.zeros(()))
        stationary = state.detach().clone()
        stationary[:, 5] = 0.
        stopped = self.bank.data[2, 65].expand(5, -1)
        stand, _ = body_losses(stationary, stopped, torch.zeros(5, 3), self.cfg)
        torch.testing.assert_close(stand["base_linear_velocity"], torch.zeros(5))
        turning = target.clone()
        turning[:, self.ref.COMMAND] = torch.tensor([0., 0., .40])
        turning[:, self.ref.BASE_LIN] = 0.
        stationary[:, 4] = torch.tensor([0., -.05, -.20, -1., -2.])
        stationary.requires_grad_()
        drift, _ = body_losses(stationary, turning, torch.zeros(5, 3), self.cfg)
        loss = drift["base_linear_velocity"]
        self.assertTrue(bool((loss.diff() > 0.).all()))
        self.assertTrue(bool((torch.autograd.grad(loss.sum(), stationary)[0][1:, 4] < 0.).all()))

    def test_window_change_penalizes_static_mean_and_backpropagates(self):
        prediction = self.prediction(74)
        centered = prediction[..., :12].mean(1, keepdim=True)
        previous = float("inf")
        for ratio in (0., .25, .5, .75, 1.):
            q = (centered + ratio * (prediction[..., :12] - centered)).clone().requires_grad_()
            motion = torch.cat((q, prediction[..., 12:]), -1)
            terms, _ = self.matcher.loss(motion, self.ids, self.anchor, self.weight)
            if ratio < 1.:
                gradient = torch.autograd.grad(terms[0, 1], q)[0]
                self.assertTrue(bool(torch.isfinite(gradient).all()))
                self.assertGreater(float(gradient.norm()), .001)
            if ratio != 0.:
                self.assertLess(float(terms[0, 1].detach()), previous)
            previous = float(terms[0, 1].detach())
        self.assertLess(previous, 1e-9)

    def test_auxiliary_changes_actor_gradient_without_changing_td_target(self):
        from go2w_supermimic.core.imagine import rollout
        from go2w_supermimic.core.policy import Actor

        # Simulate the output contract of the compiled imagination step. All
        # frame-local rewards are identical to expose any leakage into TD.
        actor = Actor(hidden=(16,))
        state = torch.zeros(1, 38)
        history = torch.zeros(1, 245)
        target_frames = self.bank.data[self.ids[:, None], self.anchor[:, None] - 1 + torch.arange(33)]
        seed = dict(state=state, previous=torch.zeros(1, 16), history=history, command=target_frames[:, 0, :3],
                    context=torch.zeros(1, 7), bias=torch.zeros(1, 12), world_pose=torch.zeros(1, 3),
                    reference=target_frames, reference_id=self.ids[:, None],
                    reference_frame=self.anchor[:, None] - 1, reference_nominal=self.bank.commands[self.ids],
                    reference_origin_pose=torch.zeros(1, 3), reference_error=torch.zeros(1, 3),
                    reference_remaining=torch.tensor([[10]]))
        constants = dict(reference_tracking=self.cfg, phase_windows=self.matcher)

        def step(state, previous, history, pose, scan, ground, command, context, bias, motion_error, **kwargs):
            remaining = kwargs["reference_remaining"]
            action = actor(history)
            nxt = torch.cat((state[:, :10], .5 * state[:, 10:22] + action[:, :12], state[:, 22:]), -1)
            reward, cont = (remaining > 1).float() * .02, (remaining > 2).float()
            return (nxt, action, history, pose, scan, ground, reward, cont, motion_error,
                    kwargs["reference_error"], torch.zeros_like(reward))

        def run(settings):
            return rollout(None, actor, lambda x: torch.zeros_like(x[..., :1]), seed, settings,
                           {}, list(range(16)), horizon=32, step_fn=step)

        weights = dict(self.cfg["weights"], leg_position=0., leg_motion=0., wheel_velocity=0.)
        body_only, _, expected_targets = run(dict(constants, reference_tracking=dict(self.cfg, weights=weights)))
        full, _, actual_targets = run(constants)
        torch.testing.assert_close(actual_targets, expected_targets)
        self.assertEqual(int(actual_targets[..., 1].sum()), 9)
        self.assertGreater(float((full - body_only).detach()), 0.)
        gradients = torch.autograd.grad(full, tuple(actor.parameters()))
        self.assertGreater(sum(float(grad.norm()) for grad in gradients), 1e-4)

    def test_real_window_uses_same_loss_and_stops_at_reset(self):
        from go2w_supermimic.core.phase_invariant_tracking import PhysicalPhaseWindows

        monitor = PhysicalPhaseWindows(self.matcher, 1, .99, 1)
        prediction = self.prediction(72)
        state = torch.zeros(1, 32, 38)
        state[..., 10:22] = prediction[..., :12]
        state[..., 34:38] = prediction[..., 12:]
        state[:, 16:] = torch.nan
        for tick in range(32):
            frame = self.anchor - 1 + tick
            valid = torch.tensor([tick != 16])
            monitor.append(state[:, tick], self.ids, frame, valid)
        discount = .99 ** self.matcher.frames
        weight = discount[None] * (self.matcher.frames < 16)
        terms, _ = self.matcher.loss(prediction, self.ids, self.anchor, weight)
        row = monitor.report()
        result = torch.tensor(list(row["unweighted_loss"].values()))
        torch.testing.assert_close(result, terms[0] / weight.sum())
        self.assertEqual(row["physical_windows"], 1)
        self.assertEqual(monitor.report()["physical_windows"], 0)

    def test_expert_cycle_search_and_continuity(self):
        from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows, PhysicalPhaseWindows

        cfg = json.loads((TOOL_DIR / "reference_tracking_expert_config.json").read_text())
        tick = torch.arange(180)
        diagonal = (tick // 10) % 2
        supports = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]])
        self.bank.data[0, :, self.ref.CONTACT] = supports[diagonal]
        self.bank.data[0, :, self.ref.LEG_Q] = .11 * torch.sin((tick[:, None] % 20)*torch.pi/10)
        matcher = PhaseWindows(self.bank, cfg, DT)
        self.assertEqual(int(matcher.cycle_period[0]), 20)
        far_anchor = torch.tensor([87])
        phase = matcher.cycle_start[self.ids] + 2
        self.assertGreater(int(far_anchor-phase), 15)
        shifted = matcher.targets(self.ids, phase)[..., :16].clone().requires_grad_()
        costs, selected = matcher.loss(shifted, self.ids, far_anchor, self.weight)
        torch.testing.assert_close(costs, torch.zeros_like(costs))
        self.assertEqual(int(selected), int(phase))
        cursor = matcher.project(self.ids, phase, 10)
        costs, selected = matcher.loss(shifted, self.ids, far_anchor, self.weight, cursor)
        self.assertGreater(float(costs.sum().detach()), 0.)
        distance = (selected-cursor).remainder(20)
        self.assertLessEqual(int(torch.minimum(distance, 20-distance)), matcher.continuity_radius)
        self.assertGreater(float(torch.autograd.grad(costs.sum(), shifted)[0].norm()), 0.)

        monitor = PhysicalPhaseWindows(matcher, 1, .99, 1)
        monitor.last_ids[:] = self.ids
        monitor.last_phase[:] = phase
        monitor.next_anchor[:] = far_anchor
        self.assertGreaterEqual(int(monitor.hint(self.ids, far_anchor)), 0)
        monitor.append(torch.zeros(1, 38), self.ids, far_anchor - 1, torch.tensor([False]))
        self.assertEqual(int(monitor.hint(self.ids, far_anchor + 1)), -1)

    def test_expert_body_targets_ideal_and_preserves_se2_underdelivery(self):
        from go2w_supermimic.core.phase_invariant_tracking import body_losses
        from go2w_supermimic.core.motion_estimator import exp

        cfg = json.loads((TOOL_DIR / "reference_tracking_expert_config.json").read_text())
        target = self.bank.data[self.ids, self.anchor].clone()
        target[:, self.ref.BASE_LIN] = torch.tensor([.3, -.3, .08])
        state = torch.zeros(1, 38)
        state[:, 3] = -1.
        state[:, 5] = .05
        command_delta = exp(target[:, self.ref.COMMAND] * DT)
        zero = torch.zeros(1, 3)
        correct = self.ref.reference_error_step(zero, command_delta, target, target, DT, 3., ideal_command=True)
        track, _ = body_losses(state, target, correct, cfg)
        torch.testing.assert_close(torch.stack(list(track.values())), torch.zeros(3, 1), atol=1e-9, rtol=0.)
        still = zero
        for _ in range(100):
            still = self.ref.reference_error_step(still, zero, target, target, DT, 3., ideal_command=True)
        self.assertGreater(float(still.norm()), .06)

    def test_expert_intermittent_hold_does_not_allow_repeated_phase_restart(self):
        from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows

        cfg = json.loads((TOOL_DIR / "reference_tracking_expert_config.json").read_text())
        data = self.bank.data[0]
        data[:, self.ref.LEG_Q] = 0.
        data[:, self.ref.WHEEL_QD] = 0.
        data[:, self.ref.CONTACT] = 1.
        for start, diagonal in ((25, [0, 1, 1, 0]), (75, [1, 0, 0, 1]), (110, [0, 1, 1, 0])):
            data[start:start+5, self.ref.CONTACT] = torch.tensor(diagonal)
            data[start:start+5, self.ref.LEG_Q] = torch.tensor([.02, .17, .22, .17, .02])[:, None]
        matcher = PhaseWindows(self.bank, cfg, DT)
        stationary = torch.zeros(1, 32, 16)
        holding, phase = matcher.loss(stationary, self.ids, torch.tensor([35]), self.weight)
        self.assertEqual(float(holding.sum()), 0.)
        hint = matcher.project(self.ids, phase, 32)
        next_cost, _ = matcher.loss(stationary, self.ids, torch.tensor([67]), self.weight, hint)
        self.assertGreater(float(next_cost.sum()), .01)

    def test_segmented_motion_difference_keeps_forward_and_cuts_predecessor(self):
        from go2w_supermimic.core.phase_invariant_tracking import motion_costs, window_cost

        target = self.matcher.targets(self.ids, self.anchor)
        prediction = target[..., :16].clone()
        prediction[:, 8:, :12] += .01
        prediction.requires_grad_()
        weight = (.99 ** self.matcher.frames)[None]
        cuts = self.matcher.frames == 8
        expected = window_cost(prediction, target, weight, self.cfg, DT)
        segmented = window_cost(prediction, target, weight, self.cfg, DT, detach_predecessor=cuts)
        torch.testing.assert_close(segmented, expected, atol=0., rtol=0.)
        step = motion_costs(prediction, target, weight > 0, self.cfg, DT, detach_predecessor=cuts)
        gradient = torch.autograd.grad(step[:, 8, 1].sum(), prediction)[0]
        self.assertEqual(float(gradient[:, :8].abs().max()), 0.)
        self.assertGreater(float(gradient[:, 8, :12].norm()), 0.)

    def test_causal_target_wraps_only_during_the_command_plateau(self):
        from go2w_supermimic.core.phase_invariant_tracking import MOTION_CRITIC_DIM, PhaseWindows

        cfg = json.loads((TOOL_DIR / "reference_tracking_expert_config.json").read_text())
        supports = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]])
        self.bank.data[0, :, self.ref.CONTACT] = supports[(torch.arange(180) // 10) % 2]
        matcher = PhaseWindows(self.bank, cfg, DT)
        self.assertEqual(int(matcher.cycle_period[0]), 20)
        hint = matcher.cycle_start[self.ids] + 19
        target, condition = matcher.causal_targets(self.ids, torch.tensor([144]), hint)
        self.assertEqual(condition.shape, (1, 33, MOTION_CRITIC_DIM))
        torch.testing.assert_close(target[0, :3], matcher.features[0, hint + torch.tensor([-1, 0, -19])])
        torch.testing.assert_close(target[0, 3], matcher.features[0, 147])
        self.assertEqual(int(condition[..., -1].sum()), 3)
        without_history, idle_condition = matcher.causal_targets(self.ids, torch.tensor([144]), -torch.ones_like(hint))
        torch.testing.assert_close(without_history[0, 1], matcher.features[0, 145])
        self.assertEqual(int(idle_condition[..., -1].sum()), 0)

    def test_causal_shared_critic_counts_motion_once(self):
        from go2w_supermimic.core.imagine import rollout
        from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows
        from go2w_supermimic.core.policy import Actor

        cfg = json.loads((TOOL_DIR / "reference_tracking_expert_config.json").read_text())
        matcher = PhaseWindows(self.bank, cfg, DT)
        actor = Actor(hidden=(16,))
        target_frames = self.bank.data[self.ids[:, None], self.anchor[:, None] + torch.arange(33)]
        seed = dict(state=torch.zeros(1, 38), previous=torch.zeros(1, 16), history=torch.zeros(1, 245),
                    command=self.bank.commands[self.ids], context=torch.zeros(1, 7), bias=torch.zeros(1, 12),
                    world_pose=torch.zeros(1, 3), reference=target_frames, reference_id=self.ids[:, None],
                    reference_frame=self.anchor[:, None], reference_nominal=self.bank.commands[self.ids],
                    reference_origin_pose=torch.zeros(1, 3), reference_error=torch.zeros(1, 3),
                    reference_phase_hint=torch.tensor([[-1]]), reference_remaining=torch.tensor([[10]]))

        def step(state, previous, history, pose, scan, ground, command, context, bias, motion_error, **kwargs):
            remaining = kwargs["reference_remaining"]
            return (state, previous, history, pose, scan, ground, (remaining > 1).float() * .02,
                    (remaining > 2).float(), motion_error, kwargs["reference_error"], torch.zeros_like(remaining))

        def run(mode):
            return rollout(None, actor, lambda x: torch.zeros_like(x[..., :1]), seed,
                           dict(reference_tracking=cfg, phase_windows=matcher, motion_value=mode),
                           {}, list(range(16)), horizon=32, step_fn=step, gamma=1., lam=1.)

        control, inputs, body_td = run("causal_body")
        treatment, shared_inputs, shared_td = run("causal_shared")
        torch.testing.assert_close(treatment, control)
        torch.testing.assert_close(inputs, shared_inputs)
        torch.testing.assert_close(shared_td[..., 1], body_td[..., 1])
        self.assertEqual(int(shared_td[..., 1].sum()), 9)
        torch.testing.assert_close(-treatment, shared_td[0, 0, 0])
        self.assertGreater(float(body_td[0, 0, 0] - shared_td[0, 0, 0]), 0.)


class CheckpointClockTest(unittest.TestCase):
    def test_monotonic_boundaries_and_resumption(self):
        from go2w_supermimic.core.checkpoint_clock import CheckpointClock

        now = [700.]
        clock = CheckpointClock(18000., 1800., now=lambda: now[0])
        now[0] += 1799.
        self.assertIsNone(clock.due())
        now[0] += 2.
        first = clock.due()
        self.assertEqual(first["elapsed_seconds"], 1801.)
        self.assertEqual(first["scheduled_seconds"], [1800.])
        clock = CheckpointClock(18000., 1800., elapsed_before=first["elapsed_seconds"],
                                next_index=first["next_index"], now=lambda: now[0])
        self.assertIsNone(clock.due())
        now[0] += 3602.
        self.assertEqual(clock.due()["scheduled_seconds"], [3600., 5400.])
        now[0] += 12700.
        last = clock.due()
        self.assertTrue(last["final"])
        self.assertEqual(last["scheduled_seconds"], list(range(7200, 18001, 1800)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    args, unittest_args = parser.parse_known_args()
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_optimization_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json", had_probe=True) as source:
        sys.path.insert(0, str(source))
        unittest.main(argv=[sys.argv[0], *unittest_args])
