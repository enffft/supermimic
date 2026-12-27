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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    args, unittest_args = parser.parse_known_args()
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_optimization_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        unittest.main(argv=[sys.argv[0], *unittest_args])
