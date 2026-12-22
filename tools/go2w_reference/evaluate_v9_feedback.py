"""Frozen V9 feedback ablations and estimator supervision against physical state."""
import argparse
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--reference', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--mode', choices=['full', 'zero_velocity', 'zero_error', 'zero_both'], required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / 'tools/go2w_reference'))
from reference_source import aligned_source, TOOL_DIR


def run(source):
    sys.path[:0] = [str(source), str(source / 'scripts')]
    from evaluate import configure, FixedCommand, Case, cases, run_episode
    from native import NativeEnvironment
    from mjlab.envs import ManagerBasedRlEnv
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.policy import StatefulActor
    from go2w_supermimic.core.motion_estimator import latest_frame, actor_features, exp, compose, inverse, error_step

    class InstrumentedActor(StatefulActor):
        def reset(self, mask=None):
            super().reset(mask)
            self.previous_pose = None
            self.gt_error = torch.zeros(1, 3)
            self.integral_error = torch.zeros(1, 3)
            self.samples = []

        def forward(self, history):
            estimator = self.policy.estimator
            if self.recurrent is None:
                self.recurrent = estimator.initial(history)
            previous = self.recurrent
            frame = latest_frame(history)
            self.recurrent, delta, residual = estimator(frame, previous, history.new_zeros(len(history)))
            features = actor_features(history, self.recurrent)
            # Log physical truth at the exact instant the Actor consumes the observation.
            position, gravity, linear, angular, q, qd = self.native.state()
            rotation = self.native.data.xmat[self.native.base].reshape(3, 3)
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            pose = torch.tensor([[position[0], position[1], yaw]], dtype=torch.float32)
            world_v = rotation @ linear
            c, s = np.cos(yaw), np.sin(yaw)
            velocity = torch.tensor([[c * world_v[0] + s * world_v[1], -s * world_v[0] + c * world_v[1]]], dtype=torch.float32)
            command = frame[:, 50:53]
            if self.previous_pose is not None:
                truth = compose(inverse(self.previous_pose), pose)
                base = exp(torch.cat(((previous[:, 64:66] + self.recurrent[:, 64:66]) * (.5 * estimator.dt),
                                      (previous[:, 66:67] + self.recurrent[:, 66:67]) * (.5 * estimator.dt)), -1))
                active = torch.ones(1, 1, dtype=torch.bool)
                self.gt_error = error_step(self.gt_error, truth, previous[:, 70:73], command, active, estimator.dt, estimator.cfg['motion_error'])
                self.integral_error = error_step(self.integral_error, base, previous[:, 70:73], command, active, estimator.dt, estimator.cfg['motion_error'])
                self.samples.append(torch.cat((command, velocity, self.recurrent[:, 64:66], truth, delta,
                                                base, self.gt_error, self.recurrent[:, 67:70], self.integral_error, residual), -1)[0].numpy().copy())
            self.previous_pose = pose
            if args.mode in ('zero_velocity', 'zero_both'):
                features[:, -5:-3] = 0
            if args.mode in ('zero_error', 'zero_both'):
                features[:, -3:] = 0
            return self.policy.actor(features)

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    actor = InstrumentedActor(checkpoint, 'cpu')
    control = FixedCommand()
    names = {'stop', 'forward_+0.05', 'forward_+0.30', 'lateral_+0.05', 'lateral_-0.05', 'lateral_+0.20',
             'yaw_+0.10', 'yaw_-0.10', 'yaw_+0.40', 'start_stop', 'up_L2', 'up_L3', 'slope_L5'}
    selected = [case for case in cases(False) if case.name in names]
    extra = [Case('forward_+0.02', 'flat', 0, ((.02, 0., 0.),), 'forward'),
             Case('lateral_+0.02', 'flat', 0, ((0., .02, 0.),), 'lateral'),
             Case('lateral_-0.02', 'flat', 0, ((0., -.02, 0.),), 'lateral'),
             Case('yaw_+0.05', 'flat', 0, ((0., 0., .05),), 'yaw'),
             Case('restart_lateral', 'flat', 0, ((0., .05, 0.), (0., 0., 0.), (0., .05, 0.)), 'switch')]
    selected = extra + selected
    results, arrays = [], {}
    args.output.mkdir(exist_ok=False, parents=True)
    for (terrain, level), group in groupby(selected, key=lambda case: (case.terrain, case.level)):
        env = ManagerBasedRlEnv(cfg=configure(checkpoint, terrain, level, control), device='cpu')
        native = NativeEnvironment(env, Go2WBridge(env), False, True)
        actor.native = native
        try:
            for case in group:
                for seed in (2026, 2027, 2028):
                    record, trace = run_episode(native, None, actor, control, case, seed, None)
                    results.append(record)
                    arrays[f'{case.name}_{seed}'] = np.stack(actor.samples)
                    print(case.name, seed, record['pass'], record['duration_s'], flush=True)
        finally:
            native.close()
    np.savez_compressed(args.output / 'estimator_samples.npz', **arrays)
    (args.output / 'results.json').write_text(json.dumps({'mode': args.mode, 'trials': results}, indent=2, allow_nan=False))


with aligned_source(args.reference, accelerated=True, optimization_config=TOOL_DIR / 'precision_optimization_config.json',
                    motion_estimation_config=TOOL_DIR / 'motion_estimation_config.json') as source:
    run(source)
