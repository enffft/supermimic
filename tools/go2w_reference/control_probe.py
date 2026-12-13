"""Test one wheel gain change on the same TGI physical state and action tapes."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from unisupermimic.rl.algos.supermimic.geometry import matvec
from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig
from unisupermimic.tasks.velocity.go2w.tgi_diagnostics import NativeProbe, checkpoint_environment


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    env = checkpoint_environment(args.checkpoint, checkpoint)
    rows = []
    try:
        probe = NativeProbe(env, SimpleNamespace(cfg=SuperMimicConfig(**checkpoint["args"])))
        original = probe.mdp.control
        for seed in (2026, 2027, 2028):
            start = probe.start(0, 0, (0., 0., 0.), seed=seed)
            action = start.action.clone()
            for _ in range(45):
                start, _, ended, _ = probe.advance(start, action)
                if ended:
                    break
            if ended:
                raise RuntimeError(f"Standing snapshot terminated for seed {seed}")
            for pattern, weights in (("common", (1.,) * 4), ("differential", (-1., 1., -1., 1.))):
                for magnitude in (.01, .03, .05):
                    velocities = {}
                    for label, config in (("resolved", original), ("gain_2", replace(original, wheel_kd=2.))):
                        probe.mdp.control = config
                        branches = []
                        for sign in (1., -1.):
                            probe.restore(start)
                            snapshot = start
                            driven = action.clone()
                            driven[0, 12:] = driven.new_tensor(weights) * (sign * magnitude)
                            for _ in range(8):
                                snapshot, _, ended, _ = probe.advance(snapshot, driven)
                                if ended:
                                    raise RuntimeError("An open-loop pulse terminated")
                            q, rotation, v, w, _, _ = snapshot.state
                            inv = rotation.transpose(-1, -2)
                            branches.append(torch.cat((matvec(inv, v)[0, :2], matvec(inv, w)[0, 2:])))
                        velocities[label] = ((branches[0] - branches[1]) / (2 * magnitude)).tolist()
                    probe.mdp.control = original
                    rows.append({"seed": seed, "pattern": pattern, "epsilon": magnitude,
                                 "velocity_derivatives_vx_vy_wz": velocities})
    finally:
        env.close()
        env.backend.close()
    with args.output.open("x") as file:
        json.dump({"checkpoint_contract": str(args.checkpoint), "horizon": 8,
                   "factor": "wheel_kd, 0.5 to 2.0", "actor_used": False,
                   "rows": rows}, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run(args)


if __name__ == "__main__":
    main()
