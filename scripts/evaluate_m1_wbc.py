"""Recheck M1 twist/TCP checkpoints under the same unassisted physical commands."""

import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path

import torch

from supermimic.policy.nets import PolicyCfg
from supermimic.robots.spec import get_robot_spec
from supermimic.sugarv2.artifacts import file_sha256, publish
from supermimic.sugarv2.contact_gait import configure_wheel_loads
from supermimic.sugarv2.prior_wbc import HEIGHT, PriorPolicy, configure, validate
from supermimic.sugarv2.sampled_wbc import PROFILE, make_environment, reachable_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    spec = get_robot_spec("m1_piper", m1_pose_profile=PROFILE)
    first = torch.load(args.checkpoints[0], weights_only=True, map_location="cpu")
    posture = tuple(first["initial_joint_pos"])
    if len(posture) != len(spec.default_joint_pos) or not all(map(isfinite, posture)):
        raise ValueError(f"Invalid reset posture in {args.checkpoints[0]}")
    spec = replace(spec, default_joint_pos=posture, default_base_height=HEIGHT)
    _, goals = reachable_targets(args.seed + 1000, count=256, default_pose=posture, base_height=HEIGHT)
    targets = torch.tensor(goals, dtype=torch.float32, device=args.device)

    def configure_env(cfg):
        configure(cfg, spec)
        configure_wheel_loads(cfg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for path in args.checkpoints:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if tuple(state["initial_joint_pos"]) != spec.default_joint_pos or state["initial_base_height"] != HEIGHT:
            raise ValueError(f"Incompatible reset posture in {path}")
        env, scales = make_environment(48, args.seed + 2000, args.device, configure=configure_env)
        try:
            if tuple(state["action_scales"]) != tuple(scales):
                raise ValueError(f"Incompatible motor scales in {path}")
            policy = PriorPolicy(PolicyCfg(**state["policy_cfg"]),
                                 arm_feedforward_only=state.get("arm_feedforward_only", False))
            policy.load_state_dict(state["policy"])
            nominal = targets.new_tensor(state["nominal_tcp_body_m"])
            result = validate(policy.to(args.device).eval(), env, nominal, targets,
                              balanced_tasks=True, contact_gait=True)
            results.append(dict(checkpoint=path.as_posix(), sha256=file_sha256(path),
                                iteration=state["iteration"], metrics=result))
            print(f"{path.parent.name} | {path.name} | score {result['selection_score']:.3f} "
                  f"| falls {result['evaluation_falls']}", flush=True)
        finally:
            env.close()
    publish(args.output, dict(seed=args.seed, device=args.device, results=results))


if __name__ == "__main__":
    main()
