"""Run the slow, matched 20 cm stair ascent screen for selected checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimization-config", type=Path,
                        default=Path(__file__).with_name("precision_optimization_config.json"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--distance-m", type=float, default=2.8)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)
    from training_acceleration import ordered_physics
    from reference_source import aligned_source

    timeout_s = max(15., 2. * args.distance_m / .10 + 5.)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ordered_physics("queued", args.device):
        with aligned_source(args.reference, accelerated=True,
                            optimization_config=args.optimization_config) as source:
            sys.path[:0] = [str(source), str(source / "scripts")]
            import evaluate
            from go2w_supermimic.core.bridge import Go2WBridge
            from go2w_supermimic.core.policy import load_actor
            from mjlab.envs import ManagerBasedRlEnv

            evaluate.TERRAIN_SECONDS = timeout_s
            case = evaluate.Case("up20_vx_0.10", "up", 5, ((.10, 0., 0.),), "up")
            results = []
            with args.output.open("w") as out:
                for cp_path in args.checkpoints:
                    checkpoint = torch.load(cp_path, map_location="cpu", weights_only=True)
                    actor = load_actor(checkpoint, args.device)
                    controls = evaluate.FixedCommand()
                    cfg = evaluate.configure(checkpoint, "up", 5, controls)
                    cfg.scene.num_envs = 1
                    cfg.episode_length_s = timeout_s + .1
                    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
                    try:
                        bridge = Go2WBridge(env)
                        if checkpoint["env_action_order"] != bridge.to_env or abs(checkpoint["dt"] - env.step_dt) > 1e-8:
                            raise RuntimeError("Checkpoint action order or timestep mismatch")
                        record, trace = evaluate.run_episode(env, bridge, actor, controls,
                                                            case, args.seed, None)
                        record.update({"checkpoint": str(cp_path.resolve()),
                                       "step": checkpoint["step"],
                                       "timeout_budget_s": timeout_s,
                                       "timeout_distance_m": args.distance_m,
                                       "seed": args.seed})
                        item = {"result": record, "trace": trace}
                        out.write(json.dumps(item, allow_nan=False) + "\n")
                        out.flush()
                        results.append(record)
                        print(f"step={checkpoint['step']} pass={record['pass']} "
                              f"duration={record['duration_s']:.2f}s progress={record['forward_progress_m']:.2f}m "
                              f"fall={record['fall']} collision={record['nonwheel_collision']}", flush=True)
                    finally:
                        env.close()
    summary = {"seed": args.seed, "command": [.10, 0., 0.], "height_cm": 20,
               "timeout_budget_s": timeout_s, "timeout_distance_m": args.distance_m,
               "results": results}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
