"""Generate single-ball references with a wider field and sampled initial headings."""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Generator checkout (defaults to this SuperMimic checkout)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(args.generator.resolve()))
    from tools.ball_collection import batch_generate, generate, scene

    def varied_scene(config):
        result = scene.freeze(config)
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 101]))
        yaw = float(rng.uniform(-np.pi, np.pi))
        result["initial_yaw"] = yaw
        result["robot_initial_pose"][3:] = [
            float(np.cos(yaw / 2)),
            0.0,
            0.0,
            float(np.sin(yaw / 2)),
        ]
        return result

    # Both the batch geometry fingerprint and the planner use the same scene.
    batch_generate.freeze = generate.freeze = varied_scene
    config_source = getattr(batch_generate, "CONTINUOUS_CONFIG", None) or batch_generate.V3_CONFIG
    config = yaml.safe_load(config_source.read_text())
    config["scene"].update(
        field_min=[-3.4, -2.8],
        field_max=[3.4, 2.8],
        initial_heading_distribution="uniform_angle_seed_101",
    )
    config_path = args.output.with_suffix(".yaml")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    contents = yaml.safe_dump(config, sort_keys=False)
    if config_path.exists():
        if config_path.read_text() != contents:
            raise ValueError(f"Configuration differs from {config_path}")
    else:
        config_path.write_text(contents)
    args.config = config_path
    args.output_dir = args.output
    args.num_episodes = args.episodes
    args.min_balls = args.max_balls = args.workers = 1
    args.balanced_counts = args.smoke = False
    args.dataset_seed = args.seed
    args.max_scene_attempts, args.max_replans = 5, 2
    args.export_mode = "dataset"
    raise SystemExit(0 if batch_generate.run_batch(args) else 1)


if __name__ == "__main__":
    main()
