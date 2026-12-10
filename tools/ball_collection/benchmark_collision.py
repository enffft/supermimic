"""Compare full and collision-disabled audits of the same in-memory trajectories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .dynamic_bank import DEFAULT_CONFIG, Generator
from .quality_check import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    generator = Generator(args.config)
    attempts = [json.loads(line) for line in (args.bank / "attempts.jsonl").read_text().splitlines()]
    rows = []
    for index, attempt in enumerate(attempts[:args.samples]):
        start = perf_counter()
        try:
            scene, params = generator.sample(attempt["seed"], count=attempt.get("ball_count"))
            clip, events, _, timing = generator.generate_ball_task(scene, params, check_collisions=False)
        except ValueError as error:
            rows.append(dict(seed=attempt["seed"], failure=str(error)))
            continue
        common_s = perf_counter() - start - timing["audit_s"]
        count = len(scene["balls"])
        times, quality = {}, None
        for enabled in ([True, False] if index % 2 else [False, True]):
            start = perf_counter()
            result, _ = audit(generator.robot, generator.arm, clip, scene, events, .02,
                              expected_picks=count, expected_places=count, dynamic=True, check_collisions=enabled)
            times["full_s" if enabled else "without_collision_s"] = perf_counter() - start
            if enabled:
                quality = result
            else:
                assert not result["geometric_checks_passed"]
        rows.append(dict(seed=attempt["seed"], common_s=common_s, **times,
                         full_passed=quality["geometric_checks_passed"], collision_pairs=quality["collision_pairs"]))
    with args.output.open("x") as stream:
        json.dump(rows, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
