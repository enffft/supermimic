"""Locate first workspace or collision failures on the deterministic timeline."""

from collections import Counter
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

from tools.ball_collection.dynamic_bank import Generator, ROOT
from tools.ball_collection.scene import write_json


class StopAtTimeline(Exception):
    pass


def main(root):
    cases = json.loads((root / "paired/cases.json").read_text())
    sources = {r["episode_id"]: json.loads((Path(r["path"]) / "record.json").read_text()) for r in cases}
    details = {}
    for group, name in (("B", "unified"), ("C", "causal")):
        generator = Generator(ROOT / f"experiments/m1_motion_generation/20261228_causal_multiball/{name}.yaml")
        results = {}
        for path in sorted((root / "paired" / group).glob("*.json")):
            row = json.loads(path.read_text())
            first = (row.get("quality") or {}).get("first_collision_frames", {})
            match = re.search(r"workspace at frame (\d+), wheel (\d+)", row.get("reason", ""))
            if not match and not first:
                continue
            locations = [int(match[1])] if match else sorted({int(item["frame"]) for item in first.values()})
            reference = sources[row["episode"]]
            scene = reference["scene"]
            scene["task_order"] = []

            def capture(robot, leg, arm, clip, events, scene, dt, contact):
                yaw_rates = np.gradient(clip["base_rpy"][:, 2], dt)
                results[str(row["episode"])] = [{
                    "frame": i, "phase": str(clip["task_phase"][i]),
                    "ball": int(clip["active_ball_id"][i]),
                    "base_height_m": float(clip["base_pos"][i, 2]),
                    "base_speed_m_s": float(np.linalg.norm(clip["base_lin_vel"][i, :2])),
                    "base_yaw_rate_rad_s": float(yaw_rates[i]),
                    "basket_distance_m": float(np.linalg.norm(clip["base_pos"][i, :2] - scene["basket_pose"][:2])),
                } for i in locations]
                raise StopAtTimeline

            try:
                with patch("tools.ball_collection.dynamic_bank.synthesize", capture):
                    generator.generate_ball_task(scene, reference["parameters"])
            except StopAtTimeline:
                pass
        details[group] = results
        print(group, Counter(step["phase"] for rows in results.values() for step in rows))
    write_json(root / "rejection_phases.json", details)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
