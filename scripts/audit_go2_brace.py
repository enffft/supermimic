"""Run one matched local Medium experiment, emitting JSON to stdout."""

import argparse
import json
from pathlib import Path

from evaluate_go2_full_mani import ppo, rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("slope", type=int)
    parser.add_argument("routing", choices=("precontact", "task_fixed"))
    args = parser.parse_args()
    payload = ppo.read_checkpoint(args.checkpoint)
    cfg = dict(
        payload["run_config"],
        mani_spawn=ppo.settings(full_mani=True)["mani_spawn"],
        head_routing=args.routing,
        front_foot_ramp_friction=0.65,
    )
    data = rollout(payload, cfg, args.slope, 0, 32, audit=True)
    del data["per_world_contact"]
    data.update(update=payload["update"], slope=args.slope, routing=args.routing)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
