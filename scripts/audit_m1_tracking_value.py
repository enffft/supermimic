"""Measure a saved critic against fresh, complete real returns under its reward contract."""

import argparse
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.tracking_imagination import TrackingImagination
from supermimic.sugarv2.tracking_model_train import bank_on, contact_labels, evaluation_actor
from supermimic.sugarv2.tracking_reward import REWARD_CONFIGS, return_upper_bound
from supermimic.sugarv2.tracking_value_calibration import real_returns
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, default=[0, 2])
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--eval-steps", type=int, default=11100)
    args = parser.parse_args()
    args.device = "cpu"
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    saved = torch.load(
        args.checkpoint / "state.pt", map_location="cpu", weights_only=True, mmap=True
    )
    version = saved["configuration"].get("reward_version", "baseline")
    config = REWARD_CONFIGS[version]
    rows = balanced_layouts(args.clean, "train", 4, args.seed + 319)[3::4]
    original = assets(args.controller)
    actor = evaluation_actor(args, original, rows[0], args.output)
    lane = original.open(
        [Path(rows[0]["path"])], args.output / "scene.xml", args.cpus, with_tables=False
    )
    try:
        model = TrackingWorldModel(
            lane.bank.execution_spec, lane.floor, TcpKinematics(lane, "cpu"), joint_limits=True
        )
        model.load_state_dict(saved["models"]["world_model"])
    finally:
        lane.close()
    critic = TrackingImagination.critic("cpu")
    critic.load_state_dict(saved["models"]["critic"])
    target = TrackingImagination.critic("cpu")
    target.load_state_dict(saved["models"]["target"])
    segments, audit = real_returns(
        args,
        original,
        actor,
        model,
        config,
        bank_on,
        contact_labels,
        rows,
        args.output / "real_scene.xml",
    )
    pairs = [pair for group in segments for pair in group]
    upper = return_upper_bound(config)
    result = {
        "checkpoint": str(args.checkpoint),
        "reward_version": version,
        "return_upper_bound": upper,
        "layout_ids": [r["episode_id"] for r in rows],
        "real_segments": audit,
        "samples": sum(len(x) for x, y in pairs),
    }
    if pairs:
        x, y = (torch.cat(v) for v in zip(*pairs, strict=True))
        with torch.no_grad():
            result["real_return_mean"] = float(y.mean())
            for name, module in (("critic", critic), ("target", target)):
                pred = module(x).squeeze(-1)
                result[name] = {
                    "value_mean": float(pred.mean()),
                    "bias": float((pred - y).mean()),
                    "mae": float((pred - y).abs().mean()),
                    "rmse": float((pred - y).square().mean().sqrt()),
                    "above_upper": float((pred > upper + 1e-4).float().mean()),
                    "value_p1_p50_p99": torch.quantile(
                        pred, torch.tensor([0.01, 0.5, 0.99])
                    ).tolist(),
                }
    write_json(args.output / "real_value.json", result)


if __name__ == "__main__":
    main()
