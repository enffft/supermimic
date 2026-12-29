#!/usr/bin/env python3
"""Compare Student checkpoints on identical expert and online supervision rows."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.student_dagger import imitation_loss
from supermimic.sugarv2.student_dagger_train import load_student
from supermimic.sugarv2.student_gait_coverage import UNKNOWN, stage_key


LABELS = ("history", "task", "command", "teacher_latent", "teacher_motion")


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def paths(values):
    return dict(value.split("=", 1) for value in values)


@torch.inference_mode()
def compare(models, shards, device):
    counts = torch.zeros(UNKNOWN + 1, dtype=torch.long)
    totals = {name: torch.zeros(len(counts), 6, dtype=torch.float64) for name in models}
    for data in shards:
        for start in range(0, len(data["target"]), 2048):
            rows = slice(start, start + 2048)
            if "teacher_executed" in data:
                keep = ~data["teacher_executed"][rows]
            else:
                keep = slice(None)
            h, t, c, z, a = [data[name][rows][keep].to(device) for name in LABELS]
            index = stage_key(data["target"][rows][keep], data["phase"][rows][keep], t.cpu(), c.cpu())
            counts += index.bincount(minlength=len(counts))
            for name, model in models.items():
                latent, motion, _ = model(h, t, c)
                errors = (motion - a).square()
                metrics = [(latent - z).square().mean(-1)]
                metrics.extend(errors[:, list(ACTION_GROUPS[k])].mean(-1) for k in ("leg", "wheel", "arm"))
                metrics.extend(((latent.abs() >= .995).float().mean(-1), (z.abs() >= .995).float().mean(-1)))
                totals[name].index_add_(0, index, torch.stack(metrics, dim=-1).double().cpu())
    return {"counts": counts.tolist(), "metric_order": ("latent_mse", "leg_mse_rad2",
            "wheel_mse_rad2_s2", "arm_mse_rad2", "prior_saturation", "posterior_saturation"),
            "sum_by_stage": {k: value.tolist() for k, value in totals.items()}}


def gradients(models, data, device):
    rng = torch.Generator().manual_seed(731)
    eligible = (~data["teacher_executed"] & data["recoverable_window"]).nonzero().flatten()
    ids = eligible[torch.randperm(len(eligible), generator=rng)[:2048]]
    batch = {k: data[k][ids].to(device) for k in LABELS}
    result = {}
    for name, model in models.items():
        params = tuple(model.encoder.parameters())
        model.encoder.requires_grad_(True)
        _, terms = imitation_loss(model, batch, motion_only=True)
        action = torch.autograd.grad(terms["action"], params, retain_graph=True)
        latent = torch.autograd.grad(.1 * terms["latent"], params)
        action = torch.cat([p.flatten() for p in action])
        latent = torch.cat([p.flatten() for p in latent])
        result[name] = {"action_norm": float(action.norm()), "weighted_latent_norm": float(latent.norm()),
                        "cosine": float(torch.nn.functional.cosine_similarity(action, latent, dim=0))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "clean", "expert-validation", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--replay", action="append", required=True, metavar="NAME=STATE")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", type=int, nargs="+", default=(0, 2, 4, 6))
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    original = assets(args.controller)
    scene = balanced_layouts(args.clean, "validation", 5, args.seed)[0]
    models = {name: load_student(SimpleNamespace(**vars(args), checkpoint=Path(file)), original, scene,
                                args.output).eval() for name, file in paths(args.policy).items()}
    baseline = next(iter(models.values()))
    for model in models.values():
        if not model.motion_only or model.contract != baseline.contract or model.teacher_identity != baseline.teacher_identity:
            raise ValueError("Expected the same Teacher and motion-only Student contract")
        for key, value in baseline.decoder.state_dict().items():
            torch.testing.assert_close(model.decoder.state_dict()[key], value, atol=0, rtol=0)
    manifest = json.loads((args.expert_validation / "manifest.json").read_text())["validation"]["shards"]
    report = {"normal_expert_validation": compare(models, (load(args.expert_validation / row["file"])
                                                          for row in manifest), args.device)}
    stage_map = paths(args.replay)
    for name, file in stage_map.items():
        data = load(file)["replay"]["data"]
        report[name] = compare(models, [data], args.device)
        report[name]["gradient_probe_fixed_replay_draw"] = gradients(models, data, args.device)
    (args.output / "fixed_state_errors.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
