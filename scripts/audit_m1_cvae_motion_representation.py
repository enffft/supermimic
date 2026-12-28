#!/usr/bin/env python3
"""Compare pretrained and RL posteriors and fit an isolated reconstruction probe."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from audit_m1_cvae_student_latent import models, write
from m1_cvae_fit_fixed_prior import load_entries
from supermimic.sugarv2.command_latent import conditions, HISTORY_FRAMES, REFERENCE_FRAME_DIM
from supermimic.sugarv2.command_latent_cvae import (
    REFERENCE_GROUPS, load_cvae_state, reference_reconstruction_loss, shared_condition_features,
)
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_reference import RECOVER, TASK
from supermimic.sugarv2.student_dagger_train import open_lane, paths_contract
from supermimic.sugarv2.tracking_control import new_cvae_actor

FIELDS = ("history", "task", "command", "future")
META = ("target", "phase", "clip", "frame", "tracking", "reference_error")


def normal_inputs(args, bank, identity, refs):
    contract = json.loads((args.audit / "contract.json").read_text())
    if contract["identity"] != identity or contract["references"] != [list(ref) for ref in refs]:
        raise ValueError("Teacher physical audit provenance differs")
    rows = json.loads((args.audit / "teacher/runs.json").read_text())
    items = []
    for row in rows:
        with np.load(args.audit / "teacher" / row["trace"]) as source:
            t = {key: torch.from_numpy(source[key]) for key in (
                "state", "last_motor23", "gate", "frame", "phase", "valid", "teacher_latent",
                "paired_teacher_motion", "xy_error", "yaw_error", "tcp_reference_error",
            )}
        clip = torch.full_like(t["frame"], row["clip"])
        obs, task, command, future = conditions(bank, t["state"], t["last_motor23"], clip, t["frame"], t["gate"])
        selected = torch.arange(len(clip))[::4]
        selected = selected[t["valid"][selected]]
        history = obs[(selected[:, None] + torch.arange(1-HISTORY_FRAMES, 1)).clamp_min(0)]
        target = t["gate"][:, TASK]
        items.append({
            "history": history, "task": task[selected], "command": command[selected], "future": future[selected],
            "target": target[selected], "phase": t["phase"][selected], "clip": clip[selected],
            "frame": t["frame"][selected], "tracking": torch.stack(
                (t["xy_error"], t["yaw_error"], t["tcp_reference_error"]), -1)[selected],
            "reference_error": future.view(len(clip), -1, REFERENCE_FRAME_DIM)[selected, 0, 52:56],
            "teacher_latent": t["teacher_latent"][selected], "teacher_motion": t["paired_teacher_motion"][selected],
        })
    return {key: torch.cat([shard[key] for shard in items]) for key in items[0]}


def heldout_inputs(data, split):
    shards = load_entries(data, split["birth"]["shards"])
    fields = (*FIELDS, *META, "teacher_latent", "teacher_motion", "tick")
    items = [{key: shard[key].clone() for key in fields} for shard in shards]
    return {key: torch.cat([shard[key] for shard in items]) for key in fields}


@torch.inference_mode()
def encode(actor, data, device):
    pieces = []
    for start in range(0, len(data["phase"]), 2048):
        selected = slice(start, start + 2048)
        inputs = [data[k][selected].to(device) for k in FIELDS]
        _, _, z = actor.encode_posterior(*inputs, sample=False)
        pieces.append(z)
    return torch.cat(pieces)


def transition(data, ends):
    target = data["target"]
    offset = data["frame"] - ends[data["clip"]]
    return ((target == 0) & (offset >= -50) & (offset <= 0)) | ((target == 1) & (offset > 0) & (offset <= 250))


def reconstruction(final, decoder, z, future, subset):
    pred = decoder(z[subset])
    future = future[subset]
    target = final.normalize_reference(future)
    loss, groups = reference_reconstruction_loss(pred, target)
    real = (final.denormalize_reference(pred) - future).unflatten(-1, (-1, REFERENCE_FRAME_DIM))
    pred_yaw = final.denormalize_reference(pred).unflatten(-1, (-1, REFERENCE_FRAME_DIM))[..., 54:56]
    true_yaw = future.unflatten(-1, (-1, REFERENCE_FRAME_DIM))[..., 54:56]
    angular = torch.atan2(pred_yaw[..., 0], pred_yaw[..., 1]) - torch.atan2(true_yaw[..., 0], true_yaw[..., 1])
    wrapped = torch.atan2(angular.sin(), angular.cos())
    physical = {k: float(real[..., lo:hi].square().mean().sqrt())
                for k, (lo, hi) in REFERENCE_GROUPS.items() if k != "jaw"}
    physical.update(jaw_position_m=float(real[..., 40].square().mean().sqrt()),
                    jaw_velocity_m_s=float(real[..., 41].square().mean().sqrt()),
                    relative_heading_deg=float(torch.rad2deg(wrapped.square().mean().sqrt())))
    return {"rows": int(len(pred)), "normalized_mse": float(loss),
            "normalized_mse_by_group": {key: float(value) for key, value in groups.items()},
            "physical_rmse": physical}


def probe_data(args, train):
    entries = train["birth"]["shards"] + train["rsi"]["shards"]
    total = sum(e["rows"] for e in entries)
    rng = torch.Generator().manual_seed(args.seed)
    fields = ("teacher_latent", "future", "clip")
    samples = []
    for row, shard in zip(entries, load_entries(args.data.resolve(), entries), strict=True):
        indices = torch.randperm(row["rows"], generator=rng)[:round(args.probe_rows * row["rows"] / total)]
        samples.append({k: shard[k][indices] for k in fields})
    return [torch.cat([s[k] for s in samples]).to(args.device) for k in fields]


def experiment(args, joint, final, candidate, normal, correction, ends, manifest):
    distributions = {
        "normal": (normal, torch.ones(len(normal["phase"]), dtype=torch.bool)),
        "student_all": (correction, torch.ones(len(correction["phase"]), dtype=torch.bool)),
        "deviation": (correction, torch.maximum(correction["tracking"][:, 0],
                                              correction["tracking"][:, 2]) > .060),
        "normal_transition": (normal, transition(normal, ends)),
        "deviation_transition": (correction, transition(correction, ends)),
    }
    suite = {}
    summary = {}
    for key, (data, mask) in distributions.items():
        z = encode(final, data, args.device)
        torch.testing.assert_close(z.cpu(), data["teacher_latent"], atol=1e-4, rtol=0)
        z_joint = encode(joint, data, args.device)
        future, mask = data["future"].to(args.device), mask.to(args.device)
        suite[key] = (z, future, mask)
        with torch.no_grad():
            summary[key] = {
                "joint_original": reconstruction(final, joint.motion_decoder, z_joint, future, mask),
                "rl_original": reconstruction(final, final.motion_decoder, z, future, mask),
            }

    z, future, clips = probe_data(args, manifest["train"])
    target = final.normalize_reference(future)
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    count = len(manifest["train"]["layouts"])
    holdout_clips = torch.randperm(count, generator=generator, device=args.device)[:count // 10]
    holdout = torch.isin(clips, holdout_clips)
    training = (~holdout).nonzero().flatten()
    eligible = holdout.nonzero().flatten()
    validation = eligible[torch.randperm(len(eligible), generator=generator, device=args.device)[:8192]]
    mean_target = target[training].mean(0, keepdim=True)

    def readout(latent):
        return mean_target.expand(len(latent), -1)

    with torch.no_grad():
        for key, (latent, ref, mask) in suite.items():
            summary[key]["constant_train_mean"] = reconstruction(final, readout, latent, ref, mask)

    optimizer = torch.optim.AdamW(candidate.parameters(), lr=3e-4)
    best = float("inf")
    with (args.output / "probe.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            ids = training[torch.randint(len(training), (1024,), generator=generator, device=args.device)]
            loss, _ = reference_reconstruction_loss(candidate(z[ids]), target[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step % 100 == 0 or step == args.steps:
                with torch.no_grad():
                    metric, _ = reference_reconstruction_loss(candidate(z[validation]), target[validation])
                row = {"step": step, "train_loss": float(loss.detach()), "probe_val_loss": float(metric)}
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if float(metric) < best:
                    best = float(metric)
                    torch.save({"state": candidate.state_dict(), "step": step, "validation": best},
                               args.output / "probe_best.pt")
    ckpt = torch.load(args.output / "probe_best.pt", map_location=args.device, weights_only=True)
    candidate.load_state_dict(ckpt["state"])
    with torch.no_grad():
        for key, (latent, ref, mask) in suite.items():
            summary[key]["rl_new_probe"] = reconstruction(final, candidate, latent, ref, mask)
    write(args.output / "reconstruction.json", summary)
    write(args.output / "probe_contract.json", {
        "joint_sha256": digest(args.joint), "teacher_sha256": digest(args.teacher),
        "same_original_motion_decoder": True, "rows": len(z), "fit_rows": len(training),
        "validation_layouts": len(holdout_clips), "validation_rows": len(validation),
        "steps": args.steps, "best_step": ckpt["step"],
    })


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    cases = balanced_layouts(args.clean, "validation", 5, args.seed)
    lane = open_lane(args, assets(args.controller), cases, args.output / "scene.xml", 1)
    try:
        final, _, identity, _, _ = models(args, lane)
        joint = new_cvae_actor(lane.bank.execution_spec, args.device)
        candidate = deepcopy(joint.motion_decoder)
        load_cvae_state(joint, torch.load(args.joint, map_location="cpu", weights_only=True, mmap=True))
        joint.requires_grad_(False).eval()
        if not all(torch.equal(value, final.motion_decoder.state_dict()[key])
                   for key, value in joint.motion_decoder.state_dict().items()):
            raise ValueError("Original Motion Decoder mismatch between local checkpoints")
        for key in ("reference_center", "reference_scale"):
            torch.testing.assert_close(getattr(joint, key), getattr(final, key), atol=0, rtol=0)
        manifest = json.loads((args.data / "manifest.json").read_text())
        refs = paths_contract(lane.bank)
        if manifest["identity"] != identity or manifest["validation"]["references"] != [list(r) for r in refs]:
            raise ValueError("Held-out correction split contract differs")
        normal = normal_inputs(args, lane.bank, identity, refs)
        correction = heldout_inputs(args.data.resolve(), manifest["validation"])
        ends = lane.bank.events[:, 0, RECOVER].clone()
        comparison = {}
        with torch.no_grad():
            for key, population in (("normal", normal), ("correction", correction)):
                comparison[key] = {k: population[k] for k in (*META, "teacher_latent", "teacher_motion", "command")}
                comparison[key]["input"] = torch.cat([
                    shared_condition_features(
                        final.decoder, *(population[k][i:i+2048].to(args.device) for k in FIELDS[:3])
                    ).cpu()
                    for i in range(0, len(population["phase"]), 2048)
                ])
        torch.save(comparison, args.output / "neighbor_inputs.pt")
    finally:
        lane.close()
    experiment(args, joint, final, candidate, normal, correction, ends, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "teacher", "student", "clean", "data", "audit", "joint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--probe-rows", type=int, default=180000)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", nargs="+", type=int, default=[0, 2])
    main(parser.parse_args())
