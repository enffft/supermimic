#!/usr/bin/env python3
"""Collect real Teacher inputs and repair the CVAE representation on a new bank."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory
from supermimic.sugarv2.command_latent_cvae import cvae_losses, gaussian_kl, reference_reconstruction_loss
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import TASK
from supermimic.sugarv2.learned_dynamics_data import episodes, write_json
from supermimic.sugarv2.learned_dynamics_eval import tracking
from supermimic.sugarv2.student_dagger_train import packed_inputs
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_model_train import evaluation_actor
from supermimic.sugarv2.tracking_rsi import PHASES, phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows, valid_state

FIELDS = ("history", "task", "command", "future")
DATA_CONTRACT = "m1_cvae_teacher_transfer_physical_v1"


def split_bank(args):
    old_layouts = {row["layout"] for row in episodes(args.old_clean) if row["split"] != "train"}
    bank = args.bank.resolve()
    rows = []
    for name in json.loads((bank / "index.json").read_text()):
        path = (bank / name).resolve()
        record = json.loads((path / "record.json").read_text())
        if record["id"] != name or not record["accepted"] or not record["quality"]["geometric_checks_passed"]:
            raise ValueError(f"Ineligible source reference {path}")
        if record["layout_hash"] in old_layouts:
            raise ValueError(f"New bank overlaps older held-out layout {path}")
        rows.append(dict(episode_id=record["seed"], path=str(path), reference=name,
                         layout=record["layout_hash"], ball_count=record["ball_count"], frames=record["length"],
                         split="train"))
    for key in ("episode_id", "layout", "reference"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"New bank contains duplicate {key}")
    rng = np.random.default_rng(args.seed)
    for count in range(1, 5):
        group = [r for r in rows if r["ball_count"] == count]
        if len(group) < 11:
            raise ValueError("Each ball count needs train, validation and test layouts")
        for i, row in enumerate(rng.permutation(group)[:10]):
            row["split"] = "validation" if i < 5 else "test"
    args.output.mkdir(parents=True, exist_ok=False)
    catalog = args.output / "episodes.jsonl"
    catalog.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = {split: dict(Counter(row["ball_count"] for row in rows if row["split"] == split))
               for split in ("train", "validation", "test")}
    write_json(args.output / "identity.json", dict(index=str(bank / "index.json"),
               index_sha256=digest(bank / "index.json"), catalog_sha256=digest(catalog), counts=summary,
               validation=[r["episode_id"] for r in rows if r["split"] == "validation"]))
    print(summary, flush=True)


@torch.inference_mode()
def collect_batch(args, original, actor, rows, path):
    lane = original.open([Path(row["path"]) for row in rows], args.output / "collection_scene.xml",
                         args.cpus, with_tables=False)
    bank = lane.bank
    bank.reference_gripper = True
    monitor = PhysicsMonitor(lane)
    history = ObservationHistory(lane.count)
    alive = torch.ones(lane.count, dtype=torch.bool)
    layout = torch.tensor([row["episode_id"] for row in rows])
    samples = []
    invalid, transitions = 0, 0
    try:
        for tick in range(args.steps):
            state, clip, frame, gate, host = packed_inputs(lane, history, args.device, host=True)
            inputs = [x.to(args.device) for x in host]
            mu, log_std, z = actor.encode_posterior(*inputs, sample=False)
            prior_mu, prior_std = actor.encode_prior(*inputs[:3])
            raw = actor.decoder.logits(*inputs[:3], z)
            motion = reference_gripper_motion(actor.decoder.motion(raw).cpu(), bank, clip, frame, gate)
            valid = alive & valid_state(state, lane.qpos, lane.qvel) & finite_rows(*host, motion)
            motor = motion_to_motor23(torch.where(valid[:, None], motion, actor.decoder.action_center.cpu()),
                                      bank.execution_spec)
            stage, target = phases(bank, clip, frame, gate), gate[:, TASK]
            error = tracking(state, bank.at(clip, frame))
            native = monitor.before()
            following, _, done, switch, _, _ = lane.step(motor)
            warned, reset = monitor.after(native)
            valid &= valid_state(following, lane.qpos, lane.qvel) & ~warned & ~reset
            transitions += int(alive.sum())
            invalid += int((alive & ~valid).sum())
            select = valid & (tick >= 9) & ((tick + lane.rows) % args.stride == 0)
            if select.any():
                data = dict(zip(FIELDS, host, strict=True)) | dict(
                    posterior_mu=mu.cpu(), posterior_log_std=log_std.cpu(), posterior_latent=z.cpu(),
                    prior_mu=prior_mu.cpu(), prior_log_std=prior_std.cpu(), motion=motion,
                    frame=frame, phase=stage, target=target, layout=layout, tracking=error,
                    switch=switch, tick=torch.full_like(frame, tick),
                )
                samples.append({key: value[select] for key, value in data.items()})
            alive &= valid & ~done
            if not alive.any():
                break
        if not samples:
            raise RuntimeError("Physical collection found no valid paired inputs")
        data = {key: torch.cat([sample[key] for sample in samples]) for key in samples[0]}
        torch.save(data, path)
        coverage = (data["target"] * len(PHASES) + data["phase"]).bincount(
            minlength=4 * len(PHASES)).reshape(4, len(PHASES))
        return dict(file=path.name, sha256=digest(path), rows=len(data["phase"]), by_ball_phase=coverage.tolist(),
                    layouts=layout.tolist(), transitions=transitions, invalid=invalid)
    finally:
        lane.close()


def collection(args):
    rows = balanced_layouts(args.clean, args.split, args.per_count, args.seed)
    if not rows:
        raise ValueError("Empty rollout split")
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    actor = evaluation_actor(args, original, rows[0], args.output).requires_grad_(False)
    entries = []
    for start in range(0, len(rows), args.envs):
        path = args.output / f"{start:04d}.pt"
        row = collect_batch(args, original, actor, rows[start:start+args.envs], path)
        entries.append(row)
        print(json.dumps(row), flush=True)
    write_json(args.output / "manifest.json", dict(schema=DATA_CONTRACT, teacher_sha256=digest(args.checkpoint),
               controller_sha256=digest(args.controller), catalog_sha256=digest(args.clean / "episodes.jsonl"),
               split=args.split, phase_names=PHASES, shards=entries))


@torch.no_grad()
def representation(actor, inputs):
    mu, log_std, z = actor.encode_posterior(*inputs, sample=False)
    pm, ps = actor.encode_prior(*inputs[:3])
    pz = pm.tanh()
    target = actor.normalize_reference(inputs[3])
    posterior, post_groups = reference_reconstruction_loss(actor.reconstruct_reference(z), target)
    prior, prior_groups = reference_reconstruction_loss(actor.reconstruct_reference(pz), target)
    a, b = [actor.decoder.motion(actor.decoder.logits(*inputs[:3], latent)) for latent in (z, pz)]
    def stats(latent, sigma):
        return dict(latent_variance=float(latent.var(dim=0, unbiased=False).mean()),
                    log_std_mean=float(sigma.mean()), log_std_min=float(sigma.min()), log_std_max=float(sigma.max()))
    return dict(posterior_reconstruction=float(posterior), prior_reconstruction=float(prior),
                posterior_reconstruction_groups={k: float(v) for k, v in post_groups.items()},
                prior_reconstruction_groups={k: float(v) for k, v in prior_groups.items()},
                kl_per_dim=float(gaussian_kl(mu, log_std, pm, ps)), latent_mse=float((z - pz).square().mean()),
                action_rmse={name: float((a[:, indices] - b[:, indices]).square().mean().sqrt())
                             for name, indices in ACTION_GROUPS.items() if name != "jaw"},
                posterior=stats(z, log_std), prior=stats(pz, ps))


def repair(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.data / "manifest.json").read_text())
    if (manifest["schema"], manifest["split"], manifest["teacher_sha256"],
        manifest["controller_sha256"], manifest["catalog_sha256"]) != (
            DATA_CONTRACT, "train", digest(args.checkpoint), digest(args.controller),
            digest(args.clean / "episodes.jsonl")):
        raise ValueError("Incompatible representation repair data")
    original = assets(args.controller)
    actor = evaluation_actor(args, original, balanced_layouts(args.clean, "train", 1, args.seed)[0], args.output)
    actor.requires_grad_(False)
    actor.prior.requires_grad_(True)
    actor.motion_decoder.requires_grad_(True)
    actor.train()
    params = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    shards = []
    for entry in manifest["shards"]:
        path = args.data / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Physical shard content changed: {path}")
        shards.append(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    data = {key: torch.cat([shard[key] for shard in shards]) for key in FIELDS}
    rng = torch.Generator().manual_seed(args.seed)
    size = len(data["history"])
    bounds = torch.randperm(size, generator=rng)[:min(8192, size)]
    diagnostic = [data[key][bounds].to(args.device) for key in FIELDS]
    def action():
        with torch.no_grad():
            return actor(*diagnostic).clone()
    before_action = action()
    before = representation(actor, diagnostic)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    start = perf_counter()
    with (args.output / "steps.jsonl").open("w", buffering=1) as log:
        step = 0
        while (perf_counter() - start < args.minutes * 60 or not step) and step < args.max_updates:
            step += 1
            selected = torch.randint(size, (args.batch_size,), generator=rng)
            values = [data[key][selected].to(args.device) for key in FIELDS]
            loss, terms = cvae_losses(actor, *values, kl_weight=args.kl_weight, sample=False)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 50 == 0:
                row = dict(step=step, elapsed_s=perf_counter()-start, loss=float(loss.detach()),
                           gradient_norm=float(norm), **{k: float(v.detach()) for k,v in terms.items()})
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)
    state = {key: tensor.detach().cpu() for key, tensor in actor.state_dict().items()}
    unchanged = all(torch.equal(tensor, source["actor"][key]) for key, tensor in state.items()
                    if not key.startswith(("prior.", "motion_decoder.")))
    if not unchanged or not torch.equal(before_action, action()):
        raise RuntimeError("Repair changed frozen control tensors or deterministic actions")
    after = representation(actor, diagnostic)
    if not (after["posterior_reconstruction"] < before["posterior_reconstruction"]
            and after["kl_per_dim"] < before["kl_per_dim"]):
        raise RuntimeError("Repair did not improve reconstruction and KL on the diagnostic inputs")
    report = dict(updates=step, seconds=perf_counter()-start, physical_samples=size, frozen_tensors_equal=unchanged,
                  deterministic_actions_equal=True, before=before, after=after, provenance=manifest,
                  data_manifest_sha256=digest(args.data / "manifest.json"), kl_weight=args.kl_weight)
    write_json(args.output / "summary.json", report)
    torch.save(source | {"actor": state, "stage": "cvae_representation_repair",
                        "representation_repair": report}, args.output / "teacher.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    split, collect, fit = (sub.add_parser(name) for name in ("split", "collect", "repair"))
    for cmd in (split, collect, fit):
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=731)
    split.add_argument("--bank", type=Path, required=True)
    split.add_argument("--old-clean", type=Path, required=True)
    for cmd in (collect, fit):
        for name in ("controller", "clean", "checkpoint"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
        cmd.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
        cmd.add_argument("--device", default="cuda")
    collect.add_argument("--split", choices=("train", "validation"), default="train")
    collect.add_argument("--steps", type=int, default=11100)
    collect.add_argument("--stride", type=int, default=4)
    collect.add_argument("--envs", type=int, default=32)
    collect.add_argument("--per-count", type=int, default=16)
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--minutes", type=float, default=15)
    fit.add_argument("--max-updates", type=int, default=1000000)
    fit.add_argument("--batch-size", type=int, default=2048)
    fit.add_argument("--learning-rate", type=float, default=1e-4)
    fit.add_argument("--kl-weight", type=float, default=1e-3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    {"split": split_bank, "collect": collection, "repair": repair}[args.mode](args)


if __name__ == "__main__":
    main()
