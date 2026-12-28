#!/usr/bin/env python3
"""Fit only the deployable Conditional Prior on immutable physical data."""

import argparse
from itertools import accumulate
import json
from pathlib import Path
from time import perf_counter

import torch

from audit_m1_cvae_student_latent import models, write
from m1_cvae_collect_corrections import SCHEMA
from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.student_dagger import imitation_loss
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_dagger_expert import ExpertReplay
from supermimic.sugarv2.student_dagger_train import EXPERT_SCHEMA, open_lane, reference_contract, save_student

MOTION_GROUPS = ("leg", "wheel", "arm")
LABELS = (*LABEL_SHAPES, "target")


def load_entries(path, entries):
    for entry in entries:
        file = path / entry["file"]
        if file.parent != path or digest(file) != entry["sha256"]:
            raise ValueError(f"Fixed-data shard hash mismatch: {file}")
        data = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
        if len(data["phase"]) != entry["rows"]:
            raise ValueError(f"Fixed-data row count mismatch: {file}")
        yield data


def consolidate(shards, sizes, keys, device):
    """Copy once to device and sample uniformly over all shards."""
    total = sum(sizes)
    destination = None
    for (stop, size), shard in zip(zip(accumulate(sizes), sizes, strict=True), shards, strict=True):
        if destination is None:
            destination = {k: torch.empty((total, *shard[k].shape[1:]), dtype=shard[k].dtype,
                                          device=device) for k in keys}
        for key in keys:
            destination[key][stop-size:stop].copy_(shard[key])
    return destination


def check_manifest(manifest, spec, train_refs, val_refs):
    schema, identity, contract = spec
    if (manifest["schema"], manifest["identity"], manifest["contract"],
        [tuple(r) for r in manifest["train"]["references"]],
        [tuple(r) for r in manifest["validation"]["references"]]) != (
        schema, identity, contract, train_refs, val_refs
    ):
        raise ValueError("Fixed dataset Teacher, input or layout identity mismatch")


def sample(data, count, generator):
    phase = data["phase"]
    rows = torch.randint(len(phase), (count,), generator=generator, device=phase.device)
    return {k: data[k][rows] for k in LABELS}


@torch.no_grad()
def evaluate(student, data, batch_size):
    student.eval()
    values = {}
    width = student.decoder.action_upper - student.decoder.action_lower
    for start in range(0, len(data["phase"]), batch_size):
        rows = slice(start, start + batch_size)
        batch = {key: value[rows] for key, value in data.items()}
        latent, motion, _ = student(batch["history"], batch["task"], batch["command"])
        latent_error = (latent - batch["teacher_latent"]).square().mean(-1)
        delta = motion - batch["teacher_motion"]
        action = sum((delta / width)[:, list(ACTION_GROUPS[k])].square().mean(-1) for k in MOTION_GROUPS) / 3
        costs = {"latent_mse": latent_error, "action_loss": action} | {
            k + "_mse": delta[:, list(idx)].square().mean(-1) for k, idx in ACTION_GROUPS.items()
        }
        phase, target = batch["phase"], batch["target"]
        masks = {
            "all": torch.ones_like(phase, dtype=torch.bool),
            "turn": (phase == 1) | (phase == 5),
            "second_approach": (target == 1) & (phase <= 1),
            "after_first_switch": (target == 1) & (phase <= 1) & (
                (batch["first_switch_offset"] >= 0) & (batch["first_switch_offset"] < 250)
            ) if "first_switch_offset" in batch else torch.zeros_like(phase, dtype=torch.bool),
        }
        for name, keep in masks.items():
            # No per-batch host sync.
            sums = torch.stack((keep.sum(), *((v * keep).sum() for v in costs.values())))
            if name in values:
                values[name] += sums
            else:
                values[name] = sums
    output = {}
    for name, sums in values.items():
        count, *total = sums.tolist()
        if count:
            means = {key: value/count for key, value in zip(costs, total, strict=True)}
            output[name] = {"rows": int(count), **means} | {
                k + "_rmse": means[k + "_mse"]**.5 for k in ACTION_GROUPS
            }
    return output


def add_transition_offset(shard, references, device):
    """Use first naturally observed target switch per validation trajectory."""
    offset = torch.full_like(shard["phase"], -99999, device=device)
    for clip in range(len(references)):
        second = (shard["clip"] == clip) & (shard["target"] == 1)
        if second.any():
            tick = shard["tick"].to(device)
            offset[second] = tick[second] - tick[second].min()
    shard["first_switch_offset"] = offset


def small_subset(data, generator, count):
    error = torch.maximum(data["tracking"][:, 0], data["tracking"][:, 2])
    drift = torch.bucketize(error, error.new_tensor([.03, .08, .16]))
    stratum = (((data["source"] * 4 + data["target"]) * 8 + data["phase"]) * 4 + drift)
    weights = stratum.bincount()[stratum].float().reciprocal()
    rows = torch.multinomial(weights, count, replacement=False, generator=generator)
    return rows, {k: data[k][rows] for k in LABELS}


def run_training(args, student, train, normal, validation, out, identity, frozen):
    out.mkdir()
    individual = normal is None
    steps = args.small_steps if individual else args.steps
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    parameters = list(student.encoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    started = perf_counter()
    best = float("inf")
    best_step = 0
    with (out / "training.jsonl").open("w") as log:
        for step in range(steps + 1):
            row = {"step": step}
            if step:
                student.train()
                optimizer.zero_grad(set_to_none=True)
                groups = {"correction": sample(train, args.batch if individual else args.batch // 2,
                                               generator)}
                if normal is not None:
                    groups["normal"] = sample(normal, args.batch // 2, generator)
                losses = {}
                for name, batch in groups.items():
                    _, terms = imitation_loss(student, batch)
                    losses[name] = terms["action"] + .1 * terms["latent"]
                    row[name] = {k: float(terms[k].detach()) for k in ("action", "latent", "jaw")}
                torch.stack(tuple(losses.values())).mean().backward()
                row["gradient"] = float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
                optimizer.step()
            if step == 0 or step % args.eval_every == 0 or step == steps:
                metrics = {k: evaluate(student, v, args.batch) for k, v in validation.items()}
                row["evaluation"] = metrics
                score = metrics["correction"]["all"]["action_loss"]
                if any(not torch.equal(value, student.state_dict()[key]) for key, value in frozen.items()):
                    raise RuntimeError("A frozen Student tensor changed")
                if score < best:
                    best, best_step = score, step
                    save_student(out / "best.pt", student, identity, iteration=step, validation=metrics,
                                 prior_parent_sha256=digest(args.student), recovery=args.recovery)
                if step == steps:
                    save_student(out / "final.pt", student, identity, iteration=step, validation=metrics,
                                 prior_parent_sha256=digest(args.student), recovery=args.recovery)
                print(json.dumps({"run": out.name, "step": step, "evaluation": metrics}, allow_nan=False), flush=True)
            row["elapsed_s"] = perf_counter() - started
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if "evaluation" in row:
                log.flush()
    write(out / "summary.json", {"steps": steps, "best_step": best_step, "action_loss": best,
                                 "elapsed_s": perf_counter() - started})


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    original = assets(args.controller)
    train_rows = balanced_layouts(args.clean, "train", None, args.seed)
    validation_rows = balanced_layouts(args.clean, "validation", 5, args.seed)
    val_refs = [reference_contract(Path(row["path"])) for row in validation_rows]
    train_refs = [reference_contract(Path(row["path"])) for row in train_rows]
    lane = open_lane(args, original, train_rows[:1], args.output / "scene.xml")
    try:
        _, student, identity, args.recovery, _ = models(args, lane)
    finally:
        lane.close()
    student.encoder.requires_grad_(True)
    frozen = {key: value.clone() for key, value in student.state_dict().items() if not key.startswith("encoder.")}
    correction_path, expert_path = args.data.resolve(), args.expert.resolve()
    correction = json.loads((correction_path / "manifest.json").read_text())
    normal = json.loads((expert_path / "manifest.json").read_text())
    check_manifest(correction, (SCHEMA, identity, student.contract), train_refs, val_refs)
    check_manifest(normal, (EXPERT_SCHEMA, identity, student.contract), train_refs, val_refs)
    if correction["student_sha256"] != digest(args.student):
        raise ValueError("Fixed correction pool behavior Student mismatch")
    train_entries = correction["train"]["birth"]["shards"] + correction["train"]["rsi"]["shards"]
    validation_entries = correction["validation"]["birth"]["shards"]
    train = consolidate(load_entries(correction_path, train_entries), [r["rows"] for r in train_entries],
                        (*LABELS, "source", "tracking"), args.device)
    val = consolidate(load_entries(correction_path, validation_entries), [r["rows"] for r in validation_entries],
                      (*LABELS, "clip", "tick"), args.device)
    add_transition_offset(val, val_refs, args.device)

    def expert_data(split):
        # The expert loader enforces the original experiment's complete shape contract.
        entries = normal[split]["shards"]
        data = ExpertReplay.load_shards(expert_path, normal[split])
        raw = (torch.load(expert_path / entry["file"], map_location="cpu", weights_only=True, mmap=True)
               for entry in entries)
        return consolidate((shard | {"target": archive["target"]}
                            for shard, archive in zip(data, raw, strict=True)),
                           [item["rows"] for item in entries], LABELS, args.device)

    normal_val = expert_data("validation")
    validation = {"normal": normal_val, "correction": val}
    sampler = torch.Generator(device=args.device).manual_seed(args.seed + 3)
    small_rows, small = small_subset(train, sampler, args.small_count)
    torch.save(small_rows.cpu(), args.output / "small_rows.pt")
    original_prior = {key: value.clone() for key, value in student.encoder.state_dict().items()}
    write(args.output / "contract.json", {
        "identity": identity, "parent_sha256": digest(args.student),
        "correction_manifest_sha256": digest(correction_path / "manifest.json"),
        "expert_manifest_sha256": digest(expert_path / "manifest.json"),
        "batch": args.batch, "lr": args.lr, "train_rows": len(train["phase"]),
        "normal_train_rows": sum(row["rows"] for row in normal["train"]["shards"]),
        "small_rows": args.small_count,
    })
    run_training(args, student, small, None, validation | {"fit_subset": small}, args.output / "small", identity, frozen)
    student.encoder.load_state_dict(original_prior)
    run_training(args, student, train, expert_data("train"), validation, args.output / "mixed", identity, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "teacher", "student", "clean", "data", "expert", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--small-steps", type=int, default=800)
    parser.add_argument("--small-count", type=int, default=6144)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", nargs="+", type=int, default=[0, 2])
    main(parser.parse_args())
