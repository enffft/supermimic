#!/usr/bin/env python3
"""Audit archived M1 data and run fixed-data distillation controls."""

import argparse
import hashlib
import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from diagnose_m1_student_local_learning import load, student_at
from m1_student_local_fit import LABELS, fit_metrics, read_data
from m1_student_local_physics import target_clearance
from summarize_m1_student_rotation import support

from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import AnchorReplay, DaggerReplay, imitation_loss, load_teacher, warm_start_student, LatentStudent
from supermimic.sugarv2.student_dagger_train import open_lane, paths_contract, save_student

SOURCE_NAMES = ("normal", "disturbed", "online", "gait", "recovery", "anchor")
COUNTS = (614, 410, 384, 256, 256, 128)
GROUPS = ("leg", "wheel", "arm")
FRACTIONS = {"A": 1., "B": .125, "C": .5}


def policy_paths(args):
    return {name: path.with_name("student.pt") for name, path in args.states.items()} | {
        f"local_{arm}": args.diagnosis / arm / "step_3000.pt" for arm in ("A", "B")
    }


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "extra"))
    for name in ("controller", "clean", "teacher", "historical", "dynamic", "best", "final",
                 "diagnosis", "normal", "disturbed", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cpus", nargs="+", type=int, default=[0, 2, 4, 6])
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--cycles", type=int, default=3000)
    p.add_argument("--extra-arms", nargs="+", default=("D", "decoder", "direct"))
    args = p.parse_args()
    args.states = dict(zip(("30499", "51162", "32728", "33662"),
                           (args.historical, args.dynamic, args.best, args.final), strict=True))
    return args


def references(catalogue):
    plans, first, held = [], [], []
    for row in catalogue:
        with np.load(Path(row["path"]) / "episode.npz") as d:
            contact, cmd = d["contact_mask"].astype(bool), d["base_command_body"]
            carry = d["object_attached_reference"].any(-1)
        diagonal = support(contact)
        turn = (abs(cmd[:, 2]) >= .18) & (np.linalg.norm(cmd[:, :2], axis=-1) < .05)
        onset = np.flatnonzero(turn & ~np.r_[False, turn[:-1]])
        initial = np.zeros(len(turn), bool)
        for start in onset:
            ids = np.flatnonzero((diagonal >= 0) & turn & (np.arange(len(turn)) >= start)
                                 & (np.arange(len(turn)) < start + 55))
            if len(ids):
                a = int(ids[0])
                b = a
                while b < min(a + 35, len(turn)) and diagonal[b] == diagonal[a]:
                    b += 1
                initial[max(0, a - 4):b] = True
        plans.append(torch.from_numpy(diagonal))
        first.append(torch.from_numpy(initial))
        held.append(torch.from_numpy(carry))
    pad = torch.nn.utils.rnn.pad_sequence
    return pad(plans, batch_first=True, padding_value=-1), pad(first, batch_first=True), pad(held, batch_first=True)


def sample_strata(data, mask, limit, rng):
    idx = mask.nonzero().flatten()
    target, phase = data["target"][idx], data["phase"][idx]
    cmd = data["command"][idx]
    motion = torch.where(cmd[:, 2].abs() >= .18, 2 + (cmd[:, 2] < 0).long(),
                         (cmd[:, :2].norm(dim=-1) >= .07).long())
    cells = target * 32 + phase * 4 + motion
    groups = [idx[cells == cell] for cell in cells.unique()]
    if not groups:
        raise ValueError("Empty fixed sample stratum")
    quota = max(1, limit // len(groups))
    picked = torch.cat([ids[torch.randperm(len(ids), generator=rng)[:quota]] for ids in groups])
    if len(picked) < min(limit, len(idx)):
        mask = mask.clone()
        mask[picked] = False
        left = mask.nonzero().flatten()
        picked = torch.cat((picked, left[torch.randperm(len(left), generator=rng)[:limit-len(picked)]]))
    return picked[torch.randperm(len(picked), generator=rng)[:limit]]


def compact(data, ids, first, provenance, *, source_id=None, case_id=-1):
    result = {k: data[k][ids].cpu() for k in (*LABELS, "clip", "frame", "target", "phase")}
    result["first_swing"] = (data["first_swing"][ids] if "first_swing" in data else
                             first[result["clip"], result["frame"]])
    result["source"] = provenance[ids] if source_id is None else torch.full((len(ids),), source_id)
    result["snapshot_id"] = torch.full((len(ids),), case_id, dtype=torch.long)
    return result


def combine(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def inventory(data, eligible, actual_source, plan, attached):
    counts = torch.zeros(4 * 8 * 3 * 2, dtype=torch.long)
    good = eligible.clone()
    hashes = set()
    clips = set()
    finite_count = first_count = diagonal_count = 0
    for ids in eligible.nonzero().flatten().split(4096):
        valid = torch.ones(len(ids), dtype=torch.bool)
        for k in LABELS:
            valid &= data[k][ids].flatten(1).isfinite().all(-1)
        good[ids[~valid]] = False
        ids = ids[valid]
        finite_count += len(ids)
        if not len(ids):
            continue
        clip, frame, phase, target = (data[k][ids] for k in ("clip", "frame", "phase", "target"))
        assert (clip >= 0).all() and (phase >= 0).all() and (target >= 0).all()
        yaw = data["command"][ids, 2]
        mode = torch.where(yaw.abs() >= .18, (yaw < 0).long() + 1, 0)
        counts += (((target * 8 + phase) * 3 + mode) * 2 +
                   attached[clip, frame].long()).bincount(minlength=len(counts))
        clips.update(clip.unique().tolist())
        diagonal_count += int(((plan[clip, frame] >= 0) & (mode > 0)).sum())
        if "first_swing" in data:
            first_count += int(data["first_swing"][ids].sum())
        # Archived sources without qpos/qvel only support exact input uniqueness.
        condition = torch.cat((data["history"][ids].flatten(1), data["task"][ids],
                               data["command"][ids]), -1).contiguous().numpy()
        hashes.update(hashlib.blake2b(row, digest_size=16).digest() for row in condition)
    return good, {"eligible": int(eligible.sum()), "finite": finite_count, "exact_distinct_raw_conditions": len(hashes),
                  "clips": sorted(clips), "teacher_executed": int((good & (actual_source == 0)).sum()),
                  "student_executed": int((good & (actual_source == 1)).sum()),
                  "turn_diagonal_reference_rows": diagonal_count, "first_swing_rows": first_count,
                  "ball_phase_direction_reference_held": counts.reshape(4, 8, 3, 2).tolist()}


def load_expert(path, contract):
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest["identity"] != contract["identity"] or manifest["contract"] != contract["student"]
            or list(map(tuple, manifest["train"]["references"])) != contract["references"]):
        raise ValueError("Expert asset mismatch")
    parts = []
    for entry in manifest["train"]["shards"]:
        file = path / entry["file"]
        if digest(file) != entry["sha256"]:
            raise ValueError(f"Expert shard hash mismatch: {file}")
        parts.append(load(file))
    return {k: torch.cat([p[k] for p in parts]) for k in (*LABELS, "clip", "frame", "target", "phase")}


def recovery_data(state, first):
    store = state["persistent_recovery"]
    parts = []
    for serial in store["panel"]:
        case = store["cases"][serial]
        for source, rows in enumerate(case["trajectories"]):
            parts.append(compact(rows, torch.arange(len(rows["history"])), first, None,
                                 source_id=source, case_id=case["case"]["id"]))
    return combine(parts)


def new_schedule(fixed, cycles, seed):
    rng = torch.Generator().manual_seed(seed)
    schedules = {}
    for name, count in zip(SOURCE_NAMES, COUNTS, strict=True):
        rows = fixed["train"][name]
        if name != "recovery":
            schedules[name] = torch.randint(len(rows["phase"]), (cycles, count), generator=rng)
            continue
        blocks = []
        for serial in rows["snapshot_id"].unique():
            for origin in (0, 1):
                allowed = (rows["snapshot_id"] == serial) & (rows["source"] == origin)
                ids = allowed.nonzero().flatten()
                first = (allowed & rows["first_swing"]).nonzero().flatten()
                n = round(.30 * 16) if len(first) else 0
                blocks.append(torch.cat((first[torch.randint(len(first), (cycles, n), generator=rng)]
                                         if n else torch.empty(cycles, 0, dtype=torch.long),
                                         ids[torch.randint(len(ids), (cycles, 16-n), generator=rng)]), -1))
        schedules[name] = torch.cat(blocks, -1)
    return schedules


def prepare(args, catalogue, model, contract):
    root = args.output
    state = load(args.best)
    old, _, diagnosis_manifest = read_data(args.diagnosis)
    files = {k: {"path": str(path.resolve()), "sha256": digest(path)} for k, path in
             (args.states | {f"policy_{k}": p for k, p in policy_paths(args).items()} |
              {"local_dataset": args.diagnosis / "dataset.pt", "local_cases": args.diagnosis / "cases.pt"}).items()}
    for name, path in args.states.items():
        candidate = load(path)
        for key in ("identity", "student", "references", "pool"):
            if candidate["contract"][key] != contract[key]:
                raise ValueError(f"{name} {key} changed")
        if candidate["iteration"] != int(name):
            raise ValueError("Unexpected checkpoint iteration")
        exported = load(path.with_name("student.pt"))
        if not exported["motion_only"] or exported["iteration"] != candidate["iteration"]:
            raise ValueError("The exported policy does not match its training checkpoint")
        for module, tensors in candidate["student"].items():
            for key, value in tensors.items():
                torch.testing.assert_close(value, exported["student"][f"{module}.{key}"], rtol=0, atol=0)
    for name, path in policy_paths(args).items():
        warm_start_student(deepcopy(model), path, contract["identity"])
        if name.startswith("local") and load(path)["dataset_sha256"] != diagnosis_manifest["dataset_sha256"]:
            raise ValueError("Local arm was fitted on a different dataset")
    plan, first, attached = references(catalogue)
    replay = DaggerReplay(131072)
    replay.load_state_dict(state["replay"])
    anchor = AnchorReplay.load(state["anchor_reference"], state["contract"], replay)
    ring = state["replay"]["data"]
    eligibility = ~ring["teacher_executed"] & ring["recoverable_window"]
    hard = recovery_data(state, first)
    fixed = {"train": {"recovery": hard}, "probe": {"recovery": hard}}
    holdout = torch.tensor([i for i in range(len(catalogue)) if i % 7 == 0 and i not in hard["clip"]])
    rng = torch.Generator().manual_seed(args.seed)
    stats = {}
    for name in SOURCE_NAMES:
        if name in ("normal", "disturbed"):
            data = load_expert(getattr(args, name), contract)
        elif name == "anchor":
            data = anchor._data
        elif name == "recovery":
            data = hard
        else:
            data = ring
        n = len(data["history"])
        eligible = (eligibility & ring["gait_window"] if name == "gait" else eligibility.clone()
                    if name == "online" else torch.ones(n, dtype=torch.bool))
        source = (data["source"] if name == "recovery" else
                  torch.full((n,), int(name not in ("normal", "disturbed"))))
        inventory_rows = data | {"first_swing": (data["first_swing"] if "first_swing" in data else
                                                 first[data["clip"], data["frame"]])}
        good, stats[name] = inventory(inventory_rows, eligible, source, plan, attached)
        stats[name]["raw_archive_rows"] = n
        if name != "recovery":
            held = torch.isin(data["clip"], holdout)
            train_ids = sample_strata(data, good & ~held, 6144, rng)
            test_ids = sample_strata(data, good & held, 768, rng)
            fixed["train"][name] = compact(data, train_ids, first, source)
            fixed["probe"][name] = compact(data, test_ids, first, source)
            stats[name]["fixed_train_rows"] = len(train_ids)
            stats[name]["other_train_layout_probe_rows"] = len(test_ids)
        print(name, stats[name]["finite"], "eligible finite rows", flush=True)
    fixed["local"] = {k: old[k] for k in (*LABELS, "first_swing", "source", "snapshot_id")}
    fixed["plans"] = {"pair": plan, "first": first, "reference_held": attached}
    torch.save(fixed, root / "fixed.pt")
    order = new_schedule(fixed, args.cycles, args.seed)
    sampled_cases = hard["snapshot_id"][order["recovery"]]
    draws = {}
    for serial in sampled_cases.unique():
        counts = (sampled_cases == serial).sum(-1)
        if not (counts == 32).all():
            raise ValueError("The shared recovery schedule is not balanced across the eight cases")
        draws[int(serial)] = int(counts.sum())
    torch.save(order, root / "sample_order.pt")
    write_json(root / "assets.json", {"inputs": files, "identity": contract["identity"],
               "reference_contract": contract["references"], "network": contract["student"],
               "anchor": state["anchor_reference"], "split_train_layouts": [r["episode_id"] for r in catalogue],
               "other_train_layout_probe": [catalogue[i]["episode_id"] for i in holdout],
               "fixed_sha256": digest(root / "fixed.pt"), "order_sha256": digest(root / "sample_order.pt"),
               "inventory": stats, "balanced_draws_per_case": draws,
               "prior_params": sum(p.numel() for p in model.encoder.parameters()),
               "decoder_params": sum(p.numel() for p in model.decoder.parameters()),
               "action_widths": {k: (model.decoder.action_upper-model.decoder.action_lower)[list(v)].tolist()
                                 for k, v in ACTION_GROUPS.items()}})
    return fixed, order


def moved(data, device):
    return {k: v.to(device) for k, v in data.items()}


def select(data, ids):
    return {k: v[ids] for k, v in data.items()}


def source_batches(data, order, step):
    return {name: select(data[name], order[name][step]) for name in SOURCE_NAMES}


def gradients(model, batches, *, extra=False):
    params = tuple(model.encoder.parameters())
    vectors, info = {}, {}
    for name, batch in batches.items():
        loss, terms = imitation_loss(model, batch, motion_only=True)
        if extra:
            parts = {k: terms[k] / 3 for k in GROUPS} | {"action": terms["action"], "latent": .1 * terms["latent"]}
            vectors_by_loss = {
                k: torch.cat([x.flatten() for x in torch.autograd.grad(t, params, retain_graph=True)])
                for k, t in parts.items()}
        g = torch.cat([x.flatten() for x in torch.autograd.grad(loss, params)])
        vectors[name] = g
        info[name] = {"loss": float(loss.detach()), "grad_norm": float(g.norm())}
        if extra:
            info[name]["group_norms"] = {k: float(v.norm()) for k, v in vectors_by_loss.items()}
            info[name]["action_latent_cosine"] = float(torch.nn.functional.cosine_similarity(
                vectors_by_loss["action"], vectors_by_loss["latent"], dim=0))
    stack = torch.stack(list(vectors.values()))
    unit = torch.nn.functional.normalize(stack, dim=-1)
    if tuple(batches) == SOURCE_NAMES:
        weighted = stack * stack.new_tensor(COUNTS)[:, None] / sum(COUNTS)
        total = weighted.sum(0)
        norm = float(total.norm())
        clip = min(1., 1. / (norm + 1e-6))
        for i, name in enumerate(batches):
            info[name].update(weighted_norm=float(weighted[i].norm()),
                              clipped_weighted_norm=float(weighted[i].norm()) * clip,
                              parallel_fraction=float(weighted[i].dot(total) / total.square().sum()))
    else:
        norm, clip = None, None
    return {"names": list(batches), "parts": info, "cosine": (unit @ unit.T).tolist(),
            "joint_norm": norm, "clip_factor": clip}


def fixed_metrics(model, fixed):
    result = {"hard": fit_metrics(model, fixed["train"]["recovery"], per_case=True),
            "local_original": fit_metrics(model, fixed["local"], per_case=True),
            "source_probe": {name: fit_metrics(model, rows) for name, rows in fixed["probe"].items()}}

    from m1_distillation_diagnostic_actors import DirectStudent
    if isinstance(model, DirectStudent):
        for group in (result["hard"], result["local_original"], *result["source_probe"].values()):
            group["latent_mse"] = None
            for key in ("by_source", "by_snapshot"):
                for stats in group.get(key, {}).values():
                    stats["latent_mse"] = None
    return result


def optimizer_probe(initial, state, fixed, order):
    batch = combine(list(source_batches(fixed["train"], order, 0).values()))
    results = {}
    policies = {}
    for label in ("fresh", "inherited"):
        model = deepcopy(initial)
        optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=1e-4)
        if label == "inherited":
            optimizer.load_state_dict(deepcopy(state))
        params = tuple(model.encoder.parameters())
        pre = torch.cat([p.detach().flatten() for p in params])
        first_update = None
        for step in range(16):
            sampled = combine(list(source_batches(fixed["train"], order, step).values()))
            optimizer.zero_grad(set_to_none=True)
            imitation_loss(model, sampled, motion_only=True)[0].backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 0:
                first_update = torch.cat([p.detach().flatten() for p in params]) - pre
        policies[label] = first_update
        results[label] = {"first_update_norm": float(first_update.norm()),
                          "mixed_loss_after_16": float(imitation_loss(model, batch, motion_only=True)[0].detach()),
                          "hard_after_16": fit_metrics(model, fixed["train"]["recovery"])}
    results["first_update_cosine"] = float(torch.nn.functional.cosine_similarity(
        policies["fresh"], policies["inherited"], dim=0))
    results["archived_steps"] = [int(x["step"]) for x in state["state"].values()]
    results["optimizer"] = state["param_groups"][0]
    return results


def load_models(args, teacher, identity):
    result = {}
    for name, path in policy_paths(args).items():
        model = LatentStudent(teacher).to(args.device)
        warm_start_student(model, path, identity)
        model.gripper.requires_grad_(False)
        result[name] = model.eval()
    return result


def evaluate_archives(args, models, fixed, order, optimizer):
    output = args.output
    by_model = {}
    cases = fixed["train"]["recovery"]
    case_batches = {str(int(s)): select(cases, (cases["snapshot_id"] == s).nonzero().flatten())
                    for s in cases["snapshot_id"].unique()}
    write_json(output / "archived_fit.json", {name: fixed_metrics(model, fixed)
                                              for name, model in models.items()})
    for name in ("30499", "51162", "32728", "33662"):
        by_model[name] = {"source": [gradients(models[name], source_batches(fixed["train"], order, step),
                                               extra=step == 0) for step in (0, 33, 103)],
                          "case": gradients(models[name], case_batches, extra=True)}
    write_json(output / "gradients.json", by_model)
    write_json(output / "optimizer.json", optimizer_probe(models["30499"], optimizer, fixed, order))


def fit(args, model, identity, recovery, fixed, order, arms):
    from m1_distillation_diagnostic_actors import DirectStudent
    stages = sorted({0, min(500, args.cycles), min(1500, args.cycles), args.cycles})
    expected = json.loads((args.output / "assets.json").read_text())
    for arm in arms:
        folder = args.output / arm
        folder.mkdir()
        current = DirectStudent(model).to(args.device) if arm == "direct" else deepcopy(model)
        if arm == "decoder":
            current.decoder.requires_grad_(True)
        params = [p for p in current.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(params, lr=1e-4)
        seconds, clipped, updates = perf_counter(), 0, 0
        scores = []
        for step in range(args.cycles + 1):
            if step in stages:
                score = fixed_metrics(current, fixed)
                scores.append({"cycle": step, "updates": updates, "elapsed_s": perf_counter()-seconds,
                               "clipped_updates": clipped, **score})
                extra = {"iteration": step, "recovery": recovery, "motion_only": True,
                         "training_stage": "distillation_audit", "arm": arm,
                         "fixed_sha256": expected["fixed_sha256"], "order_sha256": expected["order_sha256"]}
                path = folder / f"step_{step:04d}.pt"
                if arm in ("decoder", "direct"):
                    torch.save({"decoder_diagnostic": arm, "student": current.state_dict(), "identity": identity,
                                "contract": current.contract, **extra}, path)
                else:
                    for k, v in model.decoder.state_dict().items():
                        torch.testing.assert_close(v, current.decoder.state_dict()[k], rtol=0, atol=0)
                    save_student(path, current, identity, **extra)
                write_json(folder / "fit.json", scores)
                print(arm, step, score["hard"]["leg_rmse"], score["hard"]["latent_mse"], flush=True)
            if step == args.cycles:
                break
            if arm == "A":
                objectives = [(select(fixed["train"]["recovery"], order["recovery"][step]), 1.)]
            else:
                batches = source_batches(fixed["train"], order, step)
                hard = batches.pop("recovery")
                global_data = combine(list(batches.values()))
                objectives = ([(global_data, 1.), (hard, 1.)] if arm == "D" else
                              [(combine([global_data, hard]), FRACTIONS.get(arm, .5))])
            for batch, weight in objectives:
                optim.zero_grad(set_to_none=True)
                if arm == "direct":
                    motion = current(*(batch[k] for k in LABELS[:3]))[1]
                    row = action_error(current, motion, batch["teacher_motion"])
                    loss = (1-weight) * row[:-256].mean() + weight * row[-256:].mean()
                elif weight == .5:
                    latent, action, _ = current(*(batch[k] for k in LABELS[:3]))
                    row = action_error(current, action, batch["teacher_motion"])
                    row = row + .1 * (latent - batch["teacher_latent"]).square().mean(-1)
                    loss = .5 * (row[:-256].mean() + row[-256:].mean())
                else:
                    loss = imitation_loss(current, batch, motion_only=True)[0]
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                clipped += int(norm > 1)
                optim.step()
                updates += 1


def action_error(model, action, target):
    delta = (action - target) / (model.decoder.action_upper - model.decoder.action_lower)
    return sum(delta[:, list(ACTION_GROUPS[k])].square().mean(-1) for k in GROUPS) / 3


def main():
    args = parse()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    validation = balanced_layouts(args.clean, "validation", None, args.seed)
    assert not {r["episode_id"] for r in catalogue} & ({r["episode_id"] for r in validation} | {730481, 730578, 730744})
    original = assets(args.controller)
    if args.cycles < 1 or (args.stage == "prepare" and args.cycles < 104):
        raise ValueError("The three fixed gradient probe batches require at least 104 scheduled cycles")
    if args.stage == "prepare":
        args.output.mkdir(parents=True)
    scene = args.output / f"{args.stage}.xml"
    with closing(open_lane(args, original, catalogue, scene, 1)) as lane:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        historical = load(args.historical)
        contract = historical["contract"]
        assert contract["references"] == paths_contract(lane.bank) and contract["identity"] == identity
        model, recovery = student_at(args, teacher, identity, args.historical)
    if args.stage == "prepare":
        fixed, order = prepare(args, catalogue, model, contract)
    else:
        expected = json.loads((args.output / "assets.json").read_text())
        for file, key in (("fixed.pt", "fixed_sha256"), ("sample_order.pt", "order_sha256")):
            if expected[key] != digest(args.output / file):
                raise ValueError("Changed audit input")
        fixed, order = [load(args.output / f) for f in ("fixed.pt", "sample_order.pt")]
        if args.cycles > len(order["recovery"]):
            raise ValueError("Requested cycles exceed the shared diagnostic schedule")
    for key in ("train", "probe"):
        fixed[key] = {name: moved(x, args.device) for name, x in fixed[key].items()}
    fixed["local"] = moved(fixed["local"], args.device)
    order = moved(order, args.device)
    if args.stage == "prepare":
        evaluate_archives(args, load_models(args, teacher, identity), fixed, order, historical["optimizer"])
    else:
        fit(args, model, identity, recovery, fixed, order,
            ("A", "B", "C") if args.stage == "fit" else args.extra_arms)


if __name__ == "__main__":
    main()
