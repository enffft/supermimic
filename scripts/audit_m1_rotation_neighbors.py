#!/usr/bin/env python3
"""Measure cross-layout nearest-neighbor swing-label ambiguity on real M1 histories."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_m1_student_rotation import LEG, reference_turns
from summarize_m1_student_rotation import CLOSE, LABELS, support

from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, TASK
from supermimic.sugarv2.learned_dynamics_data import write_json


def shard_rows(path, group):
    meta = json.loads((path / "manifest.json").read_text())["train"]
    for entry in meta["shards"]:
        yield (
            torch.load(path / entry["file"], map_location="cpu", mmap=True, weights_only=True),
            group,
        )


def read_reference(bank_paths):
    sizes = []
    contacts = []
    entries = []
    for path in bank_paths:
        periods, plan = reference_turns(path)
        expected = support(plan.numpy())
        entering = np.zeros(len(plan), dtype=bool)
        onset = np.flatnonzero((expected >= 0) & (expected != np.r_[-1, expected[:-1]]))
        for turn in periods[True]:
            first_steps = onset[(onset >= turn.first - 35) & (onset <= turn.first + 15)]
            start = int(first_steps[0]) if len(first_steps) else turn.first
            entering[max(0, start - 8) : start + 42] = True
        sizes.append(len(plan))
        contacts.append(plan)
        entries.append(torch.from_numpy(entering))
    return (
        torch.nn.utils.rnn.pad_sequence(contacts, batch_first=True),
        (torch.nn.utils.rnn.pad_sequence(entries, batch_first=True)),
        sizes,
    )


def index_sources(args, contract):
    clean = [r for r in map(json.loads, (args.clean / "episodes.jsonl").read_text().splitlines())]
    lookup = {str(Path(r["path"]).resolve()): r for r in clean}
    normal = json.loads((args.normal / "manifest.json").read_text())
    disturbed = json.loads((args.disturbed / "manifest.json").read_text())
    assert normal["identity"] == disturbed["identity"] == contract["identity"]
    bank_paths = [Path(ref[0]).resolve() for ref in normal["train"]["references"]]
    assert bank_paths == [Path(ref[0]).resolve() for ref in disturbed["train"]["references"]]
    online = torch.load(args.online, map_location="cpu", mmap=True, weights_only=True)
    assert online["contract"]["identity"] == contract["identity"]
    assert bank_paths == [Path(ref[0]).resolve() for ref in online["contract"]["references"]]
    paths = bank_paths.copy()
    for item in contract["references"].values():
        path = Path(item["path"]).resolve()
        if path not in paths:
            paths.append(path)
    ordered = [lookup[str(path)] for path in paths]
    return online["replay"]["data"], paths, ordered


def physical_samples(root, records):
    trials = json.loads((root / "trials.json").read_text())
    clips = {r["episode_id"]: i for i, r in enumerate(records)}
    for trial in trials["birth"] + trials["paired"]:
        if trial["policy"] != "student120":
            continue
        with np.load(root / trial["file"]) as data:
            frame = data["frame"]
            gate = data["gate"]
            drag = data["contact"].all(-1) & (
                abs(data["state"][:, 12]) < 0.70 * abs(data["command"][:, 2])
            )
            selected = (
                data["valid"]
                & gate[:, PLACE].astype(bool)
                & gate[:, ASSIST_ACTIVE].astype(bool)
                & drag
                & (np.arange(len(frame)) % 3 == 0)
            )
            if not selected.any():
                continue

            def tensor(name):
                return torch.from_numpy(data[name][selected])

            yield {
                "condition": tensor("condition"),
                "clip": torch.full((int(selected.sum()),), clips[trial["episode"]]),
                "frame": tensor("frame"),
                "task": tensor("task"),
                "command": tensor("command"),
                "teacher_latent": tensor("latent")[:, 0],
                "teacher_motion": tensor("leg_target")[:, 0],
                "target": torch.from_numpy(gate[selected, TASK]),
                "actual_contact": tensor("contact"),
            }


def assemble(args, contract, decoder):
    rng = torch.Generator().manual_seed(1731)
    online, paths, records = index_sources(args, contract)
    plan, entry, length = read_reference(paths)
    data = []
    sources = list(shard_rows(args.normal, 0)) + list(shard_rows(args.disturbed, 1)) + [(online, 2)]
    sources.extend((values, 3) for values in physical_samples(args.physical, records))
    for values, source in sources:
        clip, frame = values["clip"].long(), values["frame"].long()
        command = values["command"]
        place = values["task"][:, 3] > 0.5
        pair = torch.from_numpy(support(plan[clip, frame].numpy()))
        in_turn = (command[:, 2].abs() >= 0.20) & (command[:, :2].norm(dim=-1) < 0.05) & (pair >= 0)
        if source == 2:
            in_turn &= ~values["teacher_executed"]
        ids = in_turn.nonzero().flatten()
        if not len(ids):
            continue
        group = torch.where(place, torch.where(entry[clip, frame], 1, 2), 0)[ids]
        if source == 3:
            group.fill_(3)
            features = values["condition"][ids]
        else:
            features = shared_condition_features(
                decoder, values["history"][ids], values["task"][ids], command[ids]
            )
        targets = values["teacher_motion"][ids]
        data.append(
            {
                "condition": features,
                "leg": targets if source == 3 else targets[:, LEG],
                "latent": values["teacher_latent"][ids],
                "clip": clip[ids],
                "frame": frame[ids],
                "pair": pair[ids],
                "command": command[ids],
                "source": torch.full_like(group, source),
                "ball": values["target"][ids].long(),
                "group": group,
                "contact": values["actual_contact"][ids].to(torch.int8)
                if source == 3
                else torch.full((len(ids), 4), -1, dtype=torch.int8),
            }
        )
    combined = {key: torch.cat([x[key] for x in data]) for key in data[0]}
    # Remove identical reference frames within each source before querying. All
    # ranked neighbors come from another layout, so adjacent frames cannot match.
    shuffle = torch.randperm(len(combined["frame"]), generator=rng)
    keys = torch.stack([combined[k][shuffle] for k in ("clip", "frame", "source", "group")], -1)
    _, unique = np.unique(keys.numpy(), axis=0, return_index=True)
    subset = shuffle[torch.from_numpy(unique)]
    data = {k: v[subset] for k, v in combined.items()}
    return data, records, plan, length


def summary(data, query, neighbor, separation, match, leg, latent, records, plan, length):
    valid = separation.isfinite()
    disparity = match & valid
    results = {
        "pairs": int(valid.sum()),
        "different_pair": int(disparity.sum()),
        "distance_median": float(separation[valid].median()) if valid.any() else None,
        "different_pair_fraction": float(disparity.sum() / valid.sum()) if valid.any() else None,
    }

    def describe(i):
        clip, frame = (int(data[key][i]) for key in ("clip", "frame"))
        offsets = np.array([-10, -5, 0, 5, 10, 15, 20])
        indexes = (frame + offsets).clip(0, length[clip] - 1)
        return {
            "episode": records[clip]["episode_id"],
            "frame": frame,
            "ball": int(data["ball"][i]) + 1,
            "source": int(data["source"][i]),
            "command": data["command"][i].tolist(),
            "teacher_leg_rad": data["leg"][i].tolist(),
            "planned_pair_label": int(data["pair"][i]),
            "actual_contact": data["contact"][i].tolist(),
            "contact_offsets": offsets.tolist(),
            "planned_contacts": plan[clip, indexes].tolist(),
        }

    bins = {}
    for row in (*CLOSE, 0.10, float("inf")):
        mask = valid & (separation <= row)
        bins[str(row)] = {
            "pairs": int(mask.sum()),
            "different_pair": int((mask & match).sum()),
            "opposite_leg_rmse_ge_0p05_rad": int((mask & match & (leg >= 0.05)).sum()),
        }
        for tag, chosen in (("same_pair", mask & ~match), ("opposite_pair", mask & match)):
            bins[str(row)][tag] = {
                "count": int(chosen.sum()),
                "leg_rmse_median": float(leg[chosen].median()) if chosen.any() else None,
                "latent_rmse_median": float(latent[chosen].median()) if chosen.any() else None,
            }
    results["cumulative_distance_bands"] = bins
    match_ids = (disparity & (separation <= 0.05)).nonzero().flatten()
    best = match_ids[separation[match_ids].argsort()[:3]]
    for label, selected in (
        ("closest_opposite_examples", best),
        (
            "largest_opposite_leg_gap_within_0p05",
            match_ids[leg[match_ids].argsort(descending=True)[:3]],
        ),
    ):
        results[label] = [
            {
                "condition_rms": float(separation[i]),
                "leg_rmse_rad": float(leg[i]),
                "latent_rmse": float(latent[i]),
                "query": describe(query[i]),
                "neighbor": describe(neighbor[i]),
            }
            for i in selected
        ]
    return results


def neighbors(data, group, all_candidates, device, records, plan, length):
    rng = torch.Generator().manual_seed(731)
    possible = (data["group"] == group).nonzero().flatten()
    q = possible[torch.randperm(len(possible), generator=rng)[:1400]]
    c = all_candidates
    if not len(q) or not len(c):
        return {"query_population": len(possible), "candidate_population": len(c)}
    y = data["condition"][c].to(device)
    modes = ("nearest", "forced_same", "forced_opposite")
    outputs = {mode: [] for mode in modes}
    for rows in q.split(128):
        x = data["condition"][rows].to(device)
        distance = (torch.cdist(x, y) / x.shape[-1] ** 0.5).cpu()
        allowed = data["clip"][rows, None] != data["clip"][c][None]
        yaw = data["command"][rows, 2, None]
        candidate_yaw = data["command"][c, 2][None]
        allowed &= (yaw * candidate_yaw > 0) & ((yaw - candidate_yaw).abs() <= 0.08)
        same = data["pair"][rows, None] == data["pair"][c][None]
        for mode, mask in zip(modes, (allowed, allowed & same, allowed & ~same), strict=True):
            dist, index = distance.masked_fill(~mask, torch.inf).min(-1)
            outputs[mode].append((dist, c[index]))
    result = {"query_population": len(possible), "queries": len(q), "candidate_population": len(c)}
    for mode in modes:
        d, ix = (torch.cat(rows) for rows in zip(*outputs[mode], strict=True))
        leg = (data["leg"][q] - data["leg"][ix]).square().mean(-1).sqrt()
        latent = (data["latent"][q] - data["latent"][ix]).square().mean(-1).sqrt()
        result[mode] = summary(
            data, q, ix, d, data["pair"][q] != data["pair"][ix], leg, latent, records, plan, length
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("normal", "disturbed", "online", "physical", "clean", "student", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    contract = json.loads((args.physical / "contract.json").read_text())
    saved = torch.load(args.student, weights_only=True, map_location="cpu", mmap=True)
    assert saved["identity"] == contract["identity"]
    decoder = SimpleNamespace(
        **{
            k: saved["student"]["decoder." + k]
            for k in ("obs_center", "obs_scale", "task_scale", "command_scale")
        }
    )
    data, records, plan, length = assemble(args, contract, decoder)
    results = {}
    direction_counts = {}
    for i, label in enumerate(LABELS):
        # Drag queries get the same held-turn candidate bank as normal held-turn
        # samples. This avoids treating repeated failure frames as near neighbors.
        c = (data["group"] == i) if i != 3 else ((data["group"] == 1) | (data["group"] == 2))
        results[label] = neighbors(
            data, i, c.nonzero().flatten(), args.device, records, plan, length
        )
        direction_counts[label] = {
            str(src): [
                int(
                    (
                        (data["group"] == i)
                        & (data["source"] == src)
                        & (data["command"][:, 2] * sign > 0)
                    ).sum()
                )
                for sign in (1, -1)
            ]
            for src in range(4)
        }
    write_json(
        args.output,
        {
            "condition_dimensions": data["condition"].shape[-1],
            "rows": len(data["condition"]),
            "source_codes": [
                "normal physical Teacher",
                "disturbed physical Teacher",
                "last online Student replay",
                "new Student120 physical drag",
            ],
            "minimum_command_yaw": 0.2,
            "max_planar_speed_m_s": 0.05,
            "matched_max_yaw_command_delta": 0.08,
            "distance": "RMS over 790 clipped/normalized features; cross-layout; same command yaw sign",
            "fixed_close_bands": CLOSE,
            "stride_fresh_drag": 3,
            "sampled_counts_positive_negative_by_source": direction_counts,
            "teacher_labels": "Same distributions and current-state decoder actions; planned support label from reference contact mask",
            "results": results,
        },
    )
    print({key: value.get("nearest", {}).get("pairs") for key, value in results.items()})


if __name__ == "__main__":
    main()
