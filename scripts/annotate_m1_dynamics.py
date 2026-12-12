#!/usr/bin/env python3
"""Create external, versioned approximate feed-forward sidecars for M1 banks.

The source reference files are read-only. Cache files are written only under
the required --output directory, keyed by reference ID and fully validated
against the compiled model and action definition.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import torch

from supermimic.sugarv2.dynamic_priors import (
    annotate_reference_prior,
    load_prior_cache,
    prior_manifest,
    write_prior_cache,
)
from supermimic.sugarv2.dynamic_actions import action_definition, residual_action_definition
from supermimic.sugarv2.dynamic_reference import Reference


def read_action_definition(path: Path) -> dict:
    if path.suffix == ".pt":
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        metadata = saved.get("metadata", saved)
        value = metadata.get("action_definition")
    else:
        value = json.loads(path.read_text())
        value = value.get("action_definition", value)
    if not isinstance(value, dict) or "action_scale" not in value:
        raise ValueError("Action definition JSON/checkpoint must contain action_definition")
    return value


def collect_references(paths, indexes):
    values = list(paths)
    for index in indexes:
        names = json.loads((index / "index.json").read_text())
        values.extend(index / name for name in names)
    unique = []
    seen = set()
    for path in values:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Exact compiled UniLab/MuJoCo scene XML")
    parser.add_argument("--action-definition", type=Path,
                        help="JSON action definition or checkpoint; otherwise derive from this reference set")
    parser.add_argument("--birth-reference", type=Path,
                        help="Verified birth reference required when the bank has multiple birth poses")
    parser.add_argument("--output", type=Path, required=True, help="External sidecar cache directory")
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--index", type=Path, action="append", default=[],
                        help="Reference index directory containing index.json")
    parser.add_argument("--limit-refs", type=int)
    parser.add_argument("--floor-height-m", type=float, default=0.0)
    args = parser.parse_args()

    references = collect_references(args.reference, args.index)
    if not references:
        parser.error("provide at least one --reference or --index")
    if args.limit_refs is not None:
        if args.limit_refs < 1:
            parser.error("--limit-refs must be positive")
        references = references[:args.limit_refs]
    loaded = [Reference.load(path) for path in references]
    if args.action_definition:
        definition = read_action_definition(args.action_definition)
    else:
        birth = Reference.load(args.birth_reference) if args.birth_reference else None
        definition = action_definition(loaded, args.scene, birth)
    # New dual-head runs use the symmetric action envelope, including when the
    # source definition came from an older bank checkpoint.
    definition = residual_action_definition(definition)
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path, reference in zip(references, loaded, strict=True):
        manifest = prior_manifest(reference, model, definition, floor_height_m=args.floor_height_m)
        key = hashlib.sha256(str(reference.record["id"]).encode()).hexdigest()[:20]
        cache = args.output / f"{key}.npz"
        try:
            labels = load_prior_cache(cache, manifest, frame_count=len(reference.frames))
            outcome = "cache_hit"
        except FileNotFoundError:
            labels = annotate_reference_prior(model, reference, definition,
                                              floor_height_m=args.floor_height_m)
            write_prior_cache(cache, labels, manifest)
            outcome = "annotated"
        valid_frames = int((labels.valid_bits != 0).sum())
        rows.append({"id": reference.record["id"], "frames": len(reference.frames),
                     "valid_frames": valid_frames, "cache": str(cache), "status": outcome})
        print(json.dumps(rows[-1], sort_keys=True), flush=True)
    print(json.dumps({"scene": str(args.scene.resolve()), "references": len(rows),
                      "valid_frames": sum(row["valid_frames"] for row in rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
