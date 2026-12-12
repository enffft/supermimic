#!/usr/bin/env python3
"""Create external, versioned approximate feed-forward sidecars for M1 banks.

The source reference files are read-only. Cache files are written only under
the required --output directory, keyed by reference ID and fully validated
against the compiled model and action definition.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from supermimic.sugarv2.dynamic_priors import (
    FLAG_INVALID, FLAG_NO_SUPPORT, VALID_MASK, PRIOR_INDICES,
    annotate_reference_prior, cache_location, model_fingerprint, servo_parameters,
    load_prior_cache,
    prior_manifest,
    write_prior_cache,
)
from supermimic.sugarv2.dynamic_actions import action_definition, read_action_definition, residual_action_definition
from supermimic.sugarv2.dynamic_reference import VELOCITIES, Reference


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


def action_ranges(path):
    """Retain only the rows used to compute birth poses and action ranges."""
    ref = Reference.load(path)
    joints = ref.joints[:, :22]
    speeds = ref.frames[:, VELOCITIES]
    limits = np.zeros((3, ref.frames.shape[-1]), dtype=ref.frames.dtype)
    limits[:, VELOCITIES] = np.stack((speeds[0], speeds.min(0), speeds.max(0)))
    return SimpleNamespace(path=path, joints=np.stack((joints[0], joints.min(0), joints.max(0))), frames=limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="Exact compiled UniLab/MuJoCo scene XML")
    parser.add_argument("--action-definition", type=Path,
                        help="JSON action definition or checkpoint; otherwise derive from this reference set")
    parser.add_argument("--birth-reference", type=Path,
                        help="Verified birth reference required when the bank has multiple birth poses")
    parser.add_argument("--output", type=Path, required=True, help="External sidecar cache directory")
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--index", type=Path, action="append", default=[],
                        help="Reference index directory containing index.json")
    parser.add_argument("--bank-from-checkpoint", type=Path,
                        help="Read the reference list, action definition and source scene from this checkpoint")
    parser.add_argument("--limit-refs", type=int)
    parser.add_argument("--floor-height-m", type=float)
    args = parser.parse_args()

    metadata = {}
    if args.bank_from_checkpoint:
        metadata = torch.load(args.bank_from_checkpoint, map_location="meta", weights_only=True,
                              mmap=True)["metadata"]
    scene = args.scene or (Path(metadata["source_scene"]) if metadata else None)
    if scene is None:
        parser.error("provide --scene or --bank-from-checkpoint")
    references = collect_references([*(Path(path) for path in metadata.get("references", [])),
                                     *args.reference], args.index)
    if not references:
        parser.error("provide --reference, --index or --bank-from-checkpoint")
    if args.limit_refs is not None and args.limit_refs < 1:
        parser.error("--limit-refs must be positive")
    ids = [json.loads((path / "record.json").read_text())["id"] for path in references]
    if len(set(ids)) != len(ids):
        parser.error("duplicate reference IDs in the annotation input")
    if args.action_definition:
        definition = read_action_definition(args.action_definition)
    elif metadata and args.birth_reference is None:
        definition = metadata["action_definition"]
    else:
        birth = Reference.load(args.birth_reference) if args.birth_reference else None
        definition = action_definition([action_ranges(path) for path in references], scene, birth)
    definition = residual_action_definition(definition)
    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    fingerprint = model_fingerprint(model)
    kp = servo_parameters(model)[2][list(PRIOR_INDICES)]
    references = references[:args.limit_refs]
    rows = []
    for path in references:
        reference = Reference.load(path)
        floor = reference.record["scene"]["floor_height"]
        if args.floor_height_m is not None and args.floor_height_m != floor:
            raise ValueError(f"{path}: --floor-height-m disagrees with the reference")
        manifest = prior_manifest(reference, model, definition, floor_height_m=floor, fingerprint=fingerprint)
        cache = cache_location(args.output, manifest)
        try:
            labels, _ = load_prior_cache(cache, manifest, kp)
            outcome = "cache_hit"
        except FileNotFoundError:
            labels = annotate_reference_prior(model, reference, definition,
                                              floor_height_m=floor)
            write_prior_cache(cache, labels, manifest, kp)
            outcome = "annotated"
        valid_frames = int((labels.valid_bits == VALID_MASK).sum())
        rows.append({"id": reference.record["id"], "frames": len(reference.frames),
                     "valid_frames": valid_frames,
                     "no_support_frames": int(((labels.flags & FLAG_NO_SUPPORT) != 0).sum()),
                     "invalid_frames": np.flatnonzero(labels.flags & FLAG_INVALID).tolist(), "cache": str(cache), "status": outcome})
        print(json.dumps(rows[-1], sort_keys=True), flush=True)
    print(json.dumps({"scene": str(scene.resolve()), "references": len(rows),
                      "valid_frames": sum(row["valid_frames"] for row in rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
