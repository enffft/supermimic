"""Resize only the per-environment terrain state of a local continuation checkpoint."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, required=True)
    args = parser.parse_args()
    checksum_file = args.output.with_suffix(".json")
    if args.output.exists() or checksum_file.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "go2w-terrain-policy-v1":
        raise ValueError("Expected the public Blind terrain checkpoint")
    original = checkpoint["config"]["num_envs"]
    terrain = checkpoint["terrain_state"]
    if set(terrain) != {"levels", "types"} or any(t.shape != (original,) for t in terrain.values()):
        raise ValueError("Unsupported per-environment checkpoint structure")
    if not 0 < args.envs <= original:
        raise ValueError("Expected a subset of the original terrain states")
    indices = torch.arange(args.envs, dtype=torch.long) * original // args.envs
    checkpoint["terrain_state"] = {key: tensor[indices] for key, tensor in terrain.items()}
    checkpoint["config"] = {**checkpoint["config"], "num_envs": args.envs}
    partial = args.output.with_suffix(".tmp")
    torch.save(checkpoint, partial)
    partial.replace(args.output)
    with args.source.open("rb") as file:
        source_sha = file_digest(file, "sha256").hexdigest()
    with args.output.open("rb") as file:
        output_sha = file_digest(file, "sha256").hexdigest()
    checksum_file.write_text(json.dumps({
        "source": str(args.source), "sha256": source_sha,
        "derived_sha256": output_sha, "source_envs": original, "envs": args.envs,
        "selection": "index floor(i * source_envs / envs)",
        "step": checkpoint["step"], "env_steps": checkpoint["env_steps"],
        "original_types": torch.bincount(terrain["types"]).tolist(),
        "subset_types": torch.bincount(checkpoint["terrain_state"]["types"]).tolist(),
        "original_levels": torch.bincount(terrain["levels"]).tolist(),
        "subset_levels": torch.bincount(checkpoint["terrain_state"]["levels"]).tolist(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
