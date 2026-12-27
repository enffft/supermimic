"""Immutable physical Teacher demonstrations for online DAgger."""

import json
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_dagger_train import EXPERT_SCHEMA, reference_contract


class ExpertReplay:
    def __init__(self, path, identity, contract, references, clean, seed):
        path = path.resolve()
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if (manifest["schema"], manifest["identity"], manifest["contract"]) != (
            EXPERT_SCHEMA, identity, contract
        ):
            raise ValueError("Expert Replay requires the current CVAE Teacher and Student input contract")
        train_refs = [tuple(row) for row in manifest["train"]["references"]]
        if train_refs != references:
            raise ValueError("Expert Replay training references differ from the current Motion Bank")
        validation_paths = {
            str(Path(row["path"]).resolve())
            for row in balanced_layouts(clean, "validation", None, seed)
        }
        validation_refs = [tuple(row) for row in manifest["validation"]["references"]]
        if set(validation_paths) & {row[0] for row in train_refs} or any(
            row[0] not in validation_paths or reference_contract(Path(row[0])) != row
            for row in validation_refs
        ):
            raise ValueError("Expert Replay validation references differ from the current validation split")
        self.reference = {"manifest": str(manifest_path), "sha256": digest(manifest_path)}
        self.train = self.load_shards(path, manifest["train"])
        self.validation = self.load_shards(path, manifest["validation"])
        self.ends = torch.tensor([len(shard["phase"]) for shard in self.train]).cumsum(0)

    @staticmethod
    def load_shards(path, split):
        shards = []
        shapes = LABEL_SHAPES | {"clip": (), "frame": (), "target": (), "executed_motor": (23,)}
        for entry in split["shards"]:
            file = path / entry["file"]
            if file.parent != path or digest(file) != entry["sha256"]:
                raise ValueError(f"Expert Replay integrity check failed for {file}")
            values = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            count = entry["rows"]
            if count <= 0 or {key: tuple(value.shape) for key, value in values.items()} != {
                key: (count, *shape) for key, shape in shapes.items()
            }:
                raise ValueError(f"Incompatible Expert Replay shard {file}")
            shards.append({key: values[key] for key in LABEL_SHAPES})
        if not shards:
            raise ValueError("Expert Replay requires nonempty train and validation samples")
        return shards

    def sample(self, count, rng):
        indices = torch.randint(int(self.ends[-1]), (count,), generator=rng)
        shards = torch.searchsorted(self.ends, indices, right=True)
        groups = []
        for i, shard in enumerate(self.train):
            rows = indices[shards == i]
            if len(rows):
                local = rows - (int(self.ends[i - 1]) if i else 0)
                groups.append({key: value[local] for key, value in shard.items()})
        return {key: torch.cat([group[key] for group in groups]) for key in LABEL_SHAPES}

    def mix(self, online, count, rng):
        expert = self.sample(count, rng)
        batch = {key: torch.cat((online[key], value)) for key, value in expert.items()}
        batch["expert_sample"] = torch.arange(len(batch["phase"])) >= len(online["phase"])
        return batch
