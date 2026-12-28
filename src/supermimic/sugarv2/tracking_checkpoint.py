"""Block-boundary checkpoints and paired export for physical tracking training."""

import json
import random
import re
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import numpy as np
import torch

from supermimic.sugarv2.command_latent import CONTRACT, INPUT_CONTRACT, NETWORK_CONTRACT
from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.learned_dynamics import OBSERVATION_NAMES, SCHEMA, TORQUE_JOINT_NAMES
from supermimic.sugarv2.learned_dynamics_data import write_json

CHECKPOINT_SCHEMA = "m1_alternating_tracking"
BLOCK_NAME = re.compile(r"block_\d{8}")


def capture_rng(lane, samplers, device):
    name, keys, index, gaussian, cache = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (name, torch.tensor(keys.astype(np.int64)), index, gaussian, cache),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "lane": lane.rng.get_state(), "samplers": [rng.get_state() for rng in samplers],
    }


def restore_rng(saved, lane, samplers, device):
    random.setstate(saved["python"])
    name, keys, index, gaussian, cache = saved["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), index, gaussian, cache))
    torch.set_rng_state(saved["torch"])
    if device.type == "cuda" and saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"], device)
    lane.rng.set_state(saved["lane"])
    for rng, value in zip(samplers, saved["samplers"], strict=True):
        rng.set_state(value)


def read_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path = path / "state.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved.get("schema"), saved.get("revision"), saved.get("input_contract"), saved.get("network_contract")) != (
        CHECKPOINT_SCHEMA, 1, INPUT_CONTRACT, NETWORK_CONTRACT,
    ):
        raise ValueError(f"Incompatible alternating training checkpoint: {path}")
    timing = path.with_name("clock.json")
    if timing.exists():
        saved["elapsed_s"] = json.loads(timing.read_text())["elapsed_s"]
    return saved


def policy_pair(actor, dynamics, identity, metadata, block, steps, versions):
    return {
        "teacher": {
            "schema": CONTRACT, "input_contract": INPUT_CONTRACT, "network_contract": NETWORK_CONTRACT,
            "identity": identity.copy(), "stage": "tracking", "actor": actor.state_dict(),
            "block": block, "steps": steps, "dynamics_version": versions,
        },
        "dynamics": {
            "schema": SCHEMA, "frames": dynamics.frames, "state": dynamics.state_dict(),
            "observation": OBSERVATION_NAMES, "joints": TORQUE_JOINT_NAMES,
            "metadata": metadata | {"alternating_updates": versions, "initial_identity": identity["dynamics"],
                                    "block": block, "steps": steps},
        },
    }


def write_pair(directory, pair):
    if "dynamics" not in pair:
        torch.save(pair["teacher"], directory / "teacher.pt")
        if "learner" in pair:
            torch.save(pair["learner"], directory / "learner.pt")
        return
    dynamics_path = directory / "dynamics.pt"
    torch.save(pair["dynamics"], dynamics_path)
    actor = pair["teacher"]
    torch.save(actor | {"identity": actor["identity"] | {"dynamics": digest(dynamics_path)}},
               directory / "teacher.pt")


class TrackingCheckpoints:
    def __init__(self, output, keep=3):
        self.output = output
        self.directory = output / "checkpoints"
        self.directory.mkdir()
        self.keep = keep

    @staticmethod
    def alias(directory, name, target):
        # Renaming the pointer publishes a complete pair as a unit.
        link = directory / (name + ".tmp")
        link.symlink_to(target, target_is_directory=True)
        link.replace(directory / name)

    def save(self, block, state, pair, elapsed):
        target = self.directory / f"block_{block:08d}"
        with TemporaryDirectory(prefix=".writing_", dir=self.directory) as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            teacher = pair["teacher"]
            torch.save(state | {
                "schema": CHECKPOINT_SCHEMA, "revision": 1,
                "input_contract": teacher["input_contract"], "network_contract": teacher["network_contract"],
            }, stage / "state.pt")
            write_pair(stage, pair)
            write_json(stage / "clock.json", {"elapsed_s": elapsed()})
            stage.rename(target)
        self.alias(self.output, "latest", target.relative_to(self.output))
        existing = sorted(path for path in self.directory.iterdir() if not path.is_symlink()
                          and BLOCK_NAME.fullmatch(path.name) and (path / "clock.json").is_file())
        for previous in existing[:-self.keep]:
            rmtree(previous)
        return target

    def best(self, pair):
        name = f"best_{pair['teacher']['block']:08d}"
        target = self.directory / name
        with TemporaryDirectory(prefix=".writing_", dir=self.directory) as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            write_pair(stage, pair)
            stage.rename(target)
        alias = self.output / "best"
        previous = alias.resolve() if alias.is_symlink() else None
        self.alias(self.output, "best", target.relative_to(self.output))
        if previous is not None and previous.parent == self.directory.resolve() and re.fullmatch(r"best_\d{8}", previous.name):
            rmtree(previous)

    def milestone(self, mark, pair):
        name = f"steps_{mark}"
        with TemporaryDirectory(prefix=".writing_", dir=self.directory) as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            write_pair(stage, pair)
            stage.rename(self.output / name)
