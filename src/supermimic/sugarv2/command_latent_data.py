"""Archive replay, motion label inversion and supervised batches for the M1 Teacher."""

import json
from dataclasses import fields
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    COMMAND_DIM,
    CONTRACT,
    HISTORY_FRAMES,
    INPUT_CONTRACT,
    NETWORK_CONTRACT,
    OBSERVATION_DIM,
    REFERENCE_DIM,
    TASK_DIM,
    ActionDecoder,
    CommandLatentTeacher,
    conditions,
    inverse_motion,
    motor_coordinates,
)
from supermimic.sugarv2.dynamic_execution import compose_motion
from supermimic.sugarv2.dynamic_train import checkpoint
from supermimic.sugarv2.learned_dynamics import (
    DynamicsNetwork,
    history_indices,
    physical_proprioception,
)
from supermimic.sugarv2.learned_dynamics_data import (
    episodes,
    load_episode,
    recover_clock,
    write_json,
)
from supermimic.sugarv2.student_rollout import CollectionScenes

SPLITS = ("train", "validation", "test")
DATA_FIELDS = (
    ("observation", OBSERVATION_DIM),
    ("task", TASK_DIM),
    ("command", COMMAND_DIM),
    ("reference", REFERENCE_DIM),
    ("torque", 18),
    ("motion", 23),
    ("motor", 23),
)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def execution_on(spec, device):
    return type(spec)(
        **{
            field.name: value.to(device)
            if isinstance(value := getattr(spec, field.name), torch.Tensor)
            else value
            for field in fields(spec)
        }
    )


def assets(controller):
    return CollectionScenes(checkpoint(controller, metadata_only=True))


def load_dynamics(weights, control, spec, device):
    dynamics, metadata = DynamicsNetwork.load(weights, device, kp=spec.kp)
    if dynamics.frames != 1 or metadata["data"]["control"] != control:
        raise ValueError("Expected the calibrated single-frame M1 Dynamics Network")
    return dynamics


def new_actor(spec, dynamics, device):
    decoder = ActionDecoder(spec, dynamics.center, dynamics.scale)
    return CommandLatentTeacher(decoder).to(device)


def load_actor(weights, spec, dynamics, identity, device):
    payload = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("schema") != CONTRACT or payload.get("input_contract") != INPUT_CONTRACT:
        raise ValueError("Teacher checkpoint has an incompatible input contract")
    if payload.get("network_contract") != NETWORK_CONTRACT:
        raise ValueError("Teacher checkpoint has an incompatible network contract")
    if payload["identity"] != identity:
        raise ValueError("Teacher checkpoint control, Controller or dynamics identity changed")
    actor = new_actor(spec, dynamics, device)
    actor.load_state_dict(payload["actor"])
    return actor, payload


def identity_for(controller, weights, control):
    return {"controller": digest(controller), "dynamics": digest(weights), "control": control}


def supervision(bank, state, last, clip, frame, gate, expert_motor, dynamics, spec):
    proprio = physical_proprioception(state)
    inputs = conditions(bank, state, last, clip, frame, gate, proprio=proprio)
    torque, _ = dynamics.limited(proprio.to(dynamics.kp.device)[:, None])
    torque = torque.to(spec.kp.device)
    motor = expert_motor.to(spec.kp.device)
    motion, raw, _ = inverse_motion(motor, torque, spec)
    rebuilt, _ = compose_motion(motion, torque, spec)
    return (*inputs, torque, motion, motor), raw, rebuilt


class InversionStats:
    def __init__(self):
        self.samples = 0
        self.groups = {}

    def add(self, values, raw, rebuilt, spec):
        motion, motor = values[-2:]
        error = (rebuilt - motor).abs()
        correction = (motion - raw).abs()
        _, scale = motor_coordinates(spec)
        self.samples += len(raw)
        for name, idx in ACTION_GROUPS.items():
            group = self.groups.setdefault(
                name,
                {
                    "inverse_outside": 0,
                    "imprecise_rows": 0,
                    "inverse_max_si": 0.0,
                    "motor_max_normalized": 0.0,
                    "motor_max_si": 0.0,
                },
            )
            group["inverse_outside"] += int((correction[:, idx] > 1e-6).any(-1).sum())
            group["imprecise_rows"] += int((error[:, idx] > 2e-6).any(-1).sum())
            group["inverse_max_si"] = max(group["inverse_max_si"], float(correction[:, idx].max()))
            group["motor_max_normalized"] = max(
                group["motor_max_normalized"], float(error[:, idx].max())
            )
            group["motor_max_si"] = max(
                group["motor_max_si"], float((error[:, idx] * scale[list(idx)]).max())
            )

    def report(self):
        return {
            name: group
            | {
                "outside_fraction": group["inverse_outside"] / self.samples,
                "imprecise_fraction": group["imprecise_rows"] / self.samples,
            }
            for name, group in self.groups.items()
        }


def write_array(target, values):
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values)
    temporary.replace(target)
    return target.name


def write_shard(output, name, values, lengths, *, observations=None, history_rows=None):
    sizes = [x.shape[-1] for x in values]
    if sizes != [width for _, width in DATA_FIELDS]:
        raise ValueError("Unexpected supervision field dimensions")
    item = {
        "file": write_array(
            output / f"{name}.npy", np.concatenate([x.cpu().numpy() for x in values], axis=-1)
        ),
        "rows": len(values[0]),
        "sizes": sizes,
        "episode_lengths": lengths,
    }
    if observations is not None:
        item["observations"] = write_array(output / f"{name}_observations.npy", observations)
        item["history_rows"] = write_array(output / f"{name}_history_rows.npy", history_rows)
    return item


@torch.no_grad()
def prepare(args):
    torch.set_num_threads(1)
    manifest = json.loads((args.labels / "manifest.json").read_text())
    shards = json.loads((args.labels / "shards.json").read_text())
    scenes = assets(args.controller)
    control = scenes.metadata["prior_identity"]["control"]
    identity = identity_for(args.controller, args.dynamics, control)
    if (manifest["sha256"], manifest["control"]) != (identity["controller"], control):
        raise ValueError("Clock archive was verified with a different Controller")
    roots = [Path(root) for root in manifest["archives"]]
    catalogs = [{row["episode_id"]: row for row in episodes(root)} for root in roots]
    canonical = {row["layout"]: row["split"] for row in catalogs[0].values()}
    first = Path(catalogs[0][0]["path"])
    args.output.mkdir(parents=True, exist_ok=False)
    lane = scenes.open([first], args.output / "scene.xml", args.cpus, with_tables=False)
    spec = execution_on(lane.bank.execution_spec, args.device)
    lane.close()
    dynamics = load_dynamics(args.dynamics, control, spec, args.device)
    stats = InversionStats()
    results = {split: [] for split in SPLITS}
    for count, shard in enumerate(shards):
        source = shard["source"]
        rows = [catalogs[source][i] for i in shard["episodes"]]
        details = shard["details"]
        if any(
            (row["reference"], row["layout"], row["split"], row["frames"])
            != (detail["reference"], detail["layout"], detail["split"], detail["frames"])
            or canonical[row["layout"]] != row["split"]
            for row, detail in zip(rows, details, strict=True)
        ):
            raise ValueError("Verified archive has inconsistent layouts or rows")
        if args.smoke:
            # Include both training and validation in a bounded real archive smoke.
            indices = [
                next((i for i, r in enumerate(rows) if r["split"] == split), None)
                for split in ("train", "validation")
            ]
            indices = [i for i in indices if i is not None]
        else:
            indices = [i for i, detail in enumerate(details) if detail["kept"]]
        if not indices:
            continue
        selected = [rows[i] for i in indices]
        bank = scenes.bank([Path(row["path"]) for row in selected], with_tables=False)
        pseudo_lane = SimpleNamespace(
            bank=bank,
            frame=torch.zeros(len(selected), dtype=torch.long),
            gate=torch.zeros(len(selected), bank.gate_size, dtype=torch.long),
            reference=torch.arange(len(selected)),
            count=len(selected),
        )
        batch = [load_episode(roots[source], row) for row in selected]
        frames, gates, verified = recover_clock(pseudo_lane, batch)
        boundaries = np.cumsum([0, *(detail["kept"] for detail in details)])
        with np.load(args.labels / shard["path"], allow_pickle=False) as archive:
            expected_frames = archive["frame"]
        by_split = {split: [] for split in SPLITS}
        for col, (i, row, ep) in enumerate(zip(indices, selected, batch, strict=True)):
            keep = details[i]["kept"]
            f, gate = frames[:keep, col], gates[:keep, col]
            clip = torch.full_like(f, col)
            query = bank.command_frame(clip, f, gate)
            if not verified[:keep, col].all() or not np.array_equal(
                query.numpy(), expected_frames[boundaries[i] : boundaries[i + 1]]
            ):
                raise ValueError(
                    f"Clock replay differs from verified archive at {row['reference']}"
                )
            if args.smoke:
                keep = min(keep, 64)
            last = np.concatenate((np.zeros_like(ep["actual"][:1]), ep["actual"][: keep - 1]))
            by_split[row["split"]].append(
                (col, f[:keep], gate[:keep], ep["state"][:keep], last, ep["motor"][:keep])
            )
        for split, items in by_split.items():
            if not items:
                continue
            blocks = []
            for col, frame, gate, state, last, motor in items:
                vals, raw, restored = supervision(
                    bank,
                    torch.from_numpy(state),
                    torch.from_numpy(last),
                    torch.full_like(frame, col),
                    frame,
                    gate,
                    torch.from_numpy(motor),
                    dynamics,
                    spec,
                )
                stats.add(vals, raw, restored, spec)
                blocks.append(tuple(x.cpu() for x in vals))
            values = [torch.cat(group) for group in zip(*blocks, strict=True)]
            rows_written = write_shard(
                args.output, f"{split}_{count:03}", values, [len(block[0]) for block in blocks]
            )
            results[split].append(rows_written | {"source": source})
        if args.smoke:
            break
        print(json.dumps({"archive_shard": count, "samples": stats.samples}), flush=True)
    write_json(
        args.output / "manifest.json",
        {
            "identity": identity,
            "input_contract": INPUT_CONTRACT,
            "data_fields": [list(field) for field in DATA_FIELDS],
            "splits": results,
            "layouts": canonical,
            "smoke": args.smoke,
            "inversion": stats.report(),
            "verified_clock": str(args.labels.resolve()),
        },
    )


def open_shard(root, item):
    data = np.load(root / item["file"], mmap_mode="r", allow_pickle=False)
    if data.shape != (item["rows"], sum(width for _, width in DATA_FIELDS)) or item["sizes"] != [
        width for _, width in DATA_FIELDS
    ]:
        raise ValueError("Supervision shard data dimensions do not match its contract")
    ends = np.cumsum(item["episode_lengths"], dtype=np.int64)
    if not len(ends) or np.any(np.diff(ends, prepend=0) <= 0):
        raise ValueError("Supervision shard has invalid episode boundaries")
    observations = data[:, :OBSERVATION_DIM]
    history_rows = None
    if "observations" in item:
        observations = np.load(root / item["observations"], mmap_mode="r", allow_pickle=False)
        history_rows = np.load(root / item["history_rows"], mmap_mode="r", allow_pickle=False)
        if (
            history_rows.shape != (len(data),)
            or history_rows.dtype != np.int64
            or (history_rows < 0).any()
            or (history_rows >= len(observations)).any()
        ):
            raise ValueError("Supervision shard has invalid observation indices")
    if observations.shape != (ends[-1], OBSERVATION_DIM):
        raise ValueError("Supervision shard has invalid observation boundaries")
    return data, (observations, history_rows, ends)


def data_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("input_contract") != INPUT_CONTRACT or manifest.get("data_fields") != [
        list(field) for field in DATA_FIELDS
    ]:
        raise ValueError("Supervision manifest has an incompatible input contract")
    return manifest


class Batches:
    def __init__(self, root, identity, split, *, online=()):
        manifest = data_manifest(root)
        if identity != manifest["identity"]:
            raise ValueError("BC labels and teacher use different frozen assets")
        paths = [(root, item) for item in manifest["splits"][split]]
        correction_paths = []
        for extra in online:
            meta = data_manifest(extra)
            if (
                split != "train"
                or meta["identity"] != identity
                or any(manifest["layouts"].get(layout) != "train" for layout in meta["layouts"])
            ):
                raise ValueError(
                    "Online correction labels overlap evaluation layouts or use different assets"
                )
            correction_paths.extend((extra, item) for item in meta["splits"]["train"])
        self.files = [open_shard(root, item) for root, item in paths]
        self.rows = sum(len(data) for data, _ in self.files)
        self.corrections = [open_shard(root, item) for root, item in correction_paths]
        if not self.rows:
            raise ValueError(f"Empty {split} supervision data")

    @staticmethod
    def tensors(data, history, index, device):
        observations, history_rows, ends = history
        rows = index if history_rows is None else history_rows[index]
        starts = np.r_[0, ends[:-1]][np.searchsorted(ends, rows, side="right")]
        indices = history_indices(torch.as_tensor(rows), torch.as_tensor(starts), HISTORY_FRAMES)
        windows = torch.from_numpy(observations[indices.numpy()]).to(device)
        values = torch.from_numpy(data[index, OBSERVATION_DIM:]).to(device)
        widths = [width for _, width in DATA_FIELDS[1:]]
        return (windows, *values.split(widths, dim=-1))

    def correction_count(self, total):
        return min(round(0.20 * total), 4 * sum(len(data) for data, _ in self.corrections))

    def batches(self, batch, limit, rng, device, *, shuffle=True):
        total = min(limit, self.rows)
        correction_count = self.correction_count(total)
        archive_count = total - correction_count
        remaining = archive_count
        remaining_rows = self.rows
        consumed = corrections = 0
        for idx in rng.permutation(len(self.files)) if shuffle else range(len(self.files)):
            data, item = self.files[idx]
            count = round(remaining * len(data) / remaining_rows)
            if count:
                selected = (
                    rng.choice(len(data), count, replace=False)
                    if count < len(data)
                    else np.arange(len(data))
                )
                if shuffle:
                    rng.shuffle(selected)
                base_batch = max(1, int(batch * archive_count / total))
                for offset in range(0, count, base_batch):
                    values = self.tensors(
                        data, item, selected[offset : offset + base_batch], device
                    )
                    consumed += len(values[0])
                    due = round(correction_count * consumed / archive_count)
                    if due > corrections:
                        online = self.sample(self.corrections, due - corrections, rng, device)
                        values = [
                            torch.cat((base, extra))
                            for base, extra in zip(values, online, strict=True)
                        ]
                        corrections = due
                    yield values
            remaining, remaining_rows = remaining - count, remaining_rows - len(data)

    @classmethod
    def sample(cls, files, count, rng, device):
        # Select a shard weighted by occupancy and read one random mini-batch.
        weights = np.asarray([len(data) for data, _ in files])
        index = rng.choice(len(files), p=weights / weights.sum())
        data, item = files[index]
        return cls.tensors(data, item, rng.integers(len(data), size=count), device)

    def random_batch(self, count, rng, device, *, mix=True):
        files = self.corrections if mix and self.corrections and rng.random() < 0.20 else self.files
        return self.sample(files, count, rng, device)


def motion_supervision_scale(values):
    scale = values.new_full((23,), 0.10)
    scale[list(ACTION_GROUPS["wheel"])] = 1.5
    scale[22] = 0.005
    return scale


def bc_losses(actor, values, spec):
    history, task, command, reference, torque, target, motor = values
    raw = actor(history, task, command, reference)
    motion = actor.decoder.motion(raw)
    executed, _ = compose_motion(motion, torque, spec)
    scale = motion_supervision_scale(motion)
    action_loss = F.smooth_l1_loss(motion / scale, target / scale, reduction="none")
    motor_loss = F.smooth_l1_loss(
        executed * actor.decoder.motor_scale / scale,
        motor * actor.decoder.motor_scale / scale,
        reduction="none",
    )
    # Equal weight across the four physical actuator groups.
    groups = tuple(ACTION_GROUPS.values())
    action = torch.stack([action_loss[:, idx].mean() for idx in groups])
    motor_error = torch.stack([motor_loss[:, idx].mean() for idx in groups])
    actual = torch.stack(
        [
            ((executed[:, idx] - motor[:, idx]) * actor.decoder.motor_scale[list(idx)]).abs().mean()
            for idx in groups
        ]
    )
    return action.mean() + motor_error.mean(), torch.stack((action, motor_error, actual))
