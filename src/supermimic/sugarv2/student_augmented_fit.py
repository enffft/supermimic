"""Continue Student BC on clean and physically disturbed demonstration sequences."""

import json
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import WHEELS
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES
from supermimic.sugarv2.student_bc import LAST_ACTION, OBS_DIM, PHASES, SCHEMA
from supermimic.sugarv2.student_disturbance import motor_units
from supermimic.sugarv2.student_fit import load_student, sequence_prediction

MIXTURE = np.array([0.4, 0.3, 0.3])
SOURCE_NAMES = ("clean", "light", "standard")
WINDOW = 32
RECOVERY_FRAMES = 15
METRICS = ("overall", *PHASES, "burst", "recovery", *SOURCE_NAMES)
CHANNELS = (
    *(
        (name, list(TORQUE_INDICES[start:end]))
        for name, start, end in (("leg_rad", 0, 12), ("arm_rad", 12, 18))
    ),
    ("wheel_rad_s", list(WHEELS)),
    ("jaw_m", [22]),
)


def index_source(path):
    manifest = json.loads((path / "manifest.json").read_text())
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    if len(rows) != manifest["episodes"]:
        raise ValueError(f"Incomplete demonstration dataset in {path}")
    return manifest, rows


class MappedSequences:
    """One sequentially packed disk array per source and split."""

    def __init__(self, path, rows, destination, disturbed, units):
        frames = sum(
            row.get("supervision_stop", row["frames"] - (10 if row["falls"] or row["drops"] else 0))
            for row in rows
        )
        if not frames:
            raise ValueError(f"Missing supervised frames for {destination}")
        self.data = np.lib.format.open_memmap(
            destination.with_suffix(".npy"),
            mode="w+",
            dtype=np.float32,
            shape=(frames, OBS_DIM + 64),
        )
        self.phase = np.empty(frames, np.uint8)
        self.event = np.zeros(frames, np.uint8)
        windows = []
        priorities = []
        cursor = 0
        for row in rows:
            stop = row.get(
                "supervision_stop", row["frames"] - (10 if row["falls"] or row["drops"] else 0)
            )
            if stop <= 0:
                continue
            with np.load(path / f"{row['episode_id']:05d}.npz", allow_pickle=False) as trace:
                if not trace["reset"][0] or trace["reset"][1:].any() or trace["done"][:-1].any():
                    raise ValueError(f"Invalid sequence boundary for {row['reference']}")
                obs = trace["obs"][:stop]
                if disturbed:
                    expert = trace["teacher_exec41"][:stop]
                    motor = trace["teacher_motor23"][:stop]
                    actual = trace["executed_motor23"][:stop]
                    if not np.array_equal(obs[1:, LAST_ACTION], actual[:-1]):
                        raise ValueError(f"Invalid executed motor history for {row['reference']}")
                    if not np.allclose(
                        (actual - motor) * units, trace["perturbation"][:stop], rtol=0, atol=2e-6
                    ):
                        raise ValueError(f"Invalid disturbance delta for {row['reference']}")
                    active = trace["perturbation_active"][:stop].astype(bool)
                    ends = np.flatnonzero(np.r_[False, active[:-1] & ~active[1:]])
                    event = self.event[cursor : cursor + stop]
                    for end in ends:
                        event[end : end + RECOVERY_FRAMES] = 2
                    event[active] = 1
                else:
                    expert, motor = trace["exec41"][:stop], trace["motor23"][:stop]
                fields = (obs, expert, motor)
                if not all(np.isfinite(field).all() for field in fields):
                    raise ValueError(f"Nonfinite demonstration for {row['reference']}")
                self.data[cursor : cursor + stop] = np.concatenate(fields, axis=-1)
                self.phase[cursor : cursor + stop] = trace["phase"][:stop]
            for start in range(0, stop, WINDOW):
                first, end = cursor + start, cursor + stop
                windows.append((first, cursor, end))
                events = self.event[first : min(first + WINDOW, end)]
                early_birth = disturbed and start < 150
                priorities.append(
                    1.0 + 2.0 * early_birth + 0.75 * (events == 1).any() + (events == 2).any()
                )
            cursor += stop
        self.data.flush()
        self.windows = np.array(windows, dtype=np.int64)
        self.priorities = np.array(priorities)
        self.full_windows = np.flatnonzero(self.windows[:, 0] + WINDOW <= self.windows[:, 2])
        self.offsets = np.arange(WINDOW)

    def batch(self, index):
        start, first, end = self.windows[index].T
        frames = start[:, None] + self.offsets
        valid = frames < end[:, None]
        frames = np.minimum(frames, end[:, None] - 1)
        previous = np.maximum((start - WINDOW)[:, None] + self.offsets, first[:, None])
        return (
            self.data[frames],
            self.phase[frames],
            valid,
            self.data[previous, :OBS_DIM],
            start != first,
            self.event[frames],
        )

    def samples(self, rng, count):
        # Shuffle blocks to keep random minibatch reads within bounded disk regions.
        blocks = list(np.array_split(self.full_windows, max(1, len(self.full_windows) // 4096)))
        rng.shuffle(blocks)
        draws = []
        ends = np.rint(np.linspace(0, count, len(blocks) + 1)).astype(int)
        for block, n in zip(blocks, np.diff(ends), strict=True):
            p = self.priorities[block]
            draws.append(rng.choice(block, n, replace=True, p=p / p.sum()))
        return np.concatenate(draws)


def validate_sources(sources, metadata):
    control_keys = ("teacher_sha256", "assist_hold", "control", "execution", "action_definition")
    for name, (manifest, rows) in zip(SOURCE_NAMES, sources, strict=True):
        if any(manifest[key] != metadata[key] for key in control_keys):
            raise ValueError(f"{name} demonstrations differ from the initialization contract")
        if manifest.get("disturbance") != (None if name == "clean" else name):
            raise ValueError(f"Unexpected disturbance source for {name}")
        for row in rows:
            if metadata["layout_splits"].get(row["layout"]) != row["split"]:
                raise ValueError(f"Layout split changed for {row['reference']}")
            if name != "clean" and row["split"] == "test":
                raise ValueError("Held-out layouts cannot enter disturbance datasets")


def diagnostics(value, targets, motor, predicted_motor, units):
    output = (value - targets).square()
    motor = ((predicted_motor - motor) * units).square()
    groups = [motor[..., index].mean(-1) for _, index in CHANNELS]
    groups += [output[..., index].mean(-1) for _, index in CHANNELS]
    groups.append(output[..., 23:].mean(-1))
    return torch.stack(groups, dim=-1)


def run_pass(model, datasets, spec, normalizer, phase_weights, batch_size, rng, optimizer=None):
    train = optimizer is not None
    device = model.obs_center.device
    model.train(train)
    if train:
        counts = [round(batch_size * MIXTURE[0]), round(batch_size * MIXTURE[1])]
        counts.append(batch_size - sum(counts))
        steps = max(1, len(datasets[0].full_windows) // counts[0])
        indices = [
            d.samples(rng, steps * n).reshape(steps, n)
            for d, n in zip(datasets, counts, strict=True)
        ]
        batches = zip(*indices, strict=True)
    else:
        batches = (
            tuple(b if i == source else np.empty(0, np.int64) for i in range(len(datasets)))
            for source, d in enumerate(datasets)
            for b in np.array_split(
                np.arange(len(d.windows)), max(1, (len(d.windows) + batch_size - 1) // batch_size)
            )
        )

    sums = torch.zeros((len(METRICS), 4 + 2 * len(CHANNELS) + 1), device=device)
    clipped = torch.zeros(OBS_DIM, device=device)
    grads = torch.zeros(4, device=device)
    units = motor_units(spec)
    updates = 0
    for indices in batches:
        gathered = [
            dataset.batch(ids) for dataset, ids in zip(datasets, indices, strict=True) if ids.size
        ]
        data, phase, valid, previous, continuation, event = (
            torch.from_numpy(np.concatenate(items)).to(device)
            for items in zip(*gathered, strict=True)
        )
        source = torch.from_numpy(
            np.repeat(np.arange(len(datasets)), [len(i) for i in indices])
        ).to(device)
        # Validation can contain only the clean source or both disturbance sources.
        if not train and len(datasets) == 2:
            source += 1
        obs, targets, motor = data.split((OBS_DIM, 41, 23), dim=-1)
        with torch.set_grad_enabled(train):
            prediction = sequence_prediction(model, obs, previous, continuation)
            predicted_motor = model.execute(prediction, spec)
            action, torque = (((prediction - targets) / normalizer[:41]).square()).split(
                (23, 18), dim=-1
            )
            motor_error = ((predicted_motor - motor) / normalizer[41:]).square()
            loss = torch.stack((action.mean(-1), torque.mean(-1), motor_error.mean(-1)), dim=-1)
            if train:
                weights = phase_weights[phase.long()] * valid
                objective = (loss.sum(-1) * weights).sum() / weights.sum()
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                groups = (model.gru, model.action_head, model.torque_head)
                grads[1:] += torch.stack(
                    [
                        torch.stack(
                            [parameter.grad.square().sum() for parameter in group.parameters()]
                        )
                        .sum()
                        .sqrt()
                        for group in groups
                    ]
                )
                grads[0] += torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                updates += 1
        with torch.no_grad():
            clipped += (
                (((obs - model.obs_center) / model.obs_scale).abs() > 15.0) & valid[..., None]
            ).sum((0, 1))
            values = torch.cat(
                (
                    loss,
                    torch.ones_like(loss[..., :1]),
                    diagnostics(prediction, targets, motor, predicted_motor, units),
                ),
                dim=-1,
            )
            values *= valid[..., None]
            rows = values.flatten(0, 1)
            sums[0] += rows.sum(0)
            sums[1 : 1 + len(PHASES)].index_add_(0, phase.long().flatten(), rows)
            sums[8] += rows[event.flatten() == 1].sum(0)
            sums[9] += rows[event.flatten() == 2].sum(0)
            sums[10:].index_add_(0, source, values.sum(1))
    result = {}
    for name, values in zip(METRICS, sums.tolist(), strict=True):
        a, t, m, n, *si = values
        if n:
            channels = (
                [f"motor_{name}" for name, _ in CHANNELS]
                + [f"action_{name}" for name, _ in CHANNELS]
                + ["torque_nm"]
            )
            result[name] = {
                "frames": int(n),
                "action": a / n,
                "torque": t / n,
                "motor": m / n,
                "total": (a + t + m) / n,
                "physical_rmse": dict(
                    zip(channels, (float(np.sqrt(x / n)) for x in si), strict=True)
                ),
            }
    result["clipped_obs_fraction"] = clipped.tolist()
    result["clipped_obs_fraction"] = [
        x / result["overall"]["frames"] for x in result["clipped_obs_fraction"]
    ]
    if train:
        result["updates"] = updates
        result["gradient_norm"] = dict(
            zip(("global", "gru", "action", "torque"), (grads / updates).tolist(), strict=True)
        )
    return result


def fit_augmented(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    rng = np.random.default_rng(args.seed)
    model, metadata, spec = load_student(args.initialize, device)
    inherited = torch.load(args.initialize, map_location=device, weights_only=True)
    normalizer = inherited["normalization"]
    paths = ([args.data], args.light_data, args.standard_data)
    sources = [[index_source(path) for path in variants] for variants in paths]
    for split in ("train", "validation"):
        validate_sources(
            [variants[-1] if split == "validation" else variants[0] for variants in sources],
            metadata,
        )
    args.output.mkdir(parents=True, exist_ok=False)
    packed = args.output / "packed"
    packed.mkdir()
    units = motor_units(spec).cpu().numpy()
    splits = {}
    for split in ("train", "validation"):
        selected = []
        for name, variants, manifests in zip(SOURCE_NAMES, paths, sources, strict=True):
            path, (_, rows) = (
                (variants[0], manifests[0]) if split == "train" else (variants[-1], manifests[-1])
            )
            rows = [row for row in rows if row["split"] == split]
            expected = {
                layout for layout, subset in metadata["layout_splits"].items() if subset == split
            }
            if {row["layout"] for row in rows} != expected or len(rows) != len(expected):
                raise ValueError(f"{name} {split} does not contain one episode per expected layout")
            selected.append(
                MappedSequences(path, rows, packed / f"{name}_{split}", name != "clean", units)
            )
        splits[split] = selected
    train, validation = splits["train"], splits["validation"]
    phase_weights = torch.as_tensor(inherited["parameters"]["phase_weights"], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    params = {
        **inherited["parameters"],
        "sequence": WINDOW,
        "burn_in": WINDOW,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "batch": args.batch,
        "training_mixture": MIXTURE.tolist(),
        "initialize": str(args.initialize.resolve()),
        "data_sources": [[str(p.resolve()) for p in variants] for variants in paths],
    }
    print(json.dumps(params), flush=True)
    best = float("inf")
    started = perf_counter()
    for epoch in range(args.epochs + 1):
        trained = (
            None
            if epoch == 0
            else run_pass(model, train, spec, normalizer, phase_weights, args.batch, rng, optimizer)
        )
        clean = run_pass(model, validation[:1], spec, normalizer, phase_weights, args.batch, rng)
        disturbed = run_pass(
            model, validation[1:], spec, normalizer, phase_weights, args.batch, rng
        )
        loss = float(
            MIXTURE
            @ [
                clean["overall"]["total"],
                disturbed["light"]["total"],
                disturbed["standard"]["total"],
            ]
        )
        row = {
            "epoch": epoch,
            "train": trained,
            "clean_validation": clean,
            "disturbed_validation": disturbed,
            "selection_loss": loss,
            "elapsed_s": round(perf_counter() - started, 2),
        }
        if device.type == "cuda":
            row["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
        print(
            json.dumps({"epoch": epoch, "selection_loss": loss, "elapsed_s": row["elapsed_s"]}),
            flush=True,
        )
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if not np.isfinite(loss):
            raise RuntimeError("Nonfinite augmented BC loss")
        if epoch == 0:
            continue
        weights = {
            "schema": SCHEMA,
            "student": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metadata": metadata,
            "normalization": normalizer,
            "parameters": params,
            "epoch": epoch,
            "metrics": row,
        }
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(weights, args.output / f"student_{epoch}.pt")
        if loss < best:
            best = loss
            path = args.output / "student_best.tmp"
            torch.save(weights, path)
            path.replace(args.output / "student_best.pt")
