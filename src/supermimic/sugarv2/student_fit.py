"""Fit continuous 32-step Student sequences with physical action supervision."""

import json
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.dynamic_execution import ExecutionSpec
from supermimic.sugarv2.student_bc import (
    OBS_DIM,
    PHASES,
    SCHEMA,
    RecurrentStudent,
    label_coordinates,
)


def execution_spec(metadata, device):
    return ExecutionSpec(
        **{
            key: torch.tensor(value, device=device, dtype=torch.float32)
            for key, value in metadata["execution"].items()
        }
    )


def load_student(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["schema"] != SCHEMA or not saved["metadata"]["assist_hold"]:
        raise ValueError("Expected an assisted recurrent M1 Student checkpoint")
    spec = execution_spec(saved["metadata"], device)
    state = saved["student"]
    model = RecurrentStudent(
        state["obs_center"], state["obs_scale"], state["output_center"], state["output_scale"], spec
    ).to(device)
    model.load_state_dict(state)
    return model.eval(), saved["metadata"], spec


class Sequences:
    def __init__(self, root, episodes, length, device):
        self.length = length
        self.device = device
        nframes = sum(row["frames"] for row in episodes)
        data = np.empty((nframes, OBS_DIM + 64), dtype=np.float32)
        phases = np.empty(nframes, dtype=np.uint8)
        windows = []
        used = 0
        for row in episodes:
            with np.load(root / f"{row['episode_id']:05d}.npz", allow_pickle=False) as episode:
                n = row["frames"] - (10 if row["falls"] or row["drops"] else 0)
                if n <= 0:
                    continue
                if not (
                    episode["reset"][0]
                    and not episode["reset"][1:].any()
                    and not episode["done"][:-1].any()
                ):
                    raise ValueError(f"Invalid episode boundary for {row['reference']}")
                data[used : used + n, :OBS_DIM] = episode["obs"][:n]
                data[used : used + n, OBS_DIM : OBS_DIM + 41] = episode["exec41"][:n]
                data[used : used + n, OBS_DIM + 41 :] = episode["motor23"][:n]
                phases[used : used + n] = episode["phase"][:n]
            # Store the episode start and end with every supervised window.
            windows.extend((start, used, used + n) for start in range(used, used + n, length))
            used += n
        if not windows:
            raise ValueError("Every split needs valid sequences")
        self.data = torch.from_numpy(data[:used]).to(device)
        self.phase = torch.from_numpy(phases[:used].copy()).to(device)
        self.windows = torch.tensor(windows, dtype=torch.long, device=device)
        self.offsets = torch.arange(length, device=device)

    def batch(self, indices):
        start, first, end = self.windows[indices].unbind(-1)
        steps = start[:, None] + self.offsets
        valid = steps < end[:, None]
        steps = steps.minimum(end[:, None] - 1)
        previous = (start - self.length)[:, None] + self.offsets
        burn_in = self.data[previous.maximum(first[:, None]), :OBS_DIM]
        steps = steps.contiguous()
        return self.data[steps], self.phase[steps].long(), valid, burn_in, (start != first)


def sequence_prediction(model, obs, burn_in, continuation):
    with torch.no_grad():
        _, hidden = model(burn_in)
        hidden = hidden * continuation[None, :, None]
    return model(obs, hidden)[0]


def pass_epoch(model, dataset, spec, normalizer, phase_weights, batch_size, rng, optimizer=None):
    train = optimizer is not None
    model.train(train)
    n = len(dataset.windows)
    order = (
        torch.randperm(n, generator=rng, device=dataset.device)
        if train
        else torch.arange(n, device=dataset.device)
    )
    sums = torch.zeros((len(PHASES) + 1, 4), device=dataset.device)
    gradient = torch.zeros((), device=dataset.device)
    updates = 0
    for indices in order.split(batch_size):
        data, phases, valid, burn_in, continuation = dataset.batch(indices)
        obs, targets, motors = data.split((OBS_DIM, 41, 23), dim=-1)
        with torch.set_grad_enabled(train):
            predicted = sequence_prediction(model, obs, burn_in, continuation)
            action, torque = (
                ((predicted - targets) / normalizer[:41]).square().split((23, 18), dim=-1)
            )
            motor_error = ((model.execute(predicted, spec) - motors) / normalizer[41:]).square()
            parts = torch.stack((action.mean(-1), torque.mean(-1), motor_error.mean(-1)), dim=-1)
            if train:
                weights = phase_weights[phases] * valid
                loss = (parts.sum(-1) * weights).sum() / weights.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient += torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                updates += 1
        rows = (
            torch.cat((parts.detach(), torch.ones_like(parts[..., :1])), dim=-1) * valid[..., None]
        )
        sums[0] += rows.sum((0, 1))
        sums[1:].index_add_(0, phases.flatten(), rows.flatten(0, 1))
    result = {}
    for name, (a, t, m, samples) in zip(("overall", *PHASES), sums.tolist(), strict=True):
        if samples:
            result[name] = {
                "action": a / samples,
                "torque": t / samples,
                "motor": m / samples,
                "total": (a + t + m) / samples,
                "frames": int(samples),
            }
    if train:
        result["gradient_norm"] = float(gradient / updates)
        result["updates"] = updates
    return result


def fit(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    metadata = json.loads((args.data / "manifest.json").read_text())
    records = [json.loads(line) for line in (args.data / "episodes.jsonl").read_text().splitlines()]
    if len(records) != metadata["episodes"]:
        raise ValueError("Demonstration collection is incomplete")
    layouts = {}
    for record in records:
        if layouts.setdefault(record["layout"], record["split"]) != record["split"]:
            raise ValueError("Demonstration layout appears in multiple splits")
    metadata["layout_splits"] = layouts
    spec = execution_spec(metadata, device)
    train, validation, test = (
        Sequences(args.data, [r for r in records if r["split"] == subset], args.sequence, device)
        for subset in ("train", "validation", "test")
    )
    std, center = torch.std_mean(train.data, dim=0, correction=0)
    obs_center, label_center = center.split((OBS_DIM, 64))
    obs_scale = std[:OBS_DIM].clamp_min(0.01)
    normalizer = label_coordinates(std[OBS_DIM:], spec)
    counts = torch.bincount(train.phase.long(), minlength=len(PHASES)).float()
    phase_weights = (counts.max() / counts.clamp_min(1.0)).sqrt().clamp_max(4.0)
    model = RecurrentStudent(obs_center, obs_scale, label_center[:41], normalizer[:41], spec).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=False)
    params = {
        "sequence": args.sequence,
        "burn_in": args.sequence,
        "epochs": args.epochs,
        "seed": args.seed,
        "batch": args.batch,
        "learning_rate": args.learning_rate,
        "phase_weights": phase_weights.tolist(),
        "phase_frames": counts.long().tolist(),
        "data": str(args.data.resolve()),
    }
    print(json.dumps(params), flush=True)
    best = float("inf")
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_metrics = pass_epoch(
            model, train, spec, normalizer, phase_weights, args.batch, rng, optimizer
        )
        val_metrics = pass_epoch(
            model, validation, spec, normalizer, phase_weights, args.batch, rng
        )
        val_loss = val_metrics["overall"]["total"]
        if not np.isfinite(val_loss):
            raise RuntimeError("Nonfinite validation loss")
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "elapsed_s": round(perf_counter() - start, 2),
        }
        print(json.dumps(row), flush=True)
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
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
        if val_loss < best:
            best = val_loss
            temp = args.output / "student_best.tmp"
            torch.save(weights, temp)
            temp.replace(args.output / "student_best.pt")
    saved = torch.load(args.output / "student_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["student"])
    scores = pass_epoch(model, test, spec, normalizer, phase_weights, args.batch, rng)
    (args.output / "test.json").write_text(
        json.dumps(dict(epoch=saved["epoch"], **scores), indent=2) + "\n"
    )
