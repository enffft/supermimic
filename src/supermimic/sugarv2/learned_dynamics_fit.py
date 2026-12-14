"""Supervised fitting and layout-isolated analysis of proprioceptive feedforward."""

import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.sugarv2.dynamic_priors import FLAG_OFFSET_CLIPPED, OFFSET_LIMIT_RAD
from supermimic.sugarv2.learned_dynamics import (
    LEGS,
    OBSERVATION_NAMES,
    TORQUE_JOINT_NAMES,
    DynamicsNetwork,
    history_indices,
)
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_bc import PHASES


def distribution(values):
    quantiles = np.quantile(values, [0.01, 0.5, 0.95, 0.99], axis=0)
    return {
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "min": values.min(0).tolist(),
        "max": values.max(0).tolist(),
        "q01": quantiles[0].tolist(),
        "median": quantiles[1].tolist(),
        "p95": quantiles[2].tolist(),
        "p99": quantiles[3].tolist(),
    }


def error_metrics(errors, kp):
    if not len(errors):
        return None
    absolute = np.abs(errors)
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    return {
        "mae_nm": absolute.mean(0).tolist(),
        "rmse_nm": rmse.tolist(),
        "p95_nm": np.quantile(absolute, 0.95, axis=0).tolist(),
        "mae_mrad": (1000 * absolute.mean(0) / kp).tolist(),
        "rmse_mrad": (1000 * rmse / kp).tolist(),
        "p95_mrad": (1000 * np.quantile(absolute, 0.95, axis=0) / kp).tolist(),
        "leg_rms_mrad": float(
            1000 * np.sqrt(np.mean((errors[:, : len(LEGS)] / kp[: len(LEGS)]) ** 2))
        ),
        "arm_rms_mrad": float(
            1000 * np.sqrt(np.mean((errors[:, len(LEGS) :] / kp[len(LEGS) :]) ** 2))
        ),
    }


def diagnose(obs, torque, birth, source, split, flags, kp, output, device):
    rng = np.random.default_rng(712)
    sample = rng.choice(len(obs), size=min(len(obs), 150_000), replace=False)
    clean_train = (split == 0) & (source == 0)
    clean_obs = obs[sample[clean_train[sample]]]
    clean_center, clean_scale = clean_obs.mean(0), clean_obs.std(0).clip(0.01)
    by_archive = {}
    adjacent = birth != np.arange(len(obs))
    for archive in np.unique(source):
        indices = sample[source[sample] == archive]
        z = (obs[indices] - clean_center) / clean_scale
        change = indices[adjacent[indices]]
        all_rows = source == archive
        by_archive[str(archive)] = {
            "frames": int(all_rows.sum()),
            "by_split": np.bincount(split[all_rows], minlength=3).tolist(),
            "torque_nm": distribution(torque[indices]),
            "offset_rad": distribution(torque[indices] / kp),
            "offset_rate_rad_s": distribution((torque[change] - torque[change - 1]) / kp / 0.02),
            "jump_over_20mrad": float(
                (np.abs(torque[change] - torque[change - 1]) / kp > 0.02).any(-1).mean()
            ),
            "table_offset_clip_rate": float(np.mean((flags[all_rows] & FLAG_OFFSET_CLIPPED) != 0)),
            "near_hard_bound_rate": float(
                (np.abs(torque[indices]) / kp >= OFFSET_LIMIT_RAD - 1e-5).mean()
            ),
            "std_vs_clean": (obs[indices].std(0) / clean_scale).tolist(),
            "fraction_beyond_3_clean_std": (np.abs(z) > 3).mean(0).tolist(),
        }
    # Query held-out layouts against training layouts only, avoiding temporal neighbors.
    train = np.flatnonzero(split == 0)
    validation = np.flatnonzero(split == 1)
    anchors = rng.choice(train, size=min(len(train), 35_000), replace=False)
    queries = rng.choice(validation, size=min(len(validation), 3500), replace=False)
    obs_tensor = torch.from_numpy(obs)
    birth_tensor = torch.from_numpy(birth)
    nearest = {}
    for frames in (1, 4):

        def encoded(indices, frames=frames):
            rows = torch.from_numpy(indices)
            windows = history_indices(rows, birth_tensor[rows], frames)
            return ((obs_tensor[windows].numpy() - clean_center) / clean_scale).reshape(
                len(rows), -1
            )

        pool = torch.as_tensor(encoded(anchors), device=device)
        query = torch.as_tensor(encoded(queries), device=device)
        distances, indices = [], []
        for chunk in query.split(256):
            distance, index = torch.cdist(chunk, pool).min(-1)
            distances.append(distance.cpu().numpy() / np.sqrt(pool.size(-1)))
            indices.append(index.cpu().numpy())
        distances, indices = np.concatenate(distances), np.concatenate(indices)
        delta = np.abs((torque[queries] - torque[anchors[indices]]) / kp)
        closest = distances <= np.quantile(distances, 0.1)
        nearest[str(frames)] = {
            "normalized_distance": distribution(distances),
            "closest_decile_max_distance": float(distances[closest].max()),
            "closest_decile_joint_offset_abs_mrad": distribution(delta[closest] * 1000),
            "closest_decile_offset_rms_mrad": float(1000 * np.sqrt((delta[closest] ** 2).mean())),
            "closest_decile_any_joint_over_20mrad": float((delta[closest] > 0.02).any(-1).mean()),
        }
    write_json(
        output,
        {
            "observation": OBSERVATION_NAMES,
            "joints": TORQUE_JOINT_NAMES,
            "archive": by_archive,
            "nearest": nearest,
        },
    )


def load_shards(path):
    shards = json.loads((path / "shards.json").read_text())
    count = sum(row["kept"] for shard in shards for row in shard["details"])
    fields = {
        "obs": np.empty((count, len(OBSERVATION_NAMES)), dtype=np.float32),
        "torque": np.empty((count, len(TORQUE_JOINT_NAMES)), dtype=np.float32),
        "birth": np.empty(count, dtype=np.int32),
        **{key: np.empty(count, dtype=np.uint8) for key in ("source", "split", "phase", "flags")},
    }
    offset = 0
    kp = shards[0]["kp"]
    for shard in shards:
        if shard["kp"] != kp:
            raise ValueError("Inconsistent PD gains across label shards")
        with np.load(path / shard["path"], allow_pickle=False) as data:
            end = offset + len(data["split"])
            for key, output in fields.items():
                output[offset:end] = shard["source"] if key == "source" else data[key]
            fields["birth"][offset:end] += offset
            offset = end
    if offset != count:
        raise ValueError("Label manifest and shard frame counts differ")
    return fields, np.asarray(kp, dtype=np.float32)


def normalized_loss(prediction, target, model):
    pointwise = F.smooth_l1_loss(
        prediction / (model.kp * model.offset_scale),
        target / (model.kp * model.offset_scale),
        reduction="none",
    )
    return pointwise


@torch.inference_mode()
def validate(model, rows, obs, torque, birth, batch_size, *, predictions=False):
    parts = torch.zeros(2, device=obs.device)
    result = []
    for batch in rows.split(batch_size):
        x = obs[history_indices(batch, birth[batch], model.frames)]
        raw = model(x)
        target = torque[batch]
        loss = normalized_loss(raw, target, model)
        parts += torch.stack(
            (loss[:, : len(LEGS)].mean(-1).sum(), loss[:, len(LEGS) :].mean(-1).sum())
        )
        if predictions:
            result.append(raw.cpu().numpy())
    losses = (parts / len(rows)).tolist()
    return {"loss": sum(losses) / 2, "leg_loss": losses[0], "arm_loss": losses[1]}, result


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high" if device.type == "cuda" else "highest")
    data, kp = load_shards(args.labels)
    split, source, phase = (data[key] for key in ("split", "source", "phase"))
    diagnose(
        data["obs"],
        data["torque"],
        data["birth"],
        source,
        split,
        data["flags"],
        kp,
        args.output / "data_analysis.json",
        device,
    )
    print("Data analysis complete", flush=True)
    train_sample = np.flatnonzero(split == 0)
    normalizer_rng = np.random.default_rng(args.seed)
    sample = normalizer_rng.choice(train_sample, min(len(train_sample), 500_000), replace=False)
    center = data["obs"][sample].mean(0)
    scale = data["obs"][sample].std(0).clip(0.01)
    offset_scale = (data["torque"][sample] / kp).std(0).clip(0.005)
    obs, torque, birth = (
        torch.from_numpy(data[key]).to(device) for key in ("obs", "torque", "birth")
    )
    partitions = [torch.as_tensor(np.flatnonzero(split == i), device=device) for i in range(3)]
    train, validation, test = partitions

    for frames in args.frames:
        output = args.output / ("frame" if frames == 1 else "history")
        output.mkdir()
        model = DynamicsNetwork(frames, center, scale, offset_scale, kp).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, fused=device.type == "cuda"
        )
        metadata = {
            "labels": str(args.labels.resolve()),
            "seed": args.seed,
            "batch": args.batch,
            "lr": args.learning_rate,
            "epochs": args.epochs,
            "data": json.loads((args.labels / "manifest.json").read_text()),
        }
        best, logs = float("inf"), []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            model.train()
            permutation = train[torch.randperm(len(train), device=device)]
            sums = torch.zeros(3, device=device)
            updates = 0
            for batch in permutation.split(args.batch):
                x = obs[history_indices(batch, birth[batch], frames)]
                target = torque[batch]
                losses = normalized_loss(model(x), target, model)
                leg, arm = losses[:, : len(LEGS)].mean(), losses[:, len(LEGS) :].mean()
                loss = (leg + arm) / 2
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sums += torch.stack((leg.detach(), arm.detach(), grad.detach()))
                updates += 1
            model.eval()
            train_leg, train_arm, grad = (sums / updates).tolist()
            metrics, _ = validate(model, validation, obs, torque, birth, args.batch)
            if not np.isfinite([train_leg, train_arm, grad, metrics["loss"]]).all():
                raise FloatingPointError("Non-finite dynamics loss or gradient")
            log = {
                "epoch": epoch,
                "train_leg": train_leg,
                "train_arm": train_arm,
                "grad_norm": grad,
                "validation": metrics,
                "seconds": perf_counter() - epoch_start,
                "updates": updates,
            }
            logs.append(log)
            if metrics["loss"] < best:
                best = metrics["loss"]
                model.save(output / "best.pt", {**metadata, **log})
            if epoch % 5 == 0 or epoch == args.epochs:
                model.save(output / f"epoch_{epoch}.pt", {**metadata, **log})
            write_json(output / "training.json", logs)
            print(json.dumps(dict(frames=frames, **log)), flush=True)

        best_model, best_metadata = DynamicsNetwork.load(output / "best.pt", device, kp=kp)
        evaluations = {}
        for name, rows in (("validation", validation), ("test", test)):
            if not len(rows):
                continue
            losses, batch_predictions = validate(
                best_model, rows, obs, torque, birth, args.batch, predictions=True
            )
            indices = rows.cpu().numpy()
            labels = data["torque"][indices]
            raw = np.concatenate(batch_predictions)
            bound = kp * OFFSET_LIMIT_RAD
            predictions = raw.clip(-bound, bound)
            difference = predictions - labels
            continuous = (np.diff(indices) == 1) & (data["birth"][indices[1:]] != indices[1:])
            evaluations[name] = dict(
                **losses,
                frames=len(labels),
                errors=error_metrics(difference, kp),
                zero=error_metrics(-labels, kp),
                clip_rate=float((np.abs(raw) > bound).mean()),
                clip_rate_by_joint=(np.abs(raw) > bound).mean(0).tolist(),
                rate_error_nm_s=error_metrics(np.diff(difference, axis=0)[continuous] / 0.02, kp),
                prediction_rate_nm_s=distribution(np.diff(predictions, axis=0)[continuous] / 0.02),
                by_archive={
                    str(i): error_metrics(difference[source[indices] == i], kp)
                    for i in np.unique(source[indices])
                },
                by_phase={
                    label: error_metrics(difference[phase[indices] == i], kp)
                    for i, label in enumerate(PHASES)
                },
            )
        write_json(
            output / "offline.json",
            {
                "best_epoch": best_metadata["epoch"],
                "seconds": perf_counter() - started,
                "cuda_peak_bytes": torch.cuda.max_memory_allocated()
                if device.type == "cuda"
                else None,
                "evaluation": evaluations,
            },
        )
