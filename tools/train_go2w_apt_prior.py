"""Train the Go2W motion TVAE and frozen-encoder torque decoder."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from unisupermimic.rl.algos.supermimic.geometry import quat_to_mat
from unisupermimic.tasks.velocity.go2w.apt_model import FRAMES, STATE_DIM, MotionVAE, TorqueDecoder


def features(arrays):
    position = arrays["base_pos"]
    rotation = quat_to_mat(torch.from_numpy(arrays["base_quat"])).numpy()

    def local(vectors):
        return np.einsum("tji,tj->ti", rotation, vectors)

    wheel_centers = arrays["wheel_center_fk"] - position[:, None]
    wheel_local = (wheel_centers @ rotation).reshape(-1, 12)
    result = np.column_stack(
        (
            local(arrays["base_lin_vel"]),
            local(arrays["base_ang_vel"]),
            -rotation[:, 2],
            position[:, 2],
            arrays["leg_q"],
            arrays["leg_qd"],
            arrays["wheel_qd"],
            wheel_local,
            arrays["contact_mask"],
            arrays["contact_weight"],
        )
    )
    if result.shape[1] != STATE_DIM or not np.isfinite(result).all():
        raise ValueError("Invalid offline motion features")
    return torch.from_numpy(np.ascontiguousarray(result, dtype=np.float32))


def validation_clip(command, initial, seed):
    key = tuple(np.rint(np.r_[initial, command] * 100).astype(int))
    digest = hashlib.blake2b(repr((seed, key)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 10 == 0


def read_windows(path, stride, device, seed):
    manifest_file = path / "manifest.json"
    manifest_bytes = manifest_file.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not (path / "complete.json").is_file() or manifest["format"] != "go2w_torque_shards":
        raise ValueError("Expected a completed torque shard dataset")
    total = sum(r["frame_count"] for r in manifest["motions"])
    states = torch.empty((total, STATE_DIM), device=device)
    torques = torch.empty((total, 16), device=device)
    valid = torch.zeros(total, dtype=torch.bool, device=device)
    starts = [[], []]
    stand, stand_fallback = [], []
    shards = {}
    for row in manifest["motions"]:
        shards.setdefault(row["file_path"], []).append(row)
    base = 0
    for name, rows in shards.items():
        with np.load(path / name, allow_pickle=False) as arr:
            offsets = arr["offsets"]
            size = int(offsets[-1])
            states[base : base + size] = features(arr)
            torques[base : base + size].copy_(torch.from_numpy(arr["joint_torque"]))
            valid[base : base + size].copy_(torch.from_numpy(arr["torque_valid"]))
        for row in rows:
            if row["quality_status"] == "rejected":
                continue
            i = row["shard_clip_index"]
            left, right = offsets[i : i + 2] + base
            windows = np.arange(left, right - FRAMES + 1, stride, dtype=np.int64)
            split = int(validation_clip(row["nominal_command"], row["initial_command"], seed))
            starts[split].append(windows)
            if row["motion_category"] == "standing":
                (stand_fallback if split else stand).append(windows[:: max(1, len(windows) // 4)])
        base += size
    starts = [torch.tensor(np.concatenate(s), device=device) for s in starts]
    stand = stand or stand_fallback
    if not stand or any(len(s) < 1 for s in starts):
        raise ValueError("Dataset must contain train, validation and standing clips")
    return (
        manifest,
        hashlib.sha256(manifest_bytes).hexdigest(),
        states,
        torques,
        valid,
        starts,
        torch.tensor(np.concatenate(stand), device=device),
    )


def save_atomic(payload, path):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def indices(start, device):
    return start[:, None] + torch.arange(FRAMES, device=device)


def split_batches(start, batch, train):
    if train:
        start = start[torch.randperm(len(start), device=start.device)]
    return start.split(batch)


def statistics(values, train, window=False):
    size = torch.zeros((), device=values.device, dtype=torch.float64)
    first = torch.zeros(values.shape[-1], device=values.device, dtype=torch.float64)
    second = first.clone()
    for rows in train.split(32768):
        x = values[indices(rows, rows.device)].flatten(0, 1) if window else values[rows]
        first += x.sum(0, dtype=torch.float64)
        second += x.square().sum(0, dtype=torch.float64)
        size += len(x)
    mean = first / size
    return mean.float(), (second / size - mean.square()).clamp_min(1e-6).sqrt().float()


def load_epoch(path, key, model, optimizer, sha):
    if not path.exists():
        return 0, float("inf")
    state = torch.load(path, weights_only=True, map_location=next(model.parameters()).device)
    if state["dataset_sha256"] != sha:
        raise ValueError("Checkpoint data identity differs")
    model.load_state_dict(state[key])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"].cpu())
    if torch.cuda.is_available() and "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
    return state["epoch"], state["best"]


def epoch_save(out, name, model, optimizer, epoch, best, payload, improved):
    row = payload | {
        name: model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best": best,
        "rng": torch.get_rng_state(),
    }
    if next(model.parameters()).is_cuda:
        row["cuda_rng"] = torch.cuda.get_rng_state()
    save_atomic(row, out / f"last_{name}.pt")
    if improved:
        save_atomic(row, out / f"best_{name}.pt")


def record(out, name, row):
    print(name, json.dumps(row), flush=True)
    with (out / f"{name}.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def train_vae(states, starts, out, meta, count, batch, lr):
    model = MotionVAE().to(states.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=states.is_cuda)
    epoch, best = load_epoch(out / "last_tvae.pt", "tvae", model, opt, meta["dataset_sha256"])
    for i in range(epoch, count):
        start = perf_counter()
        beta = 0.001 * min(1.0, i / max(1.0, count * 0.2))
        metrics = []
        for split in (0, 1):
            model.train(split == 0)
            aggregates = torch.zeros(3, device=states.device)
            with torch.set_grad_enabled(split == 0):
                for rows in split_batches(starts[split], batch, split == 0):
                    x = states[indices(rows, states.device)]
                    y, mean, logvar = model(x, sample=split == 0)
                    reconstruction = (
                        F.mse_loss(y[..., :50], x[..., :50])
                        + F.binary_cross_entropy_with_logits(y[..., 50:54], x[..., 50:54])
                        + F.mse_loss(y[..., 54:], x[..., 54:])
                    )
                    kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).mean()
                    loss = reconstruction + beta * kl
                    if split == 0:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    aggregates += len(rows) * torch.stack((loss, reconstruction, kl)).detach()
            metrics.append((aggregates / len(starts[split])).tolist())
        if not np.isfinite(metrics).all():
            raise FloatingPointError("Nonfinite TVAE losses")
        improved = metrics[1][1] < best
        best = min(best, metrics[1][1])
        epoch_save(out, "tvae", model, opt, i + 1, best, meta, improved)
        record(
            out,
            "tvae",
            dict(
                epoch=i + 1,
                beta=beta,
                train=metrics[0],
                validation=metrics[1],
                seconds=perf_counter() - start,
            ),
        )
    loaded = torch.load(out / "best_tvae.pt", map_location=states.device, weights_only=True)
    model.load_state_dict(loaded["tvae"])
    return model.encoder.eval().requires_grad_(False)


@torch.no_grad()
def encode(encoder, states, chosen, batch):
    mean, std = [], []
    for rows in chosen.split(batch):
        mu, logvar = encoder(states[indices(rows, states.device)])
        mean.append(mu)
        std.append((logvar * 0.5).exp())
    return torch.cat(mean), torch.cat(std)


def train_torque(encoder, states, torques, valid, starts, stand, out, meta, count, batch, lr):
    choices = [v[valid[v + FRAMES - 1]] for v in starts]
    if any(len(chosen) == 0 for chosen in choices):
        raise ValueError("No valid torque windows in train or validation")
    examples = []
    for chosen in choices:
        mu, std = encode(encoder, states, chosen, batch)
        examples.append((mu, std, torques[chosen + FRAMES - 1]))
    mu, std, tau = examples[0]
    latent_mean = mu.mean(dim=0)
    latent_std = (mu.var(dim=0, unbiased=False) + std.square().mean(dim=0)).sqrt().clamp_min(1e-4)
    tau_mean, tau_std = tau.mean(dim=0), tau.std(dim=0, unbiased=False).clamp_min(0.03)
    stand_mu, _ = encode(encoder, states, stand, batch)
    stand_latent = (stand_mu.mean(dim=0) - latent_mean) / latent_std
    meta = meta | dict(
        latent_mean=latent_mean,
        latent_std=latent_std,
        tau_mean=tau_mean,
        tau_std=tau_std,
        stand_latent=stand_latent.clamp(-3, 3),
        latent_radius=3.0,
        valid_train=len(choices[0]),
        valid_validation=len(choices[1]),
    )
    model = TorqueDecoder().to(states.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=states.is_cuda)
    epoch, best = load_epoch(
        out / "last_torque_decoder.pt", "torque_decoder", model, opt, meta["dataset_sha256"]
    )
    for i in range(epoch, count):
        started = perf_counter()
        logged = []
        for split, (mu, std, target) in enumerate(examples):
            model.train(split == 0)
            sums = torch.zeros(19, device=states.device)
            with torch.set_grad_enabled(split == 0):
                for k, rows in enumerate(
                    split_batches(torch.arange(len(mu), device=states.device), batch, split == 0)
                ):
                    latent = mu[rows]
                    if split == 0 and k % 2:
                        latent = latent + std[rows] * torch.randn_like(latent)
                    pred = model((latent - latent_mean) / latent_std)
                    error = pred - (target[rows] - tau_mean) / tau_std
                    loss = 0.5 * (error[:, :12].square().mean() + error[:, 12:].square().mean())
                    if split == 0:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        nm = error * tau_std
                        sums += len(rows) * torch.cat(
                            (
                                loss.detach().reshape(1),
                                nm[:, :12].abs().mean().reshape(1),
                                nm[:, 12:].abs().mean().reshape(1),
                                nm.square().mean(dim=0),
                            )
                        )
            avg = sums / len(mu)
            logged.append(
                dict(
                    loss=avg[0].item(),
                    leg_mae_nm=avg[1].item(),
                    wheel_mae_nm=avg[2].item(),
                    per_joint_rmse_nm=avg[3:].sqrt().tolist(),
                )
            )
        if not all(np.isfinite(m["per_joint_rmse_nm"]).all() for m in logged):
            raise FloatingPointError("Nonfinite torque decoder losses")
        improved = logged[1]["loss"] < best
        best = min(best, logged[1]["loss"])
        epoch_save(out, "torque_decoder", model, opt, i + 1, best, meta, improved)
        record(
            out,
            "torque_decoder",
            dict(
                epoch=i + 1, train=logged[0], validation=logged[1], seconds=perf_counter() - started
            ),
        )
    loaded = torch.load(
        out / "best_torque_decoder.pt", map_location=states.device, weights_only=True
    )
    model.load_state_dict(loaded["torque_decoder"])
    with torch.no_grad():
        pred = model((examples[1][0][:512] - latent_mean) / latent_std) * tau_std + tau_mean
        np.savez(
            out / "torque_validation_sample.npz",
            reference=examples[1][2][:512].cpu(),
            prediction=pred.cpu(),
        )
    save_atomic(
        meta
        | dict(
            encoder=encoder.state_dict(),
            torque_decoder=model.state_dict(),
            latent_dim=16,
            state_dim=58,
            window=FRAMES,
        ),
        out / "motion_prior_bundle.pt",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--learning-rate", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.stride, args.learning_rate) <= 0:
        p.error("Training sizes and learning rate must be positive")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest, sha, states, torque, valid, starts, stand = read_windows(
        args.dataset,
        args.stride,
        args.device,
        args.seed,
    )
    mean, std = statistics(states, starts[0], window=True)
    mean[50:54], std[50:54] = 0.0, 1.0
    states.sub_(mean).div_(std)
    meta = dict(
        dataset_sha256=sha,
        model_sha256=manifest["model_sha256"],
        joint_names=manifest["leg_joint_names"] + manifest["wheel_joint_names"],
        state_mean=mean,
        state_std=std,
        stride=args.stride,
        seed=args.seed,
    )
    print(
        f"pid={os.getpid()} frames={len(states)} train={len(starts[0])} val={len(starts[1])}",
        flush=True,
    )
    encoder = train_vae(
        states, starts, args.output, meta, args.epochs, args.batch_size, args.learning_rate
    )
    train_torque(
        encoder,
        states,
        torque,
        valid,
        starts,
        stand,
        args.output,
        meta,
        args.epochs,
        args.batch_size,
        args.learning_rate,
    )


if __name__ == "__main__":
    main()
