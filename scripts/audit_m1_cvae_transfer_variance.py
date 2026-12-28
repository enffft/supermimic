"""Measure pre-tanh dispersion, mean alignment and noise sensitivity on fixed physical inputs."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.command_latent_cvae import reference_reconstruction_loss
from supermimic.sugarv2.command_latent_data import digest

FIELDS = ("history", "task", "command", "future")


def sampled_inputs(folder, cap):
    manifest = json.loads((folder / "manifest.json").read_text())
    rng = torch.Generator().manual_seed(731)
    samples = []
    target = []
    total = sum(s["rows"] for s in manifest["shards"])
    for record in manifest["shards"]:
        path = folder / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Changed physical input archive: {path}")
        values = torch.load(path, weights_only=True, mmap=True)
        n = record["rows"]
        take = min(n, round(cap * n / total))
        idx = torch.randperm(n, generator=rng)[:take]
        samples.append([values[key][idx] for key in FIELDS])
        target.append(values["target"][idx])
    return tuple(torch.cat(v) for v in zip(*samples, strict=True)), torch.cat(target)


def load_actor(path, controller, geometry, output):
    from types import SimpleNamespace

    from supermimic.sugarv2.command_latent_data import assets
    from supermimic.sugarv2.tracking_model_train import evaluation_actor

    args = SimpleNamespace(controller=controller, checkpoint=path, cpus=[0,2], device="cpu")
    return evaluation_actor(args, assets(controller), geometry, output)


@torch.no_grad()
def profile(model, inp, draws=8):
    (qm, qs, qz), (pm, ps) = model.distributions(*inp)
    pz = pm.tanh()
    normalized = model.normalize_reference(inp[-1])
    random = torch.Generator().manual_seed(613)
    noise = torch.randn(draws, *qm.size(), generator=random)
    q = qs.exp()
    p = ps.exp()
    qdraw = (qm + q * noise).tanh()
    pdraw = (pm + p * noise).tanh()
    a_q = model.decoder.motion(model.decoder.logits(*inp[:3], qz))
    a_p = model.decoder.motion(model.decoder.logits(*inp[:3], pz))

    def distribution(mean, std, latent, values, action):
        reconstruction, _ = reference_reconstruction_loss(model.reconstruct_reference(latent), normalized)
        rec_samples = torch.stack([reference_reconstruction_loss(model.reconstruct_reference(sample), normalized)[0]
                                 for sample in values])
        motion = torch.stack([model.decoder.motion(model.decoder.logits(*inp[:3], sample)) for sample in values])
        return dict(log_std_mean=float(std.mean()), log_std_min=float(std.min()), log_std_max=float(std.max()),
                    at_upper_fraction=float((std >= 1.0-1e-6).float().mean()),
                    at_lower_fraction=float((std <= -5.0+1e-6).float().mean()),
                    mean_std=float(std.exp().mean()), mu_variance=float(mean.var(dim=0, unbiased=False).mean()),
                    latent_mean_variance=float(latent.var(dim=0, unbiased=False).mean()),
                    latent_noise_variance=float(values.var(dim=0, unbiased=False).mean()),
                    mean_reconstruction=float(reconstruction), sampled_reconstruction=float(rec_samples.mean()),
                    sampling_action_rms={k:float((motion[...,v]-action[None,...,v]).square().mean().sqrt())
                                         for k,v in ACTION_GROUPS.items() if k!="jaw"})
    mean_component = (qm-pm).square()/(2*p.square())
    variance_component = ps - qs + q.square()/(2*p.square()) - 0.5
    return dict(samples=len(qm), posterior=distribution(qm,qs,qz,qdraw,a_q),
                prior=distribution(pm,ps,pz,pdraw,a_p), pre_tanh_mu_mse=float((qm-pm).square().mean()),
                latent_mse=float((qz-pz).square().mean()),
                kl_per_dim=float((mean_component+variance_component).mean()),
                kl_mean_component=float(mean_component.mean()), kl_variance_component=float(variance_component.mean()),
                deterministic_action_rms={k:float((a_q[...,v]-a_p[...,v]).square().mean().sqrt())
                                          for k,v in ACTION_GROUPS.items() if k!="jaw"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("controller", "run", "data", "source", "output"):
        parser.add_argument("--" + param, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8192)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(731)
    inp, target = sampled_inputs(args.data, args.samples)
    geometry = json.loads((args.run / "catalog" / "episodes.jsonl").read_text().splitlines()[0])
    policies = {"source":args.source, "repaired":args.run/"repair/teacher.pt"} | {
        p.name: p for p in sorted((args.run / "rl/checkpoints").glob("block_*"))
    }
    result = {}
    for name, policy in policies.items():
        model = load_actor(policy, args.controller, geometry, args.output.parent)
        result[name] = {"all":profile(model, inp)}
        selection = target == 1
        if selection.any():
            result[name]["second_ball"] = profile(model, [x[selection] for x in inp])
        print(name, result[name]["all"]["kl_per_dim"], result[name]["all"]["posterior"]["log_std_mean"], flush=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
