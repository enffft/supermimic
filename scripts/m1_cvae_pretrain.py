#!/usr/bin/env python3
"""Pretrain the M1 CVAE motion representation on verified reference labels.

This command only trains the posterior, conditional prior and Motion Decoder.
It does not collect MuJoCo transitions or start SuperMimic reinforcement
learning. The resulting checkpoint can initialize the explicit CVAE actor path.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.command_latent_cvae import (
    ARCHITECTURE_ID,
    CHECKPOINT_SCHEMA,
    INPUT_CONTRACT,
    NETWORK_CONTRACT,
    action_supervision_loss,
    cvae_losses,
    gaussian_kl,
    reference_reconstruction_loss,
    load_cvae_state,
)
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_data import Batches, data_manifest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.tracking_control import new_cvae_actor


def save_checkpoint(path, actor, optimizer, args, step, metrics, identity):
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture_id": ARCHITECTURE_ID,
        "input_contract": INPUT_CONTRACT,
        "network_contract": NETWORK_CONTRACT,
        "identity": identity,
        "actor": {key: value.detach().cpu() for key, value in actor.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "step": step,
        "configuration": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
        "metrics": {key: float(value) for key, value in metrics.items()},
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def make_actor(args):
    scenes = assets(args.controller)
    catalog = balanced_layouts(args.clean, "train", 1, args.seed)
    if not catalog:
        raise ValueError("The clean bank has no training references")
    scene = scenes.open([Path(catalog[0]["path"])], args.output / "scene.xml", args.cpus,
                        with_tables=False, evaluation=True, seed=args.seed)
    try:
        return new_cvae_actor(scene.bank.execution_spec, args.device)
    finally:
        scene.close()


@torch.no_grad()
def evaluate(actor, batches, rng, args, *, include_action):
    actor.eval()
    totals = {}
    for _ in range(args.validation_batches):
        values = batches.random_batch(args.batch_size, rng, args.device, mix=False)
        history, task, command, reference, _, target = values[:6]
        normalized_target = actor.normalize_reference(reference)
        posterior_mu, posterior_log_std, posterior_latent = actor.encode_posterior(
            history, task, command, reference, sample=False
        )
        prior_mu, prior_log_std = actor.encode_prior(history, task, command)
        posterior_prediction = actor.reconstruct_reference(posterior_latent)
        prior_prediction = actor.reconstruct_reference(torch.tanh(prior_mu))
        posterior_motion, posterior_groups = reference_reconstruction_loss(
            posterior_prediction, normalized_target
        )
        prior_motion, prior_groups = reference_reconstruction_loss(
            prior_prediction, normalized_target
        )
        kl = gaussian_kl(posterior_mu, posterior_log_std, prior_mu, prior_log_std)
        metrics = {
            "val_posterior_motion": posterior_motion,
            "val_prior_motion": prior_motion,
            "val_kl": kl,
            "val_posterior_log_std_min": posterior_log_std.min(),
            "val_posterior_log_std_max": posterior_log_std.max(),
            "val_prior_log_std_min": prior_log_std.min(),
            "val_prior_log_std_max": prior_log_std.max(),
        }
        metrics.update({f"val_posterior_{name}": value for name, value in posterior_groups.items()})
        metrics.update({f"val_prior_{name}": value for name, value in prior_groups.items()})
        if include_action:
            action_loss, action_groups = action_supervision_loss(
                actor, history, task, command, reference, target
            )
            metrics["val_action"] = action_loss
            metrics.update({f"val_{name}": value for name, value in action_groups.items()})
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value)
    actor.train()
    return {key: value / args.validation_batches for key, value in totals.items()}


def train(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = data_manifest(args.data)
    identity = manifest["identity"]
    if args.controller is not None and identity["controller"] != digest(args.controller):
        raise ValueError("Representation data uses a different Controller")
    if args.dynamics is not None and identity["dynamics"] != digest(args.dynamics):
        raise ValueError("Representation data uses a different Dynamics checkpoint")
    actor = make_actor(args).to(args.device)
    if args.init_checkpoint is not None:
        payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        load_cvae_state(actor, payload)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate)
    batches = Batches(args.data, identity, "train")
    validation = Batches(args.data, identity, "validation")
    rng = np.random.default_rng(args.seed)
    validation_rng = np.random.default_rng(args.seed + 100_000)
    best = float("inf")
    log = []
    best_step = 0
    best_metrics = None
    for step in range(1, args.steps + 1):
        values = batches.random_batch(args.batch_size, rng, args.device, mix=False)
        observation_history, task, command, reference, _, target = values[:6]
        progress = min(1.0, (step - 1) / max(1, args.kl_warmup_steps))
        kl_weight = args.kl_start + progress * (args.kl_end - args.kl_start)
        loss, terms = cvae_losses(
            actor, observation_history, task, command, reference,
            kl_weight=kl_weight, sample=args.sample_latent,
        )
        if args.action_weight:
            action_loss, action_terms = action_supervision_loss(
                actor, observation_history, task, command, reference, target
            )
            loss = loss + args.action_weight * action_loss
            metrics_action = {key: value.detach() for key, value in action_terms.items()}
        else:
            action_loss = loss.new_zeros(())
            metrics_action = {}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), args.gradient_clip)
        optimizer.step()
        metrics = {
            "loss": loss.detach(), "motion": terms["motion"].detach(),
            "kl": terms["kl"].detach(), "kl_weight": torch.as_tensor(kl_weight),
            "action": action_loss.detach(), **metrics_action,
        }
        log.append({key: float(value) for key, value in metrics.items()})
        if step == 1 or step % args.log_every == 0:
            print(json.dumps({"step": step, **log[-1]}), flush=True)
        if step == 1 or step % args.validation_every == 0 or step == args.steps:
            validation_metrics = evaluate(
                actor, validation, validation_rng, args,
                include_action=bool(args.action_weight),
            )
            combined = {**metrics, **{key: torch.as_tensor(value) for key, value in validation_metrics.items()}}
            log[-1].update(validation_metrics)
            print(json.dumps({"step": step, **validation_metrics}), flush=True)
            score = validation_metrics["val_posterior_motion"] + validation_metrics["val_prior_motion"]
            if args.action_weight:
                score += args.action_weight * validation_metrics["val_action"]
            if score < best:
                best = score
                best_step = step
                best_metrics = combined
                save_checkpoint(args.output / "best.pt", actor, optimizer, args, step, combined, identity)
    final_metrics = best_metrics if best_metrics is not None else metrics
    save_checkpoint(args.output / "final.pt", actor, optimizer, args, args.steps, final_metrics, identity)
    (args.output / "best.json").write_text(json.dumps({"step": best_step, "score": best}) + "\n")
    (args.output / "training.json").write_text(json.dumps(log, indent=2) + "\n")
    (args.output / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--dynamics", type=Path)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--kl-start", type=float, default=1e-4)
    parser.add_argument("--kl-end", type=float, default=1e-3)
    parser.add_argument("--kl-warmup-steps", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--sample-latent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--action-weight", type=float, default=0.0,
                        help="Optional Action Decoder supervision weight for joint pretraining")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Strictly checked CVAE checkpoint used to initialize stage two")
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--validation-every", type=int, default=100)
    train(parser.parse_args())
