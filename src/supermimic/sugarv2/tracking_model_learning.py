"""Go2W update schedule, full-batch denominators and optimizer ownership."""

from copy import copy, deepcopy
from dataclasses import dataclass
from math import cos, pi
from time import perf_counter

import torch

from supermimic.sugarv2.command_latent import reference_conditions
from supermimic.sugarv2.command_latent_cvae import cvae_losses
from supermimic.sugarv2.tracking_imagination import lambda_returns
from supermimic.sugarv2.tracking_world_model import (
    EVENT_GROUPS,
    VELOCITY_GROUPS,
    world_model_loss,
    world_model_step,
)

REAL_UNIT = 2048
TARGET_TAU = 0.02
GAMMA, LAMBDA = 0.99, 0.95
WM_HORIZON, ACTOR_HORIZON = 8, 32
WM_BATCH, ACTOR_BATCH = 2048, 4096
CRITIC_EPOCHS, CRITIC_MINIBATCHES = 5, 4
GEOMETRY = ("base_pose", "leg_position", "arm_position", "jaw_position", "ball_position")
SI_GEOMETRY = ("base_position", "projected_gravity", *GEOMETRY[1:])


@dataclass
class LearningClock:
    """Every complete 2048 real transfers pays for one reference cycle."""

    real: int = 0
    real_valid: int = 0
    cycles: int = 0
    wm_windows: int = 0
    wm_predictions: int = 0
    wm_valid: int = 0
    wm_updates: int = 0
    wm_empty_samples: int = 0
    actor_starts: int = 0
    imagined: int = 0
    imagined_valid: int = 0
    actor_updates: int = 0
    critic_updates: int = 0
    target_updates: int = 0

    @property
    def owed(self):
        return self.real // REAL_UNIT - self.cycles


def actor_rate(updates, base=6e-5, ramp=1000, hold=20000, decay=0):
    ramp_factor = min(1.0, (updates + 1) / max(1, ramp))
    progress = min(1.0, max(0, updates - hold) / decay) if decay else 0.0
    return base * ramp_factor * (0.2 + 0.8 * 0.5 * (1.0 + cos(pi * progress)))


def optimizer_step(optimizer, parameters, element_clip=None, *, diagnostic=None):
    parameters = list(parameters)
    if diagnostic is None:
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    else:
        # Same operations and order as clip_grad_norm_. The callback can
        # preserve the original finite, unusually large gradient before clipping.
        norm = torch.nn.utils.get_total_norm(
            [parameter.grad for parameter in parameters if parameter.grad is not None],
            error_if_nonfinite=True,
        )
        diagnostic(float(norm))
        torch.nn.utils.clip_grads_with_norm_(parameters, 1.0, norm)
    if element_clip is not None:
        torch.nn.utils.clip_grad_value_(parameters, element_clip)
    optimizer.step()
    return norm.detach()


def fit_world_model(model, optimizer, batch, micro_batch, step=world_model_step, *, diagnostic=None):
    physical_count = batch["valid"].sum().clamp_min(1)
    event_count = batch["event_valid"].sum().clamp_min(1)
    optimizer.zero_grad(set_to_none=True)
    totals = None
    for start in range(0, len(batch["state"]), micro_batch):
        part = {name: tensor[start : start + micro_batch] for name, tensor in batch.items()}
        physical, si, events = world_model_loss(model, part, step)
        loss = physical.mean() / physical_count + events.mean() / event_count
        loss.backward()
        metrics = torch.cat(
            (physical / physical_count, (si / physical_count), events / event_count)
        ).detach()
        totals = metrics if totals is None else totals + metrics
    norm = optimizer_step(optimizer, model.parameters(), diagnostic=diagnostic)
    return totals, norm


class TrackingLearner:
    def __init__(self, imagination, args, device):
        self.imagination, self.args, self.device = imagination, args, device
        self.model = imagination.model
        self.actor = imagination.actor
        self.critic = imagination.critic(device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.models = {
            "world_model": self.model,
            "actor": self.actor,
            "critic": self.critic,
            "target": self.target,
        }
        self.optimizers = {
            name: torch.optim.Adam(self.models[name].parameters(), lr=lr)
            for name, lr in (("world_model", 2e-4), ("actor", args.actor_lr), ("critic", 2e-4))
        }
        self.clock = LearningClock()
        self.wm_step = world_model_step
        self.staging = {}
        self.failure_context = {}
        self.anomaly_hook = None
        self.cvae_auxiliary = getattr(args, "cvae_auxiliary", None)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def transfer(self, batch):
        if self.device.type != "cuda" or self.args.transfer != "pinned":
            return {
                name: tensor.to(self.device, non_blocking=True) for name, tensor in batch.items()
            }
        # Each caller completes its CUDA work before reusing these CPU buffers.
        result = {}
        for name, tensor in batch.items():
            key = name, tensor.shape, tensor.dtype
            if key not in self.staging:
                self.staging[key] = torch.empty_like(tensor, pin_memory=True)
            result[name] = self.staging[key].copy_(tensor).to(self.device, non_blocking=True)
        return result

    def fit(self, replay, rng):
        self.model.requires_grad_(True)
        started = perf_counter()
        batch, indices = replay.sample_world_model(self.args.wm_batch, WM_HORIZON, rng, indices=True)
        valid = int(batch["valid"].sum())
        if not (valid or batch["event_valid"].any()):
            self.clock.wm_empty_samples += 1
            return None
        self.failure_context = {"stage": "world_model", "batch": batch, "replay_indices": indices}
        sampled = perf_counter()
        device_batch = self.transfer(batch)
        self.synchronize()
        transferred = perf_counter()
        loss, norm = fit_world_model(
            self.model,
            self.optimizers["world_model"],
            device_batch,
            self.args.wm_micro,
            self.wm_step,
            diagnostic=self.anomaly_hook,
        )
        self.synchronize()
        self.clock.wm_windows += self.args.wm_batch
        self.clock.wm_predictions += self.args.wm_batch * WM_HORIZON
        self.clock.wm_valid += valid
        self.clock.wm_updates += 1
        groups = (*VELOCITY_GROUPS, *GEOMETRY)
        expected = len(groups)
        si_groups = (*VELOCITY_GROUPS, *SI_GEOMETRY)
        end_si = expected + len(si_groups)
        return {
            "replay_s": sampled - started,
            "transfer_s": transferred - sampled,
            "update_s": perf_counter() - transferred,
            "gradient_norm": float(norm),
            "physical": dict(zip(groups, loss[:expected].tolist(), strict=True)),
            "si_rmse": dict(zip(si_groups, loss[expected:end_si].sqrt().tolist(), strict=True)),
            "events": dict(zip(EVENT_GROUPS, loss[end_si:].tolist(), strict=True)),
            "valid": valid,
        }

    def cvae_objective(self, seed):
        settings = self.cvae_auxiliary
        progress = min(1., self.clock.actor_updates / settings["kl_warmup_updates"])
        kl_weight = settings["kl_start"] + progress * (settings["kl_end"] - settings["kl_start"])
        with torch.no_grad():
            task, command, reference = reference_conditions(
                self.imagination.bank, seed["state"], seed["clip"], seed["frame"], seed["gate"]
            )
        _, terms = cvae_losses(self.actor, seed["history"].detach(), task, command, reference,
                               kl_weight=kl_weight, sample=False)
        return settings["reconstruction"] * terms["motion"], kl_weight * terms["kl"], terms, kl_weight

    def actor_gradient_diagnostics(self, seed, parameters):
        # A compiled backward may donate buffers. Diagnose the same objective
        # on a small independent eager graph without retaining the compiled
        # training graph or modifying either optimizer.
        probe = copy(self.imagination)
        probe.step_fn = probe.step
        probe.return_fn = lambda_returns
        sample = {name: value[:32] for name, value in seed.items()}
        details = []
        process, terminal, _, _, _ = probe.rollout(sample, self.target, ACTOR_HORIZON, GAMMA, LAMBDA, details=details)
        keys = ("base_xy_tracking", "base_height_tracking", "base_position", "base_orientation", "leg_position", "arm_position")
        core = sum(GAMMA**i * d["survival"] * torch.where(d["hard_active"],
                   sum(v for k, v in d["terms"].items() if k in keys), 0.)
                   for i, d in enumerate(details)).mean()

        def flat(objective, retain):
            gradients = torch.autograd.grad(
                objective, parameters, retain_graph=retain, allow_unused=True
            )
            return torch.cat([
                (torch.zeros_like(parameter) if gradient is None else gradient).detach().flatten()
                for parameter, gradient in zip(parameters, gradients, strict=True)
            ]).double()

        p, b, c = flat(process, True), flat(terminal, True), flat(core, False)
        weight = getattr(self.args, "actor_bootstrap_weight", 1.)
        full = p + weight * b
        metrics = {
            "gradient_diagnostic_samples": len(sample["state"]),
            "reward_gradient_norm": float(p.norm()),
            "bootstrap_gradient_norm": float(b.norm()),
            "core_gradient_norm": float(c.norm()),
            "process_core_cosine": float(torch.nn.functional.cosine_similarity(p, c, dim=0)),
            "full_core_cosine": float(torch.nn.functional.cosine_similarity(full, c, dim=0)),
        }
        if self.cvae_auxiliary:
            reconstruction, kl, _, _ = self.cvae_objective(sample)
            r, k = flat(reconstruction, True), flat(kl, False)
            offset = 0
            groups = {}
            for name, parameter in self.actor.named_parameters():
                block = slice(offset, offset + parameter.numel())
                groups.setdefault(name.split(".")[0], []).append(block)
                offset = block.stop
            for name, blocks in groups.items():
                metrics[f"cvae_{name}_gradient"] = {
                    key: float(torch.cat([value[block] for block in blocks]).norm())
                    for key, value in (("rl", full), ("weighted_reconstruction", r), ("weighted_kl", k))
                }
        return metrics

    def actor_update(self, seed, *, gradient_diagnostics=False):
        self.failure_context = {"stage": "actor", "seed": seed}
        self.model.requires_grad_(False)
        self.optimizers["world_model"].zero_grad(set_to_none=True)
        args, clock = self.args, self.clock
        optimizer = self.optimizers["actor"]
        rate = actor_rate(
            clock.actor_updates, args.actor_lr, args.actor_ramp, args.actor_hold, args.actor_decay
        )
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        batch = len(seed["state"])
        process_mean = seed["state"].new_zeros(())
        terminal_mean = torch.zeros_like(process_mean)
        inputs, targets, weights = [], [], []
        events = []
        cpu_times = []
        actor_parameters = list(self.actor.parameters())
        diagnostics = self.actor_gradient_diagnostics(seed, actor_parameters) if gradient_diagnostics else {}
        before = ({name: value.detach().clone() for name, value in self.actor.named_parameters()}
                  if gradient_diagnostics and self.cvae_auxiliary else {})
        auxiliary = {}
        for start in range(0, batch, args.actor_micro):
            part = {name: tensor[start : start + args.actor_micro] for name, tensor in seed.items()}
            if self.device.type == "cuda":
                marks = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                marks[0].record()
                events.append(marks)
            cpu_times.append([perf_counter()])
            process, terminal, x, y, survival = self.imagination.rollout(
                part,
                self.target,
                ACTOR_HORIZON,
                GAMMA,
                LAMBDA,
            )
            if events:
                marks[1].record()
            cpu_times[-1].append(perf_counter())
            fraction = len(part["state"]) / batch
            bootstrap_weight = getattr(args, "actor_bootstrap_weight", 1.0)
            objective = process + terminal if bootstrap_weight == 1.0 else process
            (-objective * fraction).backward()
            if self.cvae_auxiliary:
                reconstruction, kl, terms, kl_weight = self.cvae_objective(part)
                ((reconstruction + kl) * fraction).backward()
                terms = {key: value for key, value in terms.items() if key != "total"}
                terms.update(weighted_reconstruction=reconstruction, weighted_kl=kl)
                for key, value in terms.items():
                    value = value.detach()
                    if key.endswith("_min"):
                        auxiliary[key] = torch.minimum(auxiliary.get(key, value), value)
                    elif key.endswith("_max"):
                        auxiliary[key] = torch.maximum(auxiliary.get(key, value), value)
                    else:
                        auxiliary[key] = auxiliary.get(key, 0.) + value * fraction
            if events:
                marks[2].record()
            cpu_times[-1].append(perf_counter())
            process_mean += process.detach() * fraction
            terminal_mean += terminal.detach() * fraction
            inputs.append(x)
            targets.append(y)
            weights.append(survival)
            del process, terminal
        if not torch.isfinite(process_mean + terminal_mean):
            raise FloatingPointError("Non-finite imagined Actor return")
        norm = optimizer_step(optimizer, actor_parameters, 0.1, diagnostic=self.anomaly_hook)
        if before:
            with torch.no_grad():
                deltas = {}
                for name, parameter in self.actor.named_parameters():
                    module = name.split(".")[0]
                    deltas[module] = deltas.get(module, 0.) + (parameter - before[name]).square().sum()
                diagnostics["cvae_parameter_update_norm"] = {key: float(value.sqrt()) for key, value in deltas.items()}
        self.synchronize()
        timings = (
            [sum(mark[i].elapsed_time(mark[i + 1]) for mark in events) / 1000 for i in range(2)]
            if events
            else [sum(mark[i + 1] - mark[i] for mark in cpu_times) for i in range(2)]
        )
        x, y, w = (torch.cat(values, dim=1).flatten(0, 1) for values in (inputs, targets, weights))
        clock.actor_starts += batch
        clock.imagined += batch * ACTOR_HORIZON
        clock.imagined_valid += int((w > 0).sum())
        clock.actor_updates += 1
        metrics = {
            "lr": rate,
            "process_return": float(process_mean),
            "terminal_bootstrap": float(terminal_mean),
            "actor_bootstrap_weight": getattr(args, "actor_bootstrap_weight", 1.0),
            "gradient_norm": float(norm),
            "mean_survival": float(w.mean()),
            "forward_s": timings[0],
            "backward_s": timings[1],
        }
        metrics.update(diagnostics)
        if auxiliary:
            metrics["cvae"] = {key: float(value) for key, value in auxiliary.items()} | {"kl_weight": kl_weight}
        return (x, y, w), metrics

    def fit_critic(self, batch):
        x, y, weight = batch
        self.failure_context |= {"stage": "critic", "critic_batch": batch}
        optimizer = self.optimizers["critic"]
        losses = []
        norms = []
        for _ in range(CRITIC_EPOCHS):
            order = torch.randperm(len(x), device=x.device)
            for idx in order.tensor_split(CRITIC_MINIBATCHES):
                self.failure_context["critic_indices"] = idx
                optimizer.zero_grad(set_to_none=True)
                error = self.critic(x[idx]).squeeze(-1) - y[idx]
                loss = (error.square() * weight[idx]).sum() / weight[idx].sum().clamp_min(1)
                loss.backward()
                norms.append(optimizer_step(optimizer, self.critic.parameters(), diagnostic=self.anomaly_hook))
                self.clock.critic_updates += 1
                losses.append(loss.detach())
        with torch.no_grad():
            for target, source in zip(
                self.target.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(source, TARGET_TAU)
            self.clock.target_updates += 1
            prediction = self.critic(x).squeeze(-1)
            importance = weight / weight.sum().clamp_min(1)
            residual = prediction - y
            variance = (importance * (y - (importance * y).sum()).square()).sum()
            error = (importance * (residual - (importance * residual).sum()).square()).sum()
            values = torch.stack(
                (
                    torch.stack(losses).mean(),
                    (prediction * importance).sum(),
                    (y * importance).sum(),
                    1 - error / variance.clamp_min(1e-8),
                    torch.stack(norms).max(),
                )
            ).tolist()
        return dict(
            zip(("loss", "value", "td_lambda_target", "explained_variance", "gradient_norm"), values, strict=True)
        )
