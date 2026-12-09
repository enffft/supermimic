"""Online true-environment collection, autonomous WM fitting and Actor BPTT."""

import time
from contextlib import contextmanager

import torch
from torch import nn

from supermimic.imagination.objective import gae_targets, policy_objective
from supermimic.policy.nets import MLP

from .imagination import imagine


@contextmanager
def frozen(*modules):
    params = [p for module in modules for p in module.parameters() if p.requires_grad]
    try:
        for p in params:
            p.requires_grad_(False)
        yield
    finally:
        for p in params:
            p.requires_grad_(True)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def subbatch(window, selection):
    return {k: value[selection] for k, value in window.items()}


def window_predictions(wm, window, context):
    state, button = window["state"][:, 0], window["button"][:, 0]
    # No teacher forcing after s0. At an invalid cross-episode tail, keep
    # the last in-episode state rather than feeding the next episode's control.
    for step in range(window["mask"].shape[1]):
        active = window["mask"][:, step]
        targets = [
            torch.where(active[:, None], window[key][:, step], window[key][:, 0])
            for key in ("target", "previous_target")
        ]
        pred = wm(state, *targets, button, window["physical"][:, 0], context)
        yield step, pred
        state = torch.where(active[:, None], pred.state, state)
        button = torch.where(active[:, None, None], pred.button, button)


class Learner:
    CRITIC_WIDTH = 85

    def __init__(self, actor, wm, config, device):
        self.actor, self.wm, self.config, self.device = actor, wm, config, device
        self.critic = MLP(self.CRITIC_WIDTH, (256, 128), 1).to(device)
        self.opt_actor = torch.optim.Adam(
            actor.parameters(), lr=config["actor_learning_rate"], betas=(0.9, 0.95)
        )
        self.opt_wm = torch.optim.Adam(wm.parameters(), lr=config["wm_learning_rate"])
        self.opt_critic = torch.optim.Adam(
            self.critic.parameters(), lr=config["critic_learning_rate"]
        )

    def model_update(self, window, contexts):
        wm, cfg = self.wm, self.config
        self.opt_wm.zero_grad(set_to_none=True)
        denom = window["mask"].sum().clamp_min(1)
        summaries = {}
        batch = window["state"].shape[0]
        for rows in torch.arange(batch, device=self.device).split(cfg["wm_micro_batch"]):
            part = subbatch(window, rows)
            context = contexts(part["context"][:, 0], part["physical"][:, 0])
            loss = 0
            for step, prediction in window_predictions(wm, part, context):
                terms = wm.errors(prediction, part, step, context)
                mask = part["mask"][:, step]
                for name, value in terms.items():
                    total = (value * mask).sum()
                    summaries[name] = summaries.get(name, 0) + total.detach()
                    if name in cfg["loss_weights"]:
                        loss = loss + total * cfg["loss_weights"][name] / denom
            loss.backward()
        summaries["gradient_norm"] = nn.utils.clip_grad_norm_(
            self.wm.parameters(), cfg["grad_norm"], error_if_nonfinite=True
        )
        self.opt_wm.step()
        return reduce_metrics(summaries, denom)

    def actor_update(self, samples, contexts, task):
        cfg, device = self.config, self.device
        create_feature, create_target, create_weight = [], [], []
        self.opt_actor.zero_grad(set_to_none=True)
        self.opt_wm.zero_grad(set_to_none=True)
        self.opt_critic.zero_grad(set_to_none=True)
        sums = {
            "imagined_return": 0.0,
            "action_saturation": 0.0,
            "imagination_seconds": 0.0,
            "backward_seconds": 0.0,
        }
        batch = samples["state"].shape[0]
        with frozen(self.wm, self.critic):
            for rows in torch.arange(batch, device=device).split(cfg["actor_micro_batch"]):
                start = subbatch(samples, rows)
                context = contexts(start["context"], start["physical"])
                start_time = time.monotonic()
                rollout = imagine(
                    self.actor,
                    self.wm,
                    start,
                    context,
                    task,
                    cfg["imagination_horizon"],
                    observation_noise=cfg["observation_noise"],
                )
                values = self.critic(rollout.features).squeeze(-1)
                objective = policy_objective(rollout, values[-1], cfg["gamma"])
                synchronize(device)
                sums["imagination_seconds"] += time.monotonic() - start_time
                backward_start = time.monotonic()
                weight = len(rows) / batch
                (-objective * weight).backward()
                synchronize(device)
                sums["backward_seconds"] += time.monotonic() - backward_start
                with torch.no_grad():
                    target = gae_targets(
                        rollout.rewards, rollout.done, values, cfg["gamma"], cfg["gae_lambda"]
                    )
                    create_feature.append(rollout.features[:-1].detach().flatten(0, 1))
                    create_target.append(target.flatten())
                    create_weight.append(rollout.survival[:-1].detach().flatten())
                sums["imagined_return"] += objective.detach() * weight
                sums["action_saturation"] += rollout.action_saturation.detach() * weight
        params = tuple(self.actor.parameters())
        norm = nn.utils.clip_grad_norm_(params, cfg["grad_norm"], error_if_nonfinite=True)
        nn.utils.clip_grad_value_(params, cfg["actor_grad_value"])
        self.opt_actor.step()
        sums["gradient_norm"] = float(norm)
        critic_start = time.monotonic()
        features, targets, weights = (
            torch.cat(x) for x in (create_feature, create_target, create_weight)
        )
        losses = []
        for _ in range(cfg["critic_epochs"]):
            for index in torch.randperm(targets.numel(), device=device).chunk(4):
                error = (self.critic(features[index]).squeeze(-1) - targets[index]).square()
                loss = (error * weights[index]).sum() / weights[index].sum().clamp_min(1)
                self.opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(), cfg["grad_norm"], error_if_nonfinite=True
                )
                self.opt_critic.step()
                losses.append(loss.detach())
        sums["critic_loss"] = torch.stack(losses).mean()
        synchronize(device)
        sums["critic_seconds"] = time.monotonic() - critic_start
        return {k: float(v) for k, v in sums.items()}


def reduce_metrics(values, denom):
    raw = {k: float(v) for k, v in values.items()}
    terms = {k: v / max(float(denom), 1) for k, v in raw.items() if k.endswith("_loss")}
    for key in ("contact", "button"):
        tp, fp, fn = (raw[f"{key}_{suffix}"] for suffix in ("tp", "fp", "fn"))
        for name, numerator, divisor in (
            ("precision", tp, tp + fp),
            ("recall", tp, tp + fn),
            ("f1", 2 * tp, 2 * tp + fp + fn),
        ):
            if divisor:
                terms[f"{key}_{name}"] = numerator / divisor
        terms[f"{key}_positives"] = tp + fn
    for name, count in (
        ("normal_force_error", "contact_count"),
        ("tangent_force_error", "contact_count"),
        ("contact_switch_error", "contact_switch_count"),
        ("button_displacement_mae_mm", "button_count"),
        ("button_peak_mae_mm", "button_count"),
        ("button_velocity_mae_m_s", "button_count"),
    ):
        if raw[count]:
            terms[name] = raw[name] / raw[count]
    terms["wall_force_error"] = raw["wall_force_error"] / max(float(denom), 1)
    if "gradient_norm" in raw:
        terms["gradient_norm"] = raw["gradient_norm"]
    return terms


@torch.no_grad()
def validate_model(wm, window, contexts):
    """Error and label coverage on held-out worlds, split by actual contact."""
    context = contexts(window["context"][:, 0], window["physical"][:, 0])
    result = {}
    for step, pred in window_predictions(wm, window, context):
        if step + 1 not in (1, 8, 32):
            continue
        valid = window["mask"][:, step]
        found = window["found"][:, step]
        wall = found[:, 1, :4].any(-1)
        vertical = context.normal[:, 2].abs() < 0.001
        terms = wm.errors(pred, window, step, context)
        result[str(step + 1)] = {
            "metrics": reduce_metrics({k: (v * valid).sum() for k, v in terms.items()}, valid.sum())
        }
        groups = {
            "loco": ~context.mode,
            "mani": context.mode,
            "mani_free": context.mode & ~found.flatten(1).any(-1),
            "ground_support": found[:, 0, :4].any(-1),
            "slope_support": wall & ~vertical,
            "vertical_support": wall & vertical,
            "support_lost": window["found"][:, 0, 1, :4].any(-1) & ~wall,
            "press": (window["peak"][:, step, 0] >= context.button[:, 3]) & context.mode,
        }
        for name, active in groups.items():
            mask = valid & active
            count = int(mask.sum())
            nse = float((terms["robot_state_loss"] * mask).sum() / max(1, count)) if count else None
            result[str(step + 1)][name] = {"count": count, "robot_nse": nse}
    return result
