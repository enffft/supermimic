"""Supervised and real-physics optimization for the Command–Latent Teacher."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    CONTRACT,
    INPUT_CONTRACT,
    NETWORK_CONTRACT,
    TeacherControl,
    exploration_std,
)
from supermimic.sugarv2.command_latent_data import (
    Batches,
    assets,
    bc_losses,
    digest,
    execution_on,
    identity_for,
    load_actor,
    load_dynamics,
    new_actor,
)
from supermimic.sugarv2.command_latent_rollout import (
    balanced_layouts,
    capture,
    physical_evaluate,
    restore,
    restore_reward,
    score,
)
from supermimic.sugarv2.dynamic_ppo import (
    PPOConfig,
    PPOCritic,
    gpu_utilization,
    sample_action,
    update,
)
from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward
from supermimic.sugarv2.dynamic_train import (
    TRACKING_FIELDS,
    collect,
    process_resources,
    summarize_episodes,
)
from supermimic.sugarv2.interaction_train import save_checkpoint
from supermimic.sugarv2.learned_dynamics_data import episodes, write_json

DEVELOPMENT_STEPS = (2_000_000, 10_000_000, 25_000_000)
MAX_PHYSICAL_STEPS = 50_000_000


def publish(path, actor, identity, stage, **state):
    save_checkpoint(
        path,
        schema=CONTRACT,
        input_contract=INPUT_CONTRACT,
        network_contract=NETWORK_CONTRACT,
        identity=identity,
        stage=stage,
        actor=actor.state_dict(),
        **state,
    )


def metrics_row(parts):
    return {
        name: dict(zip(ACTION_GROUPS, values.tolist(), strict=True))
        for name, values in zip(("action_loss", "motor_loss", "motor_mae_si"), parts, strict=True)
    }


@torch.inference_mode()
def condition_sensitivity(actor, data, device):
    history, task, command, reference = data.random_batch(
        min(data.rows, 4096), np.random.default_rng(731), device
    )[:4]
    _, latent = actor.encode(command, reference)
    motion = actor.decoder(history, task, command, latent)
    variants = {
        "permuted_command": actor.decoder(history, task, command.roll(1, 0), latent),
        "permuted_latent": actor.decoder(history, task, command, latent.roll(1, 0)),
    }
    return {
        name: {
            group: float((alternative[:, indices] - motion[:, indices]).square().mean().sqrt())
            for group, indices in ACTION_GROUPS.items()
        }
        for name, alternative in variants.items()
    }


def development_evaluation(args, scenes, actor, dynamics, selected, label):
    output = args.output / label
    output.mkdir()
    rows = physical_evaluate(scenes, actor, dynamics, selected, args.cpus, output, args.eval_steps)
    result = score(rows)
    write_json(output / "results.json", {"assist_hold": True, "score": result, "scenes": rows})
    return result


def make_development_set(args):
    return balanced_layouts(
        args.clean, "validation", args.dev_per_count, args.seed, smoke=args.smoke
    )


def init_runtime(args, paths, *, count=None, evaluation=True):
    sites = assets(args.controller)
    lane = sites.open(
        paths,
        args.output / "scene.xml",
        args.cpus,
        replicas=count,
        with_tables=False,
        evaluation=evaluation,
        seed=args.seed,
    )
    sig = lane.bank.prior_identity["control"]
    identity = identity_for(args.controller, args.dynamics, sig)
    return sites, lane, identity


def fit(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    selected = make_development_set(args)
    scenes, lane, identity = init_runtime(args, [Path(selected[0]["path"])])
    host_spec = lane.bank.execution_spec
    lane.close()
    spec = execution_on(host_spec, device)
    dynamics = load_dynamics(args.dynamics, identity["control"], spec, device)
    train = Batches(args.data, identity, "train", online=args.online)
    validation = Batches(args.data, identity, "validation")
    stage = "dagger" if args.online else "bc"
    if args.online and not args.initialize:
        raise ValueError("DAgger fit requires a prior Teacher checkpoint")
    actor = new_actor(spec, dynamics, device)
    if args.initialize:
        actor, _ = load_actor(args.initialize, spec, dynamics, identity, device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    best = None
    all_updates = 0
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        actor.train()
        sampled = updates = 0
        losses = torch.zeros(3, 4, device=device)
        for values in train.batches(args.batch, args.samples, rng, device):
            objective, parts = bc_losses(actor, values, spec)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            n = len(values[0])
            sampled += n
            updates += 1
            losses += n * parts.detach()
        all_updates += updates
        actor.eval()
        val_total = torch.zeros_like(losses)
        val_samples = 0
        with torch.no_grad():
            for values in validation.batches(
                args.batch,
                args.validation_samples,
                np.random.default_rng(args.seed),
                device,
                shuffle=False,
            ):
                _, parts = bc_losses(actor, values, spec)
                val_total += len(values[0]) * parts
                val_samples += len(values[0])
        row = {
            "epoch": epoch,
            "samples": sampled,
            "updates": updates,
            "updates_total": all_updates,
            "elapsed_s": perf_counter() - started,
            "train": metrics_row(losses / sampled),
            "validation": metrics_row(val_total / val_samples),
        }
        if args.online:
            row["correction_samples"] = train.correction_count(sampled)
            row["correction_fraction"] = row["correction_samples"] / sampled
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            selected_score = development_evaluation(
                args, scenes, actor, dynamics, selected, f"dev_{epoch:03d}"
            )
            row["dev_score"] = selected_score
            payload = {"epoch": epoch, "optimizer": optimizer.state_dict(), "metrics": row}
            publish(args.output / f"epoch_{epoch}.pt", actor, identity, stage, **payload)
            if best is None or selected_score > best:
                best = selected_score
                publish(args.output / "best.pt", actor, identity, stage, **payload)
        with (args.output / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
    publish(
        args.output / "final.pt",
        actor,
        identity,
        stage,
        epoch=epoch,
        optimizer=optimizer.state_dict(),
        metrics=row,
    )


class EpisodeStarts:
    def __init__(self, lane, reward, history, files, identity):
        self.lane, self.reward, self.history = lane, reward, history
        self.snapshots = {}
        for path in files:
            archive = torch.load(path, map_location="cpu", weights_only=True)
            if archive.get("input_contract") != INPUT_CONTRACT:
                raise ValueError("RSI snapshot has an incompatible observation history contract")
            if archive["identity"] != identity:
                raise ValueError("RSI snapshot was captured under different frozen assets")
            data = archive["data"]
            for old, reference in enumerate(archive["paths"]):
                current = lane.bank.paths.index(Path(reference))
                selected = (data["reference"] == old).nonzero(as_tuple=True)[0]
                if len(selected):
                    restored = {name: value[selected] for name, value in data.items()}
                    restored["reference"].fill_(current)
                    if current in self.snapshots:
                        previous = self.snapshots[current]
                        restored = {
                            name: torch.cat((previous[name], value))
                            for name, value in restored.items()
                        }
                    self.snapshots[current] = restored
        self.full_fraction = 0.5

    def __call__(self, rows):
        lane = self.lane
        references = lane.bank.sample(len(rows), lane.rng)
        full = torch.rand(len(rows), generator=lane.rng) < self.full_fraction
        if self.snapshots:
            real = ~full & (torch.rand(len(rows), generator=lane.rng) < 0.5)
            handles = torch.tensor(list(self.snapshots))
            references[real] = handles[
                torch.randint(len(handles), (int(real.sum()),), generator=lane.rng)
            ]
        impact = lane.bank.events[references, 0, 0]
        frames = (torch.rand(len(rows), generator=lane.rng) * (impact - 5).clamp_min(1)).long()
        frames.masked_fill_(full, 0)
        lane.reset(rows, reference=references, frame=frames, jitter=False)
        self.history.reset(rows)
        if not self.snapshots:
            return
        for handle in references[~full].unique().tolist():
            data = self.snapshots.get(handle)
            if data is None:
                continue
            target = rows[(references == handle) & ~full]
            sample = torch.randint(len(data["frame"]), (len(target),), generator=lane.rng)
            snapshot = {key: value[sample] for key, value in data.items()}
            restore(lane, target, snapshot, restart=True, history=self.history)
            restore_reward(self.reward, target, snapshot)


def ppo(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    archive = episodes(args.clean)
    selected = make_development_set(args)
    paths = [Path(row["path"]) for row in archive if row["split"] == "train"]
    original = assets(args.controller)
    config = PPOConfig(**original.metadata["ppo"])
    if args.smoke:
        config = replace(config, envs=4, rollout_steps=8, epochs=1, minibatches=2)
        paths = [
            Path(row["path"])
            for row in balanced_layouts(args.clean, "train", 1, args.seed, smoke=True)
        ]
    elif args.benchmark:
        paths = [Path(row["path"]) for row in balanced_layouts(args.clean, "train", 2, args.seed)]
    elif args.envs:
        config = replace(config, envs=args.envs)
    config.validate()
    args.output.mkdir(parents=True, exist_ok=False)
    scenes, lane, identity = init_runtime(args, paths, count=config.envs, evaluation=False)
    try:
        train_ppo(args, device, config, selected, scenes, lane, paths, identity)
    finally:
        lane.close()


def train_ppo(args, device, config, selected, scenes, lane, paths, identity):
    cfg, spec = scenes.config, lane.bank.execution_spec
    device_spec = execution_on(spec, device)
    dynamics = load_dynamics(args.dynamics, identity["control"], spec, "cpu")
    source = args.resume or args.initialize
    actor, saved = load_actor(source, spec, dynamics, identity, device)
    collector = actor if device.type == "cpu" else new_actor(spec, dynamics, "cpu")
    critic = PPOCritic().to(device)
    value_net = critic if device.type == "cpu" else PPOCritic()
    control = TeacherControl(collector, dynamics, spec, lane.count)
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=config.actor_learning_rate)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=config.critic_learning_rate)
    archive = Batches(args.data, identity, "train", online=args.online)
    validation = Batches(args.data, identity, "validation")
    rng = np.random.default_rng(args.seed)
    sampling = torch.Generator().manual_seed(args.seed + 1)
    shuffle = torch.Generator().manual_seed(args.seed + 2)
    initial_weights = {name: tensor.clone() for name, tensor in dynamics.state_dict().items()}
    steps = iteration = updates = 0
    best = None
    start_assets = {
        "bank": [str(path.resolve()) for path in paths],
        "rsi": [digest(path) for path in args.rsi],
        "auxiliary": [digest(path / "manifest.json") for path in (args.data, *args.online)],
    }
    contract = {
        "assets": start_assets,
        "config": asdict(config),
        "smoke": args.smoke,
        "episode_limit": args.episode_limit,
        "bc_weight": args.bc_weight,
        "aux_batch": args.aux_batch,
        "development": [row["reference"] for row in selected],
    }
    if args.resume:
        if saved["stage"] != "ppo" or saved["contract"] != contract:
            raise ValueError("Resume requires the same PPO and rollout assets")
        steps, iteration, updates = (
            saved[key] for key in ("steps", "iteration", "optimizer_updates")
        )
        actor_optimizer.load_state_dict(saved["actor_optimizer"])
        critic_optimizer.load_state_dict(saved["critic_optimizer"])
        critic.load_state_dict(saved["critic"])
        lane.rng.set_state(saved["lane_rng"])
        sampling.set_state(saved["sample_rng"])
        shuffle.set_state(saved["shuffle_rng"])
        rng.bit_generator.state = saved["auxiliary_rng"]
        std, best = saved["std"], saved["best_score"]
    else:
        with torch.no_grad():
            inputs = archive.random_batch(min(4096, archive.rows), rng, device)[:4]
            std = exploration_std(actor.decoder, actor(*inputs)).cpu()
    reward = PhysicalTeacherReward(lane, cfg.reward)
    starts = EpisodeStarts(lane, reward, control.history, args.rsi, identity)
    handoff = lane.verify_handoff() if args.smoke else None
    if args.resume:
        restore(lane, lane.rows, saved["physical_state"], history=control.history)
        reward.cleared.copy_(saved["reward_state"]["cleared"])
        reward.touched_basket.copy_(saved["reward_state"]["touched_basket"])
    else:
        starts(lane.rows)

    def save(name):
        if not all(
            torch.equal(value, dynamics.state_dict()[key]) for key, value in initial_weights.items()
        ):
            raise RuntimeError("Frozen Dynamics Network tensors changed")
        publish(
            args.output / name,
            actor,
            identity,
            "ppo",
            contract=contract,
            critic=critic.state_dict(),
            actor_optimizer=actor_optimizer.state_dict(),
            critic_optimizer=critic_optimizer.state_dict(),
            lane_rng=lane.rng.get_state(),
            sample_rng=sampling.get_state(),
            shuffle_rng=shuffle.get_state(),
            auxiliary_rng=rng.bit_generator.state,
            physical_state=capture(lane, lane.rows, history=control.history),
            reward_state={
                "cleared": reward.cleared.clone(),
                "touched_basket": reward.touched_basket.clone(),
            },
            steps=steps,
            iteration=iteration,
            optimizer_updates=updates,
            std=std,
            best_score=best,
        )

    def sampler(mean):
        return sample_action(mean, std, sampling)

    def auxiliary(model):
        return bc_losses(model, archive.random_batch(args.aux_batch, rng, device), device_spec)[0]

    if args.benchmark:
        collector.load_state_dict(actor.state_dict())
        value_net.load_state_dict(critic.state_dict())
        block, _, _, _, timing, _, _, _ = collect(
            lane,
            collector,
            value_net,
            config.rollout_steps,
            None,
            cfg.reward,
            ppo_sample=sampler,
            physical_reward=reward,
            full_control=control,
            reset=starts,
            episode_limit=args.episode_limit,
        )
        count = block["reward"].numel()
        result = {
            "envs": lane.count,
            "steps": count,
            "seconds": timing["collect_s"],
            "steps_per_s": count / timing["collect_s"],
            "optimizer_updates": 0,
        }
        write_json(args.output / "benchmark.json", result)
        print(json.dumps(result), flush=True)
        return

    if args.resume:
        save("resume_start.pt")
    else:
        actor.eval()
        best = development_evaluation(args, scenes, actor, dynamics, selected, "dev_initial")
        save("initial.pt")
        copyfile(args.output / "initial.pt", args.output / "best.pt")
        diagnostic = condition_sensitivity(actor, validation, device)
        write_json(args.output / "dev_initial" / "conditioning.json", diagnostic)
        print(json.dumps({"initial_dev_score": best}), flush=True)
    if handoff is not None:
        print(json.dumps({"handoff": handoff, "smoke": True}), flush=True)
    started = perf_counter()
    budget_seconds = args.max_minutes * 60 if args.max_minutes else float("inf")
    stop_reason = "physical_step_budget"
    cap = min(args.max_steps, MAX_PHYSICAL_STEPS)
    if args.smoke:
        cap = steps + config.envs * config.rollout_steps
    while cap - steps >= config.envs:
        rollout_steps = min(config.rollout_steps, (cap - steps) // config.envs)
        if config.envs * rollout_steps < config.minibatches:
            break
        if collector is not actor:
            collector.load_state_dict(actor.state_dict())
            value_net.load_state_dict(critic.state_dict())
        starts.full_fraction = 0.5 + 0.4 * min(steps / 25_000_000, 1.0)
        block, bootstrap, episodes_by_count, tracking, timing, _, _, _ = collect(
            lane,
            collector,
            value_net,
            rollout_steps,
            None,
            cfg.reward,
            ppo_sample=sampler,
            physical_reward=reward,
            full_control=control,
            reset=starts,
            episode_limit=args.episode_limit,
        )
        beta = args.bc_weight * max(0.0, 1.0 - steps / 10_000_000)
        trained = update(
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            block,
            bootstrap,
            config,
            device,
            shuffle,
            std=std,
            auxiliary=auxiliary,
            beta=beta,
            measure_auxiliary=True,
        )
        previous = steps
        steps += block["reward"].numel()
        iteration += 1
        updates += trained["optimizer_steps"]
        elapsed = perf_counter() - started
        row = {
            "steps": steps,
            "iteration": iteration,
            "optimizer_updates": updates,
            "total_seconds_since_start": elapsed,
            "sampling_steps_per_s": block["reward"].numel() / timing["collect_s"],
            "task_metrics": summarize_episodes(episodes_by_count),
            "tracking": dict(
                zip(
                    TRACKING_FIELDS,
                    (tracking[: len(TRACKING_FIELDS)] / block["reward"].numel()).tolist(),
                    strict=True,
                )
            ),
            "reward": float(block["reward"].mean()),
            "beta": beta,
            "full_start_probability": starts.full_fraction,
            "raw_std": std.tolist(),
            "timing": timing,
            **trained,
            **process_resources(),
            **gpu_utilization(device),
        }
        with (args.output / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        if iteration % 25 == 0:
            save(f"teacher_{iteration}.pt")
        physical_cap = cap - steps < config.envs or cap - steps < config.minibatches
        time_cap = elapsed >= budget_seconds
        last = physical_cap or time_cap
        if last or any(previous < mark <= steps for mark in DEVELOPMENT_STEPS):
            actor.eval()
            label = f"dev_{steps:09d}"
            current = development_evaluation(args, scenes, actor, dynamics, selected, label)
            diagnostic = condition_sensitivity(actor, validation, device)
            write_json(args.output / label / "conditioning.json", diagnostic)
            if best is None or current > tuple(best):
                best = current
                save("best.pt")
            if not last:
                save(f"step_{steps}.pt")
            print(
                json.dumps({"steps": steps, "dev_score": current, "best_dev_score": best}),
                flush=True,
            )
            actor.train()
        if last:
            if time_cap and not physical_cap:
                stop_reason = "wall_clock_budget"
            break
    save("final.pt")
    write_json(
        args.output / "summary.json",
        {
            "steps": steps,
            "iterations": iteration,
            "optimizer_updates": updates,
            "elapsed_s": perf_counter() - started,
            "best_dev_score": best,
            "max_minutes": args.max_minutes,
            "max_steps": cap,
            "stop_reason": stop_reason,
        },
    )
