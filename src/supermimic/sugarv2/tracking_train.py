"""Real-physics policy and forward compensation alternation."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.sugarv2.command_latent import ACTION_GROUPS, INPUT_CONTRACT, TeacherControl
from supermimic.sugarv2.command_latent_data import (
    assets, digest, execution_on, identity_for, load_actor, motion_supervision_scale, new_actor,
)
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate, restore, restore_reward, score
from supermimic.sugarv2.dynamic_ppo import PPOConfig, PPOCritic, sample_action
from supermimic.sugarv2.dynamic_train import collect, process_resources
from supermimic.sugarv2.learned_dynamics import DynamicsNetwork
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_rollout import Demonstrations
from supermimic.sugarv2.tracking_checkpoint import (
    TrackingCheckpoints, capture_rng, policy_pair, read_checkpoint, restore_rng,
)
from supermimic.sugarv2.tracking_dynamics import (
    ActualStateLabels, DynamicsReplay, DynamicsUpdate, HistoricalReplay, supervised_loss, update_dynamics,
)
from supermimic.sugarv2.tracking_ppo import KLConfig, calibrate_exploration, update_tracking
from supermimic.sugarv2.tracking_rollout import TrackingObserver, TrackingReward, expert_target
from supermimic.sugarv2.tracking_rsi import DifficultStarts, Recoverability, RecoveryConfig, Workspace, snapshot


MILESTONES = (10_000_000, 25_000_000, 50_000_000)


def load_snapshot_pool(path, identity, starts, *, subset=False, historical_motor=False):
    def check(provenance):
        if historical_motor:
            # Snapshots preserve observed Motor23, including historical feedforward.
            return all(provenance.get(key) == identity[key] for key in ("controller", "control"))
        return provenance == identity

    if path.is_dir():
        manifest = json.loads((path / "manifest.json").read_text())
        if not check(manifest["identity"]):
            raise ValueError("RSI manifest requires matching dynamics and Controller")
        paths = [path / name for name in manifest["snapshot_chunks"]]
    else:
        paths = [path]
    indices = {str(path): i for i, path in enumerate(starts.lane.bank.paths)}
    fingerprints = []
    for file in paths:
        saved = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        if saved["input_contract"] != INPUT_CONTRACT or not check(saved["identity"]):
            raise ValueError("RSI snapshots require matching dynamics, Controller and observation contracts")
        data = saved["data"]
        locations = [str(Path(path).resolve()) for path in saved["paths"]]
        handles = torch.tensor([indices.get(path, -1) if subset else indices[path] for path in locations])
        data["reference"] = handles[data["reference"]]
        phase = saved["phase"]
        if subset:
            valid = data["reference"] >= 0
            data = {name: tensor[valid] for name, tensor in data.items()}
            phase = phase[valid]
        if len(phase):
            starts.add(data, phase, old=True)
        fingerprints.append((str(file.resolve()), digest(file)))
    if not starts.pool:
        raise ValueError("Expected at least one training-layout RSI snapshot")
    return fingerprints


def same_state(module, weights):
    return all(torch.equal(value, weights[name]) for name, value in module.state_dict().items())


def paired_summary(rows):
    return {
        "scenes": len(rows),
        "falls": sum(row["falls"] for row in rows),
        "drops": sum(row.get("drops", 0) for row in rows),
        "lifts": sum(row["first_lift"] for row in rows),
        "success": sum(row["success"] for row in rows),
        "tcp_rmse": float(np.mean([row["tracking"]["tcp_m"] for row in rows])),
        "xy_rmse": float(np.mean([row["early_tracking"]["5"][0] for row in rows])),
        "leg_rmse": float(np.mean([row["early_tracking"]["5"][4] for row in rows])),
        "arm_rmse": float(np.mean([row["early_tracking"]["5"][5] for row in rows])),
    }


def motion_imitation_loss(motion, target):
    error = (motion - target) / motion_supervision_scale(motion)
    component = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
    return torch.stack([component[..., channels].mean() for channels in ACTION_GROUPS.values()]).mean()


def imitation_objective(observer, expert, bank, device):
    if not observer.supervision:
        return None
    condition, inputs = (tuple(torch.cat(parts) for parts in zip(*chunks, strict=True))
                         for chunks in zip(*observer.supervision, strict=True))
    with torch.no_grad():
        target = expert_target(expert, bank, *inputs)
        valid = target.isfinite().all(-1)
    if not valid.any():
        return None
    target = target[valid].to(device)
    tensor = [value[valid].to(device) for value in condition]

    def objective(actor):
        return motion_imitation_loss(actor.decoder.motion(actor(*tensor)), target)

    return objective


def train_tracking(args):
    prepared_started = perf_counter()
    device = torch.device(args.device)
    restored = read_checkpoint(args.resume) if args.resume else None
    original = assets(args.controller)
    rows = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    development = balanced_layouts(args.clean, "validation", 1, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    lane = original.open([Path(row["path"]) for row in rows], args.output / "scene.xml",
                         args.cpus, replicas=args.envs, with_tables=False, evaluation=False, seed=args.seed)
    try:
        run_blocks(args, device, original, lane, development, rows, restored, prepared_started)
    finally:
        lane.close()


def training_stop_reason(args, completed, steps, elapsed):
    if args.max_steps is not None and steps + args.envs * args.rollout_steps > args.max_steps:
        return "step_budget"
    if args.blocks is not None and completed >= args.blocks:
        return "block_budget"
    if elapsed >= 60 * args.max_minutes:
        return "wall_clock_budget"
    return None


def run_blocks(args, device, original, lane, development, catalog, restored, prepared_started):
    spec = lane.bank.execution_spec
    device_spec = execution_on(spec, device)
    control_id = lane.bank.prior_identity["control"]
    identity = identity_for(args.controller, args.dynamics, control_id)
    dynamics_cpu, metadata = DynamicsNetwork.load(args.dynamics, "cpu", kp=spec.kp)
    if metadata["data"]["control"] != control_id or dynamics_cpu.frames != 1:
        raise ValueError("Expected the verified single-frame Dynamics checkpoint")
    dynamics = copy.deepcopy(dynamics_cpu).to(device)
    dynamics_optimizer = torch.optim.AdamW(dynamics.parameters(), lr=args.dynamics_lr)
    if args.initialize:
        actor, _ = load_actor(args.initialize, spec, dynamics, identity, device)
    else:
        actor = new_actor(spec, dynamics, device)
    critic = PPOCritic().to(device)
    actor_cpu, critic_cpu = copy.deepcopy(actor).cpu(), copy.deepcopy(critic).cpu()
    control = TeacherControl(actor_cpu, dynamics_cpu, spec, lane.count)
    reward = TrackingReward(lane, original.config.reward, args.velocity_weights, args.velocity_sigmas)
    config = replace(PPOConfig(**original.metadata["ppo"]), envs=args.envs, rollout_steps=args.rollout_steps,
                     epochs=args.epochs, minibatches=args.minibatches, actor_learning_rate=args.actor_lr)
    config.validate()
    kl = KLConfig(args.target_kl, args.hard_kl)
    dyn_cfg = DynamicsUpdate(args.dynamics_batch, args.dynamics_updates, args.online_fraction)
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=config.actor_learning_rate)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=config.critic_learning_rate)
    starts = DifficultStarts(lane, control.history, reward, args.rsi)
    starts.recovery = Recoverability(lane.count, Workspace(lane.model, lane.tcp_offset.numpy()), RecoveryConfig())
    seed_identity = load_snapshot_pool(args.snapshots, identity, starts)
    samplers = [torch.Generator().manual_seed(args.seed + i) for i in range(1, 5)]
    sample_rng, shuffle, state_rng, explore_rng = samplers
    expert = Demonstrations(args.controller, "cpu") if args.aux_weight else None
    annotator = replay = historical_baseline = None
    if not args.fixed_dynamics:
        history_labels = HistoricalReplay(args.labels, args.output.parent / "label_mmap", control_id)
        replay = DynamicsReplay(history_labels, args.replay_capacity, args.seed + 4)
        annotator = ActualStateLabels(lane.model, lane.bank)
    config_args = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    contract = {k: v for k, v in config_args.items() if k not in (
        "output", "resume", "initialize", "blocks", "max_minutes", "max_steps", "checkpoint_every",
    )}
    contract.update({
        "identity": identity, "seed_identity": seed_identity,
        "training_references": [(row["reference"], row["layout"], row["path"]) for row in catalog],
        "development_references": [row["reference"] for row in development],
        "catalog_sha256": digest(args.clean / "episodes.jsonl"),
        "reference_files": [(digest(Path(row["path"]) / "record.json"),
                             digest(Path(row["path"]) / "episode.npz"))
                            for row in (*catalog, *development)],
    })
    if replay is not None:
        contract["history_manifest"] = {name: digest(args.labels / name) for name in ("manifest.json", "shards.json")}
    observer = TrackingObserver(lane, control, reward, starts, starts.recovery, args.rollout_steps,
                                0, 0, state_rng, args.early_termination)
    models = {"actor": actor, "critic": critic, "dynamics": dynamics}
    optimizers = {"actor": actor_optimizer, "critic": critic_optimizer, "dynamics": dynamics_optimizer}
    completed, steps, versions = 0, 0, 0
    spent = 0.
    best_pair = best_score = None
    if restored is not None:
        if restored["contract"] != contract:
            raise ValueError("Resume requires the same training configuration and input assets")
        for name, model in models.items():
            model.load_state_dict(restored["models"][name])
            optimizers[name].load_state_dict(restored["optimizers"][name])
        physical = restored["physical"]
        restore(lane, lane.rows, physical, history=control.history)
        restore_reward(reward, lane.rows, physical)
        lane.controls.copy_(physical["controls"])
        lane.io.write_control(lane.controls)
        starts.load_state_dict(restored["starts"])
        observer.load_state_dict(restored["observer"])
        if replay is not None:
            replay.load_state_dict(restored["replay"])
        historical_baseline = restored["historical_baseline"]
        std, exploration = restored["std"], restored["exploration"]
        completed, steps, versions = (restored[name] for name in ("blocks", "steps", "dynamics_version"))
        spent, best_score, best_pair = (restored[name] for name in ("elapsed_s", "best_score", "best_pair"))
        restore_rng(restored["rng"], lane, samplers, device)
        del restored
    else:
        starts.refresh_distribution()
        starts(lane.rows)
        state = lane.state()
        history = control.history.capture(lane.rows)
        condition = control.condition(lane.bank, state, lane.last, lane.reference, lane.frame, lane.gate)
        std, exploration = calibrate_exploration(
            actor_cpu, tuple(x[:512] for x in condition), control.feedforward(state[:512]), spec, explore_rng,
        )
        control.history.restore(lane.rows, history)
        if replay is not None:
            with torch.no_grad():
                historical_baseline = float(supervised_loss(dynamics, replay.history_val, device))
        # Synchronize contact history with the initial reset.
        observer.last_support.copy_(lane.wheel_ground_contacts)
    preparation_s = perf_counter() - prepared_started
    checkpoints = TrackingCheckpoints(args.output)
    all_started = perf_counter()
    elapsed = lambda: spent + perf_counter() - all_started
    if best_pair is not None:
        checkpoints.best(best_pair)
    write_json(args.output / "configuration.json", {
        "args": config_args, "preparation_s": preparation_s,
        "std": std.tolist(), "calibrated_executed_rms_si": exploration.tolist(),
        "historical_baseline": historical_baseline,
        "training_references": catalog,
    })
    last_saved = None

    def save():
        current = policy_pair(actor, dynamics, identity, metadata, completed, steps, versions)
        return checkpoints.save(completed, {
            "contract": contract, "configuration": config_args, "elapsed_s": elapsed(),
            "blocks": completed, "steps": steps, "dynamics_version": versions,
            "models": {key: model.state_dict() for key, model in models.items()},
            "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
            "std": std, "exploration": exploration, "rng": capture_rng(lane, samplers, device),
            "starts": starts.state_dict(), "observer": observer.state_dict(),
            "physical": snapshot(lane, control.history, reward, lane.rows) | {"controls": lane.controls},
            "replay": replay.state_dict() if replay is not None else None, "historical_baseline": historical_baseline,
            "best_score": best_score, "best_pair": best_pair,
        }, current, elapsed)

    def stop_reason():
        return training_stop_reason(args, completed, steps, elapsed())

    while not stop_reason():
        step = completed
        started = perf_counter()
        version = versions
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        actor_cpu.load_state_dict(actor.state_dict())
        critic_cpu.load_state_dict(critic.state_dict())
        dynamics_cpu.load_state_dict(dynamics.state_dict())
        frozen_dynamics = copy.deepcopy(dynamics.state_dict())
        if any(p.requires_grad for p in dynamics.parameters()):
            raise RuntimeError("Dynamics must be frozen while producing PPO data")
        means = []

        def sampler(mean):
            means.append(mean)
            return sample_action(mean, std, sample_rng)

        observer.begin(args.label_count if annotator else 0, args.aux_samples if expert else 0)
        reset_baseline = starts.reset_seconds
        block, bootstrap, _, _, timing, *_ = collect(
            lane, actor_cpu, critic_cpu, args.rollout_steps, None, original.config.reward,
            ppo_sample=sampler, physical_reward=reward, full_control=control,
            reset=starts, episode_limit=args.episode_limit, tracking_observer=observer,
        )
        if version != versions:
            raise RuntimeError("Dynamics changed during on-policy collection")
        ppo_started = perf_counter()
        auxiliary = imitation_objective(observer, expert, lane.bank, device) if expert else None
        trained = update_tracking(actor, critic, actor_optimizer, critic_optimizer, block, bootstrap,
                                  config, kl, device, shuffle, std=std, old_mean=torch.stack(means),
                                  auxiliary=auxiliary, beta=args.aux_weight)
        ppo_sec = perf_counter() - ppo_started
        if not same_state(dynamics, frozen_dynamics):
            raise RuntimeError("PPO changed the frozen Dynamics model")
        frozen_actor = copy.deepcopy(actor.state_dict())
        actor.requires_grad_(False)
        qp_sec = dynamics_sec = 0.
        label_metrics = dynamics_metrics = None
        if annotator is not None:
            qp_started = perf_counter()
            samples, label_metrics = annotator.annotate(observer.states)
            replay.add(samples)
            qp_sec = perf_counter() - qp_started
            if samples:
                selected = samples[:1024]
                probe = tuple(torch.stack([row[field] for row in selected]) for field in ("obs", "motion"))
                dynamics_started = perf_counter()
                paired = None
                if (step + 1) % args.paired_every == 0:
                    checks = []

                    def paired(model):
                        path = args.output / f"probe_{step+1:03d}_{len(checks)}"
                        path.mkdir()
                        evaluation = physical_evaluate(original, actor, model, development, args.cpus,
                                                       path, args.paired_steps)
                        result = paired_summary(evaluation)
                        checks.append(result)
                        write_json(path / "results.json", evaluation)
                        return result

                dynamics_metrics = update_dynamics(dynamics, dynamics_optimizer, replay, probe,
                                                   device_spec, dyn_cfg, device, paired,
                                                   historical_baseline=historical_baseline)
                dynamics_sec = perf_counter() - dynamics_started
                versions += int(dynamics_metrics["accepted"])
        if not same_state(actor, frozen_actor):
            raise RuntimeError("Dynamics supervision changed the frozen Teacher")
        actor.requires_grad_(True)
        starts.refresh_distribution()
        count = block["reward"].numel()
        previous_steps = steps
        steps += count
        completed += 1
        evaluation = None
        due = previous_steps // args.eval_every_steps != steps // args.eval_every_steps
        if elapsed() < args.max_minutes * 60 and (due or (stop_reason() and best_score is None)):
            path = args.output / f"development_{steps:012d}"
            path.mkdir()
            scenes = physical_evaluate(
                original, actor, dynamics, development, args.cpus, path, args.development_steps,
            )
            # Extend the existing task ordering with drops before the tracking tie-breaker.
            task_score = score(scenes)
            actual_score = (*task_score[:-1], -sum(row["drops"] for row in scenes), task_score[-1])
            evaluation = paired_summary(scenes) | {"score": actual_score}
            write_json(path / "results.json", {"scenes": scenes, **evaluation})
            if best_score is None or actual_score > tuple(best_score):
                best_score = actual_score
                best_pair = policy_pair(actor, dynamics, identity, metadata, completed, steps, versions)
                for module, key in (("teacher", "actor"), ("dynamics", "state")):
                    best_pair[module][key] = {
                        name: value.detach().to("cpu", copy=True) for name, value in best_pair[module][key].items()
                    }
                checkpoints.best(best_pair)
        for mark in MILESTONES:
            if previous_steps < mark <= steps:
                checkpoints.milestone(mark, policy_pair(actor, dynamics, identity, metadata, completed, steps, versions))
        if completed % args.checkpoint_every == 0 or stop_reason():
            last_saved = save()
        row = {
            "block": completed, "steps": steps, "reward": float(block["reward"].mean()),
            "elapsed_s": elapsed(), "development": evaluation,
            "ppo": trained, "dynamics_behavior_version": version, "dynamics_next_version": versions,
            "labels": label_metrics, "dynamics_update": dynamics_metrics, "rollout": observer.report(),
            "timing": {"collect_s": timing["collect_s"], "physics_s": timing["physics_s"],
                       "ppo_s": ppo_sec, "qp_s": qp_sec, "dynamics_s": dynamics_sec,
                       "reset_s": starts.reset_seconds - reset_baseline, "block_s": perf_counter() - started},
            "sampling_steps_s": count / timing["collect_s"], **process_resources(),
            "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.,
            "executed_exploration": timing["motion_actions"], "reward_terms": timing["reward_components"],
            "task_events": timing["physical_events"], "auxiliary_labels": sum(len(x[0][0]) for x in observer.supervision),
            "frozen_dynamics_during_ppo": True, "frozen_actor_during_dynamics": True,
        }
        with (args.output / "training.jsonl").open("a") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps({key: row[key] for key in ("block", "steps", "reward", "timing") } |
                         {"kl": trained["kl"], "accepted": trained["accepted"], "rejected": trained["rejected"],
                          "labels_valid": None if label_metrics is None else label_metrics["valid"],
                          "dynamics_version": versions}, allow_nan=False), flush=True)
        del block, means
    if last_saved is None or last_saved.name != f"block_{completed:08d}":
        last_saved = save()
    checkpoints.alias(args.output, "final", last_saved.relative_to(args.output))
    for file in ("teacher.pt", "dynamics.pt"):
        (args.output / file).symlink_to(Path("final") / file)
    result = starts.report()
    layout_by_reference = {row["reference"]: row["layout"] for row in catalog}
    for row in result["bins"]:
        row["layout"] = layout_by_reference[row["reference"]]
    write_json(args.output / "difficulty.json", result)
    write_json(args.output / "summary.json", {
        "steps": steps, "blocks": completed, "stop_reason": stop_reason(), "preparation_s": preparation_s,
        "dynamics_updates": versions, "elapsed_s": elapsed(),
        "snapshots": sum(map(len, starts.pool.values())),
        "actor": str(args.output / "final/teacher.pt"), "dynamics": str(args.output / "final/dynamics.pt"),
    })
