"""Real-rollout PPO for the M1 fixed-prior Teacher."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter, process_time

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from supermimic.sugarv2.ball_teacher import GOAL_SIZE, WHEELS
from supermimic.sugarv2.control import advantages
from supermimic.sugarv2.dynamic_actions import (
    incompatibility, install_limits, motor_coordinates, observation_coordinates, residual_action_definition,
)
from supermimic.sugarv2.dynamic_control import FIXED_PRIOR_RESIDUAL
from supermimic.sugarv2.dynamic_curriculum import DynamicCurriculum
from supermimic.sugarv2.dynamic_learning import TrainingConfig
from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward
from supermimic.sugarv2.dynamic_reference import (
    CONTEXT_SIZE, CRITIC_TASK_FEATURES, CommandTeacher, MotionBank, Reference,
)
from supermimic.sugarv2.dynamic_train import (
    PPO_SCHEMA, checkpoint, collect, from_index, policy_contract, require_unique_reference_ids,
    process_resources, summarize_episodes, verify_mastery,
)
from supermimic.sugarv2.dynamic_unilab import BallCollectionLane
from supermimic.sugarv2.interaction_train import save_checkpoint
from supermimic.world_model.dynamics import MLP


@dataclass(frozen=True)
class PPOConfig:
    envs: int = 1024
    rollout_steps: int = 64
    epochs: int = 3
    minibatches: int = 8
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    actor_learning_rate: float = 8e-5
    critic_learning_rate: float = 3e-4
    value_weight: float = .04
    entropy_weight: float = 0.
    gradient_clip: float = 1.
    std: tuple = (.085, .11, .09, .14)

    def validate(self):
        sizes = self.envs, self.rollout_steps, self.epochs, self.minibatches
        positive = self.actor_learning_rate, self.critic_learning_rate, self.value_weight, self.gradient_clip, *self.std
        if (any(type(n) is not int or n <= 0 for n in sizes)
                or self.envs * self.rollout_steps < self.minibatches
                or len(self.std) != 4 or any(not isfinite(n) or n <= 0 for n in positive)
                or not 0 < self.gamma < 1 or not 0 <= self.gae_lambda <= 1 or not 0 < self.clip < 1
                or not isfinite(self.entropy_weight) or self.entropy_weight < 0):
            raise ValueError("Invalid PPO configuration")

    def exploration(self, device):
        leg, wheel, arm, jaw = self.std
        std = torch.tensor([leg] * 16 + [arm] * 6 + [jaw], device=device)
        std[list(WHEELS)] = wheel
        return std


class PPOCritic(MLP):
    task_conditioned = True

    def __init__(self):
        super().__init__(CONTEXT_SIZE + GOAL_SIZE + CRITIC_TASK_FEATURES, (256, 128), 1)


def sample_action(mean, std, generator):
    distribution = torch.distributions.Normal(mean, std)
    raw = mean + std * torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    return raw, distribution.log_prob(raw).sum(-1)


def update(actor, critic, actor_opt, critic_opt, block, bootstrap, config, device, shuffle,
           *, std=None, auxiliary=None, beta=0., measure_auxiliary=False):
    reward = block["reward"]
    if "truncation_value" in block:
        reward = reward + config.gamma * block["truncation_value"]
    gain = advantages(reward, block["value"], block["done"], bootstrap, config.gamma, config.gae_lambda)
    target = (gain + block["value"]).flatten().detach().to(device)
    gain = gain.flatten().detach().to(device)
    gain = (gain - gain.mean()) / gain.std(unbiased=False).clamp_min(1e-6)
    *condition, critic_input, raw, logp = (x.flatten(0, 1).to(device) for x in block["ppo"])
    std = config.exploration(device) if std is None else std.to(device)
    with torch.no_grad():
        errors = []
        for ids in torch.arange(len(raw), device=device).split(8192):
            mean = actor(*(value[ids] for value in condition))
            initial_logp = torch.distributions.Normal(mean, std).log_prob(raw[ids]).sum(-1)
            errors.append((initial_logp - logp[ids]).abs().max())
        initial_error = float(torch.stack(errors).max())
    if not isfinite(initial_error) or initial_error > .002 or not torch.isfinite(target).all():
        raise ValueError(f"Invalid PPO rollout likelihood or return (logp error {initial_error:g})")
    metrics, module_norms = [], []
    auxiliary_norms = {}
    for _ in range(config.epochs):
        order = torch.randperm(len(target), generator=shuffle).to(device)
        for rows in order.tensor_split(config.minibatches):
            policy = torch.distributions.Normal(actor(*(x[rows] for x in condition)), std)
            difference = policy.log_prob(raw[rows]).sum(-1) - logp[rows]
            log_ratio = difference.clamp(-12., 12.)
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1. - config.clip, 1. + config.clip)
            entropy = policy.entropy().sum(-1).mean()
            policy_loss = -torch.minimum(ratio * gain[rows], clipped * gain[rows]).mean()
            value_loss = F.mse_loss(critic(critic_input[rows]).squeeze(-1), target[rows])
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            bc_loss = policy_loss.new_zeros(()) if auxiliary is None or not beta else auxiliary(actor)
            if measure_auxiliary and beta and auxiliary is not None and not metrics:
                params = tuple(actor.parameters())
                for name, objective in (("ppo_policy_grad_norm", policy_loss),
                                        ("weighted_bc_grad_norm", beta * bc_loss)):
                    gradients = torch.autograd.grad(objective, params, retain_graph=True)
                    auxiliary_norms[name] = float(torch.stack([grad.norm() for grad in gradients]).norm())
            (policy_loss - config.entropy_weight * entropy + beta * bc_loss).backward()
            (config.value_weight * value_loss).backward()
            if hasattr(actor, "decoder"):
                module_norms.append(torch.stack([
                    torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in module.parameters()]))
                    for module in (actor.encoder, actor.decoder)
                ]))
            actor_norm = nn.utils.clip_grad_norm_(actor.parameters(), config.gradient_clip, error_if_nonfinite=True)
            critic_norm = nn.utils.clip_grad_norm_(critic.parameters(), config.gradient_clip, error_if_nonfinite=True)
            actor_opt.step()
            critic_opt.step()
            with torch.no_grad():
                clip_fraction = ((ratio - 1.).abs() > config.clip).float().mean()
                approx_kl = (log_ratio.expm1() - log_ratio).mean()
                metrics.append(torch.stack((policy_loss.detach(), value_loss.detach(), actor_norm, critic_norm,
                                            clip_fraction, approx_kl, bc_loss.detach())))
    names = ("policy_loss", "value_loss", "actor_grad_norm", "critic_grad_norm", "clip_fraction", "approx_kl",
             "bc_auxiliary_loss")
    result = dict(zip(names, torch.stack(metrics).mean(0).tolist(), strict=True),
                  optimizer_steps=len(metrics), initial_logp_max_error=initial_error,
                  mean_return=float(target.mean()))
    if module_norms:
        result.update(zip(("encoder_grad_norm", "decoder_grad_norm"),
                          torch.stack(module_norms).mean(0).tolist(), strict=True))
    result.update(auxiliary_norms)
    return result


def admit_online(pool, bank, curriculum, drives, iteration, output):
    from tools.ball_collection.batch_generate import atomic_json

    for generated in pool.poll():
        if not generated["accepted"] or len(bank.ids) >= curriculum.capacity:
            continue
        try:
            ref = Reference.load(pool.directory / generated["id"])
            reason = incompatibility(ref, drives) or bank.basket_incompatibility(ref)
            if reason is not None:
                raise ValueError(reason)
            if (ref.record["id"] in curriculum.stats or any(
                    ref.record.get("layout_hash") == entry.layout_hash
                    for entry in curriculum.stats.values() if entry.layout_hash is not None)):
                raise ValueError("duplicate ID or layout")
            bank.add([ref])
        except (KeyError, ValueError, OSError) as exc:
            with (output / "admission_rejections.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(reference=generated["id"], reason=str(exc))) + "\n")
            continue
        curriculum.admit([ref.record], iteration)
        curriculum.disk_bytes[ref.record["id"]] = curriculum.reference_bytes(ref.path)
    active = [path.name for path in bank.paths if path.parent == pool.directory.resolve()]
    atomic_json(pool.directory / "index.json", active)
    pool.fill(curriculum.capacity - len(bank.ids), count=curriculum.generation_count(bank))


def archive_reference(path, archive):
    """Retain immutable source files independently of an active Bank handle."""
    target = archive / path.name
    if not target.is_dir():
        temporary = target.with_name(f".{target.name}.tmp")
        temporary.mkdir(parents=True)
        try:
            for name in ("episode.npz", "record.json", "scene.json", "events.json"):
                try:
                    os.link(path / name, temporary / name)
                except OSError:
                    shutil.copyfile(path / name, temporary / name)
            temporary.rename(target)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return str(target.resolve())


def gpu_utilization(device):
    if device.type != "cuda" or not shutil.which("nvidia-smi"):
        return {}
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=2,
        )
        return {"gpu_devices": [
            dict(utilization_pct=int(util), used_mib=int(mem))
            for util, mem in (line.split(",") for line in query.stdout.splitlines())
        ]}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def train(args):
    from tools.ball_collection.dynamic_bank import MULTIBALL_CONFIG, WorkerPool, count_probabilities, read_config

    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    saved = checkpoint(args.resume) if args.resume else None
    if saved is not None and saved["schema"] != PPO_SCHEMA:
        raise ValueError("Resume requires the fixed-prior PPO checkpoint schema")
    origin = saved["metadata"] if saved else checkpoint(args.bank_from_checkpoint, metadata_only=True)
    if saved:
        cfg = TrainingConfig.from_dict(origin["learning_config"])
        ppo = PPOConfig(**origin["ppo"])
        if not origin["assist_hold"] or origin["policy_contract"] != policy_contract(cfg):
            raise ValueError("PPO checkpoint action or reward contract has changed")
    else:
        raw = yaml.safe_load(args.learning_config.read_text())
        ppo = PPOConfig(**raw.pop("ppo", {}))
        cfg = TrainingConfig.from_dict(raw)
    if args.table is not None:
        cfg = replace(cfg, dynamics_prior=replace(cfg.dynamics_prior, source=args.table))
    cache_dir = args.prior_cache_dir or cfg.dynamics_prior.cache_dir
    if cache_dir is not None:
        cfg = replace(cfg, dynamics_prior=replace(cfg.dynamics_prior, cache_dir=str(Path(cache_dir).resolve())))
    if args.envs is not None:
        ppo = replace(ppo, envs=args.envs)
    if args.smoke and not saved:
        ppo = replace(ppo, envs=4, rollout_steps=8, epochs=1, minibatches=2)
    if args.smoke and args.resume and (ppo.envs * ppo.rollout_steps > 32 or ppo.epochs * ppo.minibatches > 2):
        raise ValueError("Smoke resume requires a small smoke checkpoint")
    ppo.validate()
    cfg.validate(max(ppo.envs, cfg.learning.validation_envs + 1), 1, device)
    if cfg.action.mode != FIXED_PRIOR_RESIDUAL:
        raise ValueError("PPO requires fixed_prior_residual")
    if args.online_workers and not cfg.motion_bank.dynamic_replacement:
        raise ValueError("Online workers require dynamic Motion Bank replacement")
    drives = residual_action_definition(origin["action_definition"])
    scene = Path(origin["source_scene"])
    paths = [Path(path) for path in origin["references"]] if not args.bank else [
        path for index in args.bank for path in from_index(index)]
    refs = [Reference.load(path) for path in paths]
    require_unique_reference_ids(refs)
    if saved:
        active_handles = {ref.record["id"]: i for i, ref in enumerate(refs)}
        if list(active_handles) != origin["reference_ids"] or active_handles != origin["dynamic_bank"]["active_handles"]:
            raise ValueError("PPO checkpoint reference handles have changed")
    for ref in refs:
        if reason := incompatibility(ref, drives):
            raise ValueError(f"{ref.path}: {reason}")
    bank_config = Path(origin["bank_config"]) if saved else (args.bank_config or MULTIBALL_CONFIG)
    probabilities = count_probabilities(read_config(bank_config)).tolist()
    capacity = args.bank_capacity or (origin["dynamic_bank"]["capacity"] if saved else len(refs))
    if capacity < len(refs) or (saved and capacity != origin["dynamic_bank"]["capacity"]):
        raise ValueError("PPO bank capacity must cover its references and match on resume")
    bank = MotionBank(refs, *observation_coordinates(drives), "cpu", probabilities,
                      assist_hold=True, action=cfg.action, task=cfg.task, prior_source=cfg.dynamics_prior.source,
                      prior_cache_dir=cfg.dynamics_prior.cache_dir)
    if not args.smoke and any(weight > 0 and len(group) == 0 for weight, group in zip(probabilities, bank.classes)):
        raise ValueError("PPO mainline requires all configured task counts")
    bank.set_action_bounds(drives)
    rng, sample_rng, shuffle_rng = (torch.Generator().manual_seed(args.seed + i) for i in range(3))
    if saved:
        for generator, state in zip((rng, sample_rng, shuffle_rng), saved["rng_states"], strict=True):
            generator.set_state(state)
    actor = CommandTeacher(zero_residual=True).to(device)
    collector = actor if device.type == "cpu" else CommandTeacher().eval()
    critic = PPOCritic().to(device)
    value_net = critic if device.type == "cpu" else PPOCritic().eval()
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=ppo.actor_learning_rate)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=ppo.critic_learning_rate)
    if saved:
        for obj, key in [(actor, "teacher"), (critic, "critic"), (actor_opt, "actor_optimizer"),
                         (critic_opt, "critic_optimizer")]:
            obj.load_state_dict(saved[key])
    args.output.mkdir(parents=True, exist_ok=False)
    action_version = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    lane = BallCollectionLane(bank, scene, args.output / "scene.xml", ppo.envs, args.cpu_ids,
                              *motor_coordinates(drives), rng, wheel_contacts=True)
    pool = None
    try:
        cache_start = perf_counter()
        bank.attach_fixed_tables(lane.model, drives)
        prior_load_s = perf_counter() - cache_start
        if saved and origin["prior_identity"] != bank.prior_identity:
            raise ValueError("PPO checkpoint prior data or model differs")
        bank.dynamics_tables.allow_compute = True  # For newly generated references only.
        install_limits(lane, drives)
        reward = PhysicalTeacherReward(lane, cfg.reward)
        curriculum = DynamicCurriculum(bank, capacity, origin["dynamic_bank"] if saved else None)
        iteration = saved["iteration"] if saved else 0
        steps = saved["steps"] if saved else 0
        optimizer_steps = saved["optimizer_steps"] if saved else 0
        next_seed = max(args.online_seed, max(ref.record["seed"] for ref in refs) + 1,
                        origin.get("next_seed", 0))
        lane.reset(lane.rows)
        if args.smoke:
            reset_checks = lane.verify_reset()
            handoff_checks = lane.verify_handoff()
            lane.reset(lane.rows)
            state = lane.state()
            with torch.no_grad():
                clip, frame, gate = lane.reference, lane.frame, lane.gate
                nominal = bank.execute(torch.zeros(ppo.envs, 23), clip, frame, gate=gate, state=state)
                logits = actor(*(x.to(device) for x in bank.condition(state, lane.last, clip, frame, gate))).cpu()
                deterministic = bank.execute(logits, clip, frame, gate=gate, state=state)
                zero_error = float((deterministic - nominal).abs().max())
            if not saved and zero_error != 0.:
                raise ValueError("Fresh PPO does not match nominal execution")
            print(json.dumps(dict(reset=reset_checks, handoff=handoff_checks, motor23_max_error=zero_error)),
                  flush=True)
        del refs

        elapsed_before = saved.get("training_elapsed_s", 0.) if saved else 0.
        elapsed = elapsed_before
        archived = {}
        if saved and saved.get("reference_archive"):
            archived.update(zip(origin["reference_ids"], origin["references"], strict=True))

        def save(name):
            active = [(key, i) for key, i in bank.ids.items() if key not in bank.retiring]
            prior = dict(control=bank.prior_identity["control"],
                         entries=[bank.prior_identity["entries"][i] for _, i in active])
            for key, i in active:
                if key not in archived:
                    archived[key] = archive_reference(bank.paths[i], args.output / "references")
            metadata = dict(
                source_scene=str(scene), action_definition=drives, assist_hold=True,
                learning_config=asdict(cfg), ppo=asdict(ppo), policy_contract=policy_contract(cfg),
                prior_identity=prior, bank_config=str(bank_config), next_seed=next_seed,
                references=[archived[key] for key, _ in active], reference_ids=[key for key, _ in active],
                dynamic_bank=curriculum.snapshot(bank),
            )
            save_checkpoint(args.output / name, schema=PPO_SCHEMA, teacher=actor.state_dict(),
                            critic=critic.state_dict(), actor_optimizer=actor_opt.state_dict(),
                            critic_optimizer=critic_opt.state_dict(), metadata=metadata,
                            rng_states=[g.get_state() for g in (rng, sample_rng, shuffle_rng)],
                            steps=steps, iteration=iteration, optimizer_steps=optimizer_steps,
                            training_elapsed_s=elapsed, reference_archive=True, git_commit=action_version)

        def publish(name):
            if not (args.output / name).exists():
                save(name)
            alias = args.output / ".teacher.link"
            os.link(args.output / name, alias)
            alias.replace(args.output / "teacher.pt")

        if not saved:
            publish("initial.pt")
        if args.online_workers:
            pool = WorkerPool(args.output / "online", bank_config, args.online_workers, next_seed,
                              attempts=args.online_attempts, cpu_ids=args.worker_cpus, managed=True)
        sample_std = ppo.exploration("cpu")

        def sampler(mean):
            return sample_action(mean, sample_std, sample_rng)

        initial_stats_count = len(curriculum.stats)
        initial_fallbacks = sum("fallback_from" in item for item in bank.prior_identity["entries"])
        start_time = datetime.now().astimezone()
        stop_time = start_time + timedelta(minutes=args.minutes) if args.minutes else None
        run = dict(
            event="training_started", started_at=start_time.isoformat(),
            deadline=stop_time.isoformat() if stop_time else None, minutes=args.minutes,
            git_commit=action_version, ppo=asdict(ppo), policy_contract=policy_contract(cfg),
            online_workers=args.online_workers, prior_cache_load_s=prior_load_s,
            prior_references=len(bank.ids), prior_fallback_references=initial_fallbacks,
            output=str(args.output.resolve()), assist_hold=True,
        )
        (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        print(json.dumps(run, allow_nan=False), flush=True)
        start = last = perf_counter()
        last_cpu = process_time()
        max_iterations = 1 if args.smoke else args.iterations
        for_run = 0
        while (max_iterations is None or for_run < max_iterations) and (
            args.minutes is None or perf_counter() - start < args.minutes * 60.
        ):
            if pool is not None:
                if iteration % 25 == 0 and (key := curriculum.candidate()):
                    if collector is not actor:
                        collector.load_state_dict(actor.state_dict())
                    wins = verify_mastery(bank.paths[bank.ids[key]], collector, cfg, drives,
                                          scene, args.output, args.cpu_ids[0])
                    curriculum.verified(key, all(wins))
                curriculum.retire(bank, bank)
                curriculum.reclaim(bank, bank, lane, None)
                admit_online(pool, bank, curriculum, drives, iteration, args.output)
                next_seed = pool.next_seed
            if collector is not actor:
                collector.load_state_dict(actor.state_dict())
                value_net.load_state_dict(critic.state_dict())
            block, bootstrap, metrics, _, timing, _, samples, _ = collect(
                lane, collector, value_net, ppo.rollout_steps, None, cfg.reward, curriculum,
                ppo_sample=sampler, physical_reward=reward,
            )
            learning = update(actor, critic, actor_opt, critic_opt, block, bootstrap, ppo, device, shuffle_rng)
            if not all(isfinite(value) for value in learning.values()):
                raise ValueError("Non-finite PPO diagnostics")
            iteration += 1
            for_run += 1
            transitions = block["reward"].numel()
            steps += transitions
            optimizer_steps += learning["optimizer_steps"]
            if samples:
                curriculum.sample(bank, torch.cat(samples), iteration)
            elapsed = elapsed_before + perf_counter() - start
            if iteration % args.checkpoint_every == 0:
                publish(f"teacher_{iteration}.pt")
            stamp = perf_counter()
            cpu = process_time()
            duration = stamp - last
            resources = dict(**process_resources(), cpu_pct=100. * (cpu - last_cpu) / duration)
            if device.type == "cuda":
                resources.update(gpu_peak_mib=torch.cuda.max_memory_reserved(device) / 2**20,
                                 gpu_reserved_mib=torch.cuda.memory_reserved(device) / 2**20)
            if for_run == 1 or iteration % args.checkpoint_every == 0:
                resources.update(gpu_utilization(device))
            row = dict(iteration=iteration, steps=steps, optimizer_steps=optimizer_steps,
                       elapsed_s=elapsed_before + stamp - start, iteration_s=duration,
                       steps_per_s=transitions / duration, resources=resources,
                       reward=float(block["reward"].mean()), learning=learning, timing=timing,
                       ball_counts=summarize_episodes(metrics), motion_bank=curriculum.metrics(bank),
                       prior_fallback_references=sum("fallback_from" in item for item in bank.prior_identity["entries"]),
                       admitted_references=len(curriculum.stats) - initial_stats_count)
            with (args.output / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row, allow_nan=False), flush=True)
            last, last_cpu = stamp, cpu
            del block
        elapsed = elapsed_before + perf_counter() - start
        publish(f"teacher_{iteration}.pt")
        print(json.dumps(dict(event="training_finished", iteration=iteration, steps=steps,
                              elapsed_s=elapsed, time_budget_s=args.minutes * 60. if args.minutes else None)),
              flush=True)
    finally:
        try:
            if pool is not None:
                pool.close()
        finally:
            lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bank-from-checkpoint", type=Path)
    source.add_argument("--resume", type=Path)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--smoke", action="store_true")
    budget.add_argument("--iterations", type=int)
    budget.add_argument("--minutes", type=float, help="Wall clock budget after initialization")
    parser.add_argument("--learning-config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--table", choices=("table_a", "table_b"))
    parser.add_argument("--prior-cache-dir", type=Path)
    parser.add_argument("--bank-config", type=Path)
    parser.add_argument("--bank", action="append", type=Path, default=[])
    parser.add_argument("--bank-capacity", type=int)
    parser.add_argument("--online-workers", type=int, default=0)
    parser.add_argument("--online-attempts", type=int)
    parser.add_argument("--online-seed", type=int, default=800000)
    parser.add_argument("--worker-cpus", nargs="+", type=int)
    parser.add_argument("--cpu-ids", nargs="+", type=int, default=[min(os.sched_getaffinity(0))])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()
    if (args.iterations is not None and args.iterations < 1) or args.checkpoint_every <= 0:
        parser.error("Expected a positive rollout budget and checkpoint interval")
    if args.minutes is not None and (not isfinite(args.minutes * 60.) or args.minutes <= 0):
        parser.error("--minutes must be finite and positive")
    if args.envs is not None and (args.envs < 1 or args.resume or args.smoke):
        parser.error("--envs requires a positive count, a fresh run and a regular budget")
    if args.online_workers < 0 or (args.online_attempts is not None and args.online_attempts < 1):
        parser.error("Invalid generation worker or attempt count")
    if args.smoke and args.online_workers:
        parser.error("Smoke mode runs one rollout with fixed references")
    if args.resume:
        if args.bank or args.bank_config or args.learning_config or args.table:
            parser.error("Resume uses the checkpoint's PPO, task, prior source and Motion Bank configuration")
    elif args.learning_config is None:
        parser.error("Fresh PPO requires --learning-config")
    train(args)


if __name__ == "__main__":
    main()
