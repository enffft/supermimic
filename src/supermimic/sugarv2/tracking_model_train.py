"""Collect real M1 transitions and train the SuperMimic tracking learner."""

import json
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.command_latent import (
    CONTRACT,
    INPUT_CONTRACT,
    NETWORK_CONTRACT,
    ObservationHistory,
    conditions,
)
from supermimic.sugarv2.command_latent_data import (
    assets,
    digest,
    execution_on,
)
from supermimic.sugarv2.command_latent_rollout import (
    balanced_layouts,
    physical_evaluate,
    restore,
    restore_reward,
)
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.dynamic_ppo import gpu_utilization
from supermimic.sugarv2.dynamic_train import process_resources
from supermimic.sugarv2.dynamic_wheels import wheel_geometry
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.tracking_checkpoint import (
    TrackingCheckpoints,
    capture_rng,
    restore_rng,
)
from supermimic.sugarv2.tracking_control import (
    GRIPPER_CONTROL,
    NORMALIZATION_CONTROL,
    NORMALIZATION_SOURCE,
    PD_CONTROL,
    exploration_units,
    explored_motor,
    new_pd_actor,
)
from supermimic.sugarv2.tracking_imagination import TrackingImagination, lambda_returns
from supermimic.sugarv2.tracking_model_learning import (
    ACTOR_HORIZON,
    GAMMA,
    LAMBDA,
    WM_HORIZON,
    LearningClock,
    TrackingLearner,
)
from supermimic.sugarv2.tracking_model_replay import TrackingReplay
from supermimic.sugarv2.tracking_reward import REWARD_CONFIG, ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import DifficultStarts, snapshot
from supermimic.sugarv2.tracking_train import load_snapshot_pool
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel

MODEL_CONTRACT = {
    "name": "m1_tracking_supermimic",
    "revision": 3,
    "rate_hz": 50,
    "control": PD_CONTROL,
    "gripper": GRIPPER_CONTROL,
}
MILESTONES = (10_000_000, 25_000_000, 50_000_000)


def development_rank(rows):
    tracking = {"base_xy_m": .35, "base_yaw_rad": .4, "leg_rad": .25, "arm_rad": .25, "tcp_m": .30}
    error = np.mean([
        np.mean([row["tracking"][key] / scale for key, scale in tracking.items()])
        for row in rows
    ])
    return tuple(sum(row[key] for row in rows) for key in ("success", "placements", "first_lift")) + (
        -sum(row["falls"] for row in rows),
        -sum(row["drops"] for row in rows),
        sum(row["first_assisted_capture"] for row in rows),
        -float(error),
    )


def compile_kernel(fn, *, preserve_rounding=False):
    options = {"triton.cudagraphs": False}
    if preserve_rounding:
        options.update({"emulate_precision_casts": True, "use_fast_math": False})
    return torch.compile(fn, dynamic=False, fullgraph=True, options=options)


def read_teacher(path, actor, identity, *, allow_historical=False):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved.get("schema"), saved.get("input_contract"), saved.get("network_contract")) != (
        CONTRACT,
        INPUT_CONTRACT,
        NETWORK_CONTRACT,
    ):
        raise ValueError("Incompatible Teacher input or network contract")
    provenance = saved["identity"]
    compatible = provenance == identity or (
        allow_historical
        and all(provenance.get(key) == identity[key] for key in ("controller", "control"))
    )
    if not compatible:
        raise ValueError("Teacher controller or execution contract differs from this lane")
    buffers = dict(actor.named_buffers())
    if any(not torch.equal(saved["actor"][name], value.cpu()) for name, value in buffers.items()):
        raise ValueError("Teacher normalization or motion coordinates differ")
    actor.load_state_dict(saved["actor"])
    return saved


def bank_on(bank, device):
    result = copy(bank)
    for name, value in vars(bank).items():
        if isinstance(value, torch.Tensor):
            setattr(result, name, value.to(device))
    result.device = device
    result.execution_spec = execution_on(bank.execution_spec, device)
    result.wheel_coefficients = tuple(value.to(result.frames) for value in wheel_geometry())
    return result


def contact_labels(lane, ball):
    return torch.cat(
        (
            lane.wheel_ground_contacts,
            lane.basket_support[lane.rows, ball, None],
            lane.robot_basket_contact[:, None],
        ),
        -1,
    )


class PhysicalTracking:
    def __init__(self, lane, actor, reward, starts, args):
        self.lane, self.actor, self.reward, self.starts = lane, actor, reward, starts
        self.history, self.args = starts.history, args
        self.noise = torch.zeros(lane.count, 23)
        self.noise_in_si = args.noise_si is not None
        self.noise_scale = (
            exploration_units(args.noise_si, self.noise)
            if self.noise_in_si
            else self.noise.new_full((23,), args.noise)
        )

    @torch.no_grad()
    def collect(self, replay, rng):
        lane, bank = self.lane, self.lane.bank
        clip, frame, gate = lane.reference.clone(), lane.frame, lane.gate
        ball = bank.target(clip, gate)
        state, previous = lane.state(ball), lane.last.clone()
        contacts, cleared, touched = (
            contact_labels(lane, ball),
            self.reward.cleared.clone(),
            self.reward.touched_basket.clone(),
        )
        target = bank.at(clip, frame)
        self.starts.observe(clip, frame, (target[:, :2] - state[:, :2]).norm(dim=-1))
        obs, task, command, ref = conditions(bank, state, previous, clip, frame, gate)
        raw = self.actor(self.history.push(obs), task, command, ref)
        # OU exploration is independent across lanes and reset with the episode.
        innovation = torch.randn(raw.shape, generator=rng)
        innovation[:, -1] = 0.0
        gain = (1 - self.args.noise_correlation**2) ** 0.5
        if self.noise_in_si:
            innovation = innovation * self.noise_scale
        else:
            gain *= self.args.noise
        self.noise.mul_(self.args.noise_correlation).add_(innovation, alpha=gain)
        motor = explored_motor(
            self.actor, bank, raw, self.noise, clip, frame, gate, in_motion_units=self.noise_in_si
        )
        started = perf_counter()
        following, reward_frame, done, switch, events, _ = lane.step(motor)
        physics_s = perf_counter() - started
        stationary = reward_frame <= frame
        for wait in (lane.grasp_wait_step, lane.basket_wait_step):
            if wait is not None:
                stationary = stationary | wait.frozen
        reward, _ = self.reward(
            following,
            clip,
            reward_frame,
            gate,
            motor,
            previous,
            events,
            done,
            switch,
            stationary=stationary,
        )
        timeout = ~done & (lane.elapsed >= self.args.episode_limit)
        next_contacts = contact_labels(lane, ball)
        replay.add(
            {
                "state": state,
                "next": following,
                "contacts": contacts,
                "next_contacts": next_contacts,
                "motor": motor,
                "previous": previous,
                "connected": lane.assist_step[:, 1].clone(),
                "clip": clip,
                "frame": frame,
                "gate": gate,
                "cleared": cleared,
                "touched": touched,
                "reward": reward,
                "done": done,
                "timeout": timeout,
                "switch": switch,
            }
        )
        failures = done & ~events[-1]
        self.starts.fail(clip[failures], reward_frame[failures])
        reset = (done | timeout).nonzero(as_tuple=True)[0]
        if len(reset):
            self.starts(reset)
            self.noise[reset] = 0.0
        return (state, contacts, following), physics_s, float(reward.mean())


def train(args):
    start = perf_counter()
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    development = balanced_layouts(args.clean, "validation", 1, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    lane = original.open(
        [Path(row["path"]) for row in catalog],
        args.output / "scene.xml",
        args.cpus,
        replicas=args.envs,
        with_tables=False,
        evaluation=False,
        seed=args.seed,
    )
    try:
        train_loop(args, original, lane, development, start)
    finally:
        lane.close()


def train_loop(args, original, lane, development, preparation_start):
    device = torch.device(args.device)
    cpu_bank = lane.bank
    cpu_bank.reference_gripper = True
    bank = bank_on(cpu_bank, device)
    control = cpu_bank.prior_identity["control"]
    if control != NORMALIZATION_CONTROL:
        raise ValueError("Scene actuator contract differs from the audited M1 calibration")
    identity = {
        "controller": digest(args.controller), "control": control, "execution": PD_CONTROL,
        "gripper": GRIPPER_CONTROL,
    }
    actor = new_pd_actor(bank.execution_spec, device)
    if args.initialize is not None:
        read_teacher(args.initialize, actor, identity, allow_historical=True)
    actor_cpu = deepcopy(actor).cpu()
    model = TrackingWorldModel(
        bank.execution_spec, lane.floor, TcpKinematics(lane, device), joint_limits=True
    ).to(device)
    reward = ReferenceTrackingReward(lane)
    imagined_reward = copy(reward)
    imagined_reward.bank = bank
    imagination = TrackingImagination(bank, actor, model, imagined_reward)
    if args.compile in ("actor", "all"):
        imagination.step_fn = compile_kernel(imagination.step, preserve_rounding=True)
    if args.compile == "all":
        imagination.return_fn = compile_kernel(lambda_returns)
    learner = TrackingLearner(imagination, args, device)
    if args.compile == "all":
        learner.wm_step = compile_kernel(learner.wm_step, preserve_rounding=True)
    replay = TrackingReplay(
        args.replay_frames, args.envs, model.motor_center.cpu(), model.motor_scale.cpu(), lane.floor
    )
    history = ObservationHistory(args.envs)
    starts = DifficultStarts(lane, history, reward, (0.3, 0.3, 0.4))
    seed_identity = (
        load_snapshot_pool(
            args.snapshots,
            identity,
            starts,
            subset=args.per_count is not None,
            historical_motor=True,
        )
        if args.snapshots
        else []
    )
    physical = PhysicalTracking(lane, actor_cpu, reward, starts, args)
    samplers = [torch.Generator().manual_seed(args.seed + offset) for offset in (1, 2)]
    sample_rng, exploration_rng = samplers
    configuration = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    contract = {
        key: value
        for key, value in configuration.items()
        if key
        not in (
            "output",
            "initialize",
            "resume",
            "iterations",
            "max_minutes",
            "checkpoint_every",
            "checkpoint_every_minutes",
            "eval_every_steps",
            "gradient_diagnostics",
            "compile",
            "transfer",
            "actor_micro",
            "wm_micro",
        )
    }
    if args.noise_si is None:
        contract.pop("noise_si")
    contract |= {
        "assets": identity,
        "snapshots": seed_identity,
        "model_contract": MODEL_CONTRACT,
        "reward": asdict(REWARD_CONFIG),
        "normalization_source": NORMALIZATION_SOURCE,
        "references": [
            (str(path), digest(path / "record.json"), digest(path / "episode.npz"))
            for path in (*cpu_bank.paths, *(Path(row["path"]) for row in development))
        ],
    }
    iteration, spent, best_score, best_pair = 0, 0.0, None, None
    if args.resume:
        path = args.resume / "state.pt" if args.resume.is_dir() else args.resume
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if saved["contract"].get("model_contract") != MODEL_CONTRACT:
            raise ValueError("Assisted reference gripper requires fresh World Model, Replay and optimizer state")
        if (
            saved["contract"] != contract
            or saved["input_contract"] != INPUT_CONTRACT
            or saved["network_contract"] != NETWORK_CONTRACT
        ):
            raise ValueError("Resume requires the same SuperMimic state, configuration and assets")
        for name, module in learner.models.items():
            module.load_state_dict(saved["models"][name])
        for name, optimizer in learner.optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][name])
        iteration, spent, best_score, best_pair = (
            saved[key] for key in ("blocks", "elapsed_s", "best_score", "best_pair")
        )
        if path.with_name("clock.json").exists():
            spent = json.loads(path.with_name("clock.json").read_text())["elapsed_s"]
        learner.clock = LearningClock(**saved["counts"])
        replay.load_state_dict(saved["replay"])
        physical.noise.copy_(saved["noise"])
        restore(lane, lane.rows, saved["physical"], history=history)
        restore_reward(reward, lane.rows, saved["physical"])
        lane.controls.copy_(saved["physical"]["controls"])
        lane.io.write_control(lane.controls)
        starts.load_state_dict(saved["starts"])
        restore_rng(saved["rng"], lane, samplers, device)
    else:
        starts.refresh_distribution()
        starts(lane.rows)

    checkpoints = TrackingCheckpoints(args.output)
    if best_pair is not None:
        checkpoints.best(best_pair)
    preparation_s = perf_counter() - preparation_start
    started = perf_counter()
    sampled_actor_update = -1
    clock = learner.clock
    last_saved = None
    checkpoint_interval = 60 * (args.checkpoint_every_minutes or 0)
    checkpoint_slot = int(spent // checkpoint_interval) if checkpoint_interval else 0

    def elapsed():
        return spent + perf_counter() - started

    def pair():
        return {
            "teacher": {
                "schema": CONTRACT,
                "stage": "assisted_reference_tracking",
                "input_contract": INPUT_CONTRACT,
                "network_contract": NETWORK_CONTRACT,
                "identity": identity,
                "actor": actor.state_dict(),
                "block": iteration,
                "steps": clock.real,
                "normalization_source": NORMALIZATION_SOURCE,
            }
        }

    def diagnostic_pair():
        result = pair()
        result["teacher"]["actor"] = {
            name: tensor.detach().to("cpu", copy=True)
            for name, tensor in actor.state_dict().items()
        }
        result["learner"] = {
            "contract": MODEL_CONTRACT, "identity": identity, "counts": asdict(clock),
            "models": {
                name: {key: value.detach().to("cpu", copy=True)
                       for key, value in module.state_dict().items()}
                for name, module in learner.models.items() if name != "actor"
            },
        }
        return result

    def save():
        return checkpoints.save(
            iteration,
            {
                "contract": contract,
                "configuration": configuration,
                "elapsed_s": elapsed(),
                "blocks": iteration,
                "counts": asdict(clock),
                "noise": physical.noise,
                "models": {name: module.state_dict() for name, module in learner.models.items()},
                "optimizers": {name: opt.state_dict() for name, opt in learner.optimizers.items()},
                "physical": snapshot(lane, history, reward, lane.rows)
                | {"controls": lane.controls},
                "replay": replay.state_dict(),
                "rng": capture_rng(lane, samplers, device),
                "starts": starts.state_dict(),
                "best_score": best_score,
                "best_pair": best_pair,
            },
            pair(),
            elapsed,
        )

    if checkpoint_interval and args.resume is None:
        last_saved = save()

    while iteration < args.iterations and elapsed() < 60 * args.max_minutes:
        tick = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if sampled_actor_update != clock.actor_updates:
            actor_cpu.load_state_dict(actor.state_dict())
            sampled_actor_update = clock.actor_updates
        real_before = clock.real
        real_physics, reward_mean, stats = 0.0, 0.0, []
        for _ in range(args.steps_per_env):
            row, seconds, value = physical.collect(replay, exploration_rng)
            stats.append([tensor.to(device, non_blocking=True) for tensor in row])
            real_physics += seconds
            reward_mean += value / args.steps_per_env
        learner.synchronize()
        collected = perf_counter()
        model.update_stats(*(torch.cat(values) for values in zip(*stats, strict=True)))
        clock.real += args.envs * args.steps_per_env
        wm_metrics, actor_metrics, critic_metrics = [], [], []
        for _ in range(clock.owed):
            cycle = clock.cycles
            clock.cycles += 1
            if replay.size >= WM_HORIZON:
                wm_metrics.extend(learner.fit(replay, sample_rng) for _ in range(4))
            if cycle < args.warmup:
                continue
            candidates = replay.actor_candidates()
            if not len(candidates):
                continue
            sample_started = perf_counter()
            seed, indices = replay.sample_actor(args.actor_batch, candidates, sample_rng, indices=True)
            sampled = perf_counter()
            seed = learner.transfer(seed)
            learner.synchronize()
            transferred = perf_counter()
            try:
                critic_batch, metrics = learner.actor_update(
                    seed, gradient_diagnostics=args.gradient_diagnostics
                )
            except (FloatingPointError, RuntimeError) as exc:
                if isinstance(exc, FloatingPointError) or "non-finite" in str(exc):
                    payload = diagnostic_pair() | {
                        "iteration": iteration, "compile": args.compile, "error": str(exc),
                        "seed": {name: value.cpu() for name, value in seed.items()},
                        "replay_indices": indices, "rng": capture_rng(lane, samplers, device),
                    }
                    path = args.output / "nonfinite_actor.pt"
                    torch.save(payload, path)
                    with torch.no_grad():
                        details = []
                        imagination.rollout(
                            seed, learner.target, ACTOR_HORIZON, GAMMA, LAMBDA, details=details
                        )
                        torch.save(details, args.output / "nonfinite_actor_rollout.pt")
                raise
            fitted = perf_counter()
            actor_metrics.append(
                metrics
                | {
                    "replay_s": sampled - sample_started,
                    "transfer_s": transferred - sampled,
                    "update_s": fitted - transferred,
                }
            )
            critic_metrics.append(
                learner.fit_critic(critic_batch) | {"update_s": perf_counter() - fitted}
            )
        iteration += 1
        if iteration % 25 == 0:
            starts.refresh_distribution()
        development_score = None
        if (
            args.eval_every_steps
            and real_before // args.eval_every_steps != clock.real // args.eval_every_steps
        ):
            directory = args.output / f"development_{clock.real:012d}"
            directory.mkdir()
            scenes = physical_evaluate(
                original, actor, None, development, args.cpus, directory, args.eval_steps,
                reference_gripper=True,
            )
            development_score = development_rank(scenes)
            write_json(directory / "results.json", {"score": development_score, "scenes": scenes})
            if best_score is None or tuple(best_score) < development_score:
                best_score, best_pair = development_score, diagnostic_pair()
                checkpoints.best(best_pair)
        for mark in MILESTONES:
            if real_before < mark <= clock.real:
                checkpoints.milestone(mark, diagnostic_pair())
        row = {
            "iteration": iteration,
            "counts": asdict(clock),
            "reward": reward_mean,
            "elapsed_s": elapsed(),
            "collect_s": collected - tick,
            "physics_s": real_physics,
            "cycle_s": perf_counter() - tick,
            "wm_predicted_per_real": clock.wm_predictions / clock.real,
            "imagined_per_real": clock.imagined / clock.real,
            "wm_valid_fraction": clock.wm_valid / max(1, clock.wm_predictions),
            "actor_valid_fraction": clock.imagined_valid / max(1, clock.imagined),
            "world_model": wm_metrics,
            "actor": actor_metrics,
            "critic": critic_metrics,
            "dev_score": development_score,
            "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else 0.0,
            "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20
            if device.type == "cuda"
            else 0.0,
            "gpu_utilization": gpu_utilization(device).get("gpu_devices", []),
            **process_resources(),
        }
        with (args.output / "training.jsonl").open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            json.dumps(
                {
                    "iteration": iteration,
                    "counts": asdict(clock),
                    "cycle_s": row["cycle_s"],
                    "peak_cuda_mib": row["peak_cuda_mib"],
                }
            ),
            flush=True,
        )
        if checkpoint_interval:
            current_slot = int(elapsed() // checkpoint_interval)
            if current_slot > checkpoint_slot:
                last_saved = save()
                checkpoint_slot = current_slot
        elif iteration % args.checkpoint_every == 0:
            last_saved = save()

    if last_saved is None or last_saved.name != f"block_{iteration:08d}":
        last_saved = save()
    checkpoints.alias(args.output, "final", last_saved.relative_to(args.output))
    write_json(
        args.output / "summary.json",
        {
            "counts": asdict(clock),
            "iterations": iteration,
            "replay_bytes": replay.bytes,
            "preparation_s": preparation_s,
            "elapsed_s": elapsed(),
            "best_score": best_score,
        },
    )


def evaluation_actor(args, original, scene, output):
    lane = original.open(
        [Path(scene["path"])], output / "scene.xml", args.cpus, with_tables=False
    )
    try:
        actor = new_pd_actor(lane.bank.execution_spec, args.device)
        identity = {
            "controller": digest(args.controller),
            "control": lane.bank.prior_identity["control"],
            "execution": PD_CONTROL,
            "gripper": GRIPPER_CONTROL,
        }
    finally:
        lane.close()
    checkpoint = args.checkpoint / "teacher.pt" if args.checkpoint.is_dir() else args.checkpoint
    read_teacher(checkpoint, actor, identity, allow_historical=True)
    return actor.eval()


def evaluate(args):
    catalog = balanced_layouts(args.clean, args.split, args.per_count, args.seed)
    if not catalog:
        raise ValueError(f"No scenes in the {args.split} split")
    original = assets(args.controller)
    args.output.mkdir(parents=True, exist_ok=False)
    actor = evaluation_actor(args, original, catalog[0], args.output)
    rows = []
    for start in range(0, len(catalog), args.batch):
        rows.extend(
            physical_evaluate(
                original,
                actor,
                None,
                catalog[start : start + args.batch],
                args.cpus,
                args.output,
                args.steps,
                reference_gripper=True,
            )
        )
    write_json(
        args.output / "results.json",
        {"control": PD_CONTROL, "gripper": GRIPPER_CONTROL, "score": development_rank(rows), "scenes": rows}
    )


def play(args):
    catalog = balanced_layouts(args.clean, args.split, None, args.seed)
    selected = next(
        (row for row in catalog if args.episode_id is None or row["episode_id"] == args.episode_id),
        None,
    )
    if selected is None:
        raise ValueError(f"No matching episode in the {args.split} split")
    original = assets(args.controller)
    with TemporaryDirectory(prefix="m1-supermimic-play-") as directory:
        output = Path(directory)
        actor = evaluation_actor(args, original, selected, output)
        print(f'Playing episode {selected["episode_id"]} from {args.checkpoint}', flush=True)
        rows = physical_evaluate(
            original, actor, None, [selected], args.cpus, output, args.steps, viewer=True,
            reference_gripper=True,
        )
    row = rows[0]
    print(json.dumps({key: row[key] for key in (
        "frames", "first_contact", "first_lift", "placements", "success", "end_reason"
    )}))
