"""Collect real M1 transitions and train the SuperMimic tracking learner."""

import hashlib
import json
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import QD
from supermimic.sugarv2.command_latent import (
    CONTRACT,
    INPUT_CLIP,
    INPUT_CONTRACT,
    NETWORK_CONTRACT,
    ObservationHistory,
    conditions,
    motor_coordinates,
)
from supermimic.sugarv2.command_latent_cvae import (
    ARCHITECTURE_ID as CVAE_ARCHITECTURE_ID,
    load_cvae_state,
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
    CHECKPOINT_SCHEMA,
    TrackingCheckpoints,
    capture_rng,
    restore_rng,
)
from supermimic.sugarv2.tracking_control import (
    GRIPPER_CONTROL,
    NORMALIZATION_CONTROL,
    NORMALIZATION_SOURCE,
    PD_CONTROL,
    POLICY_ACTION_CONTRACT,
    exploration_units,
    explored_motor,
    new_pd_actor,
    new_cvae_actor,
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
from supermimic.sugarv2.tracking_reward import REWARD_CONFIGS, ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import DifficultStarts, snapshot
from supermimic.sugarv2.tracking_train import load_snapshot_pool
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows, valid_state
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel

MODEL_CONTRACT = {
    "name": "m1_tracking_supermimic",
    "revision": 4,
    "rate_hz": 50,
    "control": PD_CONTROL,
    "gripper": GRIPPER_CONTROL,
    "policy_action": POLICY_ACTION_CONTRACT,
    "replay": "finite_native_continuous_physics",
    "normalization": "valid_physical_pairs_only",
}
MILESTONES = (10_000_000, 25_000_000, 50_000_000)


def development_rank(rows, selection="task"):
    if selection == "tracking":
        return (float(np.mean([r["coverage_tracking_score"] for r in rows])),
                -sum(r["falls"] for r in rows),
                float(np.mean([r["reference_progress"] for r in rows])),
                -float(np.mean([np.mean(r["action_saturation_fraction"]) for r in rows])),
                float(np.mean([r["wheel_contact_agreement"] for r in rows])))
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
    expected = (
        getattr(actor, "checkpoint_schema", CONTRACT),
        getattr(actor, "input_contract", INPUT_CONTRACT),
        getattr(actor, "network_contract", NETWORK_CONTRACT),
    )
    if (saved.get("schema"), saved.get("input_contract"), saved.get("network_contract")) != expected:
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


def transfer_cvae_world_model(origin, actor, repaired, model, identity, catalog_sha):
    """A weight-only transfer. Trajectory identities are rebuilt by the new lane."""
    path = origin / "state.pt" if origin.is_dir() else origin
    source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    before = source["contract"]
    if ((source.get("schema"), source.get("revision")) != (CHECKPOINT_SCHEMA, 1)
            or before.get("architecture_id") != actor.architecture_id
            or before.get("assets") != identity or before.get("model_contract") != MODEL_CONTRACT
            or before.get("normalization_source") != NORMALIZATION_SOURCE
            or repaired.get("normalization_source") != NORMALIZATION_SOURCE):
        raise ValueError("CVAE transfer source has incompatible control, architecture or world model")
    teacher_path = path.with_name("teacher.pt")
    teacher_sha = digest(teacher_path)
    report = repaired.get("representation_repair", {})
    if (report.get("provenance", {}).get("teacher_sha256") != teacher_sha
            or report.get("provenance", {}).get("catalog_sha256") != catalog_sha
            or report.get("frozen_tensors_equal") is not True or report.get("deterministic_actions_equal") is not True):
        raise ValueError("Repair provenance does not match the source Teacher and new catalog")
    export = torch.load(teacher_path, map_location="cpu", weights_only=True, mmap=True)
    original = source["models"]["actor"]
    adapted = actor.state_dict()
    if (export.get("input_contract") != actor.input_contract or export.get("network_contract") != actor.network_contract
            or export.get("identity") != identity or export.get("architecture_id") != actor.architecture_id
            or original.keys() != export["actor"].keys()
            or any(not torch.equal(value, export["actor"][key]) for key, value in original.items())
            or any(not torch.equal(adapted[key].cpu(), value) for key, value in original.items()
                   if not key.startswith(("prior.", "motion_decoder.")))):
        raise ValueError("Full source Actor, source export and repaired frozen tensors disagree")
    weights = source["models"]["world_model"]
    physical_buffers = ("motor_center", "motor_scale", "positions", "servo_order", "velocity_units",
                        "state_norm.floor", "delta_norm.floor")
    current = model.state_dict()
    if any(name not in weights or not torch.equal(current[name].cpu(), weights[name]) for name in physical_buffers):
        raise ValueError("Source World Model physical buffers differ")
    model.load_state_dict(weights)
    return dict(source_state=str(path.resolve()), source_state_sha256=digest(path),
                source_teacher_sha256=teacher_sha, source_counts=source["counts"],
                frozen_control_tensors_verified=True, world_model_loaded=True,
                catalog_sha256=catalog_sha)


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
        self.monitor = PhysicsMonitor(lane)
        self.motor_center, self.motor_scale = motor_coordinates(lane.bank.execution_spec)
        self.failure_path = args.output / "first_invalid_physics.pt"
        self.last_metrics = {}

    def recover(self, rows):
        lane = self.lane
        lane.reset(rows, reference=lane.reference[rows].clone(), frame=torch.zeros_like(rows), jitter=False)
        self.history.reset(rows)
        self.reward.reset(rows)
        self.noise[rows] = 0.0
        self.starts.signature[rows] = -1
        if not valid_state(lane.state()[rows], lane.qpos[rows], lane.qvel[rows]).all():
            raise RuntimeError("Physical recovery failed to restore a finite lane")

    @torch.no_grad()
    def collect(self, replay, rng):
        lane, bank = self.lane, self.lane.bank
        ready_history = finite_rows(self.history.window) | ~self.history.ready
        pre_valid = valid_state(lane.state(), lane.qpos, lane.qvel) & ready_history
        pre_valid &= finite_rows(lane.last, self.noise) & (lane.last.abs() <= 1.000001).all(-1)
        first_bad = (~pre_valid).nonzero(as_tuple=True)[0]
        if len(first_bad):
            if not self.failure_path.exists():
                torch.save({"clock": replay.clock, "reason": "invalid_input", "rows": first_bad,
                            "physical": snapshot(lane, self.history, self.reward, first_bad),
                            "native_state": self.monitor.integration[first_bad].clone()}, self.failure_path)
            self.recover(first_bad)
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
        raw_unfiltered = raw
        actor_valid = finite_rows(raw, obs, task, command, ref, self.history.window)
        raw = torch.where(actor_valid[:, None], raw, 0.0)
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
        target_motion = self.motor_center + motor * self.motor_scale
        lower, upper = self.actor.decoder.action_lower, self.actor.decoder.action_upper
        action_valid = finite_rows(motor) & ((target_motion[:, :-1] >= lower[:-1] - 2e-6)
                                              & (target_motion[:, :-1] <= upper[:-1] + 2e-6)).all(-1)
        before = self.monitor.before()
        native = self.monitor.integration.clone() if not self.failure_path.exists() else None
        anchors = lane.eq_data.clone() if native is not None else None
        started = perf_counter()
        following, reward_frame, done, switch, events, _ = lane.step(motor)
        physics_s = perf_counter() - started
        stationary = reward_frame <= frame
        for wait in (lane.grasp_wait_step, lane.basket_wait_step):
            if wait is not None:
                stationary = stationary | wait.frozen
        reward, terms = self.reward(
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
        commanded = torch.cat((target_motion, target_motion[:, -1:]), -1)
        action_valid &= torch.isclose(lane.controls[:, lane.motors], commanded, rtol=0., atol=3e-6).all(-1)
        warning, auto_reset = self.monitor.after(before)
        post_valid = valid_state(following, lane.qpos, lane.qvel)
        reward_valid = torch.stack([value.isfinite() for value in (reward, *terms.values())]).all(0)
        health = pre_valid & actor_valid & action_valid & post_valid & reward_valid
        valid = health & ~warning & ~auto_reset & finite_rows(contacts, next_contacts)
        invalid = ~valid
        bad = invalid.nonzero(as_tuple=True)[0]
        if len(bad) and not self.failure_path.exists():
            torch.save({
                "clock": replay.clock, "rows": bad, "before_native": native[bad],
                "after_native": self.monitor.integration[bad].clone(),
                "before_eq_data": anchors[bad], "after_eq_data": lane.eq_data[bad].clone(),
                "warning_before": before[1][bad], "warning_after": self.monitor.warnings[bad].clone(),
                "auto_reset": auto_reset[bad], "state": state[bad], "following": following[bad],
                "motor": motor[bad], "previous": previous[bad], "raw": raw_unfiltered[bad],
                "clip": clip[bad], "frame": frame[bad], "gate": gate[bad],
                "references": [str(bank.paths[int(index)]) for index in clip[bad]],
                "noise": self.noise[bad], "lane_rng": lane.rng.get_state(), "exploration_rng": rng.get_state(),
                "history": self.history.window[bad], "reward": reward[bad],
                "terms": {name: value[bad] for name, value in terms.items()},
            }, self.failure_path)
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
                "physics_valid": valid,
                "event_valid": valid,
                **({"reward_valid": valid} if getattr(self.args, "reward_version", "baseline") != "baseline" else {}),
            }
        )
        failures = done & ~events[-1] & valid
        self.starts.fail(clip[failures], reward_frame[failures])
        reset = ((done | timeout) & valid).nonzero(as_tuple=True)[0]
        if len(reset):
            self.starts(reset)
            self.noise[reset] = 0.0
        if len(bad):
            self.recover(bad)
        speed = following[valid]
        groups = {"base_linear": speed[:, 7:10], "base_angular": speed[:, 10:13],
                  "leg": speed[:, QD][:, bank.legs], "wheel": speed[:, QD][:, bank.wheels],
                  "arm": speed[:, QD][:, bank.arms]}
        self.last_metrics = {
            "collected": len(valid), "valid": int(valid.sum()), "invalid": len(bad),
            "normal_termination": int((done & valid).sum()), "timeout": int((timeout & valid).sum()),
            "recovered": len(bad), "native_warning": int(warning.sum()), "automatic_reset": int(auto_reset.sum()),
            "native_bad_warning_counts": (self.monitor.warnings[:, 3:, 1] != before[1][:, 3:, 1]).sum(0).tolist(),
            "invalid_input": int((~pre_valid).sum()), "invalid_actor": int((~actor_valid).sum()),
            "invalid_action": int((~action_valid).sum()), "invalid_output": int((~post_valid).sum()),
            "invalid_reward": int((~reward_valid).sum()),
            "speed_abs_max_p99_p999": {
                name: torch.quantile(value.abs().flatten(), value.new_tensor([1., .99, .999])).tolist()
                if len(value) else None for name, value in groups.items()
            },
            "reward_terms": {name: [float(value[valid].mean()), float(value[valid].min()), float(value[valid].max())]
                             for name, value in terms.items()} if valid.any() else {},
            "observation_clip_threshold": INPUT_CLIP,
            "observation_clip_fraction": (((obs[valid] - self.actor.decoder.obs_center)
                                            / self.actor.decoder.obs_scale).abs() > INPUT_CLIP).float().mean(0).tolist()
                                         if valid.any() else None,
        }
        return (state[valid], contacts[valid], following[valid]), physics_s, float(reward[valid].mean()) if valid.any() else 0.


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
        "policy_action": POLICY_ACTION_CONTRACT,
    }
    actor = (
        new_cvae_actor(bank.execution_spec, device)
        if getattr(args, "actor_architecture", "deterministic") == "cvae"
        else new_pd_actor(bank.execution_spec, device)
    )
    cvae_init = getattr(args, "cvae_init", None)
    cvae_transfer = getattr(args, "cvae_transfer", None)
    repaired = None
    if cvae_init is not None:
        if getattr(args, "actor_architecture", "deterministic") != "cvae":
            raise ValueError("--cvae-init requires --actor-architecture cvae")
        if cvae_transfer:
            repaired = read_teacher(cvae_init, actor, identity)
        else:
            load_cvae_state(actor, torch.load(cvae_init, map_location="cpu", weights_only=True))
    actor_cpu = deepcopy(actor).cpu()
    model = TrackingWorldModel(
        bank.execution_spec, lane.floor, TcpKinematics(lane, device), joint_limits=True
    ).to(device)
    migration = None
    if cvae_transfer:
        migration = transfer_cvae_world_model(cvae_transfer, actor, repaired, model, identity,
                                              digest(args.clean / "episodes.jsonl"))
        migration["repaired_teacher_sha256"] = digest(cvae_init)
        write_json(args.output / "migration.json", migration)
        del repaired
    reward = ReferenceTrackingReward(lane, REWARD_CONFIGS[args.reward_version])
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
    if args.snapshots and (args.snapshots / "pool.pt").is_file():
        from supermimic.sugarv2.student_dagger_train import load_pool, paths_contract
        pool_path = args.snapshots / "pool.pt"
        saved_pool = torch.load(pool_path, map_location="cpu", weights_only=True, mmap=True)
        pool_identity = saved_pool["identity"]
        if {k: v for k, v in pool_identity.items() if k != "teacher_sha256"} != identity:
            raise ValueError("Physical Teacher RSI control contract differs")
        seed_identity = [(str(pool_path.resolve()), load_pool(
            pool_path, starts, pool_identity, paths_contract(cpu_bank)
        ))]
        del saved_pool
    else:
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
            "bank_warm_start",
            "cvae_transfer",
            "iterations",
            "max_minutes",
            "checkpoint_every",
            "checkpoint_every_minutes",
            "checkpoint_at",
            "eval_every_steps",
            "gradient_diagnostics",
            "gradient_diagnostics_every",
            "compile",
            "transfer",
            "actor_micro",
            "wm_micro",
            "selection", "eval_every_minutes", "eval_at_start", "eval_at_end", "checkpoint_keep",
        )
    }
    if contract.get("cvae_auxiliary") is None:
        contract.pop("cvae_auxiliary", None)
    contract["actor_architecture"] = getattr(args, "actor_architecture", "deterministic")
    contract["architecture_id"] = getattr(actor, "architecture_id", "m1_command_latent_deterministic_v1")
    if contract["actor_architecture"] == "deterministic":
        contract.pop("actor_architecture")
        contract.pop("architecture_id")
        contract.pop("cvae_init", None)
    if args.noise_si is None:
        contract.pop("noise_si")
    if args.reward_version == "baseline" and args.actor_bootstrap_weight == 1.:
        # Keep byte-for-byte contract compatibility for existing baseline runs.
        contract.pop("reward_version")
        contract.pop("actor_bootstrap_weight")
    contract |= {
        "assets": identity,
        "snapshots": seed_identity,
        "model_contract": MODEL_CONTRACT,
        "reward": asdict(reward.config),
        "normalization_source": NORMALIZATION_SOURCE,
        "references": [
            (str(path), digest(path / "record.json"), digest(path / "episode.npz"))
            for path in (*cpu_bank.paths, *(Path(row["path"]) for row in development))
        ],
    }
    iteration, spent, best_score, best_pair = 0, 0.0, None, None
    wm_warmup_s = 0.0
    critic_calibrated = args.reward_version == "baseline"
    bank_warm_start = getattr(args, "bank_warm_start", None)
    actor_ready_cycle = args.warmup
    origin = args.resume or args.initialize or bank_warm_start
    if origin:
        path = origin / "state.pt" if origin.is_dir() else origin
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if saved["contract"].get("model_contract") != MODEL_CONTRACT:
            raise ValueError("Assisted reference gripper requires fresh World Model, Replay and optimizer state")
        expected_contract = contract.copy()
        source_contract = saved["contract"].copy()
        if args.initialize:
            for key in ("reward", "reward_version", "actor_bootstrap_weight"):
                expected_contract.pop(key, None)
                source_contract.pop(key, None)
        if bank_warm_start:
            if not args.snapshots or not (args.snapshots / "pool.pt").is_file():
                raise ValueError("Bank warm start requires a fresh physical RSI pool")
            pool_info = torch.load(args.snapshots / "pool.pt", map_location="cpu", weights_only=True, mmap=True)
            if pool_info["identity"]["teacher_sha256"] != digest(path.with_name("teacher.pt")):
                raise ValueError("Bank warm start RSI must be generated by the source Teacher")
            del pool_info
            # Only trajectory-dependent identities may change. Validation
            # layouts and their content hashes must remain identical.
            if source_contract["references"][-len(development):] != expected_contract["references"][-len(development):]:
                raise ValueError("Bank warm start changed development references")
            for key in ("clean", "references", "snapshots"):
                expected_contract.pop(key, None)
                source_contract.pop(key, None)
            if args.actor_bootstrap_weight != 0. or args.reward_version != "tracking_only_v1":
                raise ValueError("Bank warm start requires the audited C reward contract")
        actor_input_contract = getattr(actor, "input_contract", INPUT_CONTRACT)
        actor_network_contract = getattr(actor, "network_contract", NETWORK_CONTRACT)
        legacy_cvae_export = (contract.get("actor_architecture") == "cvae"
                              and source_contract.get("architecture_id") == CVAE_ARCHITECTURE_ID
                              and source_contract.get("cvae_auxiliary") is None
                              and saved["input_contract"] == INPUT_CONTRACT and saved["network_contract"] == NETWORK_CONTRACT)
        if (source_contract != expected_contract or (not legacy_cvae_export and (
                saved["input_contract"] != actor_input_contract or saved["network_contract"] != actor_network_contract))):
            differences = sorted(key for key in expected_contract.keys() | source_contract.keys()
                                 if expected_contract.get(key) != source_contract.get(key))
            raise ValueError(f"Incompatible SuperMimic initialization/resume: {differences}")
        for name, module in learner.models.items():
            if not args.initialize or name in ("actor", "world_model"):
                module.load_state_dict(saved["models"][name])
        for name, optimizer in learner.optimizers.items():
            if not args.initialize or name in ("actor", "world_model"):
                optimizer.load_state_dict(saved["optimizers"][name])
        iteration, spent, best_score, best_pair = (
            saved[key] for key in ("blocks", "elapsed_s", "best_score", "best_pair")
        )
        if path.with_name("clock.json").exists():
            spent = json.loads(path.with_name("clock.json").read_text())["elapsed_s"]
        learner.clock = LearningClock(**saved["counts"])
        migration = saved.get("migration")
        wm_warmup_s = saved.get("wm_warmup_s", 0.0)
        if migration is not None:
            write_json(args.output / "migration.json", migration)
        if args.resume or bank_warm_start:
            critic_calibrated = saved.get("critic_calibrated", True)
        actor_ready_cycle = saved.get("actor_ready_cycle", args.warmup)
        replay_state = saved["replay"]
        if args.initialize:
            # WM and Actor seed sampling use physical transitions, never old
            # reward scalars. Mark historical reward values unavailable.
            data = replay_state["data"].copy()
            data["reward"] = torch.zeros_like(data["reward"])
            data["reward_valid"] = torch.zeros_like(data["physics_valid"])
            replay_state = replay_state | {"data": data}
            learner.clock.critic_updates = learner.clock.target_updates = 0
            spent, best_score, best_pair = 0., None, None
        if bank_warm_start:
            actor_ready_cycle = learner.clock.cycles + max(args.warmup, WM_HORIZON)
            best_score, best_pair = None, None
            starts.refresh_distribution()
            starts(lane.rows)
            del replay_state
            write_json(args.output / "bank_migration.json", {
                "source": str(path), "inherited": ["models", "optimizers", "normalization", "learning_counts"],
                "fresh": ["replay", "physical_lanes", "reference_clock", "history", "noise", "rng", "difficulty"],
                "actor_ready_cycle": actor_ready_cycle,
                "old_references": saved["contract"]["references"], "new_references": contract["references"],
            })
        else:
            replay.load_state_dict(replay_state)
            del replay_state
            if saved["configuration"].get("selection", "task") != args.selection:
                best_score, best_pair = None, None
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

    def calibrate_value():
        nonlocal critic_calibrated
        from supermimic.sugarv2.tracking_value_calibration import (
            calibrate_critic,
            calibration_gradient_probe,
        )

        # Independent calibration does not advance the training collector or
        # alter the restored exploration, sampling or optimizer RNG streams.
        rng_before = capture_rng(lane, samplers, device)
        calibration = calibrate_critic(args, original, learner, reward.config, bank_on, contact_labels)
        calibration["initial_actor_gradient"] = calibration_gradient_probe(learner, replay)
        write_json(args.output / "critic_calibration.json", calibration)
        restore_rng(rng_before, lane, samplers, device)
        critic_calibrated = True

    if args.initialize:
        calibrate_value()
    if origin:
        del saved
    actor_cpu.load_state_dict(actor.state_dict())
    checkpoints = TrackingCheckpoints(args.output, keep=max(args.checkpoint_keep, len(args.checkpoint_at) + 1))
    if best_pair is not None:
        checkpoints.best(best_pair)
    preparation_s = perf_counter() - preparation_start
    started = perf_counter()
    joint_started = started if migration is None or learner.clock.actor_updates else None
    sampled_actor_update = -1
    clock = learner.clock
    last_saved = None
    checkpoint_interval = 60 * (args.checkpoint_every_minutes or 0)
    checkpoint_slot = int(spent // checkpoint_interval) if checkpoint_interval else 0
    origin_iteration, origin_real = iteration, learner.clock.real
    eval_interval = 60 * (args.eval_every_minutes or 0)
    last_eval_slot = 0
    last_eval_real = None

    def elapsed():
        return spent if joint_started is None else spent + perf_counter() - joint_started

    def pair():
        return {
            "teacher": {
                "schema": getattr(actor, "checkpoint_schema", CONTRACT),
                "stage": "assisted_reference_tracking",
                "input_contract": getattr(actor, "input_contract", INPUT_CONTRACT),
                "network_contract": getattr(actor, "network_contract", NETWORK_CONTRACT),
                "architecture_id": getattr(actor, "architecture_id", "m1_command_latent_deterministic_v1"),
                "identity": identity,
                "actor": actor.state_dict(),
                "block": iteration,
                "steps": clock.real,
                "normalization_source": NORMALIZATION_SOURCE,
                "reward_version": args.reward_version,
                "actor_bootstrap_weight": args.actor_bootstrap_weight,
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
            "reward_version": args.reward_version, "actor_bootstrap_weight": args.actor_bootstrap_weight,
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
                "critic_calibrated": critic_calibrated,
                "actor_ready_cycle": actor_ready_cycle,
                **({"migration": migration, "wm_warmup_s": wm_warmup_s} if migration is not None else {}),
            },
            pair(),
            elapsed,
        )

    def evaluate_development():
        nonlocal best_score, best_pair, last_eval_real
        directory = args.output / f"development_{clock.real:012d}"
        directory.mkdir()
        scenes = physical_evaluate(
            original, actor, None, development, args.cpus, directory, args.eval_steps,
            reference_gripper=True, traces=iteration in args.checkpoint_at,
        )
        ranked = development_rank(scenes, args.selection)
        last_eval_real = clock.real
        write_json(directory / "results.json", {"score": ranked, "scenes": scenes,
                   "iteration": iteration, "elapsed_s": elapsed(), "local_elapsed_s": elapsed() - spent})
        if best_score is None or tuple(best_score) < ranked:
            best_score, best_pair = ranked, diagnostic_pair()
            checkpoints.best(best_pair)
        return ranked

    def save_failure(exc, indices=None, seed=None, *, kind="nonfinite", norm=None):
        context = learner.failure_context
        if indices is not None:
            context["replay_indices"] = indices
        if seed is not None:
            context["seed"] = seed
        gradients = {}
        for name, module in learner.models.items():
            gradients[name] = {
                key: {"finite": bool(torch.isfinite(p.grad).all()),
                      "norm_fp64": float(p.grad.detach().double().norm())}
                for key, p in module.named_parameters() if p.grad is not None
            }
        payload = diagnostic_pair() | {
            "iteration": iteration, "compile": args.compile, "error": str(exc),
            "diagnostic_kind": kind, "preclip_norm": norm,
            "context": context, "gradients": gradients,
            "optimizers": {name: opt.state_dict() for name, opt in learner.optimizers.items()},
            "rng": capture_rng(lane, samplers, device), "physical_validity": physical.last_metrics,
        }
        stage = context["stage"]
        torch.save(payload, args.output / f"{kind}_{stage}.pt")
        if seed is not None:
            with torch.no_grad():
                details = []
                imagination.rollout(seed, learner.target, ACTOR_HORIZON, GAMMA, LAMBDA, details=details)
                torch.save(details, args.output / f"{kind}_{stage}_rollout.pt")
        elif stage == "world_model":
            from supermimic.sugarv2.tracking_world_model import world_model_loss, world_model_step

            with torch.no_grad():
                batch = {name: value.to(device) for name, value in context["batch"].items()}
                trace = []

                def step(*inputs):
                    outcome = world_model_step(*inputs)
                    trace.append((outcome[0].cpu(), outcome[1].cpu(), tuple(t.cpu() for t in outcome[2])))
                    return outcome

                world_model_loss(model, batch, step)
                torch.save(trace, args.output / f"{kind}_world_model_rollout.pt")

    def capture_large_gradient(norm):
        stage = learner.failure_context["stage"]
        # Diagnostic only. The old finite instability reached 1e6 and then
        # 1e18; save the first comparable finite gradient before clipping.
        if norm <= 1e6 or (args.output / f"large_gradient_{stage}.pt").exists():
            return
        if stage == "world_model":
            save_failure("Large finite gradient", kind="large_gradient", norm=norm)
        else:
            save_failure("Large finite gradient", indices, seed, kind="large_gradient", norm=norm)

    learner.anomaly_hook = capture_large_gradient

    if not args.resume or args.eval_at_start:
        initial_models = {}
        for name, module in learner.models.items():
            digestor = hashlib.sha256()
            layers = {}
            for key, value in module.named_parameters():
                cpu = value.detach().cpu()
                digestor.update(cpu.numpy().tobytes())
                layers[key] = {"mean": float(cpu.mean()), "std": float(cpu.std(unbiased=False))}
            initial_models[name] = {"sha256": digestor.hexdigest(), "parameters": layers}
        state = lane.state()
        obs, task, command, ref = conditions(cpu_bank, state, lane.last, lane.reference, lane.frame, lane.gate)
        with torch.no_grad():
            logits = actor_cpu(obs[:, None].expand(-1, 10, -1), task, command, ref)
            motion = actor_cpu.decoder.motion(logits)
        write_json(args.output / "initialization.json", {
            "metadata_only_controller": str(args.controller), "models": initial_models,
            "source_checkpoint": str(origin) if origin else None,
            "reward_version": args.reward_version, "actor_bootstrap_weight": args.actor_bootstrap_weight,
            "optimizer_state_sizes": {name: len(opt.state) for name, opt in learner.optimizers.items()},
            "counts": asdict(clock), "replay_size": replay.size,
            "normalization_counts": [float(model.state_norm.count), float(model.delta_norm.count)],
            "action_initial_min_mean_max": torch.stack((motion.amin(0), motion.mean(0), motion.amax(0))).tolist(),
        })
    if args.eval_at_start or (args.resume is None and 0 in args.checkpoint_at):
        evaluate_development()
    initial_checkpoint = 0 in args.checkpoint_at or (checkpoint_interval > 0 and migration is None)
    if args.eval_at_start or (initial_checkpoint and args.resume is None):
        last_saved = save()

    while (iteration < args.iterations and elapsed() < 60 * args.max_minutes
           and not (args.output / "stop_requested").exists()):
        tick = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if sampled_actor_update != clock.actor_updates:
            actor_cpu.load_state_dict(actor.state_dict())
            sampled_actor_update = clock.actor_updates
        real_before = clock.real
        real_physics, reward_mean, stats, health_rows = 0.0, 0.0, [], []
        for _ in range(args.steps_per_env):
            row, seconds, value = physical.collect(replay, exploration_rng)
            stats.append([tensor.to(device, non_blocking=True) for tensor in row])
            health_rows.append(physical.last_metrics)
            real_physics += seconds
            reward_mean += value / args.steps_per_env
        learner.synchronize()
        collected = perf_counter()
        if sum(row["valid"] for row in health_rows):
            normalized_pairs = tuple(torch.cat(values) for values in zip(*stats, strict=True))
            try:
                model.update_stats(*normalized_pairs)
            except FloatingPointError as exc:
                learner.failure_context = {"stage": "normalization", "physical_pairs": normalized_pairs}
                save_failure(exc)
                raise
        clock.real += args.envs * args.steps_per_env
        clock.real_valid += sum(row["valid"] for row in health_rows)
        wm_metrics, actor_metrics, critic_metrics = [], [], []
        candidate_count = 0
        for _ in range(clock.owed):
            cycle = clock.cycles
            clock.cycles += 1
            if replay.size >= WM_HORIZON:
                for _ in range(4):
                    try:
                        metrics = learner.fit(replay, sample_rng)
                    except (RuntimeError, FloatingPointError) as exc:
                        if "non-finite" in str(exc) or isinstance(exc, FloatingPointError):
                            save_failure(exc)
                        raise
                    if metrics is not None:
                        wm_metrics.append(metrics)
            if cycle < actor_ready_cycle:
                continue
            candidates = replay.actor_candidates()
            candidate_count = len(candidates)
            if not len(candidates):
                continue
            if not critic_calibrated:
                calibrate_value()
            if joint_started is None:
                joint_started = perf_counter()
                wm_warmup_s += joint_started - started
                write_json(args.output / "warmup.json", {"elapsed_s": wm_warmup_s, "counts": asdict(clock)})
            sample_started = perf_counter()
            seed, indices = replay.sample_actor(args.actor_batch, candidates, sample_rng, indices=True)
            sampled = perf_counter()
            seed = learner.transfer(seed)
            learner.synchronize()
            transferred = perf_counter()
            try:
                critic_batch, metrics = learner.actor_update(
                    seed, gradient_diagnostics=(args.gradient_diagnostics or
                        bool(learner.cvae_auxiliary and clock.actor_updates == 0) or
                        bool(args.gradient_diagnostics_every and cycle % args.gradient_diagnostics_every == 0))
                )
            except (FloatingPointError, RuntimeError) as exc:
                if isinstance(exc, FloatingPointError) or "non-finite" in str(exc):
                    save_failure(exc, indices, seed)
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
            try:
                critic_metrics.append(
                    learner.fit_critic(critic_batch) | {"update_s": perf_counter() - fitted}
                )
            except (RuntimeError, FloatingPointError) as exc:
                if "non-finite" in str(exc) or isinstance(exc, FloatingPointError):
                    save_failure(exc, indices, seed)
                raise
        iteration += 1
        if iteration % 25 == 0:
            starts.refresh_distribution()
        development_score = None
        eval_slot = int((elapsed() - spent) // eval_interval) if eval_interval else 0
        if iteration in args.checkpoint_at or eval_slot > last_eval_slot or (
            args.eval_every_steps
            and real_before // args.eval_every_steps != clock.real // args.eval_every_steps
        ):
            development_score = evaluate_development()
            last_eval_slot = eval_slot
        if migration is None:
            for mark in MILESTONES:
                if real_before < mark <= clock.real:
                    checkpoints.milestone(mark, diagnostic_pair())
        row = {
            "iteration": iteration,
            "counts": asdict(clock),
            "reward": reward_mean,
            "physical_validity": health_rows,
            "actor_candidate_count": candidate_count,
            "normalization": {
                key: {"count": float(norm.count), "mean": norm.mean.tolist(), "scale": norm.scale.tolist()}
                for key, norm in (("state", model.state_norm), ("delta", model.delta_norm))
            },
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
        if iteration in args.checkpoint_at or development_score is not None and args.eval_every_minutes:
            last_saved = save()
        elif checkpoint_interval:
            current_slot = int(elapsed() // checkpoint_interval)
            if current_slot > checkpoint_slot:
                last_saved = save()
                checkpoint_slot = current_slot
        elif iteration % args.checkpoint_every == 0:
            last_saved = save()

    if args.eval_at_end and last_eval_real != clock.real:
        evaluate_development()
    if last_saved is None or last_saved.name != f"block_{iteration:08d}":
        last_saved = save()
    checkpoints.alias(args.output, "final", last_saved.relative_to(args.output))
    write_json(
        args.output / "summary.json",
        {
            "counts": asdict(clock),
            "iterations": iteration,
            "origin_iteration": origin_iteration, "origin_real": origin_real,
            "local_elapsed_s": elapsed() - spent,
            "replay_bytes": replay.bytes,
            "preparation_s": preparation_s,
            **({"wm_warmup_s": wm_warmup_s} if migration is not None else {}),
            "elapsed_s": elapsed(),
            "best_score": best_score,
        },
    )


def evaluation_actor(args, original, scene, output):
    checkpoint = args.checkpoint / "teacher.pt" if args.checkpoint.is_dir() else args.checkpoint
    header = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    historical = "policy_action" not in header["identity"]
    lane = original.open(
        [Path(scene["path"])], output / "scene.xml", args.cpus, with_tables=False
    )
    try:
        architecture = header.get("architecture_id", "m1_command_latent_deterministic_v1")
        if architecture == CVAE_ARCHITECTURE_ID:
            actor = new_cvae_actor(lane.bank.execution_spec, args.device, historical=historical)
        elif architecture == "m1_command_latent_deterministic_v1":
            actor = new_pd_actor(lane.bank.execution_spec, args.device, historical=historical)
        else:
            raise ValueError(f"Unknown Teacher architecture {architecture}")
        identity = {
            "controller": digest(args.controller),
            "control": lane.bank.prior_identity["control"],
            "execution": PD_CONTROL,
            "gripper": GRIPPER_CONTROL,
            "policy_action": POLICY_ACTION_CONTRACT,
        }
    finally:
        lane.close()
    read_teacher(checkpoint, actor, identity, allow_historical=True)
    return actor.eval()


def evaluate(args):
    catalog = balanced_layouts(args.clean, args.split, args.per_count, args.seed)
    if getattr(args, "episode_id", None) is not None:
        catalog = [row for row in catalog if row["episode_id"] == args.episode_id]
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
                prior_policy=getattr(args, "prior_policy", False),
                cvae_diagnostics=getattr(args, "cvae_diagnostics", False),
                traces=getattr(args, "traces", False),
            )
        )
    write_json(
        args.output / "results.json",
        {"control": PD_CONTROL, "gripper": GRIPPER_CONTROL,
         "policy": "prior" if getattr(args, "prior_policy", False) else "posterior", "score": development_rank(rows), "scenes": rows}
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
