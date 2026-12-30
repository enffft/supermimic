"""Physical online latent distillation using the successful pure-PD Teacher."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import torch

from supermimic.sugarv2.ball_teacher import CONTACT, TCP, BALL, Q, ASSIST_OPENING_M
from supermimic.kinematics.rotations import heading_yaw, quat_apply_inverse, wrap_to_pi
from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    ObservationHistory,
    conditions,
    motor_coordinates,
)
from supermimic.sugarv2.command_latent_cvae import CVAECommandLatentTeacher
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import (
    balanced_layouts,
    physical_evaluate,
    restore,
    restore_reward,
)
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_ppo import gpu_utilization
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    TASK, IMPACT, LIFT, RELEASE, GRASP_END, TOOL, PLACED,
    PLACE,
    REF_TCP,
    RELEASED,
)
from supermimic.sugarv2.dynamic_train import process_resources
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import (
    SCHEMA,
    CVAE_STUDENT_CONTRACT,
    STUDENT_CONTRACT,
    AnchorReplay,
    DaggerReplay,
    LatentStudent,
    imitation_loss,
    load_teacher,
    select_motor,
    teacher_labels,
    warm_start_student,
)
from supermimic.sugarv2.tracking_control import (
    GRIPPER_CONTROL, PD_CONTROL, POLICY_ACTION_CONTRACT, new_cvae_actor, new_pd_actor,
    reference_gripper_motion,
)
from supermimic.sugarv2.tracking_checkpoint import capture_rng, restore_rng
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward, rotation_error_squared
from supermimic.sugarv2.tracking_rsi import (
    PHASES,
    DifficultStarts,
    Recoverability,
    RecoveryConfig,
    Workspace,
    phases,
    snapshot,
)
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows, valid_state

POOL_SCHEMA = "m1_dagger_physical_rsi"
ALIGNMENT_SCHEMA = "m1_cvae_dagger_alignment_labels_v1"
EXPERT_SCHEMA = "m1_cvae_dagger_expert_rollouts_v1"
ADAPTIVE_EXPERT_SCHEMA = "m1_cvae_dagger_adaptive_physical_v1"
RESET_REASONS = ("native_failure", "severe_tracking", "episode_limit", "invalid_physics", "success")


def student_rank(rows):
    return (
        sum(int(row["success"]) for row in rows),
        sum(row["placements"] for row in rows),
        sum(sum(int(target["lift"]) for target in row["per_target"]) for row in rows),
        sum(row["coverage_tracking_score"] for row in rows) / len(rows),
        -sum(row["falls"] for row in rows),
        -sum(row["drops"] for row in rows),
    )


def reference_contract(path):
    return (str(path.resolve()), digest(path / "record.json"), digest(path / "episode.npz"))


def paths_contract(bank):
    return [reference_contract(path) for path in bank.paths]


def open_lane(args, original, catalog, output, envs=None):
    lane = original.open(
        [Path(row["path"]) for row in catalog],
        output,
        args.cpus,
        replicas=envs,
        with_tables=False,
        evaluation=True,
        seed=args.seed,
    )
    # This flag selects the C-group physical capture/release protocol. The
    # Student execution path deliberately does not apply the reference jaw.
    lane.bank.reference_gripper = True
    return lane


def healthy(lane, state):
    return valid_state(state, lane.qpos, lane.qvel)


def physical_snapshot(lane, history, reward, rows):
    return snapshot(lane, history, reward, rows) | {"controls": lane.controls[rows].clone()}


def safe_snapshot_rows(lane, state, valid):
    ref = lane.bank.at(lane.reference, lane.frame)
    held = lane.gate[:, ASSIST_ACTIVE].bool() | (state[:, CONTACT] > 0.5).all(-1)
    return (
        valid
        & (state[:, 2] - lane.floor > 0.24)
        & ((state[:, :2] - ref[:, :2]).norm(dim=-1) < 0.18)
        & (rotation_error_squared(state[:, 3:7], ref[:, 3:7]) < 0.30**2)
        & ((state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1) < 0.12)
        & (~lane.gate[:, PLACE].bool() | lane.gate[:, RELEASED].bool() | held)
    )


def tracking_offsets(bank, state, clip, frame):
    ref = bank.at(clip, frame)
    return torch.stack(((state[:, :2] - ref[:, :2]).norm(dim=-1),
                        wrap_to_pi(heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])).abs(),
                        (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1)), -1)


class SevereTracking:
    """Sustained tracking deviation plus the existing workspace recovery test."""

    def __init__(self, lane, *, steps=20, xy=0.35, orientation=0.75, tcp=0.30):
        self.steps, self.xy, self.orientation, self.tcp = steps, xy, orientation, tcp
        self.age = torch.zeros(lane.count, dtype=torch.long)
        self.recovery = Recoverability(
            lane.count, Workspace(lane.model, lane.tcp_offset.numpy()), RecoveryConfig(steps=steps)
        )

    def reset(self, rows):
        self.age[rows] = 0
        self.recovery.reset(rows)

    def observe(self, lane, before, following, clip, frame, gate, done, switch, valid):
        bank = lane.bank
        ref = bank.at(clip, frame)
        xy = (following[:, :2] - ref[:, :2]).norm(dim=-1)
        orientation = rotation_error_squared(following[:, 3:7], ref[:, 3:7]).sqrt()
        tcp = (following[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1)
        stage = phases(bank, clip, frame, gate)
        # TCP is most meaningful in manipulation. Keep mild tracking errors
        # and ordinary waits available for online correction.
        bad = (xy > self.xy) | (orientation > self.orientation) | ((stage >= 2) & (tcp > self.tcp))
        active = valid & ~done & ~switch
        self.age = torch.where(active & bad, self.age + 1, 0)
        waiting = torch.zeros_like(done)
        for wait in (lane.grasp_wait_step, lane.basket_wait_step):
            if wait is not None:
                waiting |= wait.frozen
        # The existing reachability diagnostic expects finite geometry.
        safe_before = torch.where(valid[:, None], before, before.new_zeros(before.shape))
        safe_after = torch.where(valid[:, None], following, safe_before)
        safe_before[:, 3] = torch.where(valid, safe_before[:, 3], 1.0)
        safe_after[:, 3] = torch.where(valid, safe_after[:, 3], 1.0)
        unrecoverable = self.recovery.observe(
            bank, safe_before, safe_after, clip, frame, gate, waiting, ~active
        )
        return active & ((self.age >= self.steps) | unrecoverable)

    def state_dict(self):
        return {
            "age": self.age,
            "recovery_age": self.recovery.age,
            "first": self.recovery.first,
            "initial_distance": self.recovery.initial_distance,
        }

    def load_state_dict(self, state):
        self.age.copy_(state["age"])
        self.recovery.age.copy_(state["recovery_age"])
        self.recovery.first.copy_(state["first"])
        self.recovery.initial_distance.copy_(state["initial_distance"])


def packed_inputs(lane, history, device, *, host=False):
    state = lane.state().clone()
    clip, frame, gate = lane.reference.clone(), lane.frame.clone(), lane.gate.clone()
    obs, task, command, future = conditions(lane.bank, state, lane.last, clip, frame, gate)
    window = history.push(obs)
    host_inputs = (window, task, command, future)
    inputs = host_inputs if host else tuple(value.to(device) for value in host_inputs)
    return (
        state,
        clip,
        frame,
        gate,
        inputs,
    )


@torch.no_grad()
def query_teacher(teacher, bank, inputs, clip, frame, gate):
    latent, motion = teacher_labels(teacher, bank, *inputs, clip, frame, gate)
    return latent.cpu(), motion.cpu()


def generate_pool(args):
    original = assets(args.controller)
    adaptive = getattr(args, "adaptive_assets", False)
    catalog = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    lane = open_lane(
        args, original, catalog, args.output / "scene.xml", min(args.envs, len(catalog))
    )
    try:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        uses_alignment = bool(getattr(args, "alignment_stride", 0))
        contract = CVAE_STUDENT_CONTRACT if isinstance(teacher, CVAECommandLatentTeacher) else STUDENT_CONTRACT
        if uses_alignment and contract != CVAE_STUDENT_CONTRACT:
            raise ValueError("Prior alignment requires a CVAE Teacher")
        labels = args.output / "alignment" if uses_alignment else None
        if labels is not None:
            labels.mkdir()
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        starts = DifficultStarts(lane, history, reward, (0.3, 0.3, 0.4))
        stats = collect_teacher_rollouts(
            args, lane, teacher, catalog, history, labels, "train", starts=starts, reward=reward,
            expert=adaptive, adaptive=adaptive,
        )
        references = paths_contract(lane.bank)
        starts.refresh_distribution()
        torch.save(
            {
                "schema": POOL_SCHEMA,
                "identity": identity,
                "contract": contract,
                "references": references,
                "starts": starts.state_dict(),
            },
            args.output / "pool.pt",
        )
        actual_phases = torch.tensor([phase for bucket in starts.pool.values() for phase, _, _ in bucket])
        write_json(
            args.output / "manifest.json",
            {
                "identity": identity,
                "references": len(catalog),
                "pool_rows": starts.online_length,
                "covered_bins": len(starts.pool),
                "phase_snapshots": dict(zip(PHASES, actual_phases.bincount(minlength=8).tolist(), strict=True)),
                "total_bins": sum(starts.sizes),
                "bin_coverage": len(starts.pool) / sum(starts.sizes),
                "references_covered": len({int(shard["reference"][i]) for bucket in starts.pool.values()
                                           for _, _, (chunk, i) in bucket
                                           for shard in [starts.online_shards[chunk]]}),
                "pool_bytes": (args.output / "pool.pt").stat().st_size,
                **{key: value for key, value in stats.items() if key != "shards"},
            },
        )
    finally:
        lane.close()
    if labels is not None:
        validation = balanced_layouts(
            args.clean, "validation", args.alignment_validation_per_count, args.seed
        )
        if not validation or {row["layout"] for row in catalog} & {row["layout"] for row in validation}:
            raise ValueError("Alignment requires disjoint train and validation layouts")
        with_lane = open_lane(
            args, original, validation, labels / "validation.xml", min(args.envs, len(validation))
        )
        try:
            validation_stats = collect_teacher_rollouts(
                args, with_lane, teacher, validation, ObservationHistory(with_lane.count),
                labels, "validation", expert=adaptive, adaptive=adaptive,
            )
            validation_references = paths_contract(with_lane.bank)
        finally:
            with_lane.close()
        write_json(labels / "manifest.json", {
            "schema": ADAPTIVE_EXPERT_SCHEMA if adaptive else ALIGNMENT_SCHEMA,
            "identity": identity,
            "contract": contract,
            "stride": args.alignment_stride,
            "train": stats | {"references": references},
            "validation": validation_stats | {"references": validation_references},
        })


def generate_expert(args):
    original = assets(args.controller)
    train_catalog = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    validation = balanced_layouts(
        args.clean, "validation", args.alignment_validation_per_count, args.seed
    )
    if (not train_catalog or not validation
            or {r["layout"] for r in train_catalog} & {r["layout"] for r in validation}):
        raise ValueError("Expert collection requires disjoint train and validation layouts")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": EXPERT_SCHEMA, "contract": CVAE_STUDENT_CONTRACT,
                "stride": args.alignment_stride}
    for split, catalog in (("train", train_catalog), ("validation", validation)):
        lane = open_lane(
            args, original, catalog, args.output / f"{split}.xml", min(args.envs, len(catalog))
        )
        try:
            teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
            if not isinstance(teacher, CVAECommandLatentTeacher):
                raise ValueError("Expert collection requires a CVAE Teacher")
            manifest["identity"] = identity
            stats = collect_teacher_rollouts(
                args, lane, teacher, catalog, ObservationHistory(lane.count), args.output, split,
                expert=True,
            )
            manifest[split] = stats | {
                "references": paths_contract(lane.bank),
                "layouts": [{"layout": r["layout"], "ball_count": r["ball_count"]} for r in catalog],
            }
        finally:
            lane.close()
    write_json(args.output / "manifest.json", manifest)


def collect_teacher_rollouts(args, lane, teacher, catalog, history, labels, split, *,
                             starts=None, reward=None, expert=False, adaptive=False):
    monitor = PhysicsMonitor(lane)
    phase_counts = torch.zeros(len(PHASES), dtype=torch.long)
    transitions = invalid_count = rejected_count = success = 0
    shards = []
    coverage = torch.zeros((4, 4, len(PHASES)), dtype=torch.long)
    complete_layouts = []
    started = perf_counter()
    for start in range(0, len(catalog), lane.count):
        size = min(lane.count, len(catalog) - start)
        refs = start + torch.arange(lane.count).clamp_max(size - 1)
        lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        history.reset(lane.rows)
        if reward is not None:
            reward.reset(lane.rows)
        alive = lane.rows < size
        complete = torch.zeros_like(alive)
        stamp = torch.full_like(lane.rows, -1)
        samples = []
        pending = []
        for step in range(args.steps):
            state, clip, frame, gate, host_inputs = packed_inputs(lane, history, args.device, host=True)
            inputs = tuple(v.to(args.device) for v in host_inputs)
            latent, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
            finite = healthy(lane, state) & finite_rows(latent, motion, *host_inputs)
            motor = motion_to_motor23(
                torch.where(finite[:, None], motion, teacher.decoder.action_center.cpu()),
                lane.bank.execution_spec,
            )
            before = monitor.before()
            following, _, done, _switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            valid = finite & healthy(lane, following) & ~warning & ~reset
            successful = alive & valid & events[-1]
            complete |= successful
            success += int(successful.sum())
            transitions += int(alive.sum())
            invalid_count += int((alive & ~valid).sum())
            if labels is not None:
                keep = alive & valid & ((step + lane.rows) % args.alignment_stride == 0)
                if adaptive:
                    keep &= step >= 9
                if keep.any():
                    window, task, command, future = host_inputs
                    samples.append({
                        "history": window[keep], "task": task[keep], "command": command[keep],
                        "teacher_latent": latent[keep], "teacher_motion": motion[keep],
                        "phase": phases(lane.bank, clip, frame, gate)[keep],
                    })
                    if expert:
                        samples[-1].update(
                            clip=clip[keep], frame=frame[keep], target=gate[keep, TASK],
                            executed_motor=motor[keep],
                        )
                    if adaptive:
                        samples[-1].update(future=future[keep], tracking=tracking_offsets(lane.bank, state, clip, frame)[keep],
                                          disturbance=torch.zeros(int(keep.sum()), dtype=torch.long),
                                          strength=torch.zeros(int(keep.sum())),
                                          episode_id=torch.tensor([r["episode_id"] for r in catalog[start:start+size]])[clip[keep]-start])
            alive &= valid & ~done
            if starts is not None:
                current = lane.state()
                stage = phases(lane.bank, lane.reference, lane.frame, lane.gate)
                key = starts.key(lane.reference, lane.frame) * 8 + stage
                safe = safe_snapshot_rows(lane, current, alive)
                if adaptive and step < 9:
                    safe &= False
                rejected_count += int((alive & ~safe).sum())
                ids = (safe & (key != stamp)).nonzero(as_tuple=True)[0]
                if len(ids):
                    data = physical_snapshot(lane, history, reward, ids)
                    if adaptive:
                        pending.append((ids, data, stage[ids]))
                    else:
                        starts.add(data, stage[ids])
                        phase_counts += stage[ids].bincount(minlength=len(PHASES))
                    stamp[ids] = key[ids]
            if not alive.any():
                break
        for ids, data, stage in pending:
            keep = complete[ids]
            if keep.any():
                starts.add({key: value[keep] for key, value in data.items()}, stage[keep])
                phase_counts += stage[keep].bincount(minlength=len(PHASES))
        if labels is not None and samples:
            shard = {key: torch.cat([row[key] for row in samples]) for key in samples[0]}
            if expert:
                complete_layouts.extend(catalog[start + i]["layout"]
                                        for i in complete.nonzero(as_tuple=True)[0].tolist())
                if split == "train":
                    keep = complete[shard["clip"] - start]
                    shard = {key: value[keep] for key, value in shard.items()}
                counts = torch.tensor([r["ball_count"] for r in catalog[start:start + size]])
                flat = ((counts[shard["clip"] - start] - 1) * 4 + shard["target"])
                flat = flat * len(PHASES) + shard["phase"]
                coverage += flat.bincount(minlength=coverage.numel()).reshape_as(coverage)
            if len(shard["phase"]):
                name = f"{split}_{start:04d}.pt"
                save_atomic(labels / name, shard)
                entry = {"file": name, "rows": len(shard["phase"])}
                if expert:
                    entry["sha256"] = digest(labels / name)
                shards.append(entry)
        print(json.dumps({
            "split": split, "references": start + size, "success": success,
            "pool_rows": starts.online_length if starts is not None else 0,
            "alignment_rows": sum(item["rows"] for item in shards),
        }), flush=True)
    return {
        "shards": shards,
        "collected_transitions": transitions,
        "invalid_transitions": invalid_count,
        "unsafe_snapshot_candidates": rejected_count,
        "teacher_complete_success": success,
        "phase_admissions": dict(zip(PHASES, phase_counts.tolist(), strict=True)),
        "seconds": perf_counter() - started,
    } | ({
        "complete_layouts": complete_layouts,
        "coverage": {
            str(count): {
                str(target): dict(zip(PHASES, coverage[count - 1, target - 1].tolist(), strict=True))
                for target in range(1, count + 1)
            } for count in range(1, 5)
        },
    } if expert else {})


def load_pool(path, starts, identity, references, contract=STUDENT_CONTRACT):
    if path.is_dir():
        path /= "pool.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["schema"], saved["identity"], saved["contract"], saved["references"]) != (
        POOL_SCHEMA,
        identity,
        contract,
        references,
    ):
        raise ValueError("Physical RSI pool must match this Teacher and ordered training catalogue")
    source = saved["starts"]
    starts.seed_shards = source["online_shards"]
    for key, bucket in source["online_pool"].items():
        starts.pool[key] = [(phase, True, handle) for phase, _, handle in bucket]
    for count, (keys, _) in source["distribution"].items():
        starts.groups[count].update(keys.tolist())
    if not starts.pool:
        raise ValueError("Empty physical RSI pool")
    starts.refresh_distribution()
    return digest(path)


class PhysicalDagger:
    def __init__(self, args, lane, teacher, student, starts, replay, rng):
        self.args, self.lane, self.teacher, self.student = args, lane, teacher, student
        self.starts, self.replay, self.rng = starts, replay, rng
        self.history = starts.history
        self.monitor = PhysicsMonitor(lane)
        self.termination = SevereTracking(
            lane,
            steps=args.severe_steps,
            xy=args.severe_xy,
            orientation=args.severe_orientation,
            tcp=args.severe_tcp,
        )
        self.steps = 0
        self.last_snapshot = torch.full_like(lane.rows, -1)
        self.length = torch.zeros_like(lane.rows)
        self.episode_placements = torch.zeros_like(lane.rows)
        self.adaptive = bool(getattr(args, "adaptive_normal", None))
        self.gait = None
        self.policy_version = 0
        if self.adaptive:
            from supermimic.sugarv2.student_dagger_adaptive import RECOVERY

            self.recovery_limits = torch.tensor(RECOVERY["limits"])
            self.takeover_age = torch.zeros_like(lane.rows)
            self.takeover_bin = torch.full_like(lane.rows, -1)
            self.takeover_stable = torch.zeros_like(lane.rows)
            self.takeover_cooldown = torch.zeros_like(lane.rows)

    TAKEOVER_STATE = ("takeover_age", "takeover_bin", "takeover_stable", "takeover_cooldown")

    def select_takeovers(self, tracking, clip, frame, valid, probability):
        active = self.takeover_age > 0
        available = max(0, round(probability * self.lane.count) - int(active.sum()))
        if available:
            risk = (tracking / self.recovery_limits).amax(-1)
            candidates = valid & ~active & (self.takeover_cooldown == 0)
            candidates &= (risk > 1.5) & (risk < 4.) & (self.termination.age == 0)
            ids = candidates.nonzero(as_tuple=True)[0]
            ids = ids[torch.randperm(len(ids), generator=self.rng)[:available]]
            self.takeover_bin[ids] = self.starts.key(clip[ids], frame[ids])
            self.starts.takeovers.index_add_(0, self.takeover_bin[ids], torch.ones_like(ids))
            active[ids] = True
        return active & valid

    def finish_takeovers(self, executed, ending, tracking):
        self.takeover_cooldown.sub_(1).clamp_min_(0)
        self.takeover_age += executed.long()
        stable = (tracking <= self.recovery_limits).all(-1)
        self.takeover_stable.copy_(torch.where(executed & stable, self.takeover_stable + 1, 0))
        recovered = executed & ~ending & (self.takeover_age >= 12) & (self.takeover_stable >= 8)
        keys = self.takeover_bin[recovered]
        self.starts.recovered.index_add_(0, keys, torch.ones_like(keys))
        finish = recovered | ending | (self.takeover_age >= 36)
        self.takeover_bin[finish] = -1
        self.takeover_age[finish] = 0
        self.takeover_stable[finish] = 0
        self.takeover_cooldown[finish] = 40
        return int(recovered.sum())

    def reset(self, ids):
        self.starts(ids)
        dynamic = ids[self.starts.source[ids] >= 2] if self.starts.student is not None else ids[:0]
        controls = self.lane.controls[dynamic].clone()
        self.lane.apply_action(self.lane.last)
        self.lane.controls[dynamic] = controls
        self.lane.io.write_control(self.lane.controls)
        self.termination.reset(ids)
        self.last_snapshot[ids] = -1
        self.length[ids] = 0
        self.episode_placements[ids] = 0
        if self.gait is not None:
            self.gait.history.clear(ids, reset=True)
        if self.adaptive:
            self.takeover_age[ids] = 0
            self.takeover_bin[ids] = -1
            self.takeover_stable[ids] = 0
            self.takeover_cooldown[ids] = 0
        valid = self.pre_valid()
        if not valid[ids].all():
            torch.save(physical_snapshot(self.lane, self.history, self.starts.reward,
                                         ids[~valid[ids]]), self.args.output / "invalid_restore.pt")
            raise RuntimeError("RSI restoration produced invalid physical state")

    def pre_valid(self):
        return (healthy(self.lane, self.lane.state()) & finite_rows(self.lane.last)
                & (finite_rows(self.history.window) | ~self.history.ready))

    @torch.no_grad()
    def collect(self):
        local_start = perf_counter()
        lane, bank, args = self.lane, self.lane.bank, self.args
        pre_valid = self.pre_valid()
        bad = (~pre_valid).nonzero(as_tuple=True)[0]
        if len(bad):
            path = args.output / "first_pre_invalid.pt"
            if not path.exists():
                torch.save(physical_snapshot(lane, self.history, self.starts.reward, bad), path)
            if self.starts.student is not None:
                self.starts.student.interrupt(bad, "invalid")
            self.reset(bad)
            pre_valid = self.pre_valid()
        if self.gait is not None:
            old_history, old_ready = self.history.window, self.history.ready.clone()
        state, clip, frame, gate, host_inputs = packed_inputs(
            lane, self.history, args.device, host=True
        )
        inference_start = perf_counter()
        inputs = tuple(v.to(args.device) for v in host_inputs)
        history, task, command, _ = inputs
        teacher_z, teacher_motion = query_teacher(self.teacher, bank, inputs, clip, frame, gate)
        _, student_motion, _ = self.student(history, task, command)
        student_motion = student_motion.cpu()
        inference_s = perf_counter() - inference_start
        valid = (
            finite_rows(
                *host_inputs,
                teacher_z,
                teacher_motion,
                student_motion,
            )
            & pre_valid
        )
        probability = args.teacher_probability * max(
            0.0, 1 - self.steps / max(1, args.teacher_decay_steps)
        )
        if self.adaptive:
            tracking = tracking_offsets(bank, state, clip, frame)
            student_motion = reference_gripper_motion(student_motion, bank, clip, frame, gate)
            teacher_rows = self.select_takeovers(tracking, clip, frame, valid, probability)
        else:
            teacher_rows = torch.rand(lane.count, generator=self.rng) < probability
        gait_fields, gait_stats = {}, {}
        if self.gait is not None:
            gait_events, gait_fields, gait_stats = self.gait.observe(
                lane, self.starts.reward, self.history, old_history, old_ready, host_inputs, state,
                clip, frame, gate, student_motion, teacher_motion, teacher_z, tracking,
                valid & ~teacher_rows & (self.termination.age == 0),
            )
        pre_stage = phases(bank, clip, frame, gate)
        dynamic = self.starts.student
        if dynamic is not None:
            student_valid = valid & ~teacher_rows
            allowed = student_valid & (self.termination.age == 0)
            safe_rows = safe_snapshot_rows(lane, state, allowed)
            dynamic.prepare({"clip": clip, "frame": frame, "target": gate[:, TASK], "phase": pre_stage,
                             "command": host_inputs[2], "teacher_latent": teacher_z,
                             "teacher_motion": teacher_motion},
                            state, tracking, student_valid, allowed, safe_rows, gait_events, self.gait.history.age,
                            old_history, old_ready)
        safe = self.teacher.decoder.action_center.cpu().expand_as(student_motion)
        motor = select_motor(
            torch.where(valid[:, None], teacher_motion, safe),
            torch.where(valid[:, None], student_motion, safe),
            teacher_rows,
            bank.execution_spec,
        )
        tracking_error = (tracking[:, 0] if self.adaptive else
                          (bank.at(clip, frame)[:, :2] - state[:, :2]).norm(dim=-1))
        before = self.monitor.before()
        start = perf_counter()
        following, reward_frame, done, switch, events, _ = lane.step(motor)
        physics_s = perf_counter() - start
        warning, auto_reset = self.monitor.after(before)
        center, scale = motor_coordinates(bank.execution_spec)
        actual_motion = center + motor * scale
        expected = torch.cat((actual_motion, actual_motion[:, -1:]), -1)
        executed = torch.isclose(lane.controls[:, lane.motors], expected, rtol=0.0, atol=3e-6).all(
            -1
        )
        valid &= healthy(lane, following) & ~warning & ~auto_reset & executed
        self.starts.observe(clip, frame, tracking_error, valid=valid)
        # Use the outgoing task's state and frame together, before switch.
        severe = self.termination.observe(
            lane, state, following, clip, reward_frame, gate, done, switch, valid
        )
        self.length += 1
        self.episode_placements += (events[3] & valid).long()
        timeout = self.length >= args.episode_limit
        ending = done | severe | timeout | ~valid
        # Finite terminal/near-failure transitions retain their corrective label.
        # The physically invalid rows are excluded from both replay and RSI.
        marks = bank.events[clip, gate[:, TASK]]
        offsets = frame[:, None] - marks[:, [IMPACT, LIFT, RELEASE]]
        grasp_window = (~gate[:, PLACE].bool()) & (offsets[:, 0] >= -50) & (frame <= marks[:, GRASP_END])
        lift_window = offsets[:, 1].abs() <= 25
        release_window = offsets[:, 2].abs() <= 25
        batch = {
            "phase": pre_stage,
            "target": gate[:, TASK],
            "event_offsets": offsets,
            "grasp_window": grasp_window,
            "lift_window": lift_window,
            "release_window": release_window,
            "history": self.history.window,
            "task": host_inputs[1],
            "command": host_inputs[2],
            "teacher_latent": teacher_z,
            "teacher_motion": teacher_motion,
            "executed_motor": motor,
            "teacher_executed": teacher_rows,
            "clip": clip,
            "frame": frame,
            "source": self.starts.source.clone(),
            **gait_fields,
        }
        coverage = {}
        if self.adaptive:
            relative_error = (tracking / self.recovery_limits).amax(-1)
            recovered = self.finish_takeovers(teacher_rows & valid, ending, tracking)
            batch.update(tracking=tracking,
                         policy_version=torch.full_like(frame, self.policy_version),
                         significant_deviation=relative_error > 1.,
                         recoverable_window=(relative_error < 5.) & ~severe & (self.termination.age == 0))
            online = valid & ~teacher_rows
            coverage = {
                "student_transitions": int(online.sum()),
                "student_by_target": gate[online, TASK].bincount(minlength=4).tolist(),
                "student_deviation": int((online & batch["significant_deviation"]).sum()),
                "student_deviation_histogram": torch.bucketize(
                    relative_error[online], relative_error.new_tensor([1., 1.5, 3., 5.]),
                ).bincount(minlength=5).tolist(),
                "student_recoverable_window": int((online & batch["recoverable_window"]).sum()),
                "takeover_recoveries": recovered,
                "takeover_budget": probability,
            }
        replay_start = perf_counter()
        self.replay.add({k: v[valid] for k, v in batch.items()})
        if self.gait is not None:
            counts = self.gait.record(batch, valid, gait_events)
            if counts:
                gait_stats["gait_stage_collection"] = counts
            self.gait.history.clear((switch & ~ending).nonzero().flatten())
        replay_s = perf_counter() - replay_start
        failures = valid & (ending if self.adaptive else (done | severe)) & ~events[-1]
        self.starts.fail(clip[failures], frame[failures])
        if dynamic is not None:
            dynamic.finish(batch | {"gate": gate}, valid, ending, switch, events)
        if args.online_pool:
            stage = phases(bank, lane.reference, lane.frame, lane.gate)
            stamp = self.starts.key(lane.reference, lane.frame) * 8 + stage
            eligible = safe_snapshot_rows(lane, lane.state(), valid & ~ending & (self.termination.age == 0))
            ids = (eligible & (stamp != self.last_snapshot)).nonzero(as_tuple=True)[0]
            if len(ids):
                ids = ids[torch.randperm(len(ids), generator=self.rng)[:12]]
                self.starts.add(physical_snapshot(lane, self.history, self.starts.reward, ids), stage[ids])
                self.last_snapshot[ids] = stamp[ids]
        self.steps += lane.count
        terminal = ending.nonzero(as_tuple=True)[0]
        reasons = [
            done & ~events[-1] & valid,
            severe,
            timeout & ~done & ~severe & valid,
            ~valid,
            events[-1] & valid,
        ]
        local = quat_apply_inverse(state[:, TOOL], state[:, BALL] - state[:, TCP])
        jaw = actual_motion[:, -1]
        radius_ok = local.norm(dim=-1) <= .045
        gap_ok = local[:, 0].abs() <= state[:, Q][:, -2:].mean(-1).maximum(jaw)
        eligible_capture = ~gate[:, PLACE].bool() & ~gate[:, RELEASED].bool() & ~gate[:, PLACED].bool() & ~gate[:, ASSIST_ACTIVE].bool()
        window = grasp_window & valid & eligible_capture
        result = {
            **coverage,
            **gait_stats,
            "grasp_window_count": int(window.sum()),
            "grasp_radius_count": int((window & radius_ok).sum()),
            "grasp_joint_eligibility_count": int((window & radius_ok & gap_ok & (jaw < ASSIST_OPENING_M)).sum()),
            "collected_transitions": lane.count,
            "valid_transitions": int(valid.sum()),
            "invalid_transitions": int((~valid).sum()),
            "valid_transition_ratio": float(valid.float().mean()),
            "normal_task_failures": int(failures.sum()),
            "numerical_failures": int((~valid).sum()),
            "phase_visits": pre_stage[valid].bincount(minlength=8).tolist(),
            "phase_failures": pre_stage[failures].bincount(minlength=8).tolist(),
            "failure_reference_progress_sum": float(((frame[failures] + 1) /
                                                     bank.length[clip[failures]]).sum()),
            "collected": lane.count,
            "valid": int(valid.sum()),
            "invalid": int((~valid).sum()),
            "teacher_executed": int((teacher_rows & valid).sum()),
            "physics_s": physics_s,
            "inference_s": inference_s,
            "replay_s": replay_s,
            "warning": int(warning.sum()),
            "automatic_reset": int(auto_reset.sum()),
            "termination": dict(zip(RESET_REASONS, [int(x.sum()) for x in reasons], strict=True)),
            "episode_lengths": self.length[terminal].tolist(),
            "episode_sources": self.starts.source[terminal].tolist(),
            "native_end_reasons": lane.end_reason[terminal].tolist(),
            "episode_placements": self.episode_placements[terminal].tolist(),
            "falls": int((events[0] & valid).sum()),
            "drops": int(((lane.assist_step[:, 3] | (lane.end_reason == 4)) & valid).sum()),
            "captures": int((lane.assist_step[:, 0] & valid).sum()),
            "lifts": int((events[1] & valid).sum()),
            "placements": int((events[3] & valid).sum()),
            "pre_invalid": len(bad),
            "student_motion_rmse": float(
                ((student_motion[valid] - teacher_motion[valid]) ** 2).mean().sqrt()
            )
            if valid.any()
            else None,
        }
        result["motion_rmse_by_group_si"] = (
            {
                name: float(
                    (
                        student_motion[valid][:, list(indices)]
                        - teacher_motion[valid][:, list(indices)]
                    )
                    .square()
                    .mean()
                    .sqrt()
                )
                for name, indices in ACTION_GROUPS.items()
            }
            if valid.any()
            else {}
        )
        if (~valid).any() and not (args.output / "first_invalid.pt").exists():
            ids = (~valid).nonzero(as_tuple=True)[0]
            torch.save(
                {
                    "state": state[ids],
                    "following": following[ids],
                    "motion": student_motion[ids],
                    "teacher_motion": teacher_motion[ids],
                    "motor": motor[ids],
                    "clip": clip[ids],
                    "frame": frame[ids],
                    "warning": warning[ids],
                    "auto_reset": auto_reset[ids],
                },
                args.output / "first_invalid.pt",
            )
        if len(terminal):
            self.reset(terminal)
        result["collect_s"] = perf_counter() - local_start
        return result

    def state_dict(self):
        return {
            "steps": self.steps,
            "last_snapshot": self.last_snapshot,
            "length": self.length,
            "episode_placements": self.episode_placements,
            "termination": self.termination.state_dict(),
            **({k: getattr(self, k) for k in self.TAKEOVER_STATE} if self.adaptive else {}),
        }

    def load_state_dict(self, state):
        self.steps = state["steps"]
        for k in ("last_snapshot", "length", "episode_placements"):
            getattr(self, k).copy_(state[k])
        self.termination.load_state_dict(state["termination"])
        if self.adaptive:
            for k in self.TAKEOVER_STATE:
                getattr(self, k).copy_(state[k])


def save_atomic(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    development = balanced_layouts(args.clean, "validation", getattr(args, "dev_per_count", 1), args.seed)
    if any(row["split"] != "train" for row in catalog) or (
        {Path(row["path"]).resolve() for row in catalog} & {Path(row["path"]).resolve() for row in development}
    ):
        raise ValueError("Training catalogue must contain only disjoint training layouts")
    args.output.mkdir(parents=True, exist_ok=False)
    lane = open_lane(args, original, catalog, args.output / "scene.xml", args.envs)
    gait = []
    try:
        train_lane(args, original, lane, development, catalog=catalog, gait_resources=gait)
    finally:
        for recovery in gait:
            recovery.close()
        lane.close()


def train_lane(args, original, lane, development, *, catalog=None, gait_resources=None):
    teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    student = LatentStudent(teacher).to(args.device)
    adaptive = bool(getattr(args, "adaptive_normal", None))
    turn_fraction = getattr(args, "turn_entry_fraction", 0.)
    turn_entries = None
    initialize_turn_entries = False
    fixed = None
    if adaptive:
        from supermimic.sugarv2.student_dagger_adaptive import (
            FixedPhysicalReplay, TurnEntryWindows, check_frozen, evaluate_motion, freeze_student_motion, motion_rank,
        )
    if adaptive or getattr(args, "expert_pool", None):
        from supermimic.sugarv2.student_dagger_alignment import evaluate_alignment

    if adaptive:
        freeze_student_motion(student, teacher)
    if getattr(args, "warm_start", None):
        migration = warm_start_student(student, args.warm_start, identity)
        write_json(args.output / "migration.json", migration)
    trainable = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    history = ObservationHistory(lane.count)
    reward = ReferenceTrackingReward(lane)
    start_mixture = (0.3, 0., 0.7) if adaptive else (0.3, 0.3, 0.4)
    starts = DifficultStarts(lane, history, reward, start_mixture, decay=0.995,
                             uniform_fraction=.3 if adaptive else 0.)
    references = paths_contract(lane.bank)
    pool_hash = load_pool(args.pool, starts, identity, references, student.contract)
    if adaptive:
        if turn_fraction:
            turn_entries = TurnEntryWindows(references)
        fixed = FixedPhysicalReplay(args.adaptive_normal, args.adaptive_disturbed, identity,
                                    references, args.clean, args.seed, turn_entries=turn_entries,
                                    provenance=getattr(args, "gait_coverage", False))
        if fixed.pool_sha256 != pool_hash:
            raise ValueError("Disturbance experts and online reset must share the same physical RSI")
    unified = getattr(args, "adaptive_expert", False)
    foundation = None
    replan_gate = getattr(args, "replanned_recovery_gate", None)
    if unified:
        from supermimic.sugarv2.student_adaptive_expert import (
            EXPERT_CONTRACT, CorrectionReplay, FoundationExpert, seed_verified, update,
        )

        replay = CorrectionReplay(args.replay_capacity, catalog)
        foundation = FoundationExpert(fixed, args.foundation_anchor_manifest)
    else:
        replay = DaggerReplay(args.replay_capacity)
    sampler, behavior = (torch.Generator().manual_seed(args.seed + i) for i in (1, 2))
    collector = PhysicalDagger(args, lane, teacher, student, starts, replay, behavior)
    gait = None
    if getattr(args, "gait_recovery", False):
        from supermimic.sugarv2.student_gait_recovery import GaitRecovery, RECOVERY_CONTRACT

        gait = collector.gait = GaitRecovery(lane, replay, args.seed,
                                             coverage=getattr(args, "gait_coverage", False),
                                             correction=replay if unified else None)
        if replan_gate:
            from supermimic.sugarv2.adaptive_expert_recovery import ReplannedRecovery, planner_contract

            evidence = json.loads(replan_gate.read_text())
            if not evidence["gate"] or evidence["contract"] != planner_contract(args):
                raise ValueError("Replanning requires passing physical evidence with a matching Teacher and planner")
            gait.replan = ReplannedRecovery(args, original, catalog, teacher)
        starts.gait_coverage = gait.coverage
        gait_resources.append(gait)
    initialize_gait = False
    latent_weight = 0. if getattr(args, "diagnostic_latent_ablation", False) else .1
    anchor_fraction = getattr(args, "anchor_fraction", 0.)
    anchor_count = round(args.batch * anchor_fraction)
    anchor, anchor_reference = None, None
    expert_path = getattr(args, "expert_pool", None)
    expert_fraction = getattr(args, "expert_fraction", 0.)
    initialize_expert = getattr(args, "expert_init_from_resume", False)
    expert_count = round(expert_fraction * args.batch)
    expert = None
    expert_rng = torch.Generator().manual_seed(args.seed + 3)
    if expert_path is not None:
        from supermimic.sugarv2.student_dagger_expert import ExpertReplay

        if not student.uses_prior:
            raise ValueError("Expert Replay requires a CVAE Student")
        expert = ExpertReplay(expert_path, identity, student.contract, references, args.clean, args.seed)
    if anchor_fraction and not args.resume:
        raise ValueError("Anchor requires a complete resume")
    if getattr(args, "anchor_init_from_resume", False) and not anchor_fraction:
        raise ValueError("Anchor initialization requires a positive fraction")
    development_contract = {"paths": [str(Path(r["path"]).resolve()) for r in development],
                            "steps": args.eval_steps}
    eval_env_batch = getattr(args, "eval_env_batch", None)
    contract = {
        "anchor_fraction": anchor_fraction,
        "latent_weight": latent_weight,
        "schema": SCHEMA,
        "collection_contract": 3,
        "sampling": [getattr(args, "grasp_fraction", 0.), getattr(args, "lift_release_fraction", 0.)],
        "student": student.contract,
        "identity": identity,
        "references": references,
        "pool": pool_hash,
        "training": {
            k: v
            for k, v in vars(args).items()
            if k
            in (
                "envs",
                "device",
                "cpus",
                "replay_capacity",
                "collect_steps",
                "updates",
                "batch",
                "lr",
                "seed",
                "recent_fraction",
                "teacher_probability",
                "teacher_decay_steps",
                "episode_limit",
                "severe_steps",
                "severe_xy",
                "severe_orientation",
                "severe_tcp",
                "online_pool",
            )
        },
    }
    if expert is not None:
        contract["expert"] = expert.reference | {"fraction": expert_fraction}
    if adaptive:
        contract["adaptive"] = {"version": 1, "pools": fixed.reference,
                                "data_mix": [.3, .2, .5], "development": development_contract}
    if turn_entries is not None:
        contract["turn_entry_sampling"] = turn_entries.contract | {"fraction_per_pool": turn_fraction}
    if gait is not None:
        contract["gait_recovery"] = RECOVERY_CONTRACT
        if anchor_count:
            contract["gait_anchor"] = {"version": 1, "quota": anchor_count, "sampling": "ball_then_phase"}
    if getattr(args, "student_rsi", False):
        from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT, STUDENT_RSI_V1, StudentStarts

        if gait is None or args.online_pool or not args.resume:
            raise ValueError("Student RSI requires a gait checkpoint and the legacy online pool disabled")
        contract["student_rsi"] = STUDENT_RSI_CONTRACT
        starts.student = gait.student_rsi = StudentStarts(
            starts, mixture=EXPERT_CONTRACT["rsi_mix"] if unified else None)
    if unified:
        contract["adaptive_expert"] = EXPERT_CONTRACT | {
            "mode": args.adaptive_expert_mode,
            "foundation_history": foundation.reference,
            "seed_sha256": digest(args.correction_seed) if args.correction_seed else None,
            "replanning_sha256": digest(replan_gate) if replan_gate else None,
        }
    recovery_replay = None
    recovery_assets = getattr(args, "recovery_assets", None)
    if getattr(args, "persistent_recovery", False):
        from supermimic.sugarv2.student_recovery_replay import (
            RECOVERY_REPLAY_CONTRACT, RecoveryReplay, import_assets, same_snapshot,
        )

        if starts.student is None or anchor_count != 128 or not adaptive or not args.gait_coverage:
            raise ValueError("Persistent Recovery Replay requires adaptive gait, dynamic RSI and 128 Anchor rows")
        validation_ids = [row["episode_id"] for row in balanced_layouts(args.clean, "validation", None, args.seed)]
        recovery_replay = gait.recovery_replay = RecoveryReplay(catalog, validation_ids, args.seed + 61)
        contract["persistent_recovery"] = RECOVERY_REPLAY_CONTRACT
    if eval_env_batch is not None:
        # Keep the training reference contract and explicitly identify scores
        # produced with a different evaluation batch size.
        development_contract = development_contract | {"env_batch": eval_env_batch}
    iteration, spent, best, best_policy = 0, 0.0, None, None
    expert_start_iteration = None
    interval_origin = 0.
    if args.resume:
        path = args.resume / "state.pt" if args.resume.is_dir() else args.resume
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        source_contract = {"latent_weight": .1, "anchor_fraction": 0.} | saved["contract"]
        initialize_student_rsi = starts.student is not None and "student_rsi" not in source_contract
        initialize_unified = unified and "adaptive_expert" not in source_contract
        if initialize_unified and (not initialize_student_rsi or args.correction_seed is None):
            raise ValueError("The first unified resume requires a reference-only training state and verified seed asset")
        migrate_student_rsi = (starts.student is not None and
                               source_contract.get("student_rsi") == STUDENT_RSI_V1)
        load_new_anchor = recovery_assets is not None
        initialize_anchor = getattr(args, "anchor_init_from_resume", False) or load_new_anchor
        if recovery_assets is not None and (recovery_replay is None or not initialize_student_rsi
                                            or "persistent_recovery" in saved):
            raise ValueError("Recovery assets require an explicit initialization from reference-only gait")
        if starts.student is not None or (gait is not None and anchor_count):
            # Check the exact legacy gait contract before permitting only the
            # explicitly enabled data-source additions for this run.
            expected = contract.copy()
            if initialize_unified:
                expected.pop("adaptive_expert")
            if recovery_assets is not None:
                expected.pop("persistent_recovery")
            if initialize_student_rsi:
                expected.pop("student_rsi")
                if saved["starts"]["online_length"] or "student_rsi" in saved:
                    raise ValueError("Student RSI migration expects the reference-only gait pool")
            elif migrate_student_rsi:
                expected["student_rsi"] = STUDENT_RSI_V1
            if initialize_anchor:
                expected.pop("gait_anchor", None)
                expected["anchor_fraction"] = 0.
            if saved["contract"] != expected:
                raise ValueError("Student RSI/Anchor migration requires the same complete gait training contract")
            if initialize_student_rsi or migrate_student_rsi:
                source_contract["student_rsi"] = STUDENT_RSI_CONTRACT
        if source_contract.get("collection_contract") == 2:
            source_contract = source_contract | {"collection_contract": 3, "sampling": contract["sampling"]}
        if getattr(args, "diagnostic_latent_ablation", False):
            if source_contract["latent_weight"] != .1:
                raise ValueError("Ablation requires the original latent loss checkpoint")
            source_contract = source_contract | {"latent_weight": 0.}
        if initialize_anchor:
            if source_contract["anchor_fraction"] or saved.get("anchor_reference") is not None:
                raise ValueError("Cannot recreate an existing fixed Anchor")
            source_contract = source_contract | {"anchor_fraction": anchor_fraction}
            if "gait_anchor" in contract:
                source_contract["gait_anchor"] = contract["gait_anchor"]
        if initialize_expert:
            if "expert" in source_contract or saved.get("expert_rng") is not None:
                raise ValueError("Cannot replace an existing Expert Replay contract")
            source_contract = source_contract | {"expert": contract["expert"]}
        if turn_entries is not None and "turn_entry_sampling" not in source_contract:
            initialize_turn_entries = source_contract == {
                key: value for key, value in contract.items() if key != "turn_entry_sampling"
            }
            if initialize_turn_entries:
                source_contract["turn_entry_sampling"] = contract["turn_entry_sampling"]
        if gait is not None and "gait_recovery" not in source_contract:
            prior = source_contract.get("turn_entry_sampling")
            if prior != {"version": 1, "half_window_frames": 10, "yaw_threshold_rad_s": .20,
                         "fraction_per_pool": .10}:
                raise ValueError("Expected the verified turn-entry checkpoint for gait recovery initialization")
            initialize_gait = True
            source_contract.pop("turn_entry_sampling")
            source_contract["gait_recovery"] = RECOVERY_CONTRACT
        if recovery_assets is not None:
            source_contract["persistent_recovery"] = contract["persistent_recovery"]
        if initialize_unified:
            source_contract["adaptive_expert"] = contract["adaptive_expert"]
        if source_contract != contract:
            raise ValueError("Student resume requires the same Teacher, RSI and training contract")
        student.load_learned_state(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        starts.load_state_dict(saved["starts"])
        if starts.student is not None:
            if initialize_student_rsi:
                starts.source[starts.source > 0] = 1
                starts.student.refresh()
            else:
                starts.student.load_state_dict(saved["student_rsi"], migrate_v1=migrate_student_rsi)
        replay.load_state_dict(saved["replay"])
        replay.migrate_metadata()
        if gait is not None:
            if initialize_gait:
                gait.migrate_replay()
            else:
                gait.load_state_dict(saved["gait_recovery"])
        if unified:
            foundation.load(contract, replay, initializing=path if initialize_unified else None)
            if initialize_unified:
                validation_ids = {row["episode_id"] for row in balanced_layouts(
                    args.clean, "validation", None, args.seed)}
                seed_report = seed_verified(args.correction_seed, replay, starts.student, contract, validation_ids)
                write_json(args.output / "adaptive_expert_seed.json", seed_report | contract["adaptive_expert"])
        if load_new_anchor:
            anchor_reference = import_assets(recovery_assets, recovery_replay, starts.student, contract,
                                             path, saved["iteration"])
            anchor = AnchorReplay.load(anchor_reference, contract, replay)
        elif initialize_anchor:
            anchor, anchor_reference = AnchorReplay.create(
                replay, args.output, path, saved["iteration"], contract, bank=lane.bank if gait is not None else None)
        elif anchor_fraction:
            anchor_reference = saved.get("anchor_reference")
            if anchor_reference is None:
                raise ValueError("Anchor checkpoint has no fixed data reference")
            anchor = AnchorReplay.load(anchor_reference, contract, replay)
        elif saved.get("anchor_reference") is not None:
            raise ValueError("Cannot resume an Anchor checkpoint with Anchor disabled")
        if recovery_replay is not None and not load_new_anchor:
            recovery_replay.load_state_dict(saved["persistent_recovery"])
            for serial, item in recovery_replay.cases.items():
                physical = starts.student.entries[1].get(serial)
                if physical is not None and not same_snapshot(physical["snapshot"], item["case"]["snapshot"]):
                    raise ValueError("Recovery Replay snapshot disagrees with its live Failure RSI state")
        restore(lane, lane.rows, saved["physical"], history=history)
        restore_reward(reward, lane.rows, saved["physical"])
        lane.controls.copy_(saved["physical"]["controls"])
        lane.io.write_control(lane.controls)
        collector.load_state_dict(saved["collector"])
        restore_rng(saved["rng"], lane, (sampler, behavior), torch.device(args.device))
        if fixed is not None or (expert is not None and not initialize_expert):
            expert_rng.set_state(saved["expert_rng"])
        iteration, spent, best = saved["iteration"], saved["elapsed_s"], saved["best_score"]
        if getattr(args, "interval_from_resume", False):
            interval_origin = spent
            if starts.student is not None and not getattr(args, "restart_interval_clock", False):
                interval_origin = saved.get("student_rsi_interval_origin", spent)
        if expert is not None:
            expert_start_iteration = iteration if initialize_expert else saved["expert_start_iteration"]
        best_policy = saved["best_policy"]
        same_development = (adaptive or bool(anchor_fraction)) and saved.get("development_contract") == development_contract
        if initialize_turn_entries or initialize_gait or starts.student is not None or (
                gait is not None and gait.coverage is not None):
            restored = physical_snapshot(lane, history, reward, lane.rows)
            if "end_reason" in saved["physical"]:
                restored["end_reason"] = lane.end_reason
            keys = restored if starts.student is not None else (
                "qpos", "qvel", "gate", "frame", "controls", "observation_history", "history_ready")
            for key in keys:
                torch.testing.assert_close(restored[key], saved["physical"][key], rtol=0, atol=1e-6)
            name = "gait_recovery" if initialize_gait else "turn_entry" if initialize_turn_entries else "gait_resume"
            write_json(args.output / f"{name}_migration.json", {
                "source": str(path.resolve()), "source_sha256": digest(path), "source_iteration": iteration,
                "source_elapsed_s": spent, "sampling": contract[
                    "turn_entry_sampling" if initialize_turn_entries else "gait_recovery"], "restore_verified": True,
            })
        if starts.student is not None:
            write_json(args.output / "student_rsi_resume.json", {
                "source_iteration": iteration, "initialized": initialize_student_rsi,
                "migrated_v1": migrate_student_rsi,
                "interval_origin_s": interval_origin, "source_elapsed_s": spent,
                "student_rsi": starts.student.report(), "anchor_reference": anchor_reference,
                "training_layout_ids": [row["episode_id"] for row in catalog],
                "validation_layout_ids": [row["episode_id"] for row in development],
            })
        if (unified and (initialize_unified or args.restart_interval_clock)
                or recovery_replay is not None and (load_new_anchor or args.restart_interval_clock)
                or initialize_expert or initialize_turn_entries or initialize_gait or (
                not same_development and getattr(args, "dev_per_count", 1) != 1)):
            best, best_policy = None, None
        if best_policy is not None:
            save_atomic(args.output / "best.pt", best_policy)
            if same_development or expert is not None:
                previous_best = path.resolve().parent.parent / "best_state"
                if previous_best.exists():
                    (args.output / "best_state").symlink_to(previous_best.resolve())
        del saved
    else:
        collector.reset(lane.rows)
    if recovery_replay is not None:
        gait.recovery_cases = args.recovery_cases(args, original, catalog, teacher, student,
                                                 recovery_replay, starts.student)
    # Decoder and expert are read-only. Exported Student policy includes the
    # frozen decoder, so evaluation needs only assets and Student checkpoint.
    teacher_weights = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
    frozen = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()
              if not k.startswith("encoder.")} if adaptive else None
    started = perf_counter()
    overhead = 0.

    def elapsed():
        return spent + perf_counter() - started - overhead

    recovery_options = {
        "steps": args.severe_steps,
        "xy": args.severe_xy,
        "orientation": args.severe_orientation,
        "tcp": args.severe_tcp,
    }

    def export(path):
        metadata = {"motion_only": True, "training_stage": "adaptive_online"} if adaptive else {}
        save_student(path, student, identity, iteration=iteration, steps=collector.steps,
                     recovery=recovery_options, **metadata)

    def log_overhead(name, started_at):
        nonlocal overhead
        seconds = perf_counter() - started_at
        if adaptive:
            overhead += seconds
        with (args.output / "overhead.jsonl").open("a") as log:
            log.write(json.dumps({"iteration": iteration, "phase": name, "seconds": seconds}) + "\n")

    def evaluate(*, baseline=False, recovery_boundary=False):
        nonlocal best, best_policy
        started_at = perf_counter()
        train_seconds = elapsed()
        folder = args.output / f"development_{iteration:08d}"
        folder.mkdir()
        student.eval()
        extra = {}
        if adaptive:
            def run_condition(label, strength):
                if eval_env_batch is None:
                    return evaluate_motion(args, original, student, development, folder / label,
                                           strength=strength, recovery_options=recovery_options)
                measured = []
                for start in range(0, len(development), eval_env_batch):
                    measured.extend(evaluate_motion(
                        args, original, student, development[start:start + eval_env_batch],
                        folder / label / f"batch_{start:02d}", strength=strength,
                        recovery_options=recovery_options))
                return measured

            rows = run_condition("normal", 0.)
            disturbed = run_condition("moderate", 1.)
            validation = evaluate_alignment(student, fixed.validation, args.batch, args.device, motion_only=True)
            ranked = motion_rank(rows, disturbed, validation["all"]["loss"])
            extra = {"disturbed": disturbed, "expert_validation": validation}
        else:
            rows = physical_evaluate(
                original, student, None, development, args.cpus, folder, args.eval_steps,
                reference_gripper=True, student_policy=True, student_recovery=recovery_options,
            )
            ranked = student_rank(rows)
        results = {"scenes": rows, "score": ranked, "elapsed_s": train_seconds if adaptive else elapsed(),
                   "steps": collector.steps, "iteration": iteration} | extra
        if expert is not None:
            results["expert_validation"] = evaluate_alignment(
                student, expert.validation, args.batch, args.device
            )
        anchor_probe = foundation.anchor if unified else anchor if anchor_count and gait is not None else None
        if anchor_probe is not None:
            # A deterministic training-data probe independent of SGD draws.
            with torch.no_grad():
                draws, unique = anchor_probe.sample(args.batch, torch.Generator().manual_seed(args.seed + 57))
                fields = ("history", "task", "command", "teacher_latent", "teacher_motion", "phase")
                batch = {key: draws[key].to(args.device) for key in fields}
                batch["anchor_sample"] = torch.ones(args.batch, dtype=torch.bool, device=args.device)
                _, terms = imitation_loss(student, batch, motion_only=True, phase_metrics=True)
            results["fixed_anchor_probe"] = {key: float(value) for key, value in terms.items()
                                              if key.startswith("anchor_")} | {"draws": args.batch, "unique": unique}
        if recovery_replay is not None:
            results["persistent_recovery"] = gait.recovery_cases.evaluate(
                iteration, folder, boundary=recovery_boundary)
        write_json(folder / "results.json", results)
        if not baseline and (not adaptive or iteration > 0) and iteration != expert_start_iteration and (
            best is None or tuple(best) < ranked
        ):
            best = ranked
            export(args.output / "best.pt")
            best_policy = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
        student.train()
        log_overhead("evaluation", started_at)
        return rows

    def checkpoint():
        started_at = perf_counter()
        saved_elapsed = elapsed()
        folder = args.output / f"checkpoint_{iteration:08d}"
        folder.mkdir()
        if adaptive:
            check_frozen(student, teacher, frozen, teacher_weights)
        if not all(
            torch.equal(v.cpu(), teacher_weights[k]) for k, v in teacher.state_dict().items()
        ):
            raise RuntimeError("Frozen Teacher parameters changed")
        if not all(
            torch.equal(v.cpu(), teacher_weights["decoder." + k])
            for k, v in student.decoder.state_dict().items()
        ):
            raise RuntimeError("Frozen Student Decoder changed")
        export(folder / "student.pt")
        physical = physical_snapshot(lane, history, reward, lane.rows)
        if starts.student is not None:
            physical["end_reason"] = lane.end_reason.clone()
        save_atomic(
            folder / "state.pt",
            {
                "contract": contract,
                "student": student.learned_state(),
                "optimizer": optimizer.state_dict(),
                "starts": starts.state_dict(),
                "replay": replay.state_dict(),
                "anchor_reference": anchor_reference,
                "development_contract": development_contract,
                "physical": physical,
                "collector": collector.state_dict(),
                "rng": capture_rng(lane, (sampler, behavior), torch.device(args.device)),
                "iteration": iteration,
                "elapsed_s": saved_elapsed if adaptive else elapsed(),
                "best_score": best,
                "best_policy": best_policy,
            } | ({
                "expert_rng": expert_rng.get_state(),
                "expert_start_iteration": expert_start_iteration,
            } if expert is not None else ({"expert_rng": expert_rng.get_state()} if adaptive else {}))
            | ({"gait_recovery": gait.state_dict()} if gait is not None else {})
            | ({"persistent_recovery": recovery_replay.state_dict()} if recovery_replay is not None else {})
            | ({"student_rsi": starts.student.state_dict(), "student_rsi_interval_origin": interval_origin}
               if starts.student is not None else {}),
        )
        link = args.output / "latest.tmp"
        link.symlink_to(folder.name)
        link.replace(args.output / "latest")
        if best_policy is not None and best_policy["iteration"] == iteration:
            best_link = args.output / "best_state.tmp"
            best_link.symlink_to(folder.name)
            best_link.replace(args.output / "best_state")
        if gait is not None and gait.coverage is not None:
            write_json(folder / "gait_coverage_layouts.json", {
                "layouts": gait.coverage.layout_counts(), "rsi_starts_by_stage": starts.gait_start_counts.tolist(),
            })
        if starts.student is not None:
            write_json(folder / "student_rsi.json", starts.student.report())
        if recovery_replay is not None:
            write_json(folder / "persistent_recovery.json", recovery_replay.report(starts.student))
        log_overhead("checkpoint", started_at)

    stop_block = iteration + getattr(args, "additional_blocks", 0) if getattr(args, "additional_blocks", None) else float("inf")
    initial_rows = evaluate(baseline=initialize_turn_entries or initialize_gait or recovery_replay is not None or unified)
    checkpoint()
    migration_check = 60 * getattr(args, "migration_check_minutes", 0.)

    def next_interval(interval):
        periods = (elapsed() - interval_origin) // interval
        return interval_origin + (periods + 1) * interval

    eval_interval = 60 * args.eval_every_minutes
    next_eval = next_interval(eval_interval)
    save_interval = 60 * (getattr(args, "checkpoint_every_minutes", None) or args.eval_every_minutes)
    next_save = next_interval(save_interval)
    if gait is not None and gait.replan is not None:
        gait.replan.submit(gait.replan.jobs)
    while iteration < stop_block and elapsed() < 60 * args.max_minutes and not (args.output / "stop_requested").exists():
        tick = perf_counter()
        cpu_tick = process_time()
        size_before = replay.clock
        collector.policy_version = iteration
        collection = [collector.collect() for _ in range(args.collect_steps)]
        recent = replay.clock - size_before
        if not recent:
            raise RuntimeError("No valid online DAgger supervision in collection block")
        gait_collection = {}
        if gait is not None and iteration % RECOVERY_CONTRACT["branch_interval"] == 0:
            gait_collection = gait.collect_teacher(args, original, catalog, teacher, iteration)
        replanned_collection = gait.replan.poll(replay, starts.student) if gait is not None and gait.replan else {}
        losses = []
        update_start = perf_counter()
        turn_mask = None
        if turn_entries is not None:
            turn_mask = torch.zeros(replay.capacity, dtype=torch.bool)
            turn_mask[:replay.size] = turn_entries.rows({
                key: replay.data[key][:replay.size] for key in ("task", "clip", "frame")
            })
        for _ in range(args.updates):
            sample_started = perf_counter()
            if unified:
                correct = replay.draw(args.batch//2, sampler, starts.student)
                basis, counts = foundation.draw(args.batch-len(correct["history"]), expert_rng)
                sample_time = perf_counter()-sample_started
                basis = {k:v.to(args.device) for k,v in basis.items()}
                correct = {k:v.to(args.device) for k,v in correct.items()}
                terms = update(student, optimizer, trainable, basis, correct, args.adaptive_expert_mode)
                losses.append(terms | {"sampling": replay.last_sampling | {
                    "foundation_sources": counts, "foundation_draws": sum(counts),
                    "foundation_phase": basis["phase"].bincount(minlength=8).tolist(),
                    "correction_weight_actual": .5 if len(correct["history"]) else 0.,
                }, "sampling_seconds":sample_time})
                continue
            if gait is not None:
                sampled = gait.mix(fixed, replay, recent, sampler, expert_rng, args.recent_fraction, iteration,
                                   anchor=anchor, anchor_count=anchor_count)
            elif adaptive:
                online = replay.sample_adaptive(args.batch - round(.3 * args.batch) - round(.2 * args.batch),
                                                recent, sampler, args.recent_fraction, iteration,
                                                turn_entry=turn_mask, turn_fraction=turn_fraction)
                sampled = fixed.mix(args.batch, expert_rng, online=online, turn_fraction=turn_fraction)
                replay.last_sampling["pool_counts"] = sampled["data_pool"].bincount(minlength=3).tolist()
                if turn_mask is not None:
                    replay.last_sampling["turn_entry_by_pool"] = sampled["data_pool"][
                        sampled["turn_entry"]
                    ].bincount(minlength=3).tolist()
            else:
                sampled = replay.sample(args.batch - expert_count, recent, sampler, args.recent_fraction,
                                        grasp_fraction=getattr(args, "grasp_fraction", 0.),
                                        lift_release_fraction=getattr(args, "lift_release_fraction", 0.),
                                        anchor=anchor, anchor_fraction=anchor_fraction)
            if expert is not None:
                sampled = expert.mix(sampled, expert_count, expert_rng)
                replay.last_sampling.update(
                    expert_sample_count=expert_count, expert_fraction_actual=expert_count / args.batch
                )
            sampling_seconds = perf_counter() - sample_started
            recovery_tokens = sampled.pop("recovery_tokens", None)
            batch = {k: v.to(args.device) for k, v in sampled.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, terms = imitation_loss(student, batch, phase_metrics=True, latent_weight=latent_weight,
                                         motion_only=adaptive)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if recovery_tokens is not None:
                replay.last_sampling["persistent_case_draws"] = recovery_replay.commit(recovery_tokens)
            losses.append(
                {k: float(v.detach()) for k, v in terms.items()}
                | {"total": float(loss.detach()), "grad": float(norm), "sampling": replay.last_sampling,
                   "sampling_seconds": sampling_seconds,
                   "sampling_phase_distribution": {str(i): int(terms[f"phase_{i}_count"]) for i in range(-1, 8)}}
                | ({"anchor_loss": 0., "online_loss": float(loss.detach())}
                   if anchor is None and expert is None and not adaptive else {})
            )
        update_end = perf_counter()
        iteration += 1
        starts.decay_statistics()
        if iteration % 25 == 0:
            starts.refresh_distribution()
        seconds = perf_counter() - tick
        totals = {key: sum(item[key] for item in collection) for key in (
            "collected_transitions", "valid_transitions", "invalid_transitions",
            "normal_task_failures", "numerical_failures")}
        row = {
            **totals,
            "valid_transition_ratio": totals["valid_transitions"] / totals["collected_transitions"],
            "iteration": iteration,
            "steps": collector.steps,
            "elapsed_s": elapsed(),
            "collection": collection,
            **({"replanned_recovery": replanned_collection} if replanned_collection else {}),
            "losses": losses,
            "replay_bytes": replay.bytes,
            "anchor_bytes": foundation.anchor.bytes if unified else anchor.bytes if anchor is not None else 0,
            "lr": optimizer.param_groups[0]["lr"],
            "physics_steps_s": args.envs
            * args.collect_steps
            / sum(x["physics_s"] for x in collection),
            "valid_samples_s": recent / seconds,
            "end_to_end_steps_s": args.envs * args.collect_steps / seconds,
            "reset_seconds": starts.reset_seconds,
            **({"collection_seconds": update_start - tick,
                "optimization_seconds": update_end - update_start} if adaptive else {}),
            **({"gait_teacher_collection": gait_collection} if gait_collection else {}),
            "cpu_core_equivalents": (process_time() - cpu_tick) / max(1e-9, seconds),
            "updates_per_s": args.updates / max(1e-9, perf_counter() - update_start),
            "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20
            if torch.device(args.device).type == "cuda"
            else 0.0,
            **(gpu_utilization(torch.device(args.device)) if iteration % 25 == 0 else {}),
            "rsi_rows": sum(map(len, starts.pool.values())),
            **process_resources(),
        }
        with (args.output / "training.jsonl").open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "iteration",
                        "steps",
                        "elapsed_s",
                        "valid_samples_s",
                        "physics_steps_s",
                    )
                }
            ),
            flush=True,
        )
        if migration_check and elapsed() >= migration_check:
            rows = evaluate()
            checkpoint()
            initial_coverage = sum(r["reference_coverage"] for r in initial_rows) / len(initial_rows)
            coverage = sum(r["reference_coverage"] for r in rows) / len(rows)
            passed = bool(sum(r["first_assisted_capture"] for r in rows) or coverage > initial_coverage)
            write_json(args.output / "migration_check.json", {
                "passed": passed, "iteration": iteration, "elapsed_s": elapsed(),
                "initial_coverage": initial_coverage, "coverage": coverage,
                "captures": sum(r["first_assisted_capture"] for r in rows),
                "lifts": sum(r["first_lift"] for r in rows),
                "success": sum(r["success"] for r in rows),
            })
            if not passed:
                raise RuntimeError("Migration check found no capture or improvement in reference coverage")
            migration_check = 0.
        elif elapsed() >= min(next_eval, next_save):
            evaluate_now = elapsed() >= next_eval
            if evaluate_now:
                evaluate(recovery_boundary=True)
                next_eval = next_interval(eval_interval)
            if elapsed() >= next_save or (best_policy is not None and best_policy["iteration"] == iteration):
                checkpoint()
                if elapsed() >= next_save:
                    next_save = next_interval(save_interval)
            sampling = starts.report()
            write_json(args.output / "sampling.json", sampling)
            if evaluate_now:
                write_json(args.output / f"development_{iteration:08d}" / "sampling.json", sampling)
    if not (args.output / f"checkpoint_{iteration:08d}").exists():
        evaluate()
        checkpoint()
    export(args.output / "final.pt")
    write_json(args.output / "sampling.json", starts.report())
    write_json(
        args.output / "summary.json",
        {
            "iteration": iteration,
            "steps": collector.steps,
            "valid_labels": replay.clock,
            "elapsed_s": elapsed(),
            "best_score": best,
            **({"overhead_s": overhead, "frozen_verified": True} if adaptive else {}),
        },
    )


def save_student(path, student, identity, **metadata):
    save_atomic(path, {
        "schema": SCHEMA,
        "contract": student.contract,
        "identity": identity,
        "student": student.state_dict(),
        **metadata,
    })


def load_student(args, original, scene, output):
    path = args.checkpoint / "student.pt" if args.checkpoint.is_dir() else args.checkpoint
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA or saved["contract"] not in (STUDENT_CONTRACT, CVAE_STUDENT_CONTRACT):
        raise ValueError("Incompatible Student checkpoint")
    lane = open_lane(args, original, [scene], output / "scene.xml")
    try:
        expected = lane.bank.prior_identity["control"]
        if (
            saved["identity"]["controller"] != digest(args.controller)
            or saved["identity"]["control"] != expected
        ):
            raise ValueError("Student physical control contract changed")
        if saved["contract"] == CVAE_STUDENT_CONTRACT:
            protocol = {"execution": PD_CONTROL, "gripper": GRIPPER_CONTROL,
                        "policy_action": POLICY_ACTION_CONTRACT}
            if any(saved["identity"].get(key) != value for key, value in protocol.items()):
                raise ValueError("CVAE Student action execution contract changed")
            teacher = new_cvae_actor(lane.bank.execution_spec, "cpu")
        else:
            teacher = new_pd_actor(lane.bank.execution_spec, "cpu")
        student = LatentStudent(teacher)
        for name, value in student.decoder.named_buffers():
            torch.testing.assert_close(value, saved["student"]["decoder." + name], rtol=0, atol=0)
        student.load_state_dict(saved["student"])
        student.recovery_options = saved.get("recovery", {})
        student.teacher_identity = saved["identity"]
        student.motion_only = saved.get("motion_only", False)
        return student.to(args.device).eval()
    finally:
        lane.close()


def evaluate_rsi(args, original, student, output):
    path = args.rsi_pool / "pool.pt" if args.rsi_pool.is_dir() else args.rsi_pool
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["schema"], saved["contract"], saved["identity"]) != (
        POOL_SCHEMA,
        student.contract,
        student.teacher_identity,
    ):
        raise ValueError("RSI diagnostic pool provenance differs from Student")
    catalogue = balanced_layouts(args.clean, "train", None, args.seed)
    by_path = {str(Path(row["path"]).resolve()): row for row in catalogue}
    frozen = saved["starts"]
    candidates = {}
    for bucket in frozen["online_pool"].values():
        for phase, _, (shard, index) in bucket:
            candidates.setdefault(phase, []).append((shard, index))
    generator = torch.Generator().manual_seed(args.seed)
    results = []
    for phase, entries in sorted(candidates.items()):
        shard, index = entries[int(torch.randint(len(entries), (), generator=generator))]
        snapshot = {
            key: value[index : index + 1].clone()
            for key, value in frozen["online_shards"][shard].items()
        }
        ref, record_hash, motion_hash = saved["references"][int(snapshot["reference"][0])]
        case = by_path[ref]
        if (
            digest(Path(ref) / "record.json") != record_hash
            or digest(Path(ref) / "episode.npz") != motion_hash
        ):
            raise ValueError("RSI diagnostic reference asset changed")
        snapshot["reference"].zero_()
        folder = output / PHASES[phase]
        folder.mkdir()
        result = physical_evaluate(
            original,
            student,
            None,
            [case],
            args.cpus,
            folder,
            args.steps,
            reference_gripper=True,
            student_policy=True,
            oracle_gripper=args.oracle_gripper or student.motion_only,
            student_recovery=student.recovery_options,
            initial_snapshot=snapshot,
            traces=args.traces,
        )[0]
        result["rsi_phase"] = PHASES[phase]
        result["rsi_reference_frame"] = int(snapshot["frame"][0])
        results.append(result)
    return results


def evaluate_student(args):
    original = assets(args.controller)
    rows = balanced_layouts(
        args.clean, "train" if args.rsi_pool else args.split, args.per_count, args.seed
    )
    if args.episode_id is not None:
        rows = [r for r in rows if r["episode_id"] == args.episode_id]
    if not rows:
        raise ValueError("No selected evaluation scenes")
    if args.mode == "play" and len(rows) != 1:
        raise ValueError("Play requires one episode-id")
    with TemporaryDirectory(prefix="m1-dagger-play-") as temporary:
        output = Path(temporary) if args.mode == "play" else args.output
        if args.mode != "play":
            output.mkdir(parents=True, exist_ok=False)
        student = load_student(args, original, rows[0], output)
        oracle_gripper = args.oracle_gripper or student.motion_only
        results = []
        if args.rsi_pool:
            results = evaluate_rsi(args, original, student, output)
        for start in () if args.rsi_pool else range(0, len(rows), args.batch):
            results.extend(
                physical_evaluate(
                    original,
                    student,
                    None,
                    rows[start : start + args.batch],
                    args.cpus,
                    output,
                    args.steps,
                    reference_gripper=True,
                    student_policy=True,
                    oracle_gripper=oracle_gripper,
                    student_recovery=student.recovery_options,
                    traces=args.traces,
                    video=args.traces,
                    viewer=args.mode == "play",
                )
            )
        summary = {
            "assistance": True,
            "oracle_command": True,
            "oracle_gripper": oracle_gripper,
            "rsi_diagnostic": args.rsi_pool is not None,
            "scenes": results,
        }
        if args.mode != "play":
            write_json(output / "results.json", summary)
        print(
            json.dumps(
                {
                    "scenes": len(results),
                    "success": sum(r["success"] for r in results),
                    "placements": sum(r["placements"] for r in results),
                    "falls": sum(r["falls"] for r in results),
                }
            ),
            flush=True,
        )
