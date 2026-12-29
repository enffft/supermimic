"""Motion-only imitation on successful physical expert recovery and current DAgger data."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory, motor_coordinates
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import (
    balanced_layouts,
    physical_evaluate,
    restore,
    restore_reward,
)
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import RECOVER, TASK
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import (
    CVAE_STUDENT_CONTRACT,
    LatentStudent,
    imitation_loss,
    load_teacher,
)
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES, evaluate_alignment
from supermimic.sugarv2.student_dagger_train import (
    ADAPTIVE_EXPERT_SCHEMA,
    POOL_SCHEMA,
    healthy,
    load_student,
    open_lane,
    packed_inputs,
    paths_contract,
    query_teacher,
    reference_contract,
    save_atomic,
    save_student,
    tracking_offsets,
)
from supermimic.sugarv2.student_disturbance import rng_for_layout
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import PHASES, phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows

RECOVERY = {"limits": [0.035, 0.08726646, 0.050], "sustain": 15, "horizon": 150}
PERTURBATIONS = (
    "planar_velocity_m_s",
    "yaw_velocity_rad_s",
    "arm_target_rad",
    "wheel_target_rad_s",
)


def recovery_metric(error, limit=RECOVERY["horizon"]):
    """First sustained return, measured after an intervention stops."""
    if len(error) == 0:
        return None
    good = (error[:limit] <= error.new_tensor(RECOVERY["limits"])).all(-1)
    span = RECOVERY["sustain"]
    if len(good) < span:
        return None
    where = good.unfold(0, span, 1).all(-1).nonzero(as_tuple=True)[0]
    return int(where[0]) if len(where) else None


class PhysicalBursts:
    """Matched motor bursts or base velocity impulses with a displacement-free reset."""

    duration = 12

    def __init__(self, lane, layouts, seed, strength, *, windows=None):
        self.lane = lane
        self.strength = strength
        n = len(layouts)
        self.start = torch.full((n, 2), -1, dtype=torch.long)
        self.kind = torch.zeros((n, 2), dtype=torch.long)
        self.sign = torch.zeros((n, 2, 2))
        self.amplitude = torch.zeros((n, 2))
        self.offset = torch.zeros(n, 23)
        self._center, self.scale = motor_coordinates(lane.bank.execution_spec)
        for row, layout in enumerate(layouts):
            rng = rng_for_layout(seed, f"m1-adaptive:{layout}")
            if windows is None:
                starts = [60]
                clip = int(lane.reference[row])
                if lane.bank.ball_count[clip] > 1:
                    starts.append(int(lane.bank.events[clip, 0, RECOVER]) + 45)
                kinds = [int(rng.integers(4)) for _ in starts]
            else:
                starts, kinds = [0], [int(windows[row])]
            for i, (start, kind) in enumerate(zip(starts, kinds, strict=True)):
                self.start[row, i] = start
                self.kind[row, i] = kind
                theta = rng.uniform(0.0, 6.28318530718)
                self.sign[row, i] = torch.tensor([math.cos(theta), math.sin(theta)])
                base = (0.09, 0.20, 0.045, 0.55) if strength == 0.5 else (0.17, 0.38, 0.085, 1.05)
                self.amplitude[row, i] = base[kind] * rng.uniform(0.8, 1.05)

    def before(self, tick):
        # A velocity impulse modifies real simulator state and leaves the clock,
        # history, held ball and all gate counters intact.
        trigger = (self.start == tick) & (self.kind <= 1)
        rows, slot = trigger.nonzero(as_tuple=True)
        if not len(rows):
            return
        lane = self.lane
        qpos, qvel = lane.qpos[rows].clone(), lane.qvel[rows].clone()
        kind, amp, signs = self.kind[rows, slot], self.amplitude[rows, slot], self.sign[rows, slot]
        qvel[:, :2] += (amp * (kind == 0))[:, None] * signs
        angular = torch.zeros((len(rows), 3))
        angular[:, 2] = amp * (kind == 1) * signs[:, 0].sign()
        qvel[:, 3:6] += quat_apply_inverse(qpos[:, 3:7], angular)
        lane.backend.set_state_tensor(rows, qpos, qvel)
        lane.refresh()

    def __call__(self, tick, _phase, motor):
        offset = self.offset.zero_()
        applied = torch.zeros(len(motor), dtype=torch.bool)
        groups = torch.zeros(len(motor), dtype=torch.long)
        for slot in range(2):
            age, kind = tick - self.start[:, slot], self.kind[:, slot]
            active = (self.start[:, slot] >= 0) & (age >= 0)
            active &= torch.where(kind <= 1, age == 0, age < self.duration)
            applied |= active
            groups = torch.where(active, kind + 1, groups)
            wave = torch.sin(
                torch.pi * (age.clamp(0, self.duration) + 1) / (self.duration + 1)
            ).square()
            values = active * self.amplitude[:, slot] * wave * self.sign[:, slot, 0].sign()
            offset[:, list(ACTION_GROUPS["arm"])] += (values * (kind == 2))[
                :, None
            ] * offset.new_tensor([1, -1, 1, -1, 1, -1])
            offset[:, list(ACTION_GROUPS["wheel"])] += (values * (kind == 3))[
                :, None
            ] * offset.new_tensor([1, -1, 1, -1])
        actual = (motor + offset / self.scale).clamp(-1, 1)
        return actual, {
            "perturbation": (actual - motor) * self.scale,
            "perturbation_requested": offset.clone(),
            "perturbation_active": applied,
            "perturbation_group": groups,
            "perturbation_strength": self.strength,
        }

    def report(self, index, episode):
        errors = torch.from_numpy(episode["tracking_errors"][:, [0, 1, 3]].copy())
        trials = []
        for step, kind, amplitude in zip(
            self.start[index], self.kind[index], self.amplitude[index], strict=True
        ):
            if int(step) < 0:
                continue
            start = int(step)
            end = start + (1 if int(kind) < 2 else self.duration)
            window = errors[end : min(end + RECOVERY["horizon"], len(errors))]
            elapsed = recovery_metric(window)
            peak = errors[start : min(end + RECOVERY["horizon"], len(errors))]
            trials.append(
                {
                    "step": start,
                    "type": PERTURBATIONS[int(kind)],
                    "magnitude": float(amplitude),
                    "exposed": start < len(errors),
                    "ball": int(episode["task"][start]) + 1 if start < len(errors) else None,
                    "exceeded_band": bool((peak > errors.new_tensor(RECOVERY["limits"])).any()),
                    "recovered": elapsed is not None,
                    "recovery_s": elapsed / 50 if elapsed is not None else None,
                    "peak_error": peak.amax(0).tolist() if len(peak) else None,
                }
            )
        return trials


class TurnEntryWindows:
    """Held-ball reference turn onsets, intersected with actual place mode."""

    contract = {"version": 1, "half_window_frames": 10, "yaw_threshold_rad_s": .20}

    def __init__(self, references):
        entries = []
        for path, _, _ in references:
            with np.load(Path(path) / "episode.npz", allow_pickle=False) as data:
                yaw = data["base_command_body"][:, 2]
                attached = data["object_attached_reference"].any(-1)
                target = data["active_ball_id"]
                contacts = data["contact_mask"].astype(bool).sum(-1)
            mask = torch.zeros(len(yaw), dtype=torch.bool)
            half_window = self.contract["half_window_frames"]
            for direction in (-1, 1):
                active = np.flatnonzero((yaw * direction >= self.contract["yaw_threshold_rad_s"]) & attached)
                for run in np.split(active, np.flatnonzero(np.diff(active) != 1) + 1):
                    if len(run) < 10:
                        continue
                    first = int(run[0])
                    low = max(0, first - 16)
                    candidates = np.flatnonzero((contacts[low:first + 7] == 2) &
                                                attached[low:first + 7] &
                                                (target[low:first + 7] == target[first]))
                    if len(candidates):
                        onset = low + int(candidates[0])
                        if onset and contacts[onset - 1] >= 3:
                            first = onset
                    mask[max(0, first - half_window):first + half_window + 1] = True
            entries.append(mask)
        self.mask = torch.nn.utils.rnn.pad_sequence(entries, batch_first=True)

    def rows(self, data):
        return self.mask[data["clip"].long(), data["frame"].long()] & (data["task"][:, 3] > .5)


class FixedPhysicalReplay:
    def __init__(self, normal, disturbed, identity, references, clean, seed, *, turn_entries=None,
                 provenance=False):
        self.train = {}
        self.validation = []
        self.ends = {}
        self.reference = {}
        self.turn_indices = {}
        for kind, path in (("normal", normal), ("disturbed", disturbed)):
            root = path.resolve()
            manifest = root / "manifest.json"
            meta = json.loads(manifest.read_text())
            if (
                meta["schema"],
                meta["identity"],
                meta["contract"],
                list(map(tuple, meta["train"]["references"])),
            ) != (ADAPTIVE_EXPERT_SCHEMA, identity, CVAE_STUDENT_CONTRACT, references):
                raise ValueError(
                    f"{kind} fixed pool doesn't match the Teacher and ordered references"
                )
            self.reference[kind] = {"manifest": str(manifest), "sha256": digest(manifest)}
            if kind == "disturbed":
                self.pool_sha256 = meta["pool_sha256"]
            self.train[kind] = self.load_shards(root, meta["train"], turn_entries=turn_entries,
                                                provenance=provenance)
            self.ends[kind] = torch.tensor([len(x["phase"]) for x in self.train[kind]]).cumsum(0)
            if turn_entries is not None:
                indices = torch.cat([shard["turn_entry"] for shard in self.train[kind]]).nonzero().flatten()
                if not len(indices):
                    raise ValueError(f"No held-ball turn entry in the {kind} pool")
                self.turn_indices[kind] = indices
            if kind == "normal":
                val = balanced_layouts(clean, "validation", 5, seed)
                expected = [reference_contract(Path(r["path"])) for r in val]
                if list(map(tuple, meta["validation"]["references"])) != expected:
                    raise ValueError(
                        "Adaptive assets need the 20 fixed held-out validation layouts"
                    )
                val_windows = TurnEntryWindows(expected) if turn_entries is not None else None
                self.validation = self.load_shards(root, meta["validation"], turn_entries=val_windows)

    @staticmethod
    def load_shards(root, split, *, turn_entries=None, provenance=False):
        result = []
        for shard in split["shards"]:
            path = root / shard["file"]
            if path.resolve().parent != root or digest(path) != shard["sha256"]:
                raise ValueError(f"Changed expert data: {path}")
            data = torch.load(path, weights_only=True, mmap=True)
            if not all(
                tuple(data[k].shape) == (shard["rows"], *shape) for k, shape in LABEL_SHAPES.items()
            ):
                raise ValueError(f"Invalid expert data: {path}")
            values = {k: data[k] for k in LABEL_SHAPES}
            if provenance:
                values.update({k: data[k] for k in ("target", "clip")})
            if turn_entries is not None:
                values["turn_entry"] = turn_entries.rows(data)
            result.append(values)
        if not result:
            raise ValueError("Empty physical expert pool")
        return result

    def draw(self, kind, count, generator, *, turn_fraction=0.):
        ends = self.ends[kind]
        quota = round(count * turn_fraction)
        index = torch.randint(int(ends[-1]), (count - quota,), generator=generator)
        if quota:
            preferred = self.turn_indices[kind]
            index = torch.cat((index, preferred[torch.randint(len(preferred), (quota,), generator=generator)]))
        owner = torch.searchsorted(ends, index, right=True)
        parts = []
        for i, shard in enumerate(self.train[kind]):
            local = index[owner == i] - (int(ends[i - 1]) if i else 0)
            if len(local):
                parts.append({k: v[local] for k, v in shard.items()})
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def mix(self, count, generator, *, online=None, turn_fraction=0., provenance=False):
        normal = round(count * (0.5 if online is None else 0.3))
        disturbed = count - normal if online is None else round(count * 0.2)
        pieces = [
            self.draw("normal", normal, generator, turn_fraction=turn_fraction),
            self.draw("disturbed", disturbed, generator, turn_fraction=turn_fraction),
        ]
        if online is not None:
            pieces.append(online)
        parts = {k: torch.cat([p[k] for p in pieces]) for k in LABEL_SHAPES}
        if provenance:
            parts.update({k: torch.cat([p[k] for p in pieces]) for k in ("target", "clip")})
        if turn_fraction:
            parts["turn_entry"] = torch.cat([p["turn_entry"] for p in pieces])
        parts["data_pool"] = torch.repeat_interleave(
            torch.arange(len(pieces)), torch.tensor([len(p["phase"]) for p in pieces])
        )
        return parts


def snapshot_jobs(pool, catalog, row_limit, seed):
    starts = pool["starts"]
    groups = defaultdict(list)
    for bucket in starts["online_pool"].values():
        for stage, _, (chunk, index) in bucket:
            shard = starts["online_shards"][chunk]
            key = int(shard["reference"][index]), int(shard["gate"][index, TASK]), stage
            groups[key].append((chunk, index))
    rng = torch.Generator().manual_seed(seed)
    jobs = []
    # One randomly selected real state per reference, target and manipulation phase.
    wanted = (1, 2, 4, 5, 6, 7)
    for (clip, target, phase), handles in sorted(groups.items()):
        if phase in wanted:
            handle = handles[int(torch.randint(len(handles), (), generator=rng))]
            # Single-axis interventions. Include all four modalities without
            # overlaying them on an already shifted state.
            kind = (clip + target + phase) % len(PERTURBATIONS)
            jobs.append((clip, target, phase, *handle, kind))
    if row_limit:
        order = torch.randperm(len(jobs), generator=rng)[:row_limit]
        jobs = [jobs[i] for i in order.tolist()]
    if any(j[0] >= len(catalog) for j in jobs):
        raise ValueError("RSI pool index crosses the selected catalogue")
    return jobs


@torch.no_grad()
def generate_disturbed(args):
    manifest_root = args.normal
    pool_path = manifest_root / "pool.pt"
    data = torch.load(pool_path, map_location="cpu", weights_only=True, mmap=True)
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    lane = open_lane(args, original, catalog, args.output / "scene.xml", args.envs)
    started = perf_counter()
    cases, entries = [], []
    try:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        refs = paths_contract(lane.bank)
        if (data["schema"], data["contract"], data["identity"], data["references"]) != (
            POOL_SCHEMA,
            CVAE_STUDENT_CONTRACT,
            identity,
            refs,
        ):
            raise ValueError(
                "Disturbance generation requires successful RSI from this Teacher and catalogue"
            )
        jobs = snapshot_jobs(data, catalog, args.disturbance_jobs, args.seed)
        if not jobs:
            raise ValueError("No physical recovery jobs")
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        for strength in (0.5, 1.0):
            for start in range(0, len(jobs), lane.count):
                selected = jobs[start : start + lane.count]
                padded = selected + [selected[-1]] * (lane.count - len(selected))
                parts = [(data["starts"]["online_shards"][job[3]], job[4]) for job in padded]
                snap = {k: torch.stack([s[k][i] for s, i in parts]) for k in parts[0][0]}
                restore(lane, lane.rows, snap, restart=True, history=history)
                restore_reward(reward, lane.rows, snap)
                lane.controls.copy_(snap["controls"])
                lane.io.write_control(lane.controls)
                if not torch.allclose(
                    lane.qpos, snap["qpos"], rtol=0, atol=1e-7
                ) or not torch.equal(lane.gate, snap["gate"]):
                    raise RuntimeError("Physical recovery snapshot failed to restore")
                episode_ids = torch.tensor([catalog[j[0]]["episode_id"] for j in padded])
                pulse = PhysicalBursts(
                    lane, episode_ids.tolist(), args.seed, strength, windows=[j[-1] for j in padded]
                )
                alive = lane.rows < len(selected)
                failed = torch.zeros_like(alive)
                windows, chunks = [], []
                for step in range(pulse.duration + RECOVERY["horizon"]):
                    pulse.before(step)
                    state, clip, frame, gate, host = packed_inputs(
                        lane, history, args.device, host=True
                    )
                    valid = alive & healthy(lane, state) & finite_rows(*host)
                    z, m = query_teacher(
                        teacher,
                        lane.bank,
                        tuple(v.to(args.device) for v in host),
                        clip,
                        frame,
                        gate,
                    )
                    valid &= finite_rows(z, m)
                    motor = motion_to_motor23(
                        torch.where(valid[:, None], m, teacher.decoder.action_center.cpu()),
                        lane.bank.execution_spec,
                    )
                    applied, _ = pulse(step, None, motor)
                    border = monitor.before()
                    following, _, done, _, events, _ = lane.step(applied)
                    warned, reset = monitor.after(border)
                    valid &= healthy(lane, following) & ~warned & ~reset
                    failed |= alive & (~valid | (done & ~events[-1]))
                    err = tracking_offsets(lane.bank, state, clip, frame)
                    windows.append(err.masked_fill(~valid[:, None], torch.inf))
                    keep = valid & ((step + lane.rows) % args.alignment_stride == 0)
                    if keep.any():
                        h, t, c, future = host
                        values = {
                            "history": h,
                            "task": t,
                            "command": c,
                            "future": future,
                            "teacher_latent": z,
                            "teacher_motion": m,
                            "clip": clip,
                            "frame": frame,
                            "target": gate[:, TASK],
                            "phase": phases(lane.bank, clip, frame, gate),
                            "tracking": err,
                            "disturbance": pulse.kind[:, 0] + 1,
                            "strength": torch.full_like(err[:, 0], strength),
                            "amplitude": pulse.amplitude[:, 0],
                            "episode_id": episode_ids,
                            "executed_motor": applied,
                            "lane": lane.rows,
                        }
                        chunks.append({k: v[keep] for k, v in values.items()})
                    alive &= valid & ~done
                    if not alive.any():
                        break
                err = torch.stack(windows).transpose(0, 1)
                eligible = torch.zeros(lane.count, dtype=torch.bool)
                for i, job in enumerate(selected):
                    end = 1 if job[-1] < 2 else pulse.duration
                    delay = recovery_metric(err[i, end:])
                    eligible[i] = delay is not None and not bool(failed[i])
                    finite = err[i][torch.isfinite(err[i]).all(-1)]
                    cases.append(
                        {
                            "layout": int(episode_ids[i]),
                            "ball": job[1] + 1,
                            "phase": PHASES[job[2]],
                            "type": PERTURBATIONS[job[-1]],
                            "strength": strength,
                            "magnitude": float(pulse.amplitude[i, 0]),
                            "recovered": bool(eligible[i]),
                            "seconds": delay / 50 if delay is not None else None,
                            "ended_in_failure": bool(failed[i]),
                            "max_error": finite.amax(0).tolist() if len(finite) else None,
                        }
                    )
                if chunks:
                    total = {k: torch.cat([part[k] for part in chunks]) for k in chunks[0]}
                    row_mask = eligible[total.pop("lane")]
                    samples = {k: v[row_mask] for k, v in total.items()}
                    if row_mask.any():
                        name = f"recover_{int(2 * strength)}_{start:05d}.pt"
                        save_atomic(args.output / name, samples)
                        coverage = (
                            (samples["target"] * len(PHASES) + samples["phase"])
                            .bincount(minlength=4 * len(PHASES))
                            .reshape(4, len(PHASES))
                        )
                        entries.append(
                            {
                                "file": name,
                                "rows": int(row_mask.sum()),
                                "sha256": digest(args.output / name),
                                "by_ball_phase": coverage.tolist(),
                            }
                        )
                print(
                    json.dumps(
                        {
                            "strength": strength,
                            "jobs": len(cases),
                            "recovered": sum(c["recovered"] for c in cases),
                            "rows": sum(r["rows"] for r in entries),
                        }
                    ),
                    flush=True,
                )
        write_json(args.output / "recovery_cases.json", cases)
        write_json(
            args.output / "manifest.json",
            {
                "schema": ADAPTIVE_EXPERT_SCHEMA,
                "contract": CVAE_STUDENT_CONTRACT,
                "identity": identity,
                "train": {"references": refs, "shards": entries},
                "pool_sha256": digest(pool_path),
                "seconds": perf_counter() - started,
                "recovery": RECOVERY,
            },
        )
    finally:
        lane.close()


def freeze_student_motion(student, teacher):
    if not student.uses_prior or not all(
        torch.equal(v, teacher.prior.state_dict()[k])
        for k, v in student.encoder.state_dict().items()
    ):
        raise ValueError("Motion Student must start from the selected Teacher Prior")
    student.gripper.requires_grad_(False)
    return {
        k: v.detach().cpu().clone()
        for k, v in student.state_dict().items()
        if not k.startswith("encoder.")
    }


def check_frozen(student, teacher, student_state, teacher_state):
    for model, state in ((student, student_state), (teacher, teacher_state)):
        live = model.state_dict()
        if any(not torch.equal(live[key].cpu(), value) for key, value in state.items()):
            raise RuntimeError("Frozen decoder, jaw or Teacher tensor changed")


def disturbance_factory(seed, strength):
    def make(lane, rows):
        return PhysicalBursts(lane, [row["layout"] for row in rows], seed, strength)

    return make


def evaluate_motion(
    args,
    original,
    model,
    rows,
    output,
    *,
    strength=0.0,
    student=True,
    prior=False,
    video=False,
    recovery_options=None,
):
    output.mkdir(parents=True, exist_ok=False)
    result = physical_evaluate(
        original,
        model,
        None,
        rows,
        args.cpus,
        output,
        args.eval_steps,
        reference_gripper=True,
        student_policy=student,
        prior_policy=prior,
        oracle_gripper=True,
        student_recovery=recovery_options,
        video=video,
        disturbance_factory=disturbance_factory(args.seed, strength) if strength else None,
    )
    return result


def motion_rank(normal, disturbed, loss=0.0):
    recoveries = [trial for row in disturbed for trial in row["physical_recovery"]]
    return (
        sum(row["success"] for row in normal + disturbed),
        sum(row["placements"] for row in normal + disturbed),
        sum(trial["recovered"] for trial in recoveries),
        -sum(trial["recovery_s"] or 0.0 for trial in recoveries),
        -loss,
    )


def align_disturbed(args):
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    train = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    dev = balanced_layouts(args.clean, "validation", 1, args.seed)
    lane = open_lane(args, original, train[:1], args.output / "scene.xml")
    try:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    finally:
        lane.close()
    student = LatentStudent(teacher).to(args.device)
    frozen = freeze_student_motion(student, teacher)
    clean_teacher = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}
    refs = [reference_contract(Path(row["path"])) for row in train]
    dataset = FixedPhysicalReplay(
        args.normal / "alignment", args.disturbed, identity, refs, args.clean, args.seed
    )
    params = list(student.encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed + 1)
    started = perf_counter()
    overhead = 0.0
    step = 0
    best = None
    best_step = 0
    next_eval = 300.0

    def elapsed():
        return perf_counter() - started - overhead

    def export(name, stage):
        check_frozen(student, teacher, frozen, clean_teacher)
        save_student(
            args.output / f"{name}.pt",
            student,
            identity,
            iteration=step,
            steps=step * args.batch,
            motion_only=True,
            training_stage=stage,
        )

    def validate():
        nonlocal overhead, best, best_step
        tick = perf_counter()
        values = evaluate_alignment(
            student, dataset.validation, args.batch, args.device, motion_only=True
        )
        normal = evaluate_motion(args, original, student, dev, args.output / f"normal_{step:07d}")
        disturbed = evaluate_motion(
            args, original, student, dev, args.output / f"disturbed_{step:07d}", strength=1.0
        )
        row = {
            "step": step,
            "elapsed_s": elapsed() - (perf_counter() - tick),
            "validation": values,
            "normal": normal,
            "disturbed": disturbed,
        }
        ranked = motion_rank(normal, disturbed, values["all"]["loss"])
        if best is None or ranked > best:
            best, best_step = ranked, step
            export("best", "adaptive_supervised")
        row["rank"] = ranked
        write_json(args.output / f"validation_{step:07d}.json", row)
        print(json.dumps({"step": step, "validation_score": ranked}), flush=True)
        overhead += perf_counter() - tick

    export("initial", "teacher_prior")
    with (args.output / "training.jsonl").open("w", buffering=1) as log:
        while elapsed() < args.max_minutes * 60 and (
            not args.max_updates or step < args.max_updates
        ):
            student.train()
            batch = {k: v.to(args.device) for k, v in dataset.mix(args.batch, rng).items()}
            optimizer.zero_grad(set_to_none=True)
            loss, terms = imitation_loss(student, batch, phase_metrics=True, motion_only=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 100 == 0:
                row = dict(
                    step=step,
                    elapsed_s=elapsed(),
                    loss=float(loss.detach()),
                    gradient=float(norm),
                    **{
                        k: float(v.detach()) for k, v in terms.items() if not k.startswith("phase_")
                    },
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(json.dumps(row, allow_nan=False), flush=True)
            if elapsed() >= next_eval:
                validate()
                next_eval = 300.0 * (int(elapsed() // 300) + 1)
    if not (args.output / f"validation_{step:07d}.json").exists():
        validate()
    export("final", "adaptive_supervised")
    write_json(
        args.output / "summary.json",
        {
            "best_step": best_step,
            "final_step": step,
            "best_score": best,
            "training_s": elapsed(),
            "evaluation_s": overhead,
            "frozen_verified": True,
            "pools": dataset.reference,
        },
    )


def summarize_motion(rows):
    trials = [trial for row in rows for trial in row.get("physical_recovery", ())]
    durations = [trial["recovery_s"] for trial in trials if trial["recovered"]]
    peaks = [trial["peak_error"] for trial in trials if trial["peak_error"] is not None]
    per_ball = []
    for target in range(4):
        per_ball.append(
            {
                "eligible": sum(row["ball_count"] > target for row in rows),
                **{
                    key: sum(
                        ball[key]
                        for row in rows
                        for ball in row["per_target"]
                        if ball["task"] == target
                    )
                    for key in ("assisted_capture", "lift", "placed")
                },
            }
        )
    return {
        "layouts": len(rows),
        "success": sum(row["success"] for row in rows),
        "placements": sum(row["placements"] for row in rows),
        "per_ball": per_ball,
        "tracking": {
            key: sum(row["tracking"][key] for row in rows) / len(rows)
            for key in rows[0]["tracking"]
        },
        "end_reasons": dict(Counter(row["end_reason"] for row in rows)),
        "planned_perturbations": len(trials),
        "exposed_perturbations": sum(t["exposed"] for t in trials),
        "exact_recoveries": len(durations),
        "mean_recovery_s": sum(durations) / len(durations) if durations else None,
        "exceeded_band": sum(t["exceeded_band"] for t in trials),
        "recovered_after_exceeding": sum(t["recovered"] and t["exceeded_band"] for t in trials),
        "perturbations_by_ball": dict(Counter(t["ball"] for t in trials if t["exposed"])),
        "maximum_tracking_error": torch.tensor(peaks).amax(0).tolist() if peaks else None,
    }


def assess(args):
    from types import SimpleNamespace

    rows = balanced_layouts(args.clean, "validation", 5, args.seed)
    if len(rows) != 20 or len({row["layout"] for row in rows}) != 20:
        raise ValueError("Evaluation requires the fixed 20 distinct validation layouts")
    paths = {}
    for value in args.student:
        name, separator, path = value.partition("=")
        if (
            not separator
            or not name.isidentifier()
            or name in ("teacher", "prior")
            or name in paths
        ):
            raise ValueError("Use a unique evaluation policy name and checkpoint, NAME=FILE")
        paths[name] = Path(path)
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    lane = open_lane(args, original, rows[:1], args.output / "scene.xml")
    try:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    finally:
        lane.close()
    prior = LatentStudent(teacher).to(args.device).eval()
    freeze_student_motion(prior, teacher)
    models = {"teacher": teacher, "prior": prior}
    for name, path in paths.items():
        folder = args.output / name
        folder.mkdir()
        student = load_student(
            SimpleNamespace(**(vars(args) | {"checkpoint": path})), original, rows[0], folder
        )
        if (
            not student.motion_only
            or student.teacher_identity != identity
            or any(
                not torch.equal(tensor, teacher.decoder.state_dict()[key])
                for key, tensor in student.decoder.state_dict().items()
            )
        ):
            raise ValueError(f"{name} requires the selected Teacher and frozen Action Decoder")
        models[name] = student
    results = {}
    summary = {
        "identity": identity,
        "seed": args.seed,
        "recovery_contract": RECOVERY,
        "policies": results,
        "checkpoints": {name: str(path.resolve()) for name, path in paths.items()},
    }
    details = {}
    for name, model in models.items():
        results[name], details[name] = {}, {}
        for label, strength in (("normal", 0.0), ("light", 0.5), ("moderate", 1.0)):
            folder = args.output / name / label
            folder.parent.mkdir(exist_ok=True)
            measured = []
            for start in range(0, len(rows), args.batch):
                measured.extend(
                    evaluate_motion(
                        args,
                        original,
                        model,
                        rows[start : start + args.batch],
                        folder / f"batch_{start:02d}",
                        strength=strength,
                        student=name != "teacher",
                        recovery_options=getattr(model, "recovery_options", None),
                    )
                )
            details[name][label] = measured
            write_json(folder / "results.json", measured)
            results[name][label] = summarize_motion(measured)
            write_json(args.output / "summary.json", summary)
            print(
                json.dumps({"policy": name, "condition": label, **results[name][label]}), flush=True
            )
    if args.videos:
        from scripts.render_m1_tracking_comparison import render

        student_name = "dagger_best" if "dagger_best" in models else next(reversed(models))
        candidates = [row for row in details[student_name]["moderate"] if row["ball_count"] > 1]
        chosen = max(
            candidates,
            key=lambda row: (
                row["success"],
                row["placements"],
                row["ball_count"],
                sum(t["recovered"] for t in row["physical_recovery"]),
            ),
        )
        scene = next(row for row in rows if row["layout"] == chosen["layout"])
        videos = {}
        for name in dict.fromkeys(("teacher", student_name)):
            model = models[name]
            folder = args.output / name / "replay_moderate"
            evaluate_motion(
                args,
                original,
                model,
                [scene],
                folder,
                strength=1.0,
                video=True,
                student=name != "teacher",
                recovery_options=getattr(model, "recovery_options", None),
            )
            filename = f"{name}_episode_{scene['episode_id']}_moderate.mp4"
            render(folder, scene["episode_id"], fps=20, filename=filename)
            videos[name] = str((folder / filename).resolve())
        summary["videos"] = videos
        write_json(args.output / "summary.json", summary)
