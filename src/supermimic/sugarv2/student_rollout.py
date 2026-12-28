"""Collect deterministic PPO demonstrations using the audited physical controller."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import BALL, CONTACT, TCP
from supermimic.sugarv2.dynamic_actions import (
    install_limits,
    motor_coordinates,
    observation_coordinates,
)
from supermimic.sugarv2.dynamic_execution import ExecutionSpec, compose_motor23, motion_to_motor23
from supermimic.sugarv2.dynamic_priors import control_fingerprint
from supermimic.sugarv2.dynamic_reference import TASK, CommandTeacher, MotionBank, Reference
from supermimic.sugarv2.dynamic_train import PPO_SCHEMA, checkpoint, policy_config, policy_contract
from supermimic.sugarv2.dynamic_unilab import END_REASONS, BallCollectionLane
from supermimic.sugarv2.student_bc import OBS_DIM, PHASES, physical_observation
from supermimic.sugarv2.student_disturbance import (
    STRENGTHS,
    PhysicalDisturbance,
    disturbance_summary,
    select_layouts,
    tracking_errors,
)
from tools.ball_collection.batch_generate import scene_fingerprint


def read_record(path):
    return json.loads((path / "record.json").read_text())


def split_references(paths, seed):
    groups = {}
    for path in paths:
        record = read_record(path)
        layout = scene_fingerprint(record["scene"])
        groups.setdefault(layout, []).append(path)
    rng = np.random.default_rng(seed)
    split = {}
    for ball_count in range(1, 5):
        layouts = sorted(
            key
            for key, items in groups.items()
            if len(read_record(items[0])["scene"]["balls"]) == ball_count
        )
        rng.shuffle(layouts)
        n = len(layouts)
        for key, subset in zip(
            layouts,
            ["train"] * (n - 2 * (n // 10)) + ["validation"] * (n // 10) + ["test"] * (n // 10),
            strict=True,
        ):
            split.update({str(path): (subset, key) for path in groups[key]})
    return split


class CollectionScenes:
    def __init__(self, meta):
        self.metadata = meta
        self.config = cfg = policy_config(meta)
        if (
            not meta["assist_hold"]
            or cfg.dynamics_prior.source != "table_b"
            or meta["policy_contract"] != policy_contract(cfg)
        ):
            raise ValueError(
                "Expected an assisted B-table PPO Teacher with its saved control contract"
            )
        self.prior_entries = {row["id"]: row for row in meta["prior_identity"]["entries"]}

    def bank(self, paths, *, with_tables):
        refs = [Reference.load(path) for path in paths]
        meta, cfg = self.metadata, self.config
        drives = meta["action_definition"]
        bank = MotionBank(
            refs,
            *observation_coordinates(drives),
            "cpu",
            assist_hold=True,
            action=cfg.action,
            task=cfg.task,
            prior_source="table_b" if with_tables else "none",
            prior_cache_dir=cfg.dynamics_prior.cache_dir,
        )
        bank.set_action_bounds(drives)
        return bank

    def open(self, paths, output, cpus, *, replicas=None, with_tables=True, seed=0, evaluation=True):
        bank = self.bank(paths, with_tables=with_tables)
        meta, cfg = self.metadata, self.config
        drives = meta["action_definition"]
        lane = BallCollectionLane(
            bank,
            Path(meta["source_scene"]),
            output,
            len(paths) if replicas is None else replicas,
            cpus,
            *motor_coordinates(drives),
            torch.Generator().manual_seed(seed),
            evaluation=evaluation,
            wheel_contacts=True,
        )
        try:
            if with_tables:
                bank.attach_fixed_tables(lane.model, drives)
            else:
                bank.execution_spec = ExecutionSpec.from_model(drives, lane.model, action_config=cfg.action)
                bank.prior_identity = {"control": control_fingerprint(lane.model, drives), "entries": []}
            if bank.prior_identity["control"] != meta["prior_identity"]["control"]:
                raise ValueError("Teacher and collection actuator contracts differ")
            for entry in bank.prior_identity["entries"]:
                if entry["id"] in self.prior_entries and self.prior_entries[entry["id"]] != entry:
                    raise ValueError(f"Table identity changed for {entry['id']}")
            install_limits(lane, drives)
            lane.reset(
                lane.rows, reference=lane.rows % len(paths), frame=torch.zeros_like(lane.rows), jitter=False
            )
        except BaseException:
            lane.close()
            raise
        return lane


class Demonstrations(CollectionScenes):
    def __init__(self, weights, device):
        saved = checkpoint(weights)
        if saved["schema"] != PPO_SCHEMA:
            raise ValueError("Expected a fixed-prior PPO checkpoint")
        super().__init__(saved["metadata"])
        self.device = torch.device(device)
        self.actor = CommandTeacher().to(self.device)
        self.actor.load_state_dict(saved["teacher"])
        self.actor.eval().requires_grad_(False)

    def command(self, lane, state):
        bank = lane.bank
        condition = bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
        logits = self.actor(*(x.to(self.device) for x in condition)).cpu()
        return bank.execute(
            logits, lane.reference, lane.frame, gate=lane.gate, state=state, return_exec=True
        )


def observation(lane, state):
    bank = lane.bank
    ball = bank.target(lane.reference, lane.gate)
    return physical_observation(
        state,
        lane.last,
        lane.gate,
        bank.basket,
        bank.half,
        bank.rim,
        lane.floor,
        bank.radius,
        bank.ball_count[lane.reference],
        bank.scene[lane.reference, ball, 2],
    )


class RolloutTrace:
    """Store control-time observations and labels alongside ensuing physical events."""

    def __init__(self, steps, count, disturbed=False, *, pd=False):
        shapes = {
            "obs": (OBS_DIM,),
            **({"motion23": (23,)} if pd else {"exec41": (41,)}),
            "motor23": (23,),
            "state": (79,),
            "next_state": (79,),
            "event": (5,),
            "phase": (),
            "task": (),
            "reset": (),
            "done": (),
            "switch": (),
            "reason": (),
            "assist": (4,),
            "wheel_slip": (4,),
            "wheel_contact": (4,),
            "finger_force": (2,),
            "basket_contact": (),
        }
        flags = {
            "event",
            "phase",
            "task",
            "reset",
            "done",
            "switch",
            "reason",
            "assist",
            "wheel_contact",
            "basket_contact",
        }
        self.rows = {
            key: np.empty((steps, count, *dims), dtype=np.uint8 if key in flags else np.float32)
            for key, dims in shapes.items()
        }
        if disturbed:
            if not pd:
                self.rows["teacher_exec41"] = self.rows.pop("exec41")
                self.rows["teacher_motor23"] = self.rows.pop("motor23")
            for key in ("executed_motor23", "perturbation", "perturbation_requested"):
                self.rows[key] = np.empty((steps, count, 23), np.float32)
            for key in ("perturbation_active", "perturbation_group"):
                self.rows[key] = np.empty((steps, count), np.uint8)
            self.rows["perturbation_strength"] = np.empty((steps, count), np.float32)
            self.rows["tracking_errors"] = np.empty((steps, count, 4), np.float32)
        self.length = np.zeros(count, dtype=np.int64)

    def append(
        self,
        t,
        lane,
        alive,
        obs,
        phase,
        task,
        state,
        exec41,
        motor,
        following,
        done,
        switch,
        events,
        ball,
        disturbance=None,
    ):
        _, _, lateral = lane.bank.wheel_contact(following)
        values = {
            "obs": obs,
            ("motion23" if "motion23" in self.rows else "exec41"): exec41,
            "motor23": motor,
            "state": state,
            "next_state": following,
            "event": torch.stack(events, dim=-1),
            "phase": phase,
            "task": task,
            "reset": (t == 0),
            "done": done,
            "switch": switch,
            "reason": lane.end_reason,
            "assist": lane.assist_step,
            "wheel_slip": lateral,
            "wheel_contact": lane.wheel_ground_contacts,
            "finger_force": lane.normal[lane.rows, ball],
            "basket_contact": lane.robot_basket_contact,
        }
        if disturbance is not None:
            if "exec41" in values:
                values["teacher_exec41"] = values.pop("exec41")
                values["teacher_motor23"] = values.pop("motor23")
            values.update(disturbance)
        for key, value in values.items():
            self.rows[key][t] = value.numpy() if isinstance(value, torch.Tensor) else value
        self.length += alive.numpy()

    def episode(self, i):
        return {key: values[: self.length[i], i].copy() for key, values in self.rows.items()}


def summarize(trace):
    event, states = trace["event"], trace["next_state"]
    task, contact = trace["task"], states[:, CONTACT].astype(bool).all(-1)
    distance = np.linalg.norm(states[:, TCP] - states[:, BALL], axis=-1)
    return {
        "frames": len(event),
        "phases": np.bincount(trace["phase"], minlength=len(PHASES)).tolist(),
        "first_contact": bool((contact & (task == 0)).any()),
        "first_lift": bool(event[task == 0, 1].any()),
        "lifts": int(event[:, 1].sum()),
        "placements": int(event[:, 3].sum()),
        "success": bool(event[:, 4].any()),
        "falls": int(event[:, 0].sum()),
        "drops": int(trace["assist"][:, 3].sum() + (trace["reason"][-1] == 4)),
        "basket_collision_frames": int(trace["basket_contact"].sum()),
        "switches": int(trace["switch"].sum()),
        "end_reason": END_REASONS[trace["reason"][-1]],
        "min_tcp_to_ball_m": float(distance[task == 0].min()) if (task == 0).any() else None,
        "grasp_tcp_to_ball_m": distance[event[:, 1].astype(bool)].tolist(),
    }


@torch.inference_mode()
def rollout(lane, command, steps, render=None, disturbance=None, *, pd=False, post_step=None, pre_step=None):
    alive = torch.ones(lane.count, dtype=torch.bool)
    trace = RolloutTrace(steps, lane.count, disturbed=disturbance is not None, pd=pd)
    reconstruction_max = execution_max = 0.0
    for t in range(steps):
        if pre_step is not None:
            pre_step(t)
        state = lane.state()
        task = lane.gate[:, TASK].clone()
        ball = lane.bank.target(lane.reference, lane.gate)
        obs, phase = observation(lane, state)
        motor, exec41 = command(lane, state, obs)
        actual, details = motor, None
        if disturbance is not None:
            actual, details = disturbance(t, phase, motor)
            details.update(executed_motor23=actual, tracking_errors=tracking_errors(lane, state))
        following, _, done, switch, events, _ = lane.step(actual)
        if post_step is not None:
            done = post_step(state, following, done, switch, events)
        execution_max = max(execution_max, float((actual - lane.last).abs().max()))
        trace.append(
            t,
            lane,
            alive,
            obs,
            phase,
            task,
            state,
            exec41,
            motor,
            following,
            done,
            switch,
            events,
            ball,
            details,
        )
        reconstructed = (
            motion_to_motor23(exec41, lane.bank.execution_spec) if pd
            else compose_motor23(exec41, lane.bank.execution_spec)
        )
        reconstruction_max = max(reconstruction_max, float((reconstructed - motor).abs().max()))
        if render is not None and not render(lane):
            break
        alive &= ~done
        if not alive.any():
            break
    if reconstruction_max > 2e-6:
        raise RuntimeError(
            f"Motor23 reconstruction error {reconstruction_max:.3g} exceeds tolerance"
        )
    if execution_max > 2e-6:
        raise RuntimeError(f"Executed command disagrees with lane.last by {execution_max:.3g}")
    trace.execution_error = execution_max
    return trace, reconstruction_max


def emit_episode(output, row, episode):
    target = output / f"{row['episode_id']:05d}.npz"
    fields = {
        **episode,
        "episode_id": row["episode_id"],
        "reference_id": row["reference"],
        "layout": row["layout"],
        "split": row["split"],
    }
    with target.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **fields)
    target.with_suffix(".tmp").replace(target)


def collect(args):
    torch.set_num_threads(1)
    teacher = Demonstrations(args.teacher, args.device)
    paths = [Path(path) for path in teacher.metadata["references"]]
    selected = None
    strength = None
    if args.disturbance:
        selected = select_layouts(args.clean_data, args.split, args.per_count, args.seed)
        paths = [Path(row["path"]) for row in selected]
        clean = json.loads((args.clean_data / "manifest.json").read_text())
        if clean["teacher_sha256"] != sha256(args.teacher.read_bytes()).hexdigest():
            raise ValueError("Clean demonstrations use different Teacher weights")
        if not set(paths).issubset(map(Path, teacher.metadata["references"])):
            raise ValueError("Requested layout is missing from the audited Teacher bank")
        strength = STRENGTHS[args.disturbance] * args.disturbance_scale
    if args.limit:
        paths = paths[: args.limit]
        if selected is not None:
            selected = selected[: args.limit]
    if not paths:
        raise ValueError("No layouts selected for collection")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    split = (
        split_references(paths, args.seed)
        if selected is None
        else {row["path"]: (row["split"], row["layout"]) for row in selected}
    )
    started = perf_counter()
    for offset in range(0, len(paths), args.batch):
        batch = paths[offset : offset + args.batch]
        lane = teacher.open(batch, output / "collection.xml", args.cpus)
        try:
            disturbance = None
            if strength is not None:
                fingerprints = [scene_fingerprint(rec["scene"]) for rec in lane.bank.records]
                if fingerprints != [split[str(path)][1] for path in batch]:
                    raise ValueError("Physical layouts no longer match the clean split")
                disturbance = PhysicalDisturbance(lane, fingerprints, args.seed, strength)
            trace, error = rollout(
                lane,
                lambda lane, state, obs: teacher.command(lane, state),
                args.steps,
                disturbance=disturbance,
            )
            rows = []
            for i, path in enumerate(batch):
                episode = trace.episode(i)
                row = dict(
                    episode_id=offset + i,
                    path=str(path),
                    reference=lane.bank.records[i]["id"],
                    split=split[str(path)][0],
                    layout=split[str(path)][1],
                    ball_count=int(lane.bank.ball_count[i]),
                    **summarize(episode),
                )
                if disturbance is not None:
                    row.update(disturbance.birth[i], **disturbance_summary(episode))
                    row["supervision_stop"] = (
                        max(0, row["frames"] - 25)
                        if row["falls"] or row["drops"]
                        else row["frames"]
                    )
                emit_episode(output, row, episode)
                rows.append(row)
            with (output / "episodes.jsonl").open("a") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in rows)
            spec = lane.bank.execution_spec
            execution = {
                key: getattr(spec, key).tolist()
                for key in (
                    "motor_center",
                    "motor_scale",
                    "motor_low",
                    "motor_high",
                    "kp",
                    "action_residual_scale",
                    "torque_bound",
                )
            }
        finally:
            lane.close()
        print(
            json.dumps(
                {
                    "episodes": offset + len(batch),
                    "frames": int(trace.length.sum()),
                    "successes": sum(row["success"] for row in rows),
                    "max_exec_error": error,
                    "max_executed_error": trace.execution_error,
                    "elapsed_s": round(perf_counter() - started, 2),
                }
            ),
            flush=True,
        )
    meta = teacher.metadata
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "teacher": str(args.teacher.resolve()),
                "teacher_sha256": sha256(args.teacher.read_bytes()).hexdigest(),
                "action_definition": meta["action_definition"],
                "source_scene": meta["source_scene"],
                "execution": execution,
                "control": meta["prior_identity"]["control"],
                "assist_hold": True,
                "split_seed": args.seed,
                "max_steps": args.steps,
                "episodes": len(paths),
                "disturbance": args.disturbance,
                "disturbance_strength": strength,
                "clean_data": str(args.clean_data.resolve()) if args.clean_data else None,
            },
            indent=2,
        )
        + "\n"
    )
