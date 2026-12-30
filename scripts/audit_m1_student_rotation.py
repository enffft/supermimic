#!/usr/bin/env python3
"""Compare frozen CVAE policies from real M1 rotation snapshots and save each control step."""

import argparse
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi
from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    ObservationHistory,
    explicit_command,
    future_reference,
)
from supermimic.sugarv2.command_latent_cvae import shared_condition_features
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore, restore_reward
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, DT, IMPACT, PLACE, RELEASE, TASK
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.dynamic_wheels import WHEEL_LINKS, wheel_contact_kinematics
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking,
    healthy,
    load_student,
    open_lane,
    packed_inputs,
    physical_snapshot,
    query_teacher,
)
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_validity import PhysicsMonitor

POLICIES = ("teacher", "student90", "student120")
LEG = list(ACTION_GROUPS["leg"])
ARM = list(ACTION_GROUPS["arm"])
START_RATE = 0.20


@dataclass(frozen=True)
class Turn:
    first: int
    last: int
    sign: int


@dataclass(frozen=True)
class Trial:
    episode: int
    policy: str
    condition: str
    source: str
    turn: Turn
    clip: int


def reference_turns(path):
    with np.load(path / "episode.npz", allow_pickle=False) as data:
        command = data["base_command_body"]
        planned = data["contact_mask"].astype(bool)
        held = data["object_attached_reference"].any(-1)
    result = {False: [], True: []}
    for carrying, turns in result.items():
        for sign in (-1, 1):
            active = (held == carrying) & (sign * command[:, 2] >= START_RATE)
            active &= np.linalg.norm(command[:, :2], axis=-1) < 0.05
            indices = np.flatnonzero(active)
            for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
                if len(run) >= 35:
                    turns.append(Turn(int(run[0]), int(run[-1]), sign))
        turns.sort(key=lambda turn: turn.first)
    return result, torch.from_numpy(planned)


def compare_state(lane, ids, snapshots, history, reward, severe):
    state = {key: torch.cat([row[0][key] for row in snapshots]) for key in snapshots[0][0]}
    restore(lane, ids, state, history=history)
    restore_reward(reward, ids, state)
    lane.controls[ids] = state["controls"]
    lane.io.write_control(lane.controls)
    for key, tracked in severe.state_dict().items():
        tracked[ids] = torch.cat([row[1][key] for row in snapshots])
    measured = physical_snapshot(lane, history, reward, ids)
    for key, expected in state.items():
        torch.testing.assert_close(measured[key], expected, rtol=0, atol=1e-7)
    contact = torch.cat([row[2] for row in snapshots])
    return (contact != lane.wheel_ground_contacts[ids]).any(-1).tolist()


@torch.inference_mode()
def simulate(
    args, original, catalog, contracts, models, trials, plan, destination, *, snapshots=None,
    capture_frames=None,
):
    destination.mkdir()
    lane = open_lane(args, original, catalog, destination / "scene.xml", len(trials))
    bank = lane.bank
    history = ObservationHistory(lane.count)
    reward = ReferenceTrackingReward(lane)
    severe = SevereTracking(lane, **models["student120"].recovery_options)
    monitor = PhysicsMonitor(lane)
    clips = torch.tensor([trial.clip for trial in trials])
    ends = torch.tensor([trial.turn.last for trial in trials])
    policy_rows = {
        name: [i for i, trial in enumerate(trials) if trial.policy == name] for name in POLICIES
    }
    students = torch.tensor([t.policy != "teacher" for t in trials])
    trace = [[] for _ in trials]
    records, extracted = {}, {}
    alive = torch.ones(lane.count, dtype=torch.bool)
    try:
        lane.reset(lane.rows, reference=clips, frame=torch.zeros_like(clips), jitter=False)
        history.reset(lane.rows)
        reward.reset(lane.rows)
        severe.reset(lane.rows)
        restore_sensor = [False] * len(trials)
        if snapshots is not None:
            restore_sensor = compare_state(lane, lane.rows, snapshots, history, reward, severe)
        initial_frame = lane.frame.clone()
        for tick in range(args.max_steps):
            ids = alive.nonzero().flatten()
            if capture_frames is not None:
                for i in ids.tolist():
                    trial = trials[i]
                    if not history.ready[i]:
                        continue
                    for name, position in capture_frames[trial.episode].items():
                        target, frame = position if isinstance(position, tuple) else (1, position)
                        key = trial.episode, name
                        if int(lane.gate[i, TASK]) == target and int(lane.frame[i]) == frame and key not in extracted:
                            extracted[key] = (
                                physical_snapshot(lane, history, reward, lane.rows[i : i + 1]),
                                {k: v[i : i + 1].clone() for k, v in severe.state_dict().items()},
                                lane.wheel_ground_contacts[i : i + 1].clone(),
                            )
            elif snapshots is None:
                pre = lane.state()
                for i in ids.tolist():
                    trial = trials[i]
                    frame = int(lane.frame[i])
                    gate = lane.gate[i]
                    if not (
                        gate[TASK] == 0 and gate[PLACE] and gate[ASSIST_ACTIVE] and history.ready[i]
                    ):
                        continue
                    key = (trial.episode, trial.policy)
                    lift_end = contracts[trial.episode]["lift_end"]
                    carry = contracts[trial.episode]["carry"]
                    yaw = wrap_to_pi(
                        heading_yaw(pre[i : i + 1, 3:7])
                        - heading_yaw(
                            bank.at(lane.reference[i : i + 1], lane.frame[i : i + 1])[:, 3:7]
                        )
                    ).abs()
                    for group, condition in (
                        ("B", trial.policy == "teacher" and frame >= lift_end),
                        ("C", frame >= carry.first),
                        (
                            "D",
                            trial.policy == "student120"
                            and carry.first <= frame <= carry.last
                            and float(yaw[0]) >= np.deg2rad(12),
                        ),
                    ):
                        if condition and (*key, group) not in extracted:
                            extracted[*key, group] = (
                                physical_snapshot(lane, history, reward, lane.rows[i : i + 1]),
                                {
                                    name: value[i : i + 1].clone()
                                    for name, value in severe.state_dict().items()
                                },
                                lane.wheel_ground_contacts[i : i + 1].clone(),
                            )
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
            teacher = models["teacher"]
            expert_z, expert = query_teacher(teacher, bank, inputs, clip, frame, gate)
            # The three branches all use the same conditioned decoder and reference jaw.
            latents, commands = [expert_z], [expert]
            for name in POLICIES[1:]:
                latent, motion, _ = models[name](*inputs[:3])
                latents.append(latent.cpu())
                commands.append(reference_gripper_motion(motion.cpu(), bank, clip, frame, gate))
            motion = expert.clone()
            for i, name in enumerate(POLICIES):
                rows = policy_rows[name]
                motion[rows] = commands[i][rows]
            # Test decoder identity on actual deployed inputs in addition to comparing all tensors.
            if tick == 0:
                for student in POLICIES[1:]:
                    target = models[student].decoder(*inputs[:3], expert_z.to(args.device))
                    torch.testing.assert_close(target[:, :-1].cpu(), expert[:, :-1], rtol=0, atol=0)
            reference = bank.at(clip, frame)
            gated, stopped = future_reference(bank, state, clip, frame, gate, return_stopped=True)
            expected = explicit_command(gated[:, 0])
            torch.testing.assert_close(inputs[2].cpu(), expected, rtol=0, atol=0)
            command = expected
            raw = explicit_command(reference)
            angles = wrap_to_pi(heading_yaw(state[:, 3:7]) - heading_yaw(reference[:, 3:7]))
            contact = lane.wheel_ground_contacts.clone()
            _, height, slip = bank.wheel_contact(state)
            # FK with the actual base held fixed. This estimates commanded wheel clearance
            # rather than a prediction of the next physical state.
            leg_targets = torch.stack([target[:, LEG] for target in commands])
            _, target_height, _ = wheel_contact_kinematics(
                state[:, :13].expand(3, -1, -1),
                leg_targets,
                torch.zeros_like(leg_targets),
                bank.tread,
                bank.signature[1],
                coefficients=bank.wheel_coefficients,
            )
            condition = shared_condition_features(teacher.decoder, *inputs[:3]).cpu()
            ref_pose, _ = lane.reference_state(lane.rows, clip, frame)
            values = {
                "frame": frame,
                "elapsed": lane.elapsed.clone(),
                "raw_command": raw,
                "command": command,
                "stopped": stopped,
                "gate": gate,
                "condition": condition,
                "qpos": lane.qpos.clone(),
                "reference_qpos": ref_pose,
                "qvel": lane.qvel.clone(),
                "state": state,
                "yaw_error": angles,
                "contact": contact,
                "plan": plan[clip, frame],
                "height": height,
                "slip": slip,
                "leg_target": leg_targets.transpose(0, 1),
                "target_height": target_height.transpose(0, 1),
                "latent": torch.stack(latents, dim=1),
                "task": inputs[1].cpu(),
                "last_action": lane.last.clone(),
            }
            motor = motion_to_motor23(motion, bank.execution_spec)
            before = monitor.before()
            following, scored_frame, done, switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            valid = healthy(lane, following) & ~warning & ~reset
            severe_flag = severe.observe(
                lane, state, following, clip, scored_frame, gate, done, switch, valid
            )
            abort = severe_flag & students
            terminal = done | abort | ~valid
            outcome = torch.where(abort, 10, torch.where(~valid, 11, lane.end_reason)).clone()
            completed = (frame >= ends) | (switch if capture_frames is None else False)
            values |= {"events": torch.stack(events, -1), "valid": valid, "reason": outcome}
            saved_rows = {k: v[ids].numpy() for k, v in values.items()}
            for j, i in enumerate(ids.tolist()):
                trace[i].append({k: value[j] for k, value in saved_rows.items()})
            finished = alive & (terminal | completed)
            for i in finished.nonzero().flatten().tolist():
                records[i] = END_REASONS[int(outcome[i])] if terminal[i] else "diagnostic_turn_end"
            alive &= ~finished
            if not alive.any():
                break
            if finished.any():
                reset_rows = finished.nonzero().flatten()
                lane.reset(
                    reset_rows,
                    reference=clips[reset_rows],
                    frame=torch.zeros_like(reset_rows),
                    jitter=False,
                )
                history.reset(reset_rows)
                severe.reset(reset_rows)
        summaries = []
        for i, (trial, values) in enumerate(zip(trials, trace, strict=True)):
            prefix = f"{trial.episode}_{trial.condition}_{trial.source}_{trial.policy}"
            arrays = {key: np.stack([row[key] for row in values]) for key in values[0]}
            np.savez_compressed(destination / (prefix + ".npz"), **arrays)
            summaries.append(
                asdict(trial)
                | {
                    "file": relative(destination, prefix + ".npz", args.output),
                    "reason": records.get(i, "diagnostic_budget"),
                    "initial_frame": int(initial_frame[i]),
                    "restore_wheel_sensor_changed": restore_sensor[i],
                    "steps": len(values),
                }
            )
        return summaries, extracted
    finally:
        lane.close()


def relative(directory, name, root):
    return str((directory / name).relative_to(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "student90", "student120", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--episodes", type=int, nargs="+", default=[730481, 730578, 730917, 730200, 730204, 730755]
    )
    parser.add_argument("--max-steps", type=int, default=3500)
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    original = assets(args.controller)
    available = {
        r["episode_id"]: r
        for split in ("validation", "train")
        for r in balanced_layouts(args.clean, split, None, args.seed)
    }
    catalog = [available[episode] for episode in args.episodes]
    models = {}
    for name in POLICIES[1:]:
        args.checkpoint = getattr(args, name)
        models[name] = load_student(args, original, catalog[0], args.output).requires_grad_(False)
    source = open_lane(args, original, catalog, args.output / "scene.xml")
    contracts = {}
    plans = []
    try:
        bank = source.bank
        teacher, identity, _ = load_teacher(args.controller, args.teacher, source, args.device)
        models["teacher"] = teacher
        for clip, scene in enumerate(catalog):
            turns, contacts = reference_turns(Path(scene["path"]))
            marks = bank.events[clip, 0]
            empty = next(t for t in turns[False] if t.last < int(marks[IMPACT]))
            carry = next(
                t for t in turns[True] if int(marks[IMPACT]) < t.first < int(marks[RELEASE])
            )
            order = int(bank.order[clip, 0])
            phases = bank.records[clip]["events"]
            event_map = phases if "grasp_start" in phases else phases[str(order)]
            contracts[scene["episode_id"]] = {
                "empty": empty,
                "carry": carry,
                "lift_end": event_map["lift_end"],
            }
            plans.append(contacts)
        spec = bank.execution_spec
        control = {
            f.name: v.tolist() if isinstance(v := getattr(spec, f.name), torch.Tensor) else v
            for f in fields(spec)
        }
        sharing = {}
        for name in POLICIES[1:]:
            student = models[name]
            assert student.teacher_identity == identity and student.motion_only
            student_tensors = student.decoder.state_dict()
            properties = teacher.decoder.state_dict()
            assert all(
                torch.equal(student_tensors[key], value) for key, value in properties.items()
            )
            sharing[name] = len(properties)
        write_json(
            args.output / "contract.json",
            {
                "identity": identity,
                "shared_decoder_tensors": sharing,
                "execution": control,
                "wheel_order": WHEEL_LINKS,
                "leg_indices": LEG,
                "arm_indices": ARM,
                "dt_s": DT,
                "seed": args.seed,
                "arguments": vars(args)
                | {key: str(value) for key, value in vars(args).items() if isinstance(value, Path)},
                "checkpoint_sha256": {name: digest(getattr(args, name)) for name in POLICIES},
                "references": {
                    str(row["episode_id"]): {"path": row["path"], "split": row["split"]}
                    for row in catalog
                },
                "turns": {
                    str(key): {k: asdict(v) if isinstance(v, Turn) else v for k, v in value.items()}
                    for key, value in contracts.items()
                },
            },
        )
    finally:
        source.close()
    plan = torch.nn.utils.rnn.pad_sequence(plans, batch_first=True)
    births = [
        Trial(episode, policy, "A", "birth", contracts[episode]["carry"], clip)
        for clip, episode in enumerate(args.episodes)
        for policy in POLICIES
    ]
    summary, extracted = simulate(
        args, original, catalog, contracts, models, births, plan, args.output / "birth"
    )
    print(
        f"Finished {len(summary)} birth rollouts with {len(extracted)} physical snapshots",
        flush=True,
    )
    trials, snapshots, missing = [], [], []
    for clip, episode in enumerate(args.episodes):
        for kind, source in (
            ("B", "teacher"),
            ("C", "teacher"),
            ("C", "student120"),
            ("D", "student120"),
        ):
            snap = extracted.get((episode, source, kind))
            if snap is None:
                missing.append({"episode": episode, "condition": kind, "source": source})
                continue
            for policy in POLICIES:
                trials.append(
                    Trial(episode, policy, kind, source, contracts[episode]["carry"], clip)
                )
                snapshots.append(snap)
    rest, _ = simulate(
        args,
        original,
        catalog,
        contracts,
        models,
        trials,
        plan,
        args.output / "paired",
        snapshots=snapshots,
    )
    torch.save({"snapshots": extracted}, args.output / "physical_snapshots.pt")
    write_json(args.output / "trials.json", {"birth": summary, "paired": rest, "missing": missing})
    print(f"Finished {len(rest)} paired rollouts. Missing starts: {missing}", flush=True)


if __name__ == "__main__":
    main()
