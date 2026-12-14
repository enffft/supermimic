"""Recover control-time table labels from archived assisted Controller rollouts."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.ball_task import GRASP_HOLD_FRAMES
from supermimic.sugarv2.dynamic_reference import TASK
from supermimic.sugarv2.learned_dynamics import physical_proprioception
from supermimic.sugarv2.student_rollout import Demonstrations


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def episodes(directory):
    with (directory / "episodes.jsonl").open() as stream:
        return list(map(json.loads, stream))


def load_episode(root, row):
    with np.load(root / f"{row['episode_id']:05d}.npz", allow_pickle=False) as data:
        if (str(data["layout"]), str(data["reference_id"]), str(data["split"])) != (
            row["layout"],
            row["reference"],
            row["split"],
        ):
            raise ValueError(f"Episode metadata mismatch in {root}: {row['episode_id']}")
        result = {
            key: data[key]
            for key in ("state", "next_state", "event", "task", "phase", "switch", "done", "reset")
        }
        disturbed = "teacher_motor23" in data
        result["motor"] = data["teacher_motor23" if disturbed else "motor23"]
        result["exec"] = data["teacher_exec41" if disturbed else "exec41"]
        result["actual"] = data["executed_motor23"] if disturbed else result["motor"]
        if (
            len(result["state"]) != row["frames"]
            or not np.array_equal(np.flatnonzero(result["reset"]), [0])
            or result["done"][:-1].any()
        ):
            raise ValueError(f"Broken episode boundary in {root}: {row['episode_id']}")
        for placed in np.flatnonzero(result["event"][:, 3]):
            if placed + 1 < GRASP_HOLD_FRAMES:
                raise ValueError("Basket settled before the minimum number of control steps")
        return result


def basket_support_candidate(episode):
    # A recorded placement certifies the preceding uninterrupted settle window.
    # Extend it within that target. The physical geometry predicate still runs
    # inside interaction(). Archived PPO actions and events verify the replay.
    support = np.zeros(len(episode["state"]), dtype=bool)
    for placed in np.flatnonzero(episode["event"][:, 3]):
        target = episode["task"][placed]
        support |= (episode["task"] == target) & (
            np.arange(len(support)) >= placed + 1 - GRASP_HOLD_FRAMES
        )
    return support


def pad(episode_batch, key):
    count = max(len(episode[key]) for episode in episode_batch)
    first = episode_batch[0][key]
    result = np.zeros((count, len(episode_batch), *first.shape[1:]), dtype=first.dtype)
    for col, episode in enumerate(episode_batch):
        result[: len(episode[key]), col] = episode[key]
    return torch.from_numpy(result)


def recover_clock(lane, batch):
    bank = lane.bank
    frame, gate, clip = lane.frame.clone(), lane.gate.clone(), lane.reference
    steps = max(len(ep["state"]) for ep in batch)
    frames = torch.empty((steps, lane.count), dtype=torch.long)
    gates = torch.empty((steps, lane.count, bank.gate_size), dtype=torch.long)
    verified = torch.ones((steps, lane.count), dtype=torch.bool)
    for episode in batch:
        episode["support"] = basket_support_candidate(episode)
    state, following, actual, support, event, task, done, switch = [
        pad(batch, key)
        for key in ("state", "next_state", "actual", "support", "event", "task", "done", "switch")
    ]
    lengths = torch.tensor([len(ep["state"]) for ep in batch])
    for step in range(steps):
        live = step < lengths
        frames[step], gates[step] = frame, gate
        assisted, drop, _ = bank.assist_control(state[step], actual[step], gate)
        nxt, updated, terminal, switched, events = bank.interaction(
            following[step],
            actual[step],
            clip,
            frame,
            assisted,
            support[step],
            assist_drop=drop,
        )
        verified[step] = (
            (gate[:, TASK] == task[step])
            & (terminal == done[step].bool())
            & (switched == switch[step].bool())
            & (torch.stack(events[:4], dim=-1) == event[step, :, :4]).all(-1)
        )
        # Once an episode ends its physical transition stream has no continuation.
        gate = torch.where((live & ~terminal)[:, None], updated, gate)
        gate = torch.where((live & switched)[:, None], 0, gate)
        gate[:, TASK] += (live & switched) * (updated[:, TASK] + 1)
        frame = torch.where(live & ~terminal, nxt + switched.long(), frame)
    return frames, gates, verified


def archived_labels(lane, actor, device, batch):
    bank = lane.bank
    frames, gates, verified = recover_clock(lane, batch)
    states = torch.cat([torch.from_numpy(ep["state"]) for ep in batch])
    lasts = torch.cat(
        [
            torch.from_numpy(np.concatenate((np.zeros_like(ep["actual"][:1]), ep["actual"][:-1])))
            for ep in batch
        ]
    )
    frames = torch.cat([frames[: len(ep["state"]), i] for i, ep in enumerate(batch)])
    gates = torch.cat([gates[: len(ep["state"]), i] for i, ep in enumerate(batch)])
    verified = torch.cat([verified[: len(ep["state"]), i] for i, ep in enumerate(batch)])
    clips = torch.repeat_interleave(
        lane.reference, torch.tensor([len(ep["state"]) for ep in batch])
    )
    archived_motor = torch.cat([torch.from_numpy(ep["motor"]) for ep in batch])
    archived_exec = torch.cat([torch.from_numpy(ep["exec"]) for ep in batch])
    torque, flags, command_frames, motor_errors, exec_errors = [], [], [], [], []
    for indices in torch.arange(len(states)).split(4096):
        state, last, clip, frame, gate = (x[indices] for x in (states, lasts, clips, frames, gates))
        command_frame = bank.command_frame(clip, frame, gate)
        label, valid = bank.fixed_feedforward(clip, command_frame)
        condition = bank.actor_condition(state, last, clip, frame, gate)
        logits = actor(*(x.to(device) for x in condition)).cpu()
        motor, execution = bank.execute(
            logits, clip, frame, gate=gate, state=state, return_exec=True
        )
        torque.append(torch.where(valid[:, None], label, 0.0))
        flags.append(bank.prior_flags[bank.offset[clip] + command_frame])
        command_frames.append(command_frame)
        motor_errors.append((motor - archived_motor[indices]).abs().amax(-1))
        exec_errors.append((execution - archived_exec[indices]).abs().amax(-1))
    return (
        verified.numpy(),
        *[
            torch.cat(items).numpy()
            for items in (torque, flags, command_frames, motor_errors, exec_errors)
        ],
        physical_proprioception(states).numpy(),
    )


@torch.inference_mode()
def prepare(args):
    torch.set_num_threads(1)
    controller = Demonstrations(args.controller, args.device)
    controller_hash = sha256(args.controller.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    canonical = {row["layout"]: row["split"] for row in episodes(args.data[0])}
    run_manifest = {
        "controller": str(args.controller.resolve()),
        "sha256": controller_hash,
        "archives": [str(root.resolve()) for root in args.data],
        "control": controller.metadata["prior_identity"]["control"],
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if saved != run_manifest:
            raise ValueError("Existing label run uses a different archive or Controller")
    else:
        write_json(manifest_path, run_manifest)
    all_results = []
    for source, root in enumerate(args.data):
        manifest = json.loads((root / "manifest.json").read_text())
        if (
            manifest["teacher_sha256"] != controller_hash
            or not manifest["assist_hold"]
            or manifest["control"] != run_manifest["control"]
        ):
            raise ValueError(f"Archive Controller identity mismatch: {root}")
        rows = episodes(root)
        if any(canonical.get(row["layout"]) != row["split"] for row in rows):
            raise ValueError(f"Archive leaks a layout across data splits: {root}")
        if args.limit:
            rows = rows[: args.limit]
        shards = []
        for offset in range(0, len(rows), args.batch):
            selected = rows[offset : offset + args.batch]
            target = args.output / f"{source}_{offset:04d}.npz"
            info_path = target.with_suffix(".json")
            if target.exists() and info_path.exists():
                saved = json.loads(info_path.read_text())
                if saved["episodes"] != [row["episode_id"] for row in selected]:
                    raise ValueError(f"Existing shard has different episode boundaries: {target}")
                shards.append(saved)
                continue
            lane = controller.open(
                [Path(row["path"]) for row in selected], args.output / "physical.xml", args.cpus
            )
            try:
                batch = [load_episode(root, row) for row in selected]
                for row, record in zip(selected, lane.bank.records, strict=True):
                    if row["reference"] != record["id"]:
                        raise ValueError("Archive reference ID does not match the loaded B table")
                valid, torque, flags, command_frames, motor_error, exec_error, observations = (
                    archived_labels(lane, controller.actor, controller.device, batch)
                )
                kp = lane.bank.execution_spec.kp.tolist()
                entries = lane.bank.prior_identity["entries"]
            finally:
                lane.close()

            start = 0
            contents = {
                key: [] for key in ("obs", "torque", "flags", "frame", "phase", "split", "birth")
            }
            details = []
            for row, episode, identity in zip(selected, batch, entries, strict=True):
                end = start + len(episode["state"])
                # Match both the normalized command and the projected 41D
                # decomposition to disambiguate command-frame reconstruction.
                failures = np.flatnonzero(
                    ~valid[start:end]
                    | (motor_error[start:end] > 2e-5)
                    | (exec_error[start:end] > 5e-4)
                )
                verified = int(failures[0]) if len(failures) else end - start
                keep = min(verified, row.get("supervision_stop", end - start))
                details.append(
                    {
                        "reference": row["reference"],
                        "layout": row["layout"],
                        "split": row["split"],
                        "frames": end - start,
                        "verified": verified,
                        "kept": keep,
                        "table": identity["source"],
                        "max_motor_error": float(
                            motor_error[start : start + verified].max(initial=0)
                        ),
                        "max_exec_error": float(
                            exec_error[start : start + verified].max(initial=0)
                        ),
                    }
                )
                if keep:
                    stop = start + keep
                    split = ("train", "validation", "test").index(row["split"])
                    for key, values in (
                        ("obs", observations[start:stop]),
                        ("torque", torque[start:stop]),
                        ("flags", flags[start:stop]),
                        ("frame", command_frames[start:stop].astype(np.int32)),
                        ("phase", episode["phase"][:keep]),
                        ("split", np.full(keep, split, np.uint8)),
                        ("birth", np.full(keep, sum(map(len, contents["obs"])), np.int32)),
                    ):
                        contents[key].append(values)
                start = end
            if not contents["obs"]:
                raise ValueError(f"No verified labels for {target}")
            with target.with_suffix(".tmp").open("wb") as stream:
                np.savez(
                    stream, **{key: np.concatenate(chunks) for key, chunks in contents.items()}
                )
            target.with_suffix(".tmp").replace(target)
            info = {
                "path": target.name,
                "archive": root.name,
                "source": source,
                "episodes": [row["episode_id"] for row in selected],
                "kp": kp,
                "details": details,
            }
            write_json(info_path, info)
            shards.append(info)
            print(
                json.dumps(
                    {
                        "source": root.name,
                        "episode": offset + len(selected),
                        "verified": sum(d["verified"] for d in details),
                        "kept": sum(d["kept"] for d in details),
                    }
                ),
                flush=True,
            )
        all_results.extend(shards)
    write_json(args.output / "shards.json", all_results)
