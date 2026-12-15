"""Check tracking termination, physical RSI and actual-state labels against M1 archives."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.sugarv2.ball_teacher import BALL, Q, QD, TCP
from supermimic.sugarv2.command_latent import ObservationHistory
from supermimic.sugarv2.command_latent_data import assets, identity_for, load_dynamics
from supermimic.sugarv2.command_latent_rollout import capture, restore, restore_reward
from supermimic.sugarv2.contact_dynamics import annotate_contact_prior
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, VELOCITIES, Reference
from supermimic.sugarv2.dynamic_tables import DynamicsTables
from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward
from supermimic.sugarv2.learned_dynamics_data import episodes, load_episode, pad, recover_clock, write_json
from supermimic.sugarv2.tracking_dynamics import ActualStateLabels
from supermimic.sugarv2.tracking_rsi import DifficultStarts, PHASES, Recoverability, RecoveryConfig, Workspace, phases
from supermimic.sugarv2.tracking_train import load_snapshot_pool


def historical_rows(archives, seed):
    rng = np.random.default_rng(seed)
    for root in archives:
        all_rows = episodes(root)
        records = [row for row in all_rows if row["split"] == "train"]
        picked = []
        for count in range(1, 5):
            for succeeds in (True, False):
                eligible = [r for r in records if r["ball_count"] == count and r["success"] == succeeds]
                picked.extend(rng.choice(eligible, min(len(eligible), 2), replace=False))
        for reason in ("assist_drop", "safe_lift_timeout", "completion_unretained"):
            eligible = [r for r in records if r["end_reason"] == reason and r not in picked]
            if eligible:
                picked.append(eligible[0])
        yield root, picked


def replay_trace(lane, batch):
    bank = lane.bank
    count = len(batch)
    clips = torch.arange(count)
    pseudo = SimpleNamespace(bank=bank, count=count, reference=clips, frame=torch.zeros(count, dtype=torch.long),
                             gate=torch.zeros(count, bank.gate_size, dtype=torch.long))
    frame, gate, verified = recover_clock(pseudo, batch)
    before, state, done, switch = (pad(batch, key) for key in ("state", "next_state", "done", "switch"))
    done, switch = done.bool(), switch.bool()
    lengths = torch.tensor([len(row["state"]) for row in batch])
    detector = Recoverability(count, Workspace(lane.model, lane.tcp_offset.numpy()), RecoveryConfig())
    stopped_at = torch.full_like(lengths, -1)
    for t in range(len(frame) - 1):
        alive = t + 1 < lengths
        reward_frame = torch.where(alive, frame[t+1] - switch[t].long(), frame[t])
        waiting = reward_frame <= frame[t]
        triggered = detector.observe(bank, before[t], state[t], clips, reward_frame, gate[t], waiting,
                                     ~alive | done[t] | switch[t])
        stopped_at = torch.where(triggered & (stopped_at < 0), t, stopped_at)
    return frame, gate, verified, stopped_at


def reconstruct(lane, state, clip, gate):
    model = lane.model
    n = len(state)
    qpos = torch.from_numpy(model.qpos0.astype(np.float32)).repeat(n, 1)
    qvel = torch.zeros(n, model.nv)
    reference = lane.bank.get_scene(clip)
    qpos[:, lane.ball_q] = reference
    ball = lane.bank.target(clip, gate)
    qpos[torch.arange(n)[:, None], lane.ball_q[ball]] = state[:, BALL]
    qpos[:, :7], qpos[:, lane.robot_q] = state[:, :7], state[:, Q]
    qvel[:, :3], qvel[:, 3:6] = state[:, 7:10], quat_apply_inverse(state[:, 3:7], state[:, 10:13])
    qvel[:, lane.robot_v] = state[:, QD]
    return qpos, qvel


def label_archive(lane, batch, frame, gate, verified, dynamics, tables, rng):
    annotate = ActualStateLabels(lane.model, lane.bank)
    samples, baseline, prediction, speed_errors = [], [], [], []
    for i, episode in enumerate(batch):
        support = episode["wheel_support"]
        safe = np.flatnonzero(verified[:len(support), i].numpy() & support.any(1))
        take = np.sort(rng.choice(safe, min(len(safe), 32), replace=False))
        idx = torch.from_numpy(take)
        state = torch.from_numpy(episode["state"][take])
        clip = torch.full_like(idx, i)
        f, g = frame[idx, i], gate[idx, i]
        qpos, qvel = reconstruct(lane, state, clip, g)
        stationary = (idx > 0) & (f == frame[(idx-1).clamp_min(0), i])
        ref = lane.bank.at(clip, f, stationary=stationary)
        err = (state[:, :2] - ref[:, :2]).norm(dim=-1)
        speed = state[:, QD] - ref[:, VELOCITIES]
        speed_errors.append(torch.stack((
            speed[:, lane.bank.legs].square().mean(-1),
            speed[:, lane.bank.arms].square().mean(-1),
            (state[:, 10:13] - ref[:, 10:13]).square().mean(-1),
        ), -1))
        stamps = lane.bank.command_frame(clip, f, g)
        ref_record = Reference.load(lane.bank.paths[i])
        table, _ = tables.execution_labels(ref_record)
        old = torch.from_numpy(table.tau_total_pre[stamps])
        stages = phases(lane.bank, clip, f, g)
        for j, sample in enumerate(idx.tolist()):
            row = {
                "qpos": qpos[j], "qvel": qvel[j], "state": state[j], "clip": clip[j], "frame": f[j],
                "gate": g[j], "phase": stages[j],
                "failed": bool(episode["done"][sample] and not episode["event"][sample, -1]),
                "tracking_error": err[j], "contact_switch": bool(sample and
                                                                  (support[sample] != support[sample-1]).any()),
                "support": torch.from_numpy(support[sample]), "stationary": bool(sample and frame[sample, i] == frame[sample-1, i]),
                "connect": g[j, ASSIST_ACTIVE].bool(),
                "motion": torch.from_numpy(episode["exec"][sample, :23]),
            }
            reason, values = annotate.label(row)
            samples.append(reason)
            if reason == "valid":
                entry = values[-1]
                output = dynamics.limited(entry["obs"][None, None])[0][0]
                baseline.append((entry["torque"] - old[j]) / dynamics.kp)
                prediction.append((entry["torque"] - output) / dynamics.kp)
    return {"samples": len(samples), "filter_counts": dict(Counter(samples)),
            "old_tracking_velocity_rms_si": torch.cat(speed_errors).mean(0).sqrt().tolist(), **{
        key: torch.stack(values).square().mean(0).sqrt().tolist() if values else []
        for key, values in (("actual_vs_table_rms_rad", baseline), ("actual_vs_dynamics_rms_rad", prediction))
    }}


def audit_snapshots(expert, args, output):
    saved = torch.load(args.snapshots, map_location="cpu", weights_only=True)
    indices = [int((saved["phase"] == PHASES.index(name)).nonzero()[0])
               for name in ("grasp", "lift", "transport", "deposit", "retreat")]
    lane = expert.open([Path(path) for path in saved["paths"]], output / "restore_scene.xml", args.cpus,
                       with_tables=False, replicas=len(indices))
    try:
        history = ObservationHistory(lane.count)
        reward = PhysicalTeacherReward(lane, expert.config.reward)
        identity = identity_for(args.controller, args.dynamics, lane.bank.prior_identity["control"])
        starts = DifficultStarts(lane, history, reward, (.3, .3, .4))
        load_snapshot_pool(args.snapshots, identity, starts)
        exact = {name: data[indices] for name, data in saved["data"].items()}
        restore(lane, lane.rows, exact, restart=True, history=history)
        restore_reward(reward, lane.rows, exact)
        recovered = capture(lane, lane.rows, history=history)
        for field in ("qpos", "qvel", "observation_history", "history_ready", "reference", "frame", "gate",
                      "eq_active", "eq_data", "last"):
            torch.testing.assert_close(recovered[field], exact[field], rtol=0, atol=0)
        return {"verified_stages": [PHASES[int(saved["phase"][i])] for i in indices],
                "active_connect": exact["eq_active"].any(-1).tolist()}
    finally:
        lane.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "dynamics", "snapshots", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--archives", required=True, type=Path, nargs="+")
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    expert = assets(args.controller)
    snapshots = audit_snapshots(expert, args, args.output)
    results = {"snapshot_restore": snapshots, "archives": {}}
    for index, (root, rows) in enumerate(historical_rows(args.archives, args.seed)):
        lane = expert.open([Path(r["path"]) for r in rows], args.output / f"archive_{index}.xml",
                           args.cpus, with_tables=False)
        try:
            bank = lane.bank
            tables = DynamicsTables(lane.model, expert.metadata["action_definition"], "table_b", bank.prior_cache_dir)
            if index == 0:
                ref = Reference.load(bank.paths[0])
                old, _, _ = tables.load(ref)
                computed = annotate_contact_prior(lane.model, ref, expert.metadata["action_definition"],
                                                  floor_height_m=bank.signature[1])
                fields = ("tau_inverse_dynamics", "contact_force", "base_residual", "q_equivalent_offset", "tau_total_pre")
                results["reference_max_abs_differences"] = {
                    key: float(np.max(np.abs(getattr(computed, key) - getattr(old, key)))) for key in fields
                }
            batch = [load_episode(root, row) for row in rows]
            for row, ep in zip(rows, batch, strict=True):
                with np.load(root / f"{row['episode_id']:05d}.npz") as source:
                    ep["wheel_support"] = (source["wheel_contact"] > 0)
            frame, gate, verified, stop = replay_trace(lane, batch)
            dynamics = load_dynamics(args.dynamics, lane.bank.prior_identity["control"], bank.execution_spec, "cpu")
            metric = label_archive(lane, batch, frame, gate, verified, dynamics, tables, rng)
            summary = [{"layout": row["layout"], "end_reason": row["end_reason"], "success": row["success"],
                        "frames": row["frames"], "early_step": int(t), "saved_steps": max(0, row["frames"] - int(t) - 1) if t >= 0 else 0}
                       for t, row in zip(stop, rows, strict=True)]
            verified_counts = [int(verified[:row["frames"], i].sum()) for i, row in enumerate(rows)]
            results["archives"][str(root)] = metric | {"episodes": summary, "verified_frames": sum(verified_counts)}
            write_json(args.output / "audit.json", results)
            print(root.name, len(rows), int((stop >= 0).sum()), metric["filter_counts"], flush=True)
        finally:
            lane.close()


if __name__ == "__main__":
    main()
