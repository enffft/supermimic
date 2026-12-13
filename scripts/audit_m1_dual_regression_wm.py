#!/usr/bin/env python3
"""Measure open-loop action derivatives on assisted evaluation states before hold engagement."""

import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.sugarv2 import dynamic_train as trainer
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, compose_motor23
from supermimic.sugarv2.dynamic_learning import rollout_model
from supermimic.sugarv2.dynamic_reference import (
    BALL,
    CONTACT,
    GRASP_END,
    IMPACT,
    QD,
    TCP,
    MotionBank,
)
from supermimic.sugarv2.dynamic_unilab import BallCollectionLane

PHASES = ("approach", "turn", "descend", "close", "lift")
DIRECTIONS = {
    "leg_position": ((1, 5), (1, 5), (0.003, 0.012)),
    "wheel_speed": ((3, 7, 11, 15), (3, 7, 11, 15), (0.04, 0.16)),
    "arm_position": ((17, 18), (17, 18), (0.003, 0.012)),
    "jaw_opening": ((22,), (22, 23), (0.0003, 0.0012)),
    "leg_torque": ((24, 27), (1, 5), (0.75, 3.0)),
    "arm_torque": ((36, 37), (17, 18), (0.096, 0.384)),
}


def context(root, dest, *, assist=True):
    saved = trainer.checkpoint(root / "train/wm_030min.pt", training=True)
    meta = saved["metadata"]
    cfg = trainer.policy_config(meta)
    drives = meta["action_definition"]
    refs = trainer.evaluation_references(
        saved, [Path(f"logs/m1_multiball/eval_{n}") for n in range(1, 5)]
    )
    bank = MotionBank(
        refs,
        *trainer.observation_coordinates(drives),
        "cpu",
        assist_hold=assist,
        action=cfg.action,
        task=cfg.task,
        prior_source=cfg.dynamics_prior.source,
        prior_cache_dir=cfg.dynamics_prior.cache_dir,
        prior_torque_bound_factor=cfg.dynamics_prior.torque_bound_factor,
    )
    bank.set_action_bounds(drives)
    lane = BallCollectionLane(
        bank,
        Path(meta["source_scene"]),
        dest,
        len(refs),
        [19],
        *trainer.motor_coordinates(drives),
        torch.Generator().manual_seed(0),
        evaluation=True,
        wheel_contacts=True,
    )
    trainer.install_limits(lane, drives)
    bank.attach_prior_sidecars(lane.model, drives, torque_calibration=meta["torque_calibration"])
    return bank, lane, cfg, saved


def load_trace(path):
    with (
        np.load(path, allow_pickle=False) as npz,
        np.load(path.with_suffix(".reward.npz"), allow_pickle=False) as rewards,
    ):
        return {key: npz[key] for key in npz.files} | {key: rewards[key] for key in rewards.files}


def phase_masks(trace):
    frame = trace["control_frame"]
    marks = trace["tracking_events"]
    phase = trace["reference_task_phase"]
    yaw_speed = np.abs(trace["reference_heading_velocity"][..., 2])
    before = frame < marks[..., IMPACT]
    return (
        before & (phase == "APPROACH") & (yaw_speed < 0.2),
        before & (yaw_speed > 0.3),
        before & np.isin(phase, ("DESCEND", "PRE_GRASP")) & (yaw_speed < 0.2),
        (frame >= marks[..., IMPACT]) & (frame <= marks[..., GRASP_END]),
        (frame > marks[..., GRASP_END]) & (frame <= trace["lift_cap"]),
    )


def select(trace, count, seed, *, near_transition=False):
    rng = np.random.default_rng(seed)
    live = (
        trace["tracking_alive"]
        & ~trace["control_done"]
        & ~trace["control_target_switch"]
        & (trace["control_task"] == 0)
        & ~trace["applied_eq_active"]
    )
    valid = np.logical_and.reduce([live[i : i + len(live) - 3] for i in range(4)])
    for name, mask in zip(PHASES, phase_masks(trace), strict=True):
        matches = mask[:-3] & valid
        found = []
        for col in rng.permutation(matches.shape[1]):
            steps = np.flatnonzero(matches[:, col])
            if len(steps):
                if near_transition and name in ("close", "lift"):
                    contact = trace["finger_contact"][:, col].all(-1)
                    dist = trace["tcp_ball_distance_m"][steps, col]
                    changes = np.array([np.any(contact[t : t + 4] != contact[t]) for t in steps])
                    raw = trace["finger_normal_n"][steps, col].min(-1)
                    steps = steps[np.lexsort((dist, abs(raw - 0.05), ~changes))[:1]]
                found.append((int(rng.choice(steps)), int(col)))
            if len(found) == count:
                break
        yield name, found


class PhysicalResponse:
    def __init__(self, lane):
        self.lane = lane
        self.data = mujoco.MjData(lane.model)
        self.motors = np.asarray(lane.motors)
        self.tool = lane.model.body(lane.body_names[0]).id
        self.robot_v = lane.robot_v.numpy()
        self.center, self.scale = lane.center.numpy(), lane.scale.numpy()
        self.low, self.high = lane.lower.numpy(), lane.upper.numpy()
        self.offset = lane.tcp_offset.numpy()
        self.limited = lane.model.actuator_forcelimited[self.motors].astype(bool)
        self.force_low, self.force_high = lane.model.actuator_forcerange[self.motors].T
        self.contacts = [
            [int(lane.model.sensor(name).adr[0]) for name in pair] for pair in lane.grip_sensors
        ]

    def roll(self, qpos, qvel, motors, ball):
        model, data = self.lane.model, self.data
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.qvel[:] = qpos, qvel
        data.eq_active[:] = False
        mujoco.mj_forward(model, data)
        responses = []
        limited = []
        for motor in motors:
            data.ctrl[self.motors[:-2]] = np.clip(
                self.center + self.scale * motor[:-1], self.low, self.high
            )
            data.ctrl[self.motors[-2:]] = (motor[-1] + 1.0) * 0.025
            for _ in range(self.lane.decimation):
                mujoco.mj_step(model, data)
                force = data.actuator_force[self.motors]
                limited.append(
                    self.limited
                    & ((force <= self.force_low + 1e-6) | (force >= self.force_high - 1e-6))
                )
            row = np.zeros(79)
            row[7:10] = data.qvel[:3]
            row[QD] = data.qvel[self.robot_v]
            row[TCP] = data.xpos[self.tool] + data.xmat[self.tool].reshape(3, 3) @ self.offset
            row[BALL] = data.qpos[self.lane.ball_q[ball].numpy()]
            row[CONTACT] = data.sensordata[self.contacts[ball]] > 0.05
            responses.append(row)
        return np.stack(responses), np.stack(limited)


def measure(physical, predicted, channels, normalizer):
    real = physical[channels] / normalizer
    wm = predicted[channels] / normalizer
    nr, nw = np.linalg.norm(real), np.linalg.norm(wm)
    idx = int(np.argmax(np.abs(real)))
    if nr < 1e-5:
        return {"gain": "", "cosine": "", "sign": ""}
    return {
        "gain": float(nw / nr),
        "cosine": float(np.dot(real, wm) / max(nr * nw, 1e-12)),
        "sign": int(real[idx] * wm[idx] > 0.0),
    }


@torch.no_grad()
def probe(root, dest, count):
    bank, lane, _, saved = context(root, dest / "wm_probe_scene.xml")
    response = PhysicalResponse(lane)
    spec = bank.execution_spec
    models = {}
    for tag, ckpt in (
        ("warmup", saved),
        ("final", trainer.checkpoint(root / "train/rl_090min.pt", training=True)),
    ):
        model = trainer.make_model(trainer.policy_config(ckpt["metadata"]), "cpu").eval()
        model.load_state_dict(ckpt["model"])
        models[tag] = model
    rows, availability = [], []
    try:
        for policy in ("A", "B", "C15", "C90"):
            trace = load_trace(dest / f"{policy}.npz")
            for phase, examples in select(trace, count, 42, near_transition=True):
                availability.append(
                    {"policy": policy, "phase": phase, "initial_states": len(examples)}
                )
                for t, lane_id in examples:
                    state = torch.from_numpy(trace["control_state"][t, lane_id])
                    commands = torch.from_numpy(trace["exec41"][t : t + 4, lane_id])
                    base = compose_motor23(commands, spec)
                    torch.testing.assert_close(
                        base,
                        torch.from_numpy(trace["motor23"][t : t + 4, lane_id]),
                        atol=3e-6,
                        rtol=0.0,
                    )
                    qpos, qvel = (
                        trace[key][t, lane_id] for key in ("control_qpos", "control_qvel")
                    )
                    ball = int(trace["target_ball_id"][t, lane_id])
                    physical0, force0 = response.roll(qpos, qvel, base.numpy(), ball)
                    for group, (indices, joints, amplitudes) in DIRECTIONS.items():
                        channels = [QD.start + j for j in joints] + [
                            7,
                            8,
                            9,
                            *range(TCP.start, TCP.stop),
                        ]
                        normalizer = np.array([0.20] * len(joints) + [0.10] * 3 + [0.02] * 3)
                        for amplitude in amplitudes:
                            pair = commands[:, None].expand(-1, 2, -1).clone()
                            pair[0, 0, indices] += amplitude
                            pair[0, 1, indices] -= amplitude
                            command_pair = compose_motor23(pair, spec)
                            delta = command_pair[0] - base[0]
                            expected = torch.zeros_like(delta[0])
                            for index in indices:
                                motor = TORQUE_INDICES[index - 23] if index >= 23 else index
                                divisor = float(spec.kp[index - 23]) if index >= 23 else 1.0
                                scale = float(spec.motor_scale[motor]) if motor < 22 else 0.025
                                expected[motor] = amplitude / (divisor * scale)
                            clipped = bool(
                                (delta[0] - expected).abs().max() > 3e-6
                                or (delta[1] + expected).abs().max() > 3e-6
                            )
                            bound = indices[0] >= 23 and bool(
                                (
                                    pair[0, :, [i for i in indices]].abs()
                                    > spec.torque_bound[[i - 23 for i in indices]]
                                ).any()
                            )
                            if clipped or bound:
                                rows.append(
                                    {
                                        "policy": policy,
                                        "phase": phase,
                                        "case": group,
                                        "amplitude": amplitude,
                                        "ref": str(trace["reference_ids"][lane_id]),
                                        "frame": int(trace["control_frame"][t, lane_id]),
                                        "status": "command_limit",
                                    }
                                )
                                continue
                            pairs = [
                                response.roll(qpos, qvel, action.numpy(), ball)
                                for action in command_pair.transpose(0, 1)
                            ]
                            real_plus, real_minus = [item[0] for item in pairs]
                            new_limit = bool(any((limit & ~force0).any() for _, limit in pairs))
                            for name, model in models.items():
                                commands_3 = torch.cat((command_pair, base[:, None]), dim=1)
                                pred = rollout_model(
                                    bank, model, state.expand(3, -1), commands_3
                                ).numpy()
                                for step in (0, 3):
                                    real_delta = (real_plus[step] - real_minus[step]) * 0.5
                                    wm_delta = (pred[step, 0] - pred[step, 1]) * 0.5
                                    record = {
                                        "policy": policy,
                                        "phase": phase,
                                        "case": group,
                                        "amplitude": amplitude,
                                        "ref": str(trace["reference_ids"][lane_id]),
                                        "frame": int(trace["control_frame"][t, lane_id]),
                                        "model": name,
                                        "horizon": step + 1,
                                        "status": "new_force_limit" if new_limit else "ok",
                                        "logger_tcp_error_mm": float(
                                            np.linalg.norm(
                                                physical0[step, TCP]
                                                - trace["tracking_state"][t + step, lane_id, TCP]
                                            )
                                            * 1000
                                        ),
                                        "nominal_tcp_rmse_mm": float(
                                            np.linalg.norm(
                                                physical0[step, TCP] - pred[step, 2, TCP]
                                            )
                                            * 1000
                                        ),
                                        "real_contact_delta": int(real_plus[step, CONTACT].all())
                                        - int(real_minus[step, CONTACT].all()),
                                        "wm_contact_delta": int(
                                            (pred[step, 0, CONTACT] > 0.5).all()
                                        )
                                        - int((pred[step, 1, CONTACT] > 0.5).all()),
                                        "wm_contact_score_delta": float(
                                            np.prod(pred[step, 0, CONTACT])
                                            - np.prod(pred[step, 1, CONTACT])
                                        ),
                                    }
                                    record.update(
                                        measure(real_delta, wm_delta, channels, normalizer)
                                    )
                                    for key, selector in (
                                        ("joint_rad_or_m_s", np.array(channels[:-6])),
                                        ("base_m_s", slice(7, 10)),
                                        ("tcp_mm", TCP),
                                    ):
                                        factor = 1000.0 if key == "tcp_mm" else 1.0
                                        record[f"real_{key}"] = float(
                                            np.linalg.norm(real_delta[selector]) * factor
                                        )
                                        record[f"wm_{key}"] = float(
                                            np.linalg.norm(wm_delta[selector]) * factor
                                        )
                                    rows.append(record)
    finally:
        lane.close()
    write_csv(dest / "wm_action_response.csv", rows)
    write_csv(dest / "wm_phase_coverage.csv", availability)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--per-phase", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    probe(args.root, args.destination, args.per_phase)


if __name__ == "__main__":
    main()
