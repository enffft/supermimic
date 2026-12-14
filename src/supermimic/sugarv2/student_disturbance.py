"""Physical disturbances for collecting corrective Student demonstrations."""

import hashlib
import json

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import (
    heading_yaw,
    quat_apply_inverse,
    quat_from_rotvec,
    quat_mul,
    wrap_to_pi,
)
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import TCP, WHEELS, Q
from supermimic.sugarv2.dynamic_reference import REF_TCP
from supermimic.sugarv2.dynamic_wheels import LEG_INDICES

GROUPS = (
    "none",
    "leg_independent",
    "leg_asymmetric",
    "wheel_common",
    "wheel_differential",
    "wheel_side",
    "arm",
)
STRENGTHS = {"light": 0.5, "standard": 1.0}


def motor_units(spec):
    return torch.cat((spec.motor_scale, spec.motor_scale.new_tensor([JAW_TRAVEL / 2])))


def rng_for_layout(seed, layout):
    key = hashlib.sha256(f"{seed}:{layout}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little"))


def ground_penetration(data, terrain):
    depth = 0.0
    for contact in data.contact:
        if terrain in (contact.geom1, contact.geom2):
            depth = max(depth, -contact.dist)
    return depth


def perturb_birth(lane, rngs, strength):
    """Update only robot state; reject invalid contacts with compiled MuJoCo geometry."""
    qpos, qvel = lane.qpos.clone(), lane.qvel.clone()
    data = mujoco.MjData(lane.model)
    terrain = lane.model.geom("terrain").id
    legs = lane.robot_q[list(LEG_INDICES)]
    tcp_body = lane.model.body(lane.body_names[0]).id
    scales = np.array([0.03, 0.03, 0.025, 0.025, 0.10, *([0.02] * 12), 0.05, 0.05, 0.10])
    applied, retries, tcp_velocity = [], [], []
    for i, rng in enumerate(rngs):
        p0, v0 = qpos[i].clone(), qvel[i].clone()
        data.qpos[:], data.qvel[:] = p0.numpy(), v0.numpy()
        mujoco.mj_forward(lane.model, data)
        ground_limit = ground_penetration(data, terrain) + 0.008
        clean_other_limit = max(
            (-c.dist for c in data.contact if terrain not in (c.geom1, c.geom2)), default=0.0
        )
        for attempt in range(128):
            delta = torch.as_tensor(rng.uniform(-1.0, 1.0, len(scales)) * scales * strength).float()
            p, v = p0.clone(), v0.clone()
            p[:2] += delta[:2]
            # Compose yaw in world coordinates, then roll and pitch in the body frame.
            yaw = quat_from_rotvec(delta.new_tensor([0.0, 0.0, delta[4]]))
            tilt = quat_from_rotvec(torch.cat((delta[2:4], delta.new_zeros(1))))
            p[3:7] = quat_mul(quat_mul(yaw, p[3:7]), tilt)
            p[legs] += delta[5:17]
            if (
                (p[legs] < lane.lower[list(LEG_INDICES)])
                | (p[legs] > lane.upper[list(LEG_INDICES)])
            ).any():
                continue
            v[:2] += delta[17:19]
            v[3:6] += quat_apply_inverse(p[3:7], torch.cat((delta.new_zeros(2), delta[19:])))
            data.qpos[:], data.qvel[:] = p.numpy(), v.numpy()
            mujoco.mj_forward(lane.model, data)
            bad_contact = any(
                -c.dist > max(0.003, clean_other_limit + 0.001)
                for c in data.contact
                if terrain not in (c.geom1, c.geom2)
            )
            if (
                bad_contact
                or ground_penetration(data, terrain) > ground_limit
                or not np.isfinite(data.qacc).all()
            ):
                continue
            jac = np.empty((3, lane.model.nv))
            point = (
                data.xpos[tcp_body] + data.xmat[tcp_body].reshape(3, 3) @ lane.tcp_offset.numpy()
            )
            mujoco.mj_jac(lane.model, data, jac, None, point, tcp_body)
            tcp_velocity.append(jac @ data.qvel)
            qpos[i], qvel[i] = p, v
            applied.append(delta.tolist())
            retries.append(attempt)
            break
        else:
            raise RuntimeError(
                f"Could not sample a valid perturbed birth for {lane.bank.records[i]['id']}"
            )
    lane.backend.set_state_tensor(lane.rows, qpos, qvel)
    lane.refresh()
    lane.tool_velocity.copy_(torch.from_numpy(np.stack(tcp_velocity)).float())
    torch.testing.assert_close(lane.qpos[:, lane.ball_q], qpos[:, lane.ball_q])
    return [
        {"birth_delta_si": delta, "birth_retries": retry}
        for delta, retry in zip(applied, retries, strict=True)
    ]


class PhysicalDisturbance:
    def __init__(self, lane, layouts, seed, strength):
        birth_rng = [rng_for_layout(seed, f"birth:{layout}") for layout in layouts]
        self.birth = perturb_birth(lane, birth_rng, strength)
        self.rngs = [rng_for_layout(seed, f"motor:{layout}") for layout in layouts]
        self.strength = strength
        self.start = np.array([rng.integers(5, 17) for rng in self.rngs])
        self.duration = np.zeros(lane.count, dtype=np.int64)
        self.group = np.zeros(lane.count, dtype=np.uint8)
        self.amplitude = np.zeros((lane.count, 23), dtype=np.float32)
        self.units = motor_units(lane.bank.execution_spec)
        spec = lane.bank.execution_spec
        self.low = torch.cat(
            ((spec.motor_low - spec.motor_center) / spec.motor_scale, torch.tensor([-1.0]))
        )
        self.high = torch.cat(
            ((spec.motor_high - spec.motor_center) / spec.motor_scale, torch.tensor([1.0]))
        )

    def __call__(self, step, phase, motor):
        for i in np.flatnonzero(step == self.start):
            rng = self.rngs[i]
            group = rng.choice(np.arange(1, len(GROUPS)), p=(0.25, 0.25, 0.14, 0.14, 0.14, 0.08))
            self.group[i] = group
            self.duration[i] = rng.integers(5, 16)
            value = self.amplitude[i]
            value.fill(0.0)
            if group == 1:
                value[list(LEG_INDICES)] = rng.uniform(-0.04, 0.04, len(LEG_INDICES))
            elif group == 2:
                side = rng.choice((-1.0, 1.0)) * np.repeat([1.0, -1.0, 1.0, -1.0], 3)
                value[list(LEG_INDICES)] = rng.uniform(0.012, 0.04, len(LEG_INDICES)) * side
            elif group < 6:
                mode = (
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, -1.0, 1.0, -1.0],
                    [1.0, 0.0, 1.0, 0.0] if rng.random() < 0.5 else [0.0, 1.0, 0.0, 1.0],
                )[group - 3]
                value[list(WHEELS)] = rng.uniform(-0.6, 0.6) * np.asarray(mode)
            else:
                value[16:22] = rng.uniform(-0.015, 0.015, 6)
        age = step - self.start
        active = (age >= 0) & (age < self.duration)
        envelope = np.sin(np.pi * (age.clip(0) + 1) / (self.duration + 1)) ** 2
        requested = torch.from_numpy(
            (self.amplitude * (active * envelope * self.strength)[:, None]).astype(np.float32)
        )
        executed = torch.where(
            torch.from_numpy(active)[:, None],
            (motor + requested / self.units).clamp(self.low, self.high),
            motor,
        )
        ended = np.flatnonzero(active & (age == self.duration - 1))
        for i in ended:
            early = step < 150 or int(phase[i]) <= 1
            low, high = (25, 34) if early else (68, 76)
            self.start[i] = step + 1 + self.rngs[i].integers(low, high)
        return executed, {
            "perturbation": (executed - motor) * self.units,
            "perturbation_requested": requested,
            "perturbation_active": active,
            "perturbation_group": np.where(active, self.group, 0),
            "perturbation_strength": self.strength,
        }


def tracking_errors(lane, state):
    ref = lane.bank.at(lane.reference, lane.frame)
    return torch.stack(
        (
            (state[:, :2] - ref[:, :2]).norm(dim=-1),
            wrap_to_pi(heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])).abs(),
            (state[:, Q][:, list(LEG_INDICES)] - ref[:, Q][:, list(LEG_INDICES)])
            .square()
            .mean(-1)
            .sqrt(),
            (state[:, TCP] - ref[:, REF_TCP.start : REF_TCP.start + 3]).norm(dim=-1),
        ),
        dim=-1,
    )


def disturbance_summary(episode):
    active = episode["perturbation_active"].astype(bool)
    begin = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    end = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
    errors = episode["tracking_errors"]
    complete = end + 15 < len(errors)
    end = end[complete]
    begin = begin[complete]
    pre = errors[begin]
    stopped = errors[end]
    recovery = errors[end + 15]
    return {
        "bursts": int(np.count_nonzero(active & ~np.r_[False, active[:-1]])),
        "approach_turn_bursts": int(
            (episode["phase"][np.flatnonzero(active & ~np.r_[False, active[:-1]])] <= 1).sum()
        ),
        "active_frames": int(active.sum()),
        "first_burst_step": int(np.flatnonzero(active)[0]) if active.any() else None,
        "active_peak_si": np.abs(episode["perturbation"]).max(axis=0).tolist(),
        "recovery_events": len(end),
        "tracking_error_sums": np.stack((pre.sum(0), stopped.sum(0), recovery.sum(0))).tolist(),
        "recovery_decreased": (recovery < stopped).sum(0).tolist(),
    }


def select_layouts(path, split, per_count, seed):
    rows = [
        r
        for r in map(json.loads, (path / "episodes.jsonl").read_text().splitlines())
        if r["split"] == split
    ]
    if not per_count:
        return rows
    return [
        row
        for count in range(1, 5)
        for row in sorted(
            (r for r in rows if r["ball_count"] == count),
            key=lambda r: rng_for_layout(seed, r["layout"]).random(),
        )[:per_count]
    ]
