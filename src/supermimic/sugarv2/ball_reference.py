"""Independent single-ball references and physical-event-aware timing."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from supermimic.kinematics.rotations import (
    heading_yaw,
    quat_apply_inverse,
    quat_normalize,
    wrap_to_pi,
)
from supermimic.robots.spec import M1_LEG_JOINTS
from supermimic.sugarv2.ball_task import BASKET_POSITION, Reference, reference_joints
from supermimic.sugarv2.wbc import frame_commands

DT = 0.02
EVENTS = ("grasp_end", "safe_lift", "release_open")
PHASES = ("approach", "grasp", "lift", "transport", "place", "release")
WHEEL_NAMES = tuple(name.removesuffix("_FOOT_JOINT") for name in M1_LEG_JOINTS[3::4])
DIAGONALS = ((0, 3), (1, 2))
# Nominal four-wheel transfer in the exported dataset (0.08 s settle plus
# the shared zero-height endpoint of the swing).
TRANSFER_FRAMES = 5


@dataclass
class SingleBallReference(Reference):
    events: dict | None = None
    tcp_pose: np.ndarray | None = None
    tcp_actual: np.ndarray | None = None
    contact_mask: np.ndarray | None = None
    contact_phase: np.ndarray | None = None
    wheel_clearance: np.ndarray | None = None


def gait_timing(support):
    """Recover local cycle phase from swing bouts and adjacent transfer frames."""
    phase = np.zeros(len(support), dtype=np.float32)
    active = np.zeros(len(support), dtype=bool)
    swing = ~support
    bouts = np.flatnonzero(np.diff(np.r_[False, swing.any(axis=1), False])).reshape(-1, 2)
    for i, (start, stop) in enumerate(bouts):
        pair = swing[start].nonzero()[0].tolist()
        # In the source order FAR/RBL starts at phase 0, FBL/RAR at 1/2.
        phase_start = 0.5 if tuple(pair) == DIAGONALS[1] else 0.0
        next_start = bouts[i + 1, 0] if i + 1 < len(bouts) else len(support)
        links_next = (
            i + 1 < len(bouts)
            and next_start - stop <= TRANSFER_FRAMES
            and not np.array_equal(swing[start], swing[next_start])
        )
        end = next_start if links_next else stop
        phase[start:end] = phase_start + 0.5 * np.arange(end - start) / (end - start)
        active[start:end] = True
        # Keep the original zero-clearance takeoff and touchdown samples.
        if start and not active[start - 1]:
            active[start - 1] = True
            phase[start - 1] = phase_start
        if end == stop and stop < len(support):
            active[stop] = True
            phase[stop] = phase_start + 0.5
    return phase, active


def index_rows(dataset):
    rows = [json.loads(line) for line in (dataset / "dataset_index.jsonl").read_text().splitlines()]
    return [
        r
        for r in rows
        if r["ball_count"] == 1
        and r.get("kinematic_qualified", True)
        and r.get("independent_audit_passed") is not False
    ]


def read_scene(dataset, row):
    return json.loads((dataset / row["scene_path"]).read_text())


def read_reference(dataset, row, scene):
    if len(scene["balls"]) != 1 or len(row["operations"]) != 1 or not np.isclose(row["dt"], DT):
        raise ValueError(f"{row['episode_id']} is not an independent 50 Hz single-ball reference")
    basket = np.array(scene["basket_pose"])
    if not np.allclose(np.abs(basket[3:]), (1.0, 0.0, 0.0, 0.0)) or not np.isclose(basket[2], 0.0):
        raise ValueError("References must use the upright, axis-aligned basket at floor height")
    origin = basket[:3] - BASKET_POSITION
    operation = row["operations"][0]
    events = {key.removesuffix("_frame"): value for key, value in operation.items() if key.endswith("_frame")}
    events["approach"] = 0
    with np.load(dataset / row["npz_path"], allow_pickle=False) as clip:
        base = [
            torch.as_tensor(clip[key], dtype=torch.float32)
            for key in (
                "base_pos",
                "base_quat",
                "base_lin_vel",
                "base_ang_vel",
                "base_rpy",
            )
        ]
        tcp = torch.as_tensor(clip["ee_pose_reference_world"], dtype=torch.float32)
        tcp_actual = clip["ee_pose_actual_world"].copy()
        tcp_actual[:, :3] -= origin
        zeros = torch.zeros_like(tcp[:, :3])
        command = frame_commands(*base, tcp[:, :3], tcp[:, 3:], zeros)[:, [*range(9), *range(12, 18)]]
        jaw = clip["gripper_q"].mean(axis=-1)
        command = np.column_stack((command.numpy(), jaw))
        attached = clip["object_attached_reference"][:, 0].astype(bool)
        root = torch.cat(base[:4], dim=-1).numpy()
        root[:, :3] -= origin
        tcp = tcp.numpy()
        tcp[:, :3] -= origin
        ball = clip["ball_reference_positions"][:, 0] - origin
        joints, velocities = reference_joints(clip, slice(None), len(root))
        if "gripper_qd" in clip:
            velocities[:, -2:] = clip["gripper_qd"]
        gait_keys = ("contact_mask", "contact_phase", "wheel_clearance")
        gait = tuple(clip[key] for key in gait_keys) if all(key in clip for key in gait_keys) else ()
        if gait:
            support, labels, clearance = gait
            if (
                any(array.shape != (len(root), len(WHEEL_NAMES)) for array in gait)
                or support.dtype != np.bool_
                or not np.isin(labels, ("ROLLING", "STANCE", "SWING")).all()
                or not np.array_equal(support, labels != "SWING")
                or not np.isfinite(clearance).all()
                or (clearance < 0.0).any()
            ):
                raise ValueError(f"Invalid wheel gait reference in {row['episode_id']}")
        elif any(key in clip for key in gait_keys):
            raise ValueError(f"Incomplete wheel gait reference in {row['episode_id']}")
    if operation["ball_id"] != 0 or not attached.any():
        raise ValueError(f"Missing nominal attachment metadata for {row['episode_id']}")
    events["attach"] = int(np.flatnonzero(attached)[0])
    # The named release frame marks detachment after opening has already started.
    search = np.arange(events["place_start"] + 1, events["release"] + 1)
    opening = search[jaw[search] > jaw[search - 1] + 1e-6]
    events["release_open"] = int(opening[0] - 1) if len(opening) else events["release"] - 1
    ordered = [
        events[name]
        for name in (
            "approach",
            "prepare_start",
            "grasp_start",
            "grasp_end",
            "safe_lift",
            "carry_ready",
            "place_start",
            "release_open",
            "release",
            "settled",
        )
    ]
    if ordered != sorted(ordered) or ordered[-1] >= len(root):
        raise ValueError(f"Invalid event order in {row['episode_id']}: {events}")
    if not all(np.isfinite(x).all() for x in (root, joints, velocities, tcp, tcp_actual, ball, command)):
        raise ValueError(f"Non-finite reference: {row['episode_id']}")
    return SingleBallReference(
        row["episode_id"],
        root,
        joints,
        velocities,
        tcp[:, :3],
        command,
        ball,
        attached,
        events["grasp_start"],
        events["release"],
        events["carry_ready"],
        events,
        tcp,
        tcp_actual,
        *gait,
    )


def scene_stratum(scene):
    spawn = np.array(scene["robot_initial_pose"])
    delta = np.asarray(scene["balls"][0]["position"][:2]) - spawn[:2]
    yaw = scene.get("initial_yaw", Rotation.from_quat(spawn[3:], scalar_first=True).as_euler("xyz")[2])
    relative = (np.arctan2(delta[1], delta[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
    sector = int(np.floor((relative + np.pi / 8) / (np.pi / 4))) % 8
    return sector, int(np.linalg.norm(delta) >= 2.3)


def stratified_split(groups, seed):
    """Split source scenes once, including any variants of a source in its split."""
    rng = np.random.default_rng(seed)
    if len(groups) < 3:
        raise ValueError("At least three independent source scenes are needed")
    sources = sorted(groups)
    strata = sorted(set(groups.values()))
    features = np.zeros((len(sources), 10 + len(strata)))
    for i, source in enumerate(sources):
        sector, far = groups[source]
        features[i, [sector, 8 + far, 10 + strata.index((sector, far))]] = 1.0
    holdout = max(1, round(len(groups) * 0.1))
    totals = features.sum(axis=0)
    # Balance angle and distance marginals first, then their intersections.
    weights = np.r_[np.ones(10), np.full(len(strata), 0.35)] / np.maximum(totals, 1.0) ** 0.5
    expected = totals * (holdout / len(sources))
    counts = np.zeros((2, len(totals)))
    assigned = np.zeros(len(sources), dtype=bool)
    split = dict.fromkeys(sources, "train")
    for _ in range(holdout):
        for i in rng.permutation(2):
            # The change in squared distance to the desired feature counts.
            scores = features @ ((2.0 * (expected - counts[i]) - 1.0) * weights)
            choice = int(np.where(assigned, -np.inf, scores + rng.uniform(0, 1e-6, len(sources))).argmax())
            split[sources[choice]] = ("validation", "test")[i]
            counts[i] += features[choice]
            assigned[choice] = True
    return split


def source_id(row):
    return row.get("source_scene_id", row.get("scene_fingerprint", row["episode_id"]))


def scene_signature(scene):
    return (
        scene["ball_mass"],
        scene["balls"][0]["radius"],
        *scene["basket_inner_size"],
        scene["basket_height"],
        scene["basket_thickness"],
    )


def audit(dataset, seed):
    rows = index_rows(dataset)
    groups, scenes = {}, {}
    for row in rows:
        scene = read_scene(dataset, row)
        scenes[row["episode_id"]] = scene
        groups.setdefault(source_id(row), scene_stratum(scene))
    if len({scene_signature(s) for s in scenes.values()}) != 1:
        raise ValueError("The dataset must share one physical ball and basket configuration")
    split = stratified_split(groups, seed)
    stats = defaultdict(Counter)
    for row in rows:
        scene = scenes[row["episode_id"]]
        ref = read_reference(dataset, row, scene)
        summary = stats[split[source_id(row)]]
        sector, far = scene_stratum(scene)
        summary.update({"clips": 1, f"sector_{sector}": 1, f"distance_{'far' if far else 'near'}": 1})
        approach = slice(0, ref.grasp_frame)
        speed = np.linalg.norm(ref.root[:, 7:10], axis=-1)
        summary["lateral_approaches"] += int((np.abs(ref.command[approach, 1]) > 0.05).sum() >= 10)
        summary["turning_approaches"] += int((np.abs(ref.command[approach, 2]) > 0.2).sum() >= 10)
        summary["max_speed_m_s"] = max(summary["max_speed_m_s"], float(speed.max()))
        summary["max_lateral_speed_m_s"] = max(
            summary["max_lateral_speed_m_s"], float(np.abs(ref.command[approach, 1]).max())
        )
        summary["max_yaw_rate_rad_s"] = max(
            summary["max_yaw_rate_rad_s"], float(np.abs(ref.command[approach, 2]).max())
        )
        rotary = [i for i in range(22) if i not in (3, 7, 11, 15)]
        summary["max_joint_step_rad"] = max(
            summary["max_joint_step_rad"],
            float(np.abs(np.diff(ref.joints[:, rotary], axis=0)).max()),
        )
        summary["max_wheel_speed_rad_s"] = max(
            summary["max_wheel_speed_rad_s"], float(np.abs(ref.velocities[:, (3, 7, 11, 15)]).max())
        )
        summary["physical_grasp_validated"] += int(row.get("physical_grasp_validated") is True)
    manifest = {
        "seed": seed,
        "splits": {row["episode_id"]: split[source_id(row)] for row in rows},
        "sources": split,
        "coverage": dict(stats),
    }
    path = dataset / "hierarchical_splits.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Existing split manifest differs: {path}")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_split(dataset, split):
    manifest = json.loads((dataset / "hierarchical_splits.json").read_text())
    rows = [row for row in index_rows(dataset) if manifest["splits"].get(row["episode_id"]) == split]
    if not rows:
        raise ValueError(f"No scenes in {split}")
    refs = []
    for row in rows:
        scene = read_scene(dataset, row)
        refs.append(read_reference(dataset, row, scene))
    return refs, scene, manifest


def interpolate_quat(first, second, mix):
    second = torch.where((first * second).sum(-1, keepdim=True) < 0.0, -second, second)
    return quat_normalize(first.lerp(second, mix))


class ReferenceClock:
    def __init__(
        self, refs, count, *, adaptive=True, mode=None, wait_seconds=2.0, timeout_scale=1.5, pickup=False
    ):
        self.mode = mode or ("continuous" if adaptive else "fixed")
        if self.mode not in ("events", "continuous", "fixed"):
            raise ValueError(f"Unknown reference clock: {self.mode}")
        self.adaptive = self.mode != "fixed"
        self.event_count = 2 if pickup else len(EVENTS)
        self.timeout_scale = timeout_scale
        self.tail_steps = 100 if pickup else 50
        self.wait_budget = round(wait_seconds / DT)
        self.length = torch.tensor(
            [ref.events["carry_ready"] + 1 if pickup else len(ref.root) for ref in refs]
        )
        self.timeout = (self.length * timeout_scale).ceil().long() + self.wait_budget
        self.landmarks = torch.tensor([[ref.events[name] for name in EVENTS] for ref in refs])
        self.phases = torch.tensor(
            [
                [
                    ref.events[name]
                    for name in (
                        "prepare_start",
                        "grasp_end",
                        "carry_ready",
                        "place_start",
                        "release_open",
                    )
                ]
                for ref in refs
            ]
        )
        self.progress = torch.zeros(count)
        self.phase = torch.zeros(count, dtype=torch.long)
        self.rate = torch.ones(count)
        self.elapsed = torch.zeros_like(self.phase)
        self.wait = torch.zeros_like(self.phase)
        self.event = torch.zeros_like(self.phase)
        self.event_timeout = torch.zeros(count, dtype=torch.bool)
        self.deadline = torch.zeros_like(self.elapsed)

    def remaining_budget(self, clip, frame, event, wait):
        remaining = (self.length[clip] - 1 - frame).clamp_min(0.0)
        events = (self.event_count - event).clamp_min(0) if self.adaptive else 0
        return (
            (remaining * self.timeout_scale).ceil().long()
            + events * self.wait_budget
            - wait
            + self.tail_steps
        )

    def phase_at(self, clip):
        return (self.progress[:, None] > self.phases[clip]).sum(-1)

    def boundary(self, clip):
        return torch.where(
            self.event < self.event_count,
            self.landmarks[clip, self.event.clamp_max(len(EVENTS) - 1)],
            self.length[clip] - 1,
        ).minimum(self.length[clip] - 1)

    def target_frame(self, clip, lookahead=3):
        limit = self.boundary(clip) if self.adaptive else self.length[clip] - 1
        return (self.progress + lookahead * self.rate).minimum(limit)

    def reset(self, rows, clip, frame):
        self.progress[rows] = frame.float()
        self.phase[rows] = (frame[:, None] > self.phases[clip]).sum(-1)
        self.rate[rows] = 1.0
        for field in (self.event, self.elapsed, self.wait, self.event_timeout):
            field[rows] = 0
        self.deadline[rows] = self.remaining_budget(clip, frame, self.event[rows], self.wait[rows])

    def advance(self, clip, error, ready):
        self.elapsed += 1
        end = self.length[clip] - 1
        if not self.adaptive:
            self.progress = (self.progress + 1.0).minimum(end)
            self.rate = (self.progress < end).float()
            self.phase = self.phase_at(clip)
            return
        boundary = self.boundary(clip)
        at_event = (self.event < self.event_count) & (self.progress >= boundary)
        at_event &= self.landmarks[clip, self.event.clamp_max(len(EVENTS) - 1)] == boundary
        satisfied = at_event & ready.gather(1, self.event.clamp_max(len(EVENTS) - 1)[:, None]).squeeze(-1)
        self.event += satisfied.long()
        waiting = at_event & ~satisfied
        self.wait = torch.where(waiting, self.wait + 1, 0)
        self.event_timeout = self.wait >= self.wait_budget
        rate = (-error).exp().clamp(0.25, 1.0) if self.mode == "continuous" else 1.0
        next_progress = (self.progress + rate).minimum(self.boundary(clip))
        unmet = (self.event < self.event_count) & ~ready.gather(
            1, self.event.clamp_max(len(EVENTS) - 1)[:, None]
        )[:, 0]
        paused = ((next_progress >= self.boundary(clip)) & unmet) | (next_progress >= end)
        self.rate = torch.where(paused, 0.0, next_progress - self.progress)
        self.progress = next_progress
        self.phase = self.phase_at(clip)


def phase_error(phase, root, quat, tcp_local_ball, ball, basket, target, raised=False):
    position = (root[:, :2] - target["root"][:, :2]).norm(dim=-1) / 0.25
    yaw = wrap_to_pi(heading_yaw(quat) - heading_yaw(target["root"][:, 3:7])).abs() / 0.45
    approach = 0.65 * position + 0.35 * yaw
    aligned = (
        tcp_local_ball - quat_apply_inverse(target["tcp"][:, 3:], target["ball"] - target["tcp"][:, :3])
    ).norm(dim=-1) / 0.08
    lift = (ball[:, 2] - target["ball"][:, 2]).abs() / 0.08 + 0.5 * aligned
    transport = 0.55 * position + 0.45 * (ball - target["ball"]).norm(dim=-1) / 0.30
    place = ((ball - basket) - (target["ball"] - basket)).norm(dim=-1) / 0.15
    if raised:
        return torch.stack((approach, aligned, lift, lift, lift, lift), dim=-1).gather(1, phase[:, None])[
            :, 0
        ]
    return torch.stack((approach, aligned, lift, transport, place, torch.zeros_like(place)), dim=-1).gather(
        1, phase[:, None]
    )[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.seed)["coverage"], indent=2))


if __name__ == "__main__":
    main()
