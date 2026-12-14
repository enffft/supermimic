"""Batch Go2W tracking and traversal evaluation with restartable telemetry shards."""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from evaluate import HEIGHTS, FixedCommand, configure
from reference_source import REFERENCE_SHA, aligned_source
from tracking_cases import direction, finish_x, flat_cases, group_key, terrain_cases, time_budget
from training_acceleration import ordered_physics, set_precision

WHEELS = ("FL_wheel_link", "FR_wheel_link", "RL_wheel_link", "RR_wheel_link")
POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
FIELDS = {
    "command": 3, "velocity_body": 3, "base_position": 3, "base_quat_wxyz": 4,
    "linear_velocity_world": 3, "angular_velocity_body": 3, "leg_position": 12,
    "leg_velocity": 12, "leg_torque": 12, "wheel_velocity_target": 4, "wheel_velocity": 4,
    "wheel_torque": 4, "action": 16, "wheel_contact": 4, "wheel_force_world": 12,
    "wheel_position": 12, "selected_contact_position": 12, "selected_contact_normal": 12,
    "slip_tangent_m_s": 4, "nonwheel_peak_n": 1, "termination": 1,
    "termination_reason_mask": 1, "nonwheel_collision": 1, "first_crossing": 1,
}
SLICES = {}
for field, width in FIELDS.items():
    start = max((s.stop for s in SLICES.values()), default=0)
    SLICES[field] = slice(start, start + width)

FALL, COLLISION, COURSE_EXIT, TIMEOUT, CHANNEL_EXIT = 1, 2, 4, 8, 16
REASON_FLAGS = {"fall": FALL, "nonwheel_collision": COLLISION, "course_exit": COURSE_EXIT,
                "timeout": TIMEOUT, "channel_exit": CHANNEL_EXIT}


def sha256(file):
    with file.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_atomic(path, value):
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    part.replace(path)


class BatchCommands:
    value: torch.Tensor

    def config(self):
        from mjlab.tasks.velocity.mdp.velocity_command import (
            UniformVelocityCommand,
            UniformVelocityCommandCfg,
        )

        control = self

        class Command(UniformVelocityCommand):
            def _resample_command(self, env_ids):
                self._update_command(env_ids)

            def _update_command(self, env_ids=None):
                if env_ids is None:
                    self.vel_command_b.copy_(control.value)
                else:
                    self.vel_command_b[env_ids] = control.value[env_ids]

        @dataclass(kw_only=True)
        class CommandConfig(UniformVelocityCommandCfg):
            def build(self, env):
                return Command(self, env)

        return CommandConfig(entity_name="robot", resampling_time_range=(1.e9, 1.e9),
                             heading_command=False, rel_heading_envs=0., rel_standing_envs=0.,
                             rel_forward_envs=0., debug_vis=False,
                             ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-1., 1.),
                                                                    lin_vel_y=(-.4, .4),
                                                                    ang_vel_z=(-1., 1.)))


class PairedReset:
    pose: torch.Tensor

    def apply(self, env, env_ids):
        from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        robot = env.scene["robot"]
        state = robot.data.default_root_state[env_ids]
        offset = self.pose[env_ids]
        pos = state[:, :3] + env.scene.env_origins[env_ids] + offset[:, :3]
        orientation = quat_mul(state[:, 3:7], quat_from_euler_xyz(*offset[:, 3:].unbind(-1)))
        robot.write_root_link_pose_to_sim(torch.cat((pos, orientation), -1), env_ids=env_ids)
        robot.write_root_link_velocity_to_sim(state[:, 7:13], env_ids=env_ids)


def draw_poses(trials, ranges, rules, device):
    """One reference uniform six-vector per seed, reused across every condition."""
    generator = torch.Generator(device=device)
    draw = {}
    for seed in sorted({seed for _, seed in trials}):
        draw[seed] = torch.rand(6, generator=generator.manual_seed(seed), device=device)
    u = torch.stack([draw[seed] for _, seed in trials])
    intervals = u.new_tensor([ranges.get(key, (0., 0.)) for key in POSE_KEYS])
    pose = (u * (intervals[:, 1] - intervals[:, 0]) + intervals[:, 0]).cpu().numpy()
    for row, (case, seed) in enumerate(trials):
        pose[row, 0] += case.spawn_x
        pose[row, 4] += math.radians(case.pitch_deg)
        if case.yaw_deg is not None:
            pose[row, 5] = math.radians(case.yaw_deg)
        if case.joint_randomization:
            rng = np.random.default_rng(seed + rules["joint_randomization_seed_offset"])
            pose[row, 0] += rng.uniform(*rules["spawn_x_offset_m"])
            pose[row, 4] += math.radians(rng.uniform(*rules["pitch_deg"]))
            pose[row, 5] = math.radians(rng.uniform(min(rules["yaw_deg"]), max(rules["yaw_deg"])))
    return pose


def add_single_step(cfg, case):
    from go2w_supermimic.env.terrain import CourseCfg
    from mjlab.terrains.terrain_generator import TerrainGeometry
    from mujoco import mjtGeom

    @dataclass
    class SingleStep(CourseCfg):
        def function(self, difficulty, spec, rng):
            output = super().function(difficulty, spec, rng)
            body = spec.body("terrain")
            h = HEIGHTS[case.level]
            up = case.kind == "single_up"
            bounds = ((0., 7.), (9., 16.)) if up else ((7., 9.),)
            for lo, hi in bounds:
                geom = body.add_geom(type=mjtGeom.mjGEOM_BOX, pos=((lo + hi) / 2., 8., h / 2.),
                                     size=((hi - lo) / 2., 8., h / 2.))
                output.geometries.append(TerrainGeometry(geom=geom, color=(.5, .48, .42, 1.)))
            output.origin[2] = 0. if up else h
            return output

    gen = cfg.scene.terrain.terrain_generator
    gen.sub_terrains = {"single": SingleStep(kind="flat", bidirectional=True, proportion=1.)}


def scene_config(checkpoint, case, num_envs, controls, reset):
    cfg = configure(checkpoint, "flat" if case.kind.startswith("single") else case.kind,
                    case.level, FixedCommand())
    if case.kind.startswith("single"):
        add_single_step(cfg, case)
    if case.kind in ("up", "down"):
        cfg.scene.terrain.terrain_generator.sub_terrains[case.kind].stair_tread = case.tread
    cfg.scene.num_envs = num_envs
    cfg.commands["twist"] = controls.config()
    pose_range = cfg.events["reset_base"].params["pose_range"].copy()
    cfg.events["reset_base"].func = reset.apply
    cfg.events["reset_base"].params = {}
    wheel_sensor = next(sensor for sensor in cfg.scene.sensors if sensor.name == "wheel_ground_contact")
    # Add evaluation-only sensor readings. The training contact sensor, physics
    # model, collision checks, rewards and actor observation groups stay intact.
    cfg.scene.sensors += (replace(wheel_sensor, name="selected_wheel_contact",
                                  fields=("found", "pos", "normal"), reduce="maxforce"),)
    return cfg, pose_range


class Telemetry:
    def __init__(self, env, bridge):
        self.env = env
        self.bridge = bridge
        self.robot = bridge.robot
        self.wheels, _ = self.robot.find_bodies(WHEELS, preserve_order=True)
        sensor = env.scene["wheel_ground_contact"]
        self.order = [tuple(x.rsplit("/", 1)[-1] for x in sensor.primary_names).index(name) for name in WHEELS]

    def sample(self):
        d = self.robot.data
        p = d.root_link_pos_w - self.env.scene.env_origins
        linear_w, angular_b = d.root_link_lin_vel_w, d.root_link_ang_vel_b
        v = torch.cat((d.root_link_lin_vel_b[:, :2], angular_b[:, 2:3]), -1)
        contact = self.env.scene["wheel_ground_contact"].data
        point = self.env.scene["selected_wheel_contact"].data
        found = contact.found[:, self.order] > 0
        center = d.body_link_pos_w[:, self.wheels]
        point_w, normal_w = point.pos[:, self.order], point.normal[:, self.order]
        velocity_at_point = d.body_link_lin_vel_w[:, self.wheels] + torch.cross(
            d.body_link_ang_vel_w[:, self.wheels], point_w - center, dim=-1)
        tangent = velocity_at_point - (velocity_at_point * normal_w).sum(-1, keepdim=True) * normal_w
        slip = torch.where(found, tangent.norm(dim=-1), 0.)
        origins = self.env.scene.env_origins[:, None, :]
        contact_point = torch.where(found[..., None], point_w - origins, 0.)
        normal = torch.where(found[..., None], normal_w, 0.)
        return (p, v, linear_w, angular_b, center - origins, found, contact.force[:, self.order],
                contact_point, normal, slip)


def crossing(case, env, bridge, p, wheel_position, contacts):
    stable = (bridge.robot.data.projected_gravity_b[:, :2].norm(dim=-1) < .4) & (contacts.sum(-1) >= 2)
    x, y, z = p.unbind(-1)
    if case.kind in ("up", "down", "single_up", "single_down"):
        count = 1 if case.kind.startswith("single") else 5
        height = count * HEIGHTS[case.level] * (-1 if case.kind.endswith("down") else 1)
        last = 1. + (count - 1) * case.tread
        return ((x > finish_x(case)) & (y.abs() < 2.5) & (z > height + .20) & (z < height + .60)
                & (wheel_position[:, :, 0].amin(-1) > last + .02) & stable)
    if case.kind == "slope_down":
        return (x < .9) & (z < .60) & (y.abs() < 2.5) & stable
    return (x > finish_x(case)) & (y.abs() < 2.5) & stable


def friction_values(trials, rules):
    values = []
    for case, seed in trials:
        v = case.wheel_friction
        if case.joint_randomization:
            rng = np.random.default_rng(seed + rules["joint_randomization_seed_offset"] + 1)
            v = rng.uniform(min(rules["wheel_friction"]), max(rules["wheel_friction"]))
        values.append(v)
    return values


def collect(checkpoint, actor, device, trials, config, smoke=False):
    from go2w_supermimic.core.bridge import Go2WBridge
    from mjlab.envs import ManagerBasedRlEnv

    started = time.perf_counter()
    n = len(trials)
    case = trials[0][0]
    controls, reset = BatchCommands(), PairedReset()
    cfg, pose_range = scene_config(checkpoint, case, n, controls, reset)
    pose = draw_poses(trials, pose_range, config["terrain"], device)
    dt = config["control_dt_s"]
    seconds = np.concatenate([time_budget(c, pose[i:i+1, 0], config) for i, (c, _) in enumerate(trials)])
    recovery = round(config["terrain"]["recovery_seconds"] / dt)
    horizon = np.ceil(seconds / dt - 1.e-8).astype(int)
    if smoke:
        # Preserve computed trial budgets in the metadata; cap only this smoke rollout.
        horizon = np.minimum(horizon, 16)
        recovery = 3
    end = int(max(horizon)) + (recovery if case.kind != "flat" else 0)
    cfg.episode_length_s = (end + 2) * dt
    times = np.arange(end + 1) * dt
    schedules = {c: c.schedule(times).astype(np.float32) for c, _ in trials}
    command = torch.as_tensor(np.stack([schedules[c] for c, _ in trials], axis=1), device=device)
    controls.value = command[0]
    reset.pose = torch.as_tensor(pose, device=device)
    friction = friction_values(trials, config["terrain"])
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        bridge = Go2WBridge(env)
        if bridge.to_env != checkpoint["env_action_order"] or env.step_dt != checkpoint["dt"]:
            raise RuntimeError("Checkpoint control protocol differs from the benchmark")
        if any(v != .8 for v in friction):
            env.sim.expand_model_fields(("geom_friction",))
            env.sim.model.geom_friction[:, bridge.geoms, 0] = command.new_tensor(friction)[:, None]
        telemetry = Telemetry(env, bridge)
        d = bridge.robot.data
        pos_ids, wheel_ids = bridge.legs, bridge.wheels
        obs, _ = env.reset()
        initial = (d.root_link_pos_w - env.scene.env_origins).clone()
        initial_quat = d.root_link_quat_w.clone()
        active = torch.ones(n, device=device, dtype=torch.bool)
        crossed = torch.zeros(n, device=device, dtype=torch.int32)
        lengths = torch.zeros_like(crossed)
        reasons = torch.zeros_like(crossed)
        limits = torch.as_tensor(horizon, device=device)
        input_error, finite = command.new_zeros(()), torch.ones((), device=device, dtype=torch.bool)
        buffer = torch.empty((end, n, max(x.stop for x in SLICES.values())), dtype=torch.float32, device=device)
        zero = torch.zeros_like(crossed)
        for i in range(end):
            tick = i + 1
            expected = command[i]
            input_error = torch.maximum(input_error, (obs["actor"][:, -3:] - expected).abs().amax())
            a = actor(obs["actor"])
            finite &= torch.isfinite(a).all()
            controls.value = command[tick]
            obs, _, terminated, truncated, _ = env.step(bridge.env_action(a))
            (p, v, linear, angular, wheel_position, contact, force, contact_pos, normal, slip) = telemetry.sample()
            if case.kind != "flat" and case.family != "aux_coupled":
                passed = crossing(case, env, bridge, p, wheel_position, contact)
                outside = (p[:, 1].abs() > 2.5) | (direction(case) * (p[:, 0] - initial[:, 0]) < -.65)
                just_crossed = active & (crossed == 0) & passed & ~terminated & ~truncated & ~outside & (tick <= limits)
                crossed = torch.where(just_crossed, tick, crossed)
            else:
                just_crossed = torch.zeros_like(active)
                outside = torch.zeros_like(active)
            timeout = (tick >= limits) & (crossed == 0) & (case.kind != "flat") & (case.family != "aux_coupled")
            finish = ((tick >= limits) & (crossed == 0)) | ((crossed > 0) & (tick >= crossed + recovery))
            fall = env.termination_manager.get_term("fell_over")
            collision = env._nonwheel_hit
            flags = (fall.int() * FALL + collision.int() * COLLISION
                     + env.termination_manager.get_term("course_exit").int() * COURSE_EXIT
                     + (timeout | env.termination_manager.get_term("time_out")).int() * TIMEOUT
                     + outside.int() * CHANNEL_EXIT)
            ended = terminated | truncated | outside | finish
            packed = torch.cat((
                expected, v, p, d.root_link_quat_w, linear, angular,
                d.joint_pos[:, pos_ids], d.joint_vel[:, pos_ids], d.qfrc_actuator[:, pos_ids],
                env.action_manager.get_term("wheel_vel")._processed_actions,
                d.joint_vel[:, wheel_ids], d.qfrc_actuator[:, wheel_ids], a, contact,
                force.flatten(1), wheel_position.flatten(1), contact_pos.flatten(1), normal.flatten(1), slip,
                env._nonwheel_peak[:, None], ended[:, None], flags[:, None], collision[:, None],
                just_crossed[:, None],
            ), dim=-1)
            buffer[i] = torch.where(active[:, None], packed, 0.)
            lengths += active
            reasons |= torch.where(active, flags, zero)
            active &= ~ended
            # Keep failed worlds out of the manual-reset guard while preserving their
            # terminal sample before calling reset. Padding samples are discarded.
            reset_ids = (terminated | truncated).nonzero(as_tuple=False).flatten()
            if len(reset_ids):
                obs, _ = env.reset(env_ids=reset_ids)
            if i % 32 == 31 and not active.any().item():
                break
        if not finite.item() or input_error.item() > 1.e-6:
            raise RuntimeError(f"Invalid actor output or command history mismatch {input_error.item():g}")
        lengths_np = lengths.cpu().numpy()
        if np.any(lengths_np == 0):
            raise RuntimeError("No telemetry for at least one trial")
        trace = buffer[:int(lengths_np.max())].cpu().numpy()
        summaries = [dict(condition=c.name, family=c.family, kind=c.kind, level=c.level, seed=seed,
                          start=initial[i].tolist(), initial_quat=initial_quat[i].tolist(),
                          timeout_budget_s=float(seconds[i]), friction=friction[i], pose_offsets=pose[i].tolist())
                     for i, (c, seed) in enumerate(trials)]
        return dict(trace=trace, lengths=lengths_np, crossed=crossed.cpu().numpy(), reasons=reasons.cpu().numpy()), {
            "trials": summaries, "conditions": {c.name: asdict(c) for c, _ in trials},
            "elapsed_s": time.perf_counter() - started, "command_error_max": input_error.item(),
        }
    finally:
        env.close()


def make_plan(conditions, batch_size, seeds, pack_terrain_speeds=False):
    def packing_key(case):
        key = group_key(case)
        if pack_terrain_speeds and case.kind != "flat" and case.family != "aux_coupled":
            return (*key[:-1], 0)
        return key

    grouped = sorted(conditions, key=packing_key)
    for _, group in groupby(grouped, key=packing_key):
        trials = [(case, seed) for case in group for seed in seeds]
        for head in range(0, len(trials), batch_size):
            yield trials[head:head + batch_size]


def run(args, config, suites):
    from go2w_supermimic.core.policy import load_actor

    torch.set_num_threads(1)
    set_precision("fp32", args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor = load_actor(checkpoint, args.device)
    code_root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=True)
    for suite in suites:
        cases = list(flat_cases(config) if suite == "flat" else terrain_cases(config, suite))
        if args.conditions:
            requested = set(args.conditions)
            cases = [c for c in cases if c.name in requested]
            if {c.name for c in cases} != requested:
                raise ValueError("Unknown condition in " + suite)
        if args.smoke:
            cases = [next(c for c in cases if c.name == name) for name in (
                ("stop", "vx_+0.050", "start_vx_+0.010", "sine_vy_0.25hz") if suite == "flat" else
                ("up_5_0.05", "down_5_0.5") if suite == "stairs" else
                ("single_up_5_0.5", "slope_down_2_0.2") if suite == "aux" else
                ("up_5_0.5_yaw_30", "up_5_0.5_friction_0.6", "down_5_0.5_joint")
            )]
        count = 2 if args.smoke else args.trials or config["trials_per_condition"]
        first = args.first_seed if args.first_seed is not None else config["seed_first"]
        seeds = list(range(first, first + count))
        plan = list(make_plan(cases, args.batch_size, seeds, args.pack_terrain_speeds))
        root = args.output / (suite + ("_smoke" if args.smoke else ""))
        root.mkdir(exist_ok=True)
        identity = dict(reference_sha=REFERENCE_SHA, config_sha256=sha256(args.config),
                        checkpoint_sha256=config["checkpoint_sha256"], device=args.device, execution=args.execution,
                        suite=suite, batch_size=args.batch_size, conditions=[asdict(c) for c in cases],
                        seeds=seeds, smoke=args.smoke, shards=len(plan), pack_terrain_speeds=args.pack_terrain_speeds,
                        project_head=subprocess.check_output(["git", "-C", str(code_root), "rev-parse", "HEAD"],
                                                             text=True).strip(),
                        code_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                     ("benchmark_tracking.py", "tracking_cases.py", "evaluate.py", "reference_source.py")},
                        packages={name: version(name) for name in ("torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab")},
                        control_dt_s=config["control_dt_s"], fields=FIELDS, reason_flags=REASON_FLAGS)
        manifest = root / "plan.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            comparable = json.loads(json.dumps(identity))
            # HEAD can advance when this identical implementation is committed.
            comparable["project_head"] = previous["project_head"]
            if previous != comparable:
                raise ValueError(f"Cannot resume a different plan at {root}")
        else:
            json_atomic(manifest, identity)
        print(f"{suite}: {len(cases)} conditions, {sum(map(len, plan))} trials, {len(plan)} shards", flush=True)
        with torch.inference_mode():
            for index, trials in enumerate(plan):
                meta = root / f"{index:04d}.json"
                raw = root / f"{index:04d}.npz"
                if meta.exists():
                    if not raw.is_file() or sha256(raw) != json.loads(meta.read_text())["raw_sha256"]:
                        raise ValueError(f"Invalid completed shard {raw}")
                    continue
                batch, info = collect(checkpoint, actor, args.device, trials, config, args.smoke)
                gc.collect()
                temp = raw.with_suffix(".part")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **batch)
                temp.replace(raw)
                info["raw_sha256"], info["size_bytes"] = sha256(raw), raw.stat().st_size
                json_atomic(meta, info)
                print(f"{suite} shard {index + 1}/{len(plan)}: {len(trials)} trials, "
                      f"{sum(batch['lengths']):,} transitions in {info['elapsed_s']:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--execution", default="queued", choices=("reference", "queued"))
    p.add_argument("--batch-size", type=int, default=240)
    p.add_argument("--suite", nargs="+", choices=("flat", "stairs", "aux", "robust"), required=True)
    p.add_argument("--first-seed", type=int)
    p.add_argument("--trials", type=int)
    p.add_argument("--conditions", nargs="+")
    p.add_argument("--pack-terrain-speeds", action="store_true",
                   help="Batch different time limits on the same geometry, with individual trial deadlines")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.batch_size < 1 or args.trials is not None and args.trials < 1:
        p.error("Batch size and number of trials must be positive")
    config = json.loads(args.config.read_text())
    if sha256(args.checkpoint) != config["checkpoint_sha256"] or config["reference_sha"] != REFERENCE_SHA:
        p.error("Checkpoint or pinned reference SHA does not match this study")
    args.output.mkdir(parents=True, exist_ok=True)
    # A complete shard has a single writer even when suites are scheduled in
    # parallel. Acquire all requested locks in a stable order.
    with ExitStack() as stack:
        for suite in sorted(set(args.suite)):
            suffix = "_smoke" if args.smoke else ""
            lock = stack.enter_context((args.output / f".{suite}{suffix}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        stack.enter_context(ordered_physics(args.execution, args.device))
        source = stack.enter_context(aligned_source(args.reference, accelerated=True))
        sys.path[:0] = [str(source), str(source / "scripts")]
        run(args, config, args.suite)


if __name__ == "__main__":
    main()
