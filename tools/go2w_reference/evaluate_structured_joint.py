"""Run the targeted Go2W structured joint evaluation in batched MJLab worlds."""

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from benchmark_tracking import BatchCommands, PairedReset
from evaluate import FixedCommand, configure
from evaluate import cases as legacy_cases
from evaluate_checkpoint_sweep import make_commands
from evaluate_extended_terrain import CASES as EXTENDED_CASES
from reference_source import REFERENCE_SHA, aligned_source
from tracking_cases import AXES, axis_command
from training_acceleration import ordered_physics

SEED = 2026
TERRAIN_SEED = 0  # The historical course geometry was generated with seed 0.
CONFIG = Path(__file__).with_name("precision_optimization_config.json")


@dataclass(frozen=True)
class Trial:
    name: str
    command: tuple = (0., 0., 0.)
    seconds: float = 10.
    terrain: str = "flat"
    level: int = 0
    height: float | None = None
    distance: float | None = None
    phases: tuple = ()
    phase_durations: tuple = ()
    entry_prefix_s: float = 0.
    stop_trigger: str | None = None
    flat_start_x_offset: float = 0.

    def command_at(self, step, dt):
        if not self.phases:
            return self.command
        elapsed = step * dt
        durations = self.phase_durations or (3.,) * len(self.phases)
        for phase, duration in zip(self.phases, durations):
            if elapsed < duration:
                return phase
            elapsed -= duration
        return self.phases[-1]


def course(name, terrain, level, height, speed, distance):
    return Trial(name, axis_command(0, speed), max(15., 2. * distance / speed + 5.),
                 terrain, level, height, distance)


def trial_sets():
    _, rows = make_commands("cpu")
    rows += [axis_command(0, .5)]
    rows += [axis_command(1, v) for v in (-.2, .2)]
    rows += [axis_command(2, v) for v in (-.4, .4)]
    def flat(command):
        condition = next((f"{axis}={value:+.2f}" for axis, value in zip(AXES, command) if value), "stop")
        return Trial(condition, tuple(command))

    extended = {r.name: course(r.name, r.kind, r.level, r.height_m, r.vx, r.distance_m) for r in EXTENDED_CASES}
    core = [course(f"stair_up_20cm_vx{round(v * 100):03}", "up", 5, .20, v, 2.8) for v in (.10, .50)]
    core += [extended[name] for name in ("stair_up_25cm_vx010", "platform_30cm_vx030")]
    harder = [course("stair_up_20cm_vx005", "up", 5, .20, .05, 2.8)]
    harder += [extended[name] for name in ("stair_up_25cm_vx030", "stair_down_25cm_vx010",
               "stair_down_25cm_vx050", "platform_35cm_vx030", "platform_40cm_vx030")]
    harder += [Trial("slope_up_7p8deg", (.30, 0., 0.), 25., "slope", 2, distance=5.4),
               Trial("slope_down_7p8deg", (.30, 0., 0.), 25., "slope_down", 2, distance=4.3),
               Trial("rubble_8cm_vx030", (.30, 0., 0.), 25., "rubble", 2, height=.08, distance=5.4),
               Trial("rubble_8cm_vy010", (0., .10, 0.), 15., "rubble", 2, height=.08)]
    micro = [flat(axis_command(axis, sign * value)) for axis, value in enumerate((.01, .02, .02))
             for sign in (-1., 1.)]
    z = (0., 0., 0.)
    micro += [Trial("longitudinal_switch", seconds=15.,
                    phases=(z, (.30, 0., 0.), z, (-.30, 0., 0.), z)),
              Trial("lateral_yaw_switch", seconds=15.,
                    phases=((0., .10, 0.), (0., -.10, 0.), (0., 0., .10), (0., 0., -.10), z)),
              Trial("stop_30s", seconds=30.)]
    precision_flat = [flat(axis_command(axis, sign * value))
                      for axis, values in ((0, (.01, .05, .30)),
                                           (1, (.02, .05, .10, .20)),
                                           (2, (.02, .10, .20, .40)))
                      for value in values for sign in (-1., 1.)]
    precision_flat.append(flat(z))
    selection = [course("screen_stair_up_20cm_vx010", "up", 5, .20, .10, 2.8),
                 course("screen_stair_up_25cm_vx010", "up", 7, .25, .10, 2.8),
                 course("screen_stair_down_25cm_vx010", "down", 7, .25, .10, 2.8),
                 course("screen_platform_30cm_vx030", "platform", 7, .30, .30, 5.4)]
    low_speed = [Trial(f"low_{axis}_{sign:+d}_{value:.2f}", axis_command(axis, sign * value), 30.)
                 for axis, values in ((0, (.01, .05)), (1, (.02, .05)), (2, (.02, .05, .10)))
                 for value in values for sign in (-1, 1)]
    low_speed.append(Trial("flat_stop_30s", seconds=30.))
    complex_terrain = [
        Trial("slope_7p8_vx030", (.30, 0., 0.), 10., "slope", 2, height=.078),
        Trial("slope_7p8_vy_pos015", (0., .15, 0.), 14., "slope", 2, height=.078,
              phases=((.4, 0., 0.), (0., .15, 0.)), phase_durations=(4., 10.), entry_prefix_s=4.),
        Trial("slope_7p8_vy_neg015", (0., -.15, 0.), 14., "slope", 2, height=.078,
              phases=((.4, 0., 0.), (0., -.15, 0.)), phase_durations=(4., 10.), entry_prefix_s=4.),
        Trial("slope_7p8_wz_pos030", (0., 0., .30), 14., "slope", 2, height=.078,
              phases=((.4, 0., 0.), (0., 0., .30)), phase_durations=(4., 10.), entry_prefix_s=4.),
        Trial("slope_7p8_wz_neg030", (0., 0., -.30), 14., "slope", 2, height=.078,
              phases=((.4, 0., 0.), (0., 0., -.30)), phase_durations=(4., 10.), entry_prefix_s=4.),
        Trial("rubble_8cm_vx030", (.30, 0., 0.), 10., "rubble", 2, height=.08),
        Trial("rubble_8cm_vy015", (0., .15, 0.), 10., "rubble", 2, height=.08),
        Trial("rubble_8cm_wz030", (0., 0., .30), 10., "rubble", 2, height=.08),
    ]
    for label, terrain, level, height, axis, value, prefix in (
        ("stair12_up_vy015", "up", 3, .12, 1, .15, 4.),
        ("stair12_up_wz030", "up", 3, .12, 2, .30, 4.),
        ("stair16_up_vy015", "up", 4, .16, 1, .15, 4.),
        ("stair16_up_wz030", "up", 4, .16, 2, .30, 4.),
        ("stair16_down_vy015", "down", 4, .16, 1, .15, 4.),
        ("stair16_down_wz030", "down", 4, .16, 2, .30, 4.),
        ("platform16_vy015", "platform", 4, .16, 1, .15, 8.),
        ("platform16_wz030", "platform", 4, .16, 2, .30, 8.),
    ):
        command = axis_command(axis, value)
        complex_terrain.append(Trial(label, tuple(command), prefix + 5., terrain, level, height=height,
                                     phases=((.4, 0., 0.), tuple(command)),
                                     phase_durations=(prefix, 5.), entry_prefix_s=prefix))
    start_stop = [
        Trial("stop_slope_up_vx030", (.30, 0., 0.), 22., "slope", 2, height=.078,
              phases=((.4, 0., 0.), (.30, 0., 0.), (0., 0., 0.), (.30, 0., 0.)),
              phase_durations=(4., 2., 5., 5.), entry_prefix_s=4., stop_trigger="noncoplanar"),
        Trial("stop_slope_down_vx030", (.30, 0., 0.), 22., "slope_down", 2, height=.078,
              phases=((.4, 0., 0.), (.30, 0., 0.), (0., 0., 0.), (.30, 0., 0.)),
              phase_durations=(4., 2., 5., 5.), entry_prefix_s=4., stop_trigger="noncoplanar"),
        Trial("stop_slope_vy015", (0., .15, 0.), 22., "slope", 2, height=.078,
              phases=((.4, 0., 0.), (0., .15, 0.), (0., 0., 0.), (0., .15, 0.)),
              phase_durations=(4., 2., 5., 5.), entry_prefix_s=4., stop_trigger="noncoplanar"),
        Trial("stop_rubble_vx030", (.30, 0., 0.), 18., "rubble", 2, height=.08,
              phases=((.30, 0., 0.), (0., 0., 0.), (.30, 0., 0.)), phase_durations=(4., 5., 5.), stop_trigger="noncoplanar"),
        Trial("stop_stair12_up_vx030", (.30, 0., 0.), 22., "up", 3, height=.12,
              phases=((.4, 0., 0.), (.30, 0., 0.), (0., 0., 0.), (.30, 0., 0.)),
              phase_durations=(4., 2., 5., 5.), entry_prefix_s=4., stop_trigger="noncoplanar"),
        Trial("stop_stair16_down_vx030", (.30, 0., 0.), 22., "down", 4, height=.16,
              phases=((.4, 0., 0.), (.30, 0., 0.), (0., 0., 0.), (.30, 0., 0.)),
              phase_durations=(4., 2., 5., 5.), entry_prefix_s=4., stop_trigger="noncoplanar"),
        Trial("stop_platform16_vx030", (.30, 0., 0.), 26., "platform", 4, height=.16,
              phases=((.4, 0., 0.), (.30, 0., 0.), (0., 0., 0.), (.30, 0., 0.)),
              phase_durations=(8., 2., 5., 5.), entry_prefix_s=8., stop_trigger="platform_top"),
    ]
    obstacle_final = [
        course("final_stair_up_20cm_vx005", "up", 5, .20, .05, 2.8),
        course("final_stair_up_20cm_vx010", "up", 5, .20, .10, 2.8),
        course("final_stair_up_25cm_vx010", "up", 7, .25, .10, 2.8),
        course("final_stair_up_25cm_vx030", "up", 7, .25, .30, 2.8),
        course("final_stair_down_25cm_vx010", "down", 7, .25, .10, 2.8),
        course("final_stair_down_25cm_vx030", "down", 7, .25, .30, 2.8),
        course("final_platform_30cm_vx030", "platform", 7, .30, .30, 5.4),
        course("final_platform_35cm_vx030", "platform", 8, .35, .30, 5.4),
        course("final_platform_40cm_vx030", "platform", 9, .40, .30, 5.4),
    ]
    extra = []
    for axis, values in ((0, (.02, -.02, .10, -.10, -.50, 1.)), (1, (-.40, .40)),
                         (2, (-1., -.50, -.05, .05, .50, 1.))):
        for value in values:
            case = flat(axis_command(axis, value))
            extra.append(Trial(case.name, case.command, 30. if abs(value) <= .05 else 10.))
    extra += [Trial("mixed_forward_left_turn", (.30, .10, .20)),
              Trial("mixed_reverse_right_turn", (-.30, -.10, -.20))]
    for axis, fast, slow in ((0, .30, .02), (1, .20, .02), (2, .30, .05)):
        axis_name = AXES[axis]
        full, low, reverse = (tuple(axis_command(axis, speed)) for speed in (fast, slow, -fast))
        extra += [
            Trial(f"stop_restart_{axis_name}", full, 20., phases=(z, full, z, full),
                  phase_durations=(3., 5., 5., 7.)),
            Trial(f"reverse_{axis_name}", full, 15., phases=(z, full, reverse), phase_durations=(3., 6., 6.)),
            Trial(f"hold_low_{axis_name}", low, 30., phases=(z, full, low), phase_durations=(3., 5., 22.)),
            Trial(f"start_low_{axis_name}", low, 30., phases=(z, low), phase_durations=(8., 22.)),
        ]
    extra += [
        Trial("rubble_entry_4cm_vx030", (.30, 0., 0.), 18., "rubble", 1, height=.04),
        Trial("slope_down_7p8_vx030", (.30, 0., 0.), 20., "slope_down", 2, distance=4.3),
        course("stair_up_12cm_vx030", "up", 3, .12, .30, 2.8),
        course("stair_down_12cm_vx030", "down", 3, .12, .30, 2.8),
        course("stair_up_16cm_vx030", "up", 4, .16, .30, 2.8),
        course("stair_down_16cm_vx030", "down", 4, .16, .30, 2.8),
    ]
    mixed = [Trial(case.name, case.commands[0]) for case in legacy_cases(False)
             if case.skill == "coupled"]
    stair_diagnostic = [course(f"stair_{kind}_20cm_vx030", kind, 5, .20, .30, 2.8) for kind in ("up", "down")]
    return {"flat": [flat(row) for row in rows], "core": core, "extra_flat": micro,
            "harder": harder, "precision_flat": precision_flat, "selection": selection,
            "low_speed": low_speed, "complex_terrain": complex_terrain,
            "start_stop": start_stop, "obstacle_final": obstacle_final, "external_supplement": extra,
            "stair_diagnostic": stair_diagnostic, "mixed": mixed}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_entries(checkpoints, device):
    from go2w_supermimic.core.policy import checkpoint_wheel_vel, load_actor

    result = []
    for path in checkpoints:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["history"] != 5 or ckpt["config"].get("terrain_revision") != 8:
            raise ValueError(f"Incompatible Blind V8 Actor protocol: {path}")
        wheel_observation = checkpoint_wheel_vel(ckpt)
        iteration = ckpt.get("logical_actor_iteration", ckpt["step"])
        result.append({
            "path": str(path.resolve()), "sha256": sha(path),
            "iteration": f"{iteration}-wheel" if wheel_observation else iteration,
            "actor_wheel_vel": wheel_observation,
            "global_iteration": ckpt["step"], "actor": load_actor(ckpt, device),
            "order": ckpt["env_action_order"], "dt": ckpt["dt"],
        })
    return result


def collision_config(cfg):
    # Do not load evaluator settings from an Actor checkpoint.
    collision = cfg.terminations["illegal_nonwheel_contact"].params
    collision.update(force_threshold=60., light_force_threshold=10., severe_force_threshold=60.,
                     terminate_on_light=False, terminate_on_severe=True)
    return dict(collision)


def starts_on_rubble(trial):
    return trial.terrain == "rubble" and trial.name not in ("rubble_8cm_vx030", "rubble_entry_4cm_vx030")


def make_scene(trial, controls, reset, n, device, max_seconds, *, wheel_observation=False):
    protocol = {"format": "go2w-terrain-policy-v1", "history": 5, "actor_wheel_vel": wheel_observation,
                "config": {"seed": TERRAIN_SEED, "terrain_revision": 8,
                           "precision_optimization_config": str(CONFIG)}}
    cfg = configure(protocol, trial.terrain, trial.level, FixedCommand())
    cfg.seed = SEED
    cfg.scene.num_envs = n
    cfg.episode_length_s = max_seconds + 4.
    cfg.commands["twist"] = controls.config()
    if starts_on_rubble(trial):
        # Start the historical lateral, yaw and stop trials on the rock strip.
        # The longitudinal entry trials start before the strip.
        cfg.events["reset_base"].params["pose_range"].update(x=(2.93, 2.93), z=(.08, .08))
    ranges = cfg.events["reset_base"].params["pose_range"]
    keys = ("x", "y", "z", "roll", "pitch", "yaw")
    intervals = torch.tensor([ranges.get(key, (0., 0.)) for key in keys], device=device)
    u = torch.rand(6, generator=torch.Generator(device=device).manual_seed(SEED), device=device)
    draw = intervals[:, 0] + u * (intervals[:, 1] - intervals[:, 0])
    if trial.flat_start_x_offset:
        if trial.terrain != "flat":
            raise ValueError("Flat start offset is supported only on flat terrain")
        draw[0] += trial.flat_start_x_offset
    # Use identical root pose and the unchanged nominal joint reset on every world.
    reset.pose = draw.expand(n, -1).contiguous()
    cfg.events["reset_base"].func = reset.apply
    cfg.events["reset_base"].params = {}
    collision = collision_config(cfg)
    return cfg, draw.tolist(), collision


class PlatformContact:
    """Identify exact wheel/box contacts that bear load on each top face."""

    def __init__(self, env, bridge, height):
        import mujoco
        import warp as wp

        self.env = env
        self.wp = wp
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.boxes = []
        for i in range(model.ngeom):
            center, size = data.geom_xpos[i], model.geom_size[i]
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i]))
            if (body == "terrain" and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX and center[0] > 0
                    and abs(size[0] - .45) < .001 and abs(center[2] + size[2] - height) < .001):
                self.boxes.append((float(center[0]), int(i), float(center[0] + size[0])))
        self.boxes.sort()
        if len(self.boxes) != 2:
            raise ValueError(f"Expected two positive-direction .90 m platforms of {height} m: {self.boxes}")
        self.height = height
        self.fars = torch.tensor([row[2] for row in self.boxes], device=env.device)
        raw = env.sim.wp_data
        size = raw.contact.geom.shape[0]
        self.ids = wp.from_torch(torch.arange(size, dtype=torch.int32, device=env.device))
        self.force = wp.zeros(size, dtype=wp.spatial_vector, device=wp.get_device(env.device))
        self.wheel_geoms = bridge.geoms
        self.index = torch.arange(size, device=env.device)

    def sample(self):
        import mujoco_warp as mjw

        env, wp = self.env, self.wp
        d = env.sim.wp_data
        mjw.contact_force(env.sim.wp_model, d, self.ids, False, self.force)
        pairs, pos, frame = (wp.to_torch(getattr(d.contact, field)) for field in ("geom", "pos", "frame"))
        worlds = wp.to_torch(d.contact.worldid).long().clamp(0, env.num_envs - 1)
        normal_force = wp.to_torch(self.force)[:, 0]
        normal_z = frame[:, 0, 2].abs()
        valid = ((self.index < wp.to_torch(d.nacon)[0]) & (normal_force > 1.)
                 & (normal_z >= .8) & ((pos[:, 2] - self.height).abs() <= .025))
        hits = []
        for _, geom, _ in self.boxes:
            other = torch.where(pairs[:, 0] == geom, pairs[:, 1],
                                torch.where(pairs[:, 1] == geom, pairs[:, 0], -1))
            load = (other[:, None] == self.wheel_geoms[None, :]) & valid[:, None]
            tally = torch.zeros(env.num_envs, 4, dtype=torch.int32, device=env.device)
            tally.index_add_(0, worlds, load.int())
            hits.append(tally > 0)
        return torch.stack(hits, dim=1)


def cartesian_groups(entries, trials, suite):
    groups = defaultdict(list)
    for entry in entries:
        for trial in trials:
            if suite == "flat" and entry["iteration"] == 65000 and trial.command[0] == 0.:
                continue
            spawn = trial.name if starts_on_rubble(trial) else ""
            groups[(trial.terrain, trial.level, spawn, trial.flat_start_x_offset)].append((entry, trial))
    return groups.values()


def metrics_for(entry, trial, series, initial, dt, ended, crossing, contacts,
                phase_offsets=None, stop_trigger_observed=None):
    p, velocity, yaw = series[:, :3], series[:, 3:6], series[:, 6]
    scale = -1. if trial.terrain == "slope_down" else 1.
    distance = scale * (p[:, 0] - initial[0])
    elapsed = len(series) * dt
    full = len(series) >= round(trial.seconds / dt)
    fall, collision, outside, bad = map(bool, ended)
    result = {
        "iteration": entry["iteration"], "case": trial.name, "terrain": trial.terrain, "level": trial.level,
        "height_m": trial.height, "seed": SEED, "target_vx": trial.command[0], "target_vy": trial.command[1],
        "target_wz": trial.command[2], "timeout_s": trial.seconds, "duration_s": elapsed,
        "fall": fall, "nonwheel_collision": collision, "nonfinite": bad,
        "max_forward_progress_m": float(max(0., np.max(distance))),
    }
    wheel_qd, wheel_contact, wheel_z, platform_top = series[:, 19:23], series[:, 23:27] > .5, series[:, 27:31], series[:, 31:35] > .5
    leg_qd = series[:, 7:19]
    support_count = wheel_contact.sum(1)
    contact_max = np.max(np.where(wheel_contact, wheel_z, -np.inf), axis=1)
    contact_min = np.min(np.where(wheel_contact, wheel_z, np.inf), axis=1)
    height_range = np.where(support_count >= 1, contact_max - contact_min, 0.)
    noncoplanar = (support_count >= 2) & (height_range > .02)
    result.update(
        wheel_contact_fraction=float(np.mean(support_count >= 2)),
        noncoplanar_support_fraction=float(np.mean(noncoplanar)),
        obstacle_surface_support_fraction=float(np.mean(platform_top.any(1))),
        mean_loaded_wheels=float(np.mean(support_count)),
        leg_joint_velocity_rms_rad_s=float(np.sqrt(np.mean(leg_qd**2))),
        wheel_velocity_rms_rad_s=float(np.sqrt(np.mean(wheel_qd**2))),
    )
    if series.shape[1] >= 40:
        result.update(
            body_angular_velocity_rms_rad_s=float(np.sqrt(np.mean(series[:, 35:37]**2))),
            max_abs_roll_deg=float(np.max(np.abs(np.arctan2(np.sin(series[:, 37]), np.cos(series[:, 37])))) * 180. / np.pi),
            max_abs_pitch_deg=float(np.max(np.abs(series[:, 38])) * 180. / np.pi),
            light_nonwheel_contact_fraction=float(np.mean(series[:, 39] >= 10.)),
            peak_nonwheel_force_n=float(series[:, 39].max()),
        )
    terminal = fall or collision or outside or bad
    if trial.terrain == "flat":
        steady = velocity[round(5. / dt) - 1:round(10. / dt) - 1] if trial.seconds == 10. else velocity[-round(5. / dt):]
        if terminal or not full:
            steady = steady[:0]
        result["completed"] = full and not terminal
        result["steady_samples"] = len(steady)
        for i, name in enumerate(AXES):
            bias = steady[:, i] - trial.command[i]
            for label, value in (
                ("mean", lambda: np.mean(steady[:, i])), ("bias", lambda: np.mean(bias)),
                ("rmse", lambda: np.sqrt(np.mean(bias**2))), ("std", lambda: np.std(steady[:, i])),
            ):
                result[f"steady_{label}_{name}"] = float(value()) if len(steady) else None
            mean = float(np.mean(steady[:, i])) if len(steady) else None
            result[f"actual_mean_velocity_{name}"] = mean
            result[f"signed_bias_{name}"] = mean - trial.command[i] if mean is not None else None
            result[f"absolute_bias_{name}"] = abs(mean - trial.command[i]) if mean is not None else None
            result[f"rmse_{name}"] = float(np.sqrt(np.mean(bias**2))) if len(steady) else None
            result[f"velocity_std_{name}"] = float(np.std(steady[:, i])) if len(steady) else None
            result[f"tracking_gain_{name}"] = (mean / trial.command[i]
                                                 if mean is not None and trial.command[i] else None)
        inactive_axes = [i for i, value in enumerate(trial.command) if abs(value) <= 1.e-12]
        result["cross_axis_error"] = (float(np.mean(np.abs(steady[:, inactive_axes])))
                                      if len(steady) and inactive_axes else None)
        delta = p[-1, :2] - initial[:2]
        turn = float(np.arctan2(np.sin(yaw[-1] - initial[3]), np.cos(yaw[-1] - initial[3])))
        result["net_xy_m"], result["net_yaw_rad"] = float(np.linalg.norm(delta)), turn
        path_steps = np.diff(np.vstack((initial[:2], p[:, :2])), axis=0)
        drift = p[:, :2] - initial[:2]
        result["xy_path_length_m"] = float(np.linalg.norm(path_steps, axis=1).sum())
        result["max_xy_drift_m"] = float(np.linalg.norm(drift, axis=1).max())
        window = max(1, round(1. / dt))
        if len(velocity) >= window and not trial.phases:
            cumulative = np.vstack((np.zeros((1, 3)), np.cumsum(velocity, axis=0)))
            means = (cumulative[window:] - cumulative[:-window]) / window
            result["one_second_mean_velocity_rmse"] = np.sqrt(np.mean((means - np.asarray(trial.command))**2, axis=0)).tolist()
        if trial.phases:
            result["phases"] = []
            offsets = np.cumsum((0.,) + (trial.phase_durations or (3.,) * len(trial.phases)))
            for j, target in enumerate(trial.phases):
                a0, b0 = round(offsets[j] / dt), min(len(p), round(offsets[j + 1] / dt))
                data = velocity[max(a0, b0 - round(1. / dt)):b0]
                a, b = a0, min(len(p) - 1, b0 - 1)
                result["phases"].append({"target": target, "last_second_mean": data.mean(0).tolist() if len(data) else None,
                                         "last_second_std": data.std(0).tolist() if len(data) else None,
                                         "position_drift_m": float(np.linalg.norm(p[b, :2] -
                                             (initial[:2] if a == 0 else p[a - 1, :2]))) if b >= a else None})
            if len(trial.phases) == 3 and trial.phases[1] == (0., 0., 0.):
                move_end = min(len(p), round(offsets[1] / dt))
                stop_end = min(len(p), round(offsets[2] / dt))
                move_start = max(0, move_end - 1)
                stop_path = p[move_end:stop_end, :2]
                stop_yaw = yaw[move_end:stop_end]
                quiet = ((np.linalg.norm(velocity[:, :2], axis=1) < .02) & (np.abs(velocity[:, 2]) < .05))
                sustained = round(.3 / dt)
                onset = next((k for k in range(move_end, max(move_end, stop_end - sustained + 1))
                              if quiet[k:k + sustained].all()), None)
                restart_start, restart_end = stop_end, min(len(p), round(offsets[3] / dt))
                restart_velocity = velocity[restart_start:restart_end]
                restart_target = np.asarray(trial.phases[2])
                active_axis = int(np.flatnonzero(np.abs(restart_target) > 1.e-12)[0]) if np.any(restart_target) else None
                restart_hit = None
                if active_axis is not None:
                    predicate = restart_velocity[:, active_axis] * np.sign(restart_target[active_axis]) >= .8 * abs(restart_target[active_axis])
                    restart_hit = next((k for k in range(max(0, len(predicate) - sustained + 1))
                                        if predicate[k:k + sustained].all()), None)
                drift = stop_path - stop_path[0] if len(stop_path) else np.empty((0, 2))
                yaw_drift = np.unwrap(stop_yaw) - stop_yaw[0] if len(stop_yaw) else np.empty(0)
                result.update(
                    braking_time_s=None if onset is None else (onset - move_end) * dt,
                    braking_distance_m=None if onset is None else float(np.linalg.norm(p[onset, :2] - p[move_start, :2])),
                    stable_stop=onset is not None,
                    stop_final_drift_m=float(np.linalg.norm(drift[-1])) if len(drift) else None,
                    stop_max_drift_m=float(np.linalg.norm(drift, axis=1).max()) if len(drift) else None,
                    stop_yaw_drift_rad=float(yaw_drift[-1]) if len(yaw_drift) else None,
                    stop_leg_velocity_rms_rad_s=float(np.sqrt(np.mean(leg_qd[move_end:stop_end]**2))) if stop_end > move_end else None,
                    stop_wheel_velocity_rms_rad_s=float(np.sqrt(np.mean(wheel_qd[move_end:stop_end]**2))) if stop_end > move_end else None,
                    restart_response_s=None if restart_hit is None else restart_hit * dt,
                    restart_reached_80pct=restart_hit is not None,
                    restart_progress_m=float(np.linalg.norm(p[restart_end - 1, :2] - p[restart_start, :2])) if restart_end > restart_start else None,
                )
        if trial.entry_prefix_s:
            start = min(len(series), round(trial.entry_prefix_s / dt))
            active_contact = noncoplanar[start:] if trial.terrain in ("up", "down") else (
                platform_top[start:].any(1) if trial.terrain == "platform" else support_count[start:] >= 2)
            result.update(entry_prefix_started=True, entry_prefix_completed=bool(active_contact.any()) if len(active_contact) else False,
                          effective_complex_contact_fraction=float(active_contact.mean()) if len(active_contact) else 0.,
                          total_samples=int(len(series)), noncoplanar_support_samples=int(noncoplanar.sum()),
                          obstacle_surface_support_samples=int(platform_top.any(1).sum()),
                          two_or_more_wheel_contact_samples=int((support_count >= 2).sum()),
                          wheel_ground_height_difference_m=float(np.max(height_range)) if len(height_range) else 0.)
        elif result["completed"]:
            theta = float(initial[3])
            c, s = math.cos(theta), math.sin(theta)
            actual = np.array((c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]))
            vx, vy, wz = trial.command
            times = np.arange(1, len(series) + 1) * dt
            angles = times * wz
            if wz:
                target_x = (vx * np.sin(angles) - vy * (1. - np.cos(angles))) / wz
                target_y = (vx * (1. - np.cos(angles)) + vy * np.sin(angles)) / wz
            else:
                target_x, target_y = times * vx, times * vy
            actual_path = p[:, :2] - initial[:2]
            path_x = c * actual_path[:, 0] + s * actual_path[:, 1]
            path_y = -s * actual_path[:, 0] + c * actual_path[:, 1]
            pose_errors = np.column_stack((path_x - target_x, path_y - target_y))
            actual_yaw = np.unwrap(np.r_[theta, yaw])[1:] - theta
            yaw_errors = np.arctan2(np.sin(actual_yaw - angles), np.cos(actual_yaw - angles))
            result.update(position_error_m=float(np.linalg.norm(actual - np.array((target_x[-1], target_y[-1])))),
                          yaw_error_rad=float(yaw_errors[-1]),
                          pose_error_rmse_m=float(np.sqrt(np.mean(np.sum(pose_errors**2, axis=1)))),
                          max_position_error_m=float(np.linalg.norm(pose_errors, axis=1).max()),
                          max_abs_yaw_error_rad=float(np.abs(yaw_errors).max()),
                          off_axis_drift_m=float(abs(actual[1]) if vx else abs(actual[0]) if vy else np.linalg.norm(actual)))
        return result

    axis = 2 if trial.command[2] else 1 if trial.command[1] else 0
    result["mean_vx"] = float(velocity[:, 0].mean())
    result["vx_rmse"] = float(np.sqrt(np.mean((velocity[:, 0] - trial.command[0])**2)))
    result["mean_primary_speed"] = float(velocity[:, axis].mean())
    result["primary_rmse"] = float(np.sqrt(np.mean((velocity[:, axis] - trial.command[axis])**2)))
    stable_traverse = crossing > 0 and (trial.terrain not in ("up", "down") or
        (len(series) - crossing >= round(3. / dt) and distance[-1] > distance[crossing - 1]))
    passed = bool(not terminal and (stable_traverse or (trial.distance is None and full)))
    result["passed"] = passed
    result["crossing_s"] = crossing * dt if passed and crossing else None
    tail = series[-round(10. / dt):]
    stuck = (elapsed >= min(20., trial.seconds) and abs(tail[-1, axis] - tail[0, axis]) < .08
             and np.mean(np.abs(tail[:, 3 + axis])) < .03)
    result["outcome"] = ("pass" if passed else "severe_collision" if collision else "fall" if fall
                         else "off_route" if outside else "nonfinite" if bad else "stuck" if stuck
                         else "post_crossing_instability" if crossing else "timeout_insufficient_progress")
    if contacts is not None:
        result["platform_loaded_wheels"] = contacts.tolist()
    if trial.phases:
        offsets = (phase_offsets if phase_offsets is not None else
                   np.cumsum((0.,) + (trial.phase_durations or (3.,) * len(trial.phases))).tolist())
        result["command_phase_times_s"] = offsets
        if trial.stop_trigger is not None:
            result["stop_trigger_kind"] = trial.stop_trigger
            result["stop_trigger_observed"] = bool(stop_trigger_observed)
        result["phases"] = []
        for j, target in enumerate(trial.phases):
            begin, end = offsets[j:j + 2]
            first = len(p) if begin is None else min(len(p), round(begin / dt))
            last = len(p) if end is None else min(len(p), round(end / dt))
            window = velocity[max(first, last - round(1. / dt)):last]
            result["phases"].append({"target": target,
                                     "last_second_mean": window.mean(0).tolist() if len(window) else None,
                                     "last_second_std": window.std(0).tolist() if len(window) else None})
        parked = len(trial.phases) in (3, 4) and trial.phases[-2] == (0., 0., 0.)
        if parked and offsets[-3] is not None:
            move_end = min(len(p), round(offsets[-3] / dt))
            stop_end = len(p) if offsets[-2] is None else min(len(p), round(offsets[-2] / dt))
            sustained = round(.3 / dt)
            quiet = ((np.linalg.norm(velocity[:, :2], axis=1) < .02) & (np.abs(velocity[:, 2]) < .05))
            onset = next((k for k in range(move_end, max(move_end, stop_end - sustained + 1))
                          if quiet[k:k + sustained].all()), None)
            drift = p[move_end:stop_end, :2] - p[move_end, :2] if stop_end > move_end else np.empty((0, 2))
            yaw_drift = np.unwrap(yaw[move_end:stop_end]) if stop_end > move_end else np.empty(0)
            restart_start, restart_end = stop_end, min(len(p), round(offsets[-1] / dt))
            restart_velocity = velocity[restart_start:restart_end]
            target = np.asarray(trial.phases[-1])
            active_axis = int(np.flatnonzero(np.abs(target) > 1.e-12)[0]) if np.any(target) else None
            restart_hit = None
            if active_axis is not None:
                predicate = restart_velocity[:, active_axis] * np.sign(target[active_axis]) >= .8 * abs(target[active_axis])
                restart_hit = next((k for k in range(max(0, len(predicate) - sustained + 1))
                                    if predicate[k:k + sustained].all()), None)
            result.update(stable_stop=onset is not None,
                          braking_time_s=None if onset is None else (onset - move_end) * dt,
                          braking_distance_m=None if onset is None else float(np.linalg.norm(p[onset, :2] - p[max(0, move_end - 1), :2])),
                          stop_final_drift_m=float(np.linalg.norm(drift[-1])) if len(drift) else None,
                          stop_max_drift_m=float(np.linalg.norm(drift, axis=1).max()) if len(drift) else None,
                          stop_yaw_drift_rad=float(yaw_drift[-1] - yaw_drift[0]) if len(yaw_drift) else None,
                          stop_leg_velocity_rms_rad_s=float(np.sqrt(np.mean(leg_qd[move_end:stop_end]**2))) if stop_end > move_end else None,
                          stop_wheel_velocity_rms_rad_s=float(np.sqrt(np.mean(wheel_qd[move_end:stop_end]**2))) if stop_end > move_end else None,
                          stop_mean_loaded_wheels=float(np.mean(support_count[move_end:stop_end])) if stop_end > move_end else None,
                          stop_noncoplanar_support_fraction=float(np.mean(noncoplanar[move_end:stop_end])) if stop_end > move_end else None,
                          stop_platform_top_support_fraction=float(np.mean(platform_top[move_end:stop_end].any(1))) if stop_end > move_end else None,
                          restart_response_s=None if restart_hit is None else restart_hit * dt,
                          restart_reached_80pct=restart_hit is not None,
                          restart_progress_m=float(np.linalg.norm(p[restart_end - 1, :2] - p[restart_start, :2])) if restart_end > restart_start else None)
    if trial.entry_prefix_s:
        start = min(len(series), round(trial.entry_prefix_s / dt))
        active_contact = noncoplanar[start:] if trial.terrain in ("up", "down") else (
            platform_top[start:].any(1) if trial.terrain == "platform" else support_count[start:] >= 2)
        result.update(entry_prefix_started=True, entry_prefix_completed=bool(active_contact.any()) if len(active_contact) else False,
                      effective_complex_contact_fraction=float(active_contact.mean()) if len(active_contact) else 0.,
                      total_samples=int(len(series)), noncoplanar_support_samples=int(noncoplanar.sum()),
                      obstacle_surface_support_samples=int(platform_top.any(1).sum()),
                      two_or_more_wheel_contact_samples=int((support_count >= 2).sum()),
                      wheel_ground_height_difference_m=float(np.max(height_range)) if len(height_range) else 0.,
                      command_phase_mean_velocity=velocity[start:].mean(0).tolist() if start < len(series) else None)
    return result


def roll_batch(items, device, suite, preserve_traces, extended_telemetry=False, *,
               command_sequence=None, record_state=None):
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.policy import actor_feature_indices
    from go2w_supermimic.core.stair_curriculum import stair_pass
    from mjlab.envs import ManagerBasedRlEnv

    trial = items[0][1]
    n = len(items)
    duration = max(t.seconds for _, t in items)
    controls, reset = BatchCommands(), PairedReset()
    wheel_observation = any(entry.get("actor_wheel_vel", False) for entry, _ in items)
    cfg, pose_draw, collision_cfg = make_scene(
        trial, controls, reset, n, device, duration, wheel_observation=wheel_observation)
    blind_columns = actor_feature_indices(5)[0] if wheel_observation else None
    controls.value = torch.tensor([t.command_at(0, .02) for _, t in items], device=device)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        bridge = Go2WBridge(env)
        dt = env.step_dt
        if any(entry.get("order", bridge.to_env) != bridge.to_env or abs(entry["dt"] - dt) > 1.e-8 for entry, _ in items):
            raise ValueError("Checkpoint action order or control period mismatch")
        model = env.sim.mj_model
        sensors = [(model.geom(i).name, int(model.geom_contype[i]), int(model.geom_conaffinity[i]))
                   for i in range(model.ngeom) if "front_sensor_" in model.geom(i).name and "collision" in model.geom(i).name]
        if len(sensors) != 2 or any(a or b for _, a, b in sensors):
            raise ValueError(f"Front sensor collision must be disabled: {sensors}")
        friction = model.geom_friction[bridge.geoms.cpu().numpy()].tolist()
        obs, _ = env.reset(seed=SEED)
        d = bridge.robot.data
        pos = d.root_link_pos_w - env.scene.env_origins
        start = torch.cat((pos, d.heading_w[:, None]), -1).clone()
        for state in (env.sim.data.qpos, env.sim.data.qvel):
            if not torch.allclose(state, state[:1].expand_as(state), rtol=0, atol=1.e-7):
                raise ValueError("Checkpoint worlds did not share the same initial physical state")
        wheel_bodies, _ = bridge.robot.find_bodies(
            [f"{leg}_wheel_link" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)
        platforms = PlatformContact(env, bridge, trial.height) if trial.terrain == "platform" else None
        supported = torch.zeros((n, 2, 4), dtype=torch.bool, device=device) if platforms else None
        exited = torch.zeros((n, 2), dtype=torch.bool, device=device) if platforms else None
        stair = trial.terrain in ("up", "down")
        recovery = round(3. / dt) if stair and suite != "start_stop" else 0
        steps = torch.as_tensor([math.ceil(t.seconds / dt - 1.e-8) for _, t in items], device=device)
        limit = round(duration / dt) + recovery
        active = torch.ones(n, dtype=torch.bool, device=device)
        length = torch.zeros(n, dtype=torch.long, device=device)
        cross = torch.zeros_like(length)
        ended = torch.zeros(n, 4, dtype=torch.bool, device=device)
        # Compact telemetry: pose/velocity, leg and wheel motion, wheel contact/heights, exact platform top load.
        data = torch.zeros((limit, n, 64 if extended_telemetry else 40), device=device)
        nonwheel = env.scene["nonwheel_ground_contact"]
        peak_body = torch.zeros((limit, n), dtype=torch.long, device=device) if extended_telemetry else None
        position_term = env.action_manager.get_term("joint_pos")
        wheel_term = env.action_manager.get_term("wheel_vel")
        groups = []
        i = 0
        while i < n:
            j = i + 1
            while j < n and items[j][0] is items[i][0]:
                j += 1
            index, entry = slice(i, j), items[i][0]
            external = entry["external"].bind(bridge, index) if "external" in entry else None
            columns = blind_columns if not entry.get("actor_wheel_vel", False) else None
            groups.append((index, entry.get("actor"), external, columns))
            i = j
        command_table = None
        if any(t.phases for _, t in items) and suite != "start_stop":
            command_table = torch.tensor([[t.command_at(i, dt) for _, t in items]
                                          for i in range(limit + 1)], device=device)
        stop_states = [0 if case.entry_prefix_s else 1 for _, case in items]
        stop_state_since = [0.] * n
        stop_trigger_observed = [False] * n
        phase_offsets = []
        for _, case in items:
            boundaries = [0.] + [None] * (len(case.phases) - 1) + [case.seconds]
            if case.entry_prefix_s:
                boundaries[1] = case.entry_prefix_s
            phase_offsets.append(boundaries)
        platform_trigger = torch.tensor([case.stop_trigger == "platform_top" for _, case in items], device=device)
        support_event = torch.zeros(n, dtype=torch.bool, device=device)
        command_error = torch.zeros((), device=device)
        levels = torch.full((n,), trial.level, device=device, dtype=torch.long)
        up = torch.full((n,), trial.terrain == "up", device=device, dtype=torch.bool)
        if command_sequence is not None:
            sequence = torch.as_tensor(command_sequence, device=device, dtype=controls.value.dtype)
            if (sequence.shape != (limit + 1, 3) or not torch.isfinite(sequence).all()
                    or not torch.allclose(sequence[0].expand_as(controls.value), controls.value)):
                raise ValueError("Command sequence must match the step count and initial command")
            command_table = sequence[:, None, :].expand(-1, n, -1)
        if record_state is not None:
            record_state(env, bridge, 0, None)
        for i in range(limit):
            tick = i + 1
            command_error = torch.maximum(command_error, (obs["actor"][:, -3:] - controls.value).abs().max())
            if suite == "start_stop":
                elapsed = i * dt
                active_rows, support_now = torch.stack((active, support_event)).cpu().tolist()
                for j, (_, case) in enumerate(items):
                    if not active_rows[j] or case.stop_trigger is None:
                        continue
                    if stop_states[j] == 0 and elapsed + 1.e-8 >= case.entry_prefix_s:
                        stop_states[j] = 1
                        stop_state_since[j] = elapsed
                        controls.value[j] = torch.as_tensor(case.command, device=device)
                    elif stop_states[j] == 1:
                        fallback = elapsed >= case.entry_prefix_s + 8.
                        if (elapsed - stop_state_since[j] >= 2. - 1.e-8
                                and (support_now[j] or fallback)):
                            stop_states[j] = 2
                            stop_state_since[j] = elapsed
                            stop_trigger_observed[j] = support_now[j]
                            stop_index = len(case.phases) - 2
                            phase_offsets[j][stop_index] = elapsed
                            controls.value[j] = 0.
                    elif stop_states[j] == 2 and elapsed - stop_state_since[j] >= 5. - 1.e-8:
                        stop_states[j] = 3
                        stop_state_since[j] = elapsed
                        restart_index = len(case.phases) - 1
                        phase_offsets[j][restart_index] = elapsed
                        phase_offsets[j][-1] = elapsed + 5.
                        steps[j] = tick + round(5. / dt)
                        controls.value[j] = torch.as_tensor(case.command, device=device)
            current_command = obs["actor"][:, -3:]
            actions = torch.cat([
                external(current_command[index]) if external is not None
                else bridge.env_action(actor(obs["actor"][index] if columns is None else obs["actor"][index][:, columns]))
                for index, actor, external, columns in groups
            ])
            if record_state is not None:
                recorded_command = current_command.clone()
            if command_table is not None:
                controls.value = command_table[tick]
            obs, _, terminated, truncated, _ = env.step(actions)
            if record_state is not None:
                record_state(env, bridge, tick, recorded_command)
            pos = d.root_link_pos_w - env.scene.env_origins
            velocity = torch.cat((d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3]), -1)
            wheel_contact = bridge.contacts()[:, :4] > 0.
            wheel_z = d.body_link_pos_w[:, wheel_bodies, 2] - env.scene.env_origins[:, None, 2]
            platform_hits = platforms.sample() if platforms else None
            top_contacts = platform_hits.any(1) if platforms else torch.zeros_like(wheel_contact)
            if suite == "start_stop":
                height_max = torch.where(wheel_contact, wheel_z, -torch.inf).amax(dim=1)
                height_min = torch.where(wheel_contact, wheel_z, torch.inf).amin(dim=1)
                noncoplanar_event = (wheel_contact.sum(-1) >= 2) & ((height_max - height_min) > .02)
                support_event = torch.where(platform_trigger, top_contacts.any(1), noncoplanar_event)
            gravity = d.projected_gravity_b
            roll = torch.atan2(gravity[:, 1], -gravity[:, 2])
            pitch = torch.atan2(-gravity[:, 0], torch.linalg.vector_norm(gravity[:, 1:3], dim=-1))
            data[i, :, :40] = torch.cat((pos, velocity, d.heading_w[:, None], d.joint_vel[:, bridge.legs],
                                 d.joint_vel[:, bridge.wheels], wheel_contact.float(), wheel_z,
                                 top_contacts.float(), d.root_link_ang_vel_b[:, :2],
                                 roll[:, None], pitch[:, None], env._nonwheel_peak[:, None]), -1)
            if extended_telemetry:
                forces = nonwheel.data.force_history
                if forces is None:
                    forces = nonwheel.data.force
                # At this point auto_reset is disabled and the contact history
                # still contains the exact window used by the termination.
                per_body = torch.nan_to_num(forces, nan=0., posinf=0., neginf=0.).norm(dim=-1)
                if per_body.ndim > 2:
                    per_body = per_body.flatten(2).amax(-1)
                peak_body[i] = per_body.argmax(-1)
                targets = torch.cat((position_term._processed_actions, wheel_term._processed_actions), -1)
                data[i, :, 40:] = torch.cat((current_command, bridge.canonical_action(targets),
                                            active.float()[:, None], env._nonwheel_severe.float()[:, None],
                                            env._nonwheel_light.float()[:, None],
                                            terminated.float()[:, None], truncated.float()[:, None]), -1)
            length += active
            fall = env.termination_manager.get_term("fell_over").bool()
            collision = env._nonwheel_severe.bool()
            bad = ~(torch.isfinite(data[i]).all(1) & torch.isfinite(actions).all(1))
            outside = torch.zeros_like(fall)
            passed = torch.zeros_like(fall)
            if trial.terrain != "flat":
                wheels = d.body_link_pos_w[:, wheel_bodies]
                land = wheel_contact.sum(-1) >= 2
                backward = 1. if trial.terrain == "slope_down" else -1.
                outside = (pos[:, 1].abs() >= 2.5) | (backward * (pos[:, 0] - start[:, 0]) > .65)
                if stair:
                    beyond = (wheels[..., 0] - env.scene.env_origins[:, None, 0]).amin(-1) > 2.2 + .086
                    passed = beyond & land & stair_pass(pos, d.projected_gravity_b, levels, up)
                elif platforms:
                    contacts = platform_hits
                    supported[:, 0] |= active[:, None] & contacts[:, 0]
                    supported[:, 1] |= active[:, None] & exited[:, :1] & contacts[:, 1]
                    for j in range(2):
                        new_exit = ((wheels[..., 0].amin(-1) > platforms.fars[j] + .086)
                                    & supported[:, j].all(-1) & active & land
                                    & (pos[:, 2] < trial.height + .30))
                        exited[:, j] |= new_exit
                    passed = exited.all(1) & land & (pos[:, 0] >= 5.4)
                elif trial.terrain == "slope_down":
                    passed = land & (pos[:, 0] <= .9) & (pos[:, 2] < .6)
                elif trial.distance is not None:
                    passed = land & (pos[:, 0] >= 5.4)
            flags = torch.stack((fall, collision, outside | (truncated & (tick < steps)), bad), -1)
            ended |= flags & active[:, None]
            done = flags.any(1) | terminated
            record_crossing = suite != "start_stop"
            cross = torch.where(active & passed & ~done & (tick <= steps) & (cross == 0) & record_crossing, tick, cross)
            active &= ~(done | truncated | ((cross == 0) & (tick >= steps)) |
                        ((cross > 0) & (tick >= cross + recovery)))
            # Preserve terminal observations before resetting worlds for MJLab's next manual step.
            reset_ids = (terminated | truncated).nonzero(as_tuple=True)[0]
            if len(reset_ids):
                obs, _ = env.reset(env_ids=reset_ids)
                for index, _, external, _ in groups:
                    if external is not None:
                        external.reset((terminated | truncated)[index])
            if i % 16 == 15 and not active.any().item():
                break
        if command_error.item() > 1.e-6:
            raise ValueError(f"Wrong command in Actor observation: {command_error.item()}")
        counts, stop_flags, crossed = (x.cpu().numpy() for x in (length, ended, cross))
        packed = data[:int(counts.max())].cpu().numpy()
        initial = start.cpu().numpy()
        support = supported.cpu().numpy() if platforms else None
        results, traces = [], {}
        bodies = peak_body.cpu().numpy() if extended_telemetry else None
        for j, (entry, case) in enumerate(items):
            series = packed[:counts[j], j]
            results.append(metrics_for(entry, case, series, initial[j], dt, stop_flags[j], crossed[j],
                                       support[j] if platforms else None,
                                       phase_offsets[j] if suite == "start_stop" else None,
                                       stop_trigger_observed[j] if suite == "start_stop" else None))
            if extended_telemetry:
                row = results[-1]
                finish = series[-1]
                peak = int(series[:, 39].argmax())
                row.update(
                    end_position_m=finish[:3].tolist(), end_pitch_deg=float(np.degrees(finish[38])),
                    end_wheel_heights_m=finish[27:31].tolist(), end_wheel_contact=(finish[23:27] > 0).tolist(),
                    end_nonwheel_force_n=float(finish[39]),
                    peak_nonwheel_body=nonwheel.primary_names[bodies[peak, j]] if series[peak, 39] > 0 else None,
                    end_nonwheel_body=nonwheel.primary_names[bodies[counts[j] - 1, j]] if finish[39] > 0 else None,
                    wheel_target_rmse_rad_s=np.sqrt(np.mean((series[:, 55:59] - series[:, 19:23])**2, 0)).tolist(),
                )
            if preserve_traces or (suite == "harder" and
                                   (case.terrain == "platform" or case.name == "stair_up_20cm_vx005")):
                traces[f"{entry['iteration']}_{case.name}"] = np.column_stack(
                    (np.arange(1, len(series) + 1) * dt, series))
                if not extended_telemetry:
                    traces[f"{entry['iteration']}_{case.name}"] = traces[f"{entry['iteration']}_{case.name}"][::5]
        protocol = {"terrain": trial.terrain, "level": trial.level, "terrain_seed": TERRAIN_SEED, "seed": SEED,
                    "controller_dt_s": dt, "physics_dt_s": env.physics_dt, "decimation": cfg.decimation,
                    "reset_pose_offset": pose_draw, "wheel_friction": friction, "front_sensor_collision_masks": sensors,
                    "collision_termination": collision_cfg, "observation_noise": cfg.observations["actor"].enable_corruption,
                    "action_order": bridge.to_env, "action_scales": {k: cfg.actions[k].scale for k in cfg.actions},
                    "terrain_sizes_m": list(cfg.scene.terrain.terrain_generator.size),
                    "platform_boxes": platforms.boxes if platforms else None}
        return results, traces, protocol
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-onnx", type=Path)
    parser.add_argument("--suite", choices=trial_sets(), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cases", nargs="+", help="Rerun selected fixed cases and retain their trajectories")
    args = parser.parse_args()
    if not args.checkpoints and not args.external_onnx:
        parser.error("Supply --checkpoints, --external-onnx, or both")
    trials = trial_sets()[args.suite]
    if args.cases is not None:
        requested = set(args.cases)
        if requested - {t.name for t in trials}:
            parser.error("A requested case is not in this suite")
        trials = [t for t in trials if t.name in requested]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.output.exists():
        parser.error("Use a new output path")
    with aligned_source(args.reference, accelerated=True, optimization_config=CONFIG) as source:
        sys.path[:0] = [str(source), str(source / "scripts")]
        with ordered_physics("queued", args.device), torch.no_grad():
            entries = load_entries(args.checkpoints, args.device)
            if args.external_onnx:
                from external_actor import external_entry
                entries.append(external_entry(args.external_onnx))
            rows, traces, protocols = [], {}, []
            for group in cartesian_groups(entries, trials, args.suite):
                result, trajectory, protocol = roll_batch(
                    group, args.device, args.suite, args.cases is not None or args.external_onnx is not None,
                    extended_telemetry=args.external_onnx is not None)
                rows.extend(result)
                traces.update(trajectory)
                protocols.append(protocol)
                print(args.suite, protocol["terrain"], protocol["level"], len(result),
                      [(r["iteration"], r["case"], r.get("outcome", r.get("completed"))) for r in result
                       if args.suite in ("core", "harder")], flush=True)
        summary = {"suite": args.suite, "reference_sha": REFERENCE_SHA, "seed": SEED, "backend": "MJLab/MuJoCo Warp",
                   "device": args.device, "deterministic_actor": True, "exploration_noise": False,
                   "checkpoints": [{k: v for k, v in e.items() if k not in ("actor", "external")} for e in entries],
                   "protocols": protocols, "trials": [asdict(trial) for trial in trials], "results": rows}
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        if traces:
            np.savez_compressed(args.output.with_suffix(".traces.npz"), **traces)


if __name__ == "__main__":
    main()
