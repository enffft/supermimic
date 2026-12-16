"""Run the targeted Go2W structured joint evaluation in batched MJLab worlds."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from benchmark_tracking import BatchCommands, PairedReset
from evaluate import FixedCommand, configure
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

    def command_at(self, step, dt):
        return self.phases[min(len(self.phases) - 1, int(step * dt / 3. + 1.e-8))] if self.phases else self.command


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
    return {"flat": [flat(row) for row in rows], "core": core, "extra_flat": micro, "harder": harder}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_entries(checkpoints, device):
    from go2w_supermimic.core.policy import checkpoint_wheel_vel, load_actor

    result = []
    for path in checkpoints:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if (ckpt["history"] != 5 or ckpt["config"].get("terrain_revision") != 8
                or checkpoint_wheel_vel(ckpt)):
            raise ValueError(f"Incompatible Blind V8 Actor protocol: {path}")
        result.append({
            "path": str(path.resolve()), "sha256": sha(path), "iteration": ckpt.get("logical_actor_iteration", ckpt["step"]),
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


def make_scene(trial, controls, reset, n, device, max_seconds):
    protocol = {"format": "go2w-terrain-policy-v1", "history": 5, "actor_wheel_vel": False,
                "config": {"seed": TERRAIN_SEED, "terrain_revision": 8,
                           "precision_optimization_config": str(CONFIG)}}
    cfg = configure(protocol, trial.terrain, trial.level, FixedCommand())
    cfg.seed = SEED
    cfg.scene.num_envs = n
    cfg.episode_length_s = max_seconds + 4.
    cfg.commands["twist"] = controls.config()
    if trial.name == "rubble_8cm_vy010":
        # Start at the center of the historical rock strip for the short
        # lateral trial. From the entry pad a pure sideways command stays flat.
        cfg.events["reset_base"].params["pose_range"].update(x=(2.93, 2.93), z=(.08, .08))
    ranges = cfg.events["reset_base"].params["pose_range"]
    keys = ("x", "y", "z", "roll", "pitch", "yaw")
    intervals = torch.tensor([ranges.get(key, (0., 0.)) for key in keys], device=device)
    u = torch.rand(6, generator=torch.Generator(device=device).manual_seed(SEED), device=device)
    draw = intervals[:, 0] + u * (intervals[:, 1] - intervals[:, 0])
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
            spawn = trial.name if trial.name == "rubble_8cm_vy010" else ""
            groups[(trial.terrain, trial.level, spawn)].append((entry, trial))
    return groups.values()


def metrics_for(entry, trial, series, initial, dt, ended, crossing, contacts):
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
        delta = p[-1, :2] - initial[:2]
        turn = float(np.arctan2(np.sin(yaw[-1] - initial[3]), np.cos(yaw[-1] - initial[3])))
        result["net_xy_m"], result["net_yaw_rad"] = float(np.linalg.norm(delta)), turn
        if trial.phases:
            result["phases"] = []
            for j, target in enumerate(trial.phases):
                data = velocity[round((j * 3. + 2.) / dt):round((j + 1) * 3. / dt)]
                a, b = round(j * 3. / dt), min(len(p) - 1, round((j + 1) * 3. / dt) - 1)
                result["phases"].append({"target": target, "last_second_mean": data.mean(0).tolist() if len(data) else None,
                                         "last_second_std": data.std(0).tolist() if len(data) else None,
                                         "position_drift_m": float(np.linalg.norm(p[b, :2] -
                                             (initial[:2] if a == 0 else p[a - 1, :2]))) if b >= a else None})
        elif trial.seconds == 10. and result["completed"]:
            theta = float(initial[3])
            c, s = math.cos(theta), math.sin(theta)
            actual = np.array((c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]))
            vx, vy, wz = trial.command
            angle = 10. * wz
            if wz:
                target = np.array(((vx * math.sin(angle) - vy * (1. - math.cos(angle))) / wz,
                                   (vx * (1. - math.cos(angle)) + vy * math.sin(angle)) / wz))
            else:
                target = np.array((10. * vx, 10. * vy))
            actual_yaw = np.unwrap(np.r_[theta, yaw])[-1] - theta
            result.update(position_error_m=float(np.linalg.norm(actual - target)),
                          yaw_error_rad=float(actual_yaw - angle),
                          off_axis_drift_m=float(abs(actual[1]) if vx else abs(actual[0]) if vy else np.linalg.norm(actual)))
        return result

    axis = 1 if trial.command[1] else 0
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
    return result


def roll_batch(items, device, suite, preserve_traces):
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.stair_curriculum import stair_pass
    from mjlab.envs import ManagerBasedRlEnv

    trial = items[0][1]
    n = len(items)
    duration = max(t.seconds for _, t in items)
    controls, reset = BatchCommands(), PairedReset()
    cfg, pose_draw, collision_cfg = make_scene(trial, controls, reset, n, device, duration)
    controls.value = torch.tensor([t.command_at(0, .02) for _, t in items], device=device)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        bridge = Go2WBridge(env)
        dt = env.step_dt
        if any(entry["order"] != bridge.to_env or abs(entry["dt"] - dt) > 1.e-8 for entry, _ in items):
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
        recovery = round(3. / dt) if stair else 0
        steps = torch.as_tensor([math.ceil(t.seconds / dt - 1.e-8) for _, t in items], device=device)
        limit = round(duration / dt) + recovery
        active = torch.ones(n, dtype=torch.bool, device=device)
        length = torch.zeros(n, dtype=torch.long, device=device)
        cross = torch.zeros_like(length)
        ended = torch.zeros(n, 4, dtype=torch.bool, device=device)
        data = torch.zeros((limit, n, 7), device=device)
        groups = []
        i = 0
        while i < n:
            j = i + 1
            while j < n and items[j][0] is items[i][0]:
                j += 1
            groups.append((slice(i, j), items[i][0]["actor"]))
            i = j
        command_table = None
        if any(t.phases for _, t in items):
            command_table = torch.tensor([[t.command_at(i, dt) for _, t in items]
                                          for i in range(limit + 1)], device=device)
        command_error = torch.zeros((), device=device)
        levels = torch.full((n,), trial.level, device=device, dtype=torch.long)
        up = torch.full((n,), trial.terrain == "up", device=device, dtype=torch.bool)
        for i in range(limit):
            tick = i + 1
            command_error = torch.maximum(command_error, (obs["actor"][:, -3:] - controls.value).abs().max())
            actions = torch.cat([actor(obs["actor"][index]) for index, actor in groups])
            if command_table is not None:
                controls.value = command_table[tick]
            obs, _, terminated, truncated, _ = env.step(bridge.env_action(actions))
            pos = d.root_link_pos_w - env.scene.env_origins
            velocity = torch.cat((d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3]), -1)
            data[i] = torch.cat((pos, velocity, d.heading_w[:, None]), -1)
            length += active
            fall = env.termination_manager.get_term("fell_over").bool()
            collision = env._nonwheel_severe.bool()
            bad = ~(torch.isfinite(data[i]).all(1) & torch.isfinite(actions).all(1))
            outside = torch.zeros_like(fall)
            passed = torch.zeros_like(fall)
            if trial.terrain != "flat":
                wheels = d.body_link_pos_w[:, wheel_bodies]
                land = (bridge.contacts()[:, :4] > 0.).sum(-1) >= 2
                backward = 1. if trial.terrain == "slope_down" else -1.
                outside = (pos[:, 1].abs() >= 2.5) | (backward * (pos[:, 0] - start[:, 0]) > .65)
                if stair:
                    beyond = (wheels[..., 0] - env.scene.env_origins[:, None, 0]).amin(-1) > 2.2 + .086
                    passed = beyond & land & stair_pass(pos, d.projected_gravity_b, levels, up)
                elif platforms:
                    contacts = platforms.sample()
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
            cross = torch.where(active & passed & ~done & (tick <= steps) & (cross == 0), tick, cross)
            active &= ~(done | truncated | ((cross == 0) & (tick >= steps)) |
                        ((cross > 0) & (tick >= cross + recovery)))
            # Preserve terminal observations before resetting worlds for MJLab's next manual step.
            reset_ids = (terminated | truncated).nonzero(as_tuple=True)[0]
            if len(reset_ids):
                obs, _ = env.reset(env_ids=reset_ids)
            if i % 16 == 15 and not active.any().item():
                break
        if command_error.item() > 1.e-6:
            raise ValueError(f"Wrong command in Actor observation: {command_error.item()}")
        counts, stop_flags, crossed = (x.cpu().numpy() for x in (length, ended, cross))
        packed = data[:int(counts.max())].cpu().numpy()
        initial = start.cpu().numpy()
        support = supported.cpu().numpy() if platforms else None
        results, traces = [], {}
        for j, (entry, case) in enumerate(items):
            series = packed[:counts[j], j]
            results.append(metrics_for(entry, case, series, initial[j], dt, stop_flags[j], crossed[j],
                                       support[j] if platforms else None))
            if preserve_traces or (suite == "harder" and
                                   (case.terrain == "platform" or case.name == "stair_up_20cm_vx005")):
                traces[f"{entry['iteration']}_{case.name}"] = np.column_stack(
                    (np.arange(1, len(series) + 1) * dt, series))[::5]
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
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("flat", "core", "extra_flat", "harder"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cases", nargs="+", help="Rerun selected fixed cases and retain their trajectories")
    args = parser.parse_args()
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
            rows, traces, protocols = [], {}, []
            for group in cartesian_groups(entries, trials, args.suite):
                result, trajectory, protocol = roll_batch(group, args.device, args.suite, args.cases is not None)
                rows.extend(result)
                traces.update(trajectory)
                protocols.append(protocol)
                print(args.suite, protocol["terrain"], protocol["level"], len(result),
                      [(r["iteration"], r["case"], r.get("outcome", r.get("completed"))) for r in result
                       if args.suite in ("core", "harder")], flush=True)
        summary = {"suite": args.suite, "reference_sha": REFERENCE_SHA, "seed": SEED, "backend": "MJLab/MuJoCo Warp",
                   "device": args.device, "deterministic_actor": True, "exploration_noise": False,
                   "checkpoints": [{k: v for k, v in e.items() if k != "actor"} for e in entries],
                   "protocols": protocols, "results": rows}
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        if traces:
            np.savez_compressed(args.output.with_suffix(".traces.npz"), **traces)


if __name__ == "__main__":
    main()
