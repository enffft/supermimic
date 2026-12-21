"""Evaluate an unchanged public Go2W Blind checkpoint in its original MJLab task."""

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

ZERO = (0., 0., 0.)
HEIGHTS = (.02, .04, .08, .12, .16, .20)
AXES = ("vx", "vy", "wz")
FLAT_SECONDS = 10.
TERRAIN_SECONDS = 16.


def shared_yaw(seed):
    return .0125 * (seed % 5 - 2)


@dataclass(frozen=True)
class Case:
    name: str
    terrain: str
    level: int
    commands: tuple
    skill: str


class FixedCommand:
    """Use the author's keyboard command adapter with deterministic commands."""

    speed, lateral_speed, turn_speed = 1., .3, .8

    def __init__(self):
        self.value = ZERO

    def clear(self):
        pass

    def command(self):
        return self.value


def cases(compact):
    def flat(name, skill, *commands):
        return Case(name, "flat", 0, commands, skill)

    yield flat("stop", "stop", ZERO)
    for axis, name, commands in (
        (0, "forward", (.05, .1, .3, .5)),
        (0, "backward", (-.1, -.2, -.3)),
        (1, "lateral", (.05, -.05, .1, -.1, .2, -.2, .3, -.3)),
        (2, "yaw", (.1, -.1, .2, -.2, .4, -.4, .8, -.8)),
    ):
        for value in commands:
            if compact and abs(value) not in (.05, .1, .2, .3, .4):
                continue
            command = tuple(value if i == axis else 0. for i in range(3))
            yield flat(f"{name}_{value:+.2f}", name, command)
    for name, command in (
        ("forward_lateral", (.3, .1, 0.)),
        ("forward_yaw", (.3, 0., .4)),
        ("lateral_yaw", (0., .1, -.4)),
    ):
        yield flat(name, "coupled", command)
    for name, commands in (
        ("start_stop", (ZERO, (.3, 0., 0.), ZERO)),
        ("reverse", ((.3, 0., 0.), (-.3, 0., 0.))),
        ("change_mode", ((.3, 0., 0.), (0., .15, 0.), (0., 0., -.4))),
    ):
        yield flat(name, "switch", *commands)
    levels = (0, 2) if compact else range(6)
    for kind in ("rubble", "slope", "slope_down", "platform", "up", "down"):
        for level in levels:
            yield Case(f"{kind}_L{level}", kind, level, ((.5, 0., 0.),), kind)


def sustained(inside, n):
    valid = np.convolve(inside.astype(int), np.ones(n, dtype=int), mode="full")[:len(inside)]
    positions = np.flatnonzero(valid == n)
    return int(positions[0]) - n + 1 if len(positions) else None


def flat_metrics(velocity, commands, phases, dt):
    results = []
    for index, command in enumerate(commands):
        data = velocity[phases == index]
        target = np.asarray(command)
        tolerance = np.maximum((.05, .05, .10), .35 * np.abs(target))
        if not data.size:
            results.append({"pass": False, "observations": 0})
            continue
        error = data - target
        rmse = np.sqrt(np.mean(error**2, axis=0))
        steady = error[len(error)//2:]
        onset = sustained((np.abs(error) <= tolerance).all(axis=1), round(.2 / dt))
        axis_active = target != 0
        enough_motion = (data.mean(axis=0)[axis_active] * np.sign(target[axis_active])
                         >= .4 * np.abs(target[axis_active]))
        results.append({
            "observations": len(data), "rmse": rmse.tolist(),
            "steady_bias": steady.mean(axis=0).tolist(),
            "steady_rmse": np.sqrt((steady**2).mean(axis=0)).tolist(),
            "steady_mean_velocity": (steady.mean(axis=0) + target).tolist(),
            "non_target_steady_bias": [None if active else float(bias)
                                       for active, bias in zip(axis_active, steady.mean(axis=0))],
            "response_s": None if onset is None else onset * dt,
            "pass": bool((rmse <= tolerance).all() and enough_motion.all()),
        })
    return results


def configure(checkpoint, kind, level, control, wheel_noise=0.):
    from go2w_supermimic.core.policy import evaluation_env_cfg
    from play_keyboard import keyboard_command_cfg

    cfg = evaluation_env_cfg(checkpoint, level, "slope" if kind == "slope_down" else kind)
    if wheel_noise:
        from mjlab.utils.noise import UniformNoiseCfg
        actor = cfg.observations["actor"]
        if "wheel_vel" not in actor.terms:
            raise ValueError("Wheel observation noise requires measured wheel observations")
        actor.enable_corruption = True
        for term in actor.terms.values():
            term.noise = None
        actor.terms["wheel_vel"].noise = UniformNoiseCfg(n_min=-wheel_noise, n_max=wheel_noise)
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    cfg.commands["twist"] = keyboard_command_cfg(control)
    cfg.episode_length_s = 35.
    cfg.viewer.width, cfg.viewer.height = 640, 480
    if kind == "slope_down":
        pose = cfg.events["reset_base"].params["pose_range"]
        angle = math.radians(3 + 12 * level / 5)
        pose.update(x=(5.1, 5.3), z=(3 * math.sin(angle),) * 2,
                    yaw=(math.pi - .08, math.pi + .08))
    return cfg


def record_step(bridge, env, case, start, action, command, phase, step, stair_pass):
    import torch

    data = bridge.robot.data
    offset = data.root_link_pos_w - env.scene.env_origins
    gravity = data.projected_gravity_b
    contacts = env.scene["wheel_ground_contact"].data.found.reshape(1, -1)
    land = bool((contacts > 0).sum() >= 2)
    position = offset[0].tolist()
    direction = -1. if case.terrain == "slope_down" else 1.
    distance = direction * (position[0] - start[0])
    if case.terrain in ("up", "down"):
        up = offset.new_tensor([case.terrain == "up"], dtype=torch.bool)
        passed = land and bool(stair_pass(offset, gravity, case.level, up)[0])
    elif case.terrain == "slope_down":
        passed = land and position[0] < .9 and position[2] < .60
    elif case.terrain in ("rubble", "slope"):
        passed = land and position[0] > 5.4 and abs(position[1]) < 2.5
    else:
        passed = False
    reach_platform = (
        case.terrain == "platform" and land and 1.35 < position[0] < 1.85
        and HEIGHTS[case.level] + .20 < position[2] < HEIGHTS[case.level] + .55
    )
    leave_platform = (
        case.terrain == "platform" and land and 2.28 < position[0] < 3.05
        and .20 < position[2] < .52
    )
    return {
        "time_s": (step + 1) * env.step_dt, "phase": phase,
        "command": command, "velocity": [*data.root_link_lin_vel_b[0, :2].tolist(),
                                          float(data.root_link_ang_vel_b[0, 2])],
        "position": position, "distance": distance, "gravity": gravity[0].tolist(),
        "quaternion": data.root_link_quat_w[0].tolist(),
        "leg_positions": data.joint_pos[0, bridge.legs].tolist(),
        "leg_velocities": data.joint_vel[0, bridge.legs].tolist(),
        "wheel_velocities": data.joint_vel[0, bridge.wheels].tolist(), "action": action[0].tolist(),
        "nonwheel_peak_n": float(env._nonwheel_peak[0]),
    }, passed, reach_platform, leave_platform


def run_episode(env, bridge, actor, controls, case, seed, video):
    import torch
    from go2w_supermimic.core.stair_curriculum import stair_pass

    controls.value = case.commands[0]
    observations, _ = env.reset(seed=seed)
    if hasattr(actor, "reset"):
        actor.reset()
    if hasattr(env, "native_rollout"):
        return env.native_rollout(observations, actor, controls, case, seed, video)
    start = (bridge.robot.data.root_link_pos_w - env.scene.env_origins)[0].tolist()
    flat = case.terrain == "flat"
    n_steps = round((FLAT_SECONDS if flat else TERRAIN_SECONDS) / env.step_dt)
    trace = []
    passed = reaches = leaves = fell = collision = timeout = False
    success_time = None
    with torch.no_grad():
        for step in range(n_steps):
            phase = step * len(case.commands) // n_steps
            next_phase = min((step + 1) * len(case.commands) // n_steps, len(case.commands) - 1)
            controls.value = case.commands[next_phase]
            action = actor(observations["actor"])
            observations, _, terminated, truncated, _ = env.step(bridge.env_action(action))
            if not torch.isfinite(observations["actor"]).all():
                raise RuntimeError(f"Non-finite observation in {case.name} seed {seed}")
            row, crossed, reached, left = record_step(
                bridge, env, case, start, action, case.commands[phase], phase, step, stair_pass
            )
            trace.append(row)
            reaches |= reached
            leaves |= reaches and left
            passed |= crossed or leaves
            if passed and success_time is None:
                success_time = row["time_s"]
            fell = bool(env.termination_manager.get_term("fell_over")[0])
            collision = bool(env._nonwheel_hit[0])
            timeout = bool(truncated[0])
            if video and step % 2 == 0:
                video.add_image(env.render())
            if bool(terminated[0]) or timeout or passed:
                break
    return summarize(case, seed, env.step_dt, trace, n_steps, passed, reaches, leaves,
                     fell, collision, timeout, success_time), trace


def summarize(case, seed, dt, trace, n_steps, passed, reaches, leaves, fell, collision, timeout, success_time):
    flat = case.terrain == "flat"
    velocity = np.array([r["velocity"] for r in trace])
    phase_records = flat_metrics(velocity, case.commands, np.array([r["phase"] for r in trace]), dt)
    endpoint = trace[-1]
    record = {
        "case": case.name, "terrain": case.terrain, "skill": case.skill,
        "level": case.level, "height_cm": HEIGHTS[case.level] * 100 if case.terrain in ("up", "down", "platform") else None,
        "seed": seed, "steps": len(trace), "duration_s": endpoint["time_s"],
        "pass": bool((len(trace) == n_steps and all(p["pass"] for p in phase_records)
                      if flat else passed) and not (fell or collision)),
        "fall": bool(fell), "nonwheel_collision": bool(collision), "course_exit": bool(timeout),
        "crossing_s": success_time, "single_step_up": bool(reaches),
        "single_step_down_after_up": bool(leaves), "phases": phase_records,
        "final_position_from_origin": endpoint["position"],
        "forward_progress_m": endpoint["distance"],
        "peak_nonwheel_force_n": max(r["nonwheel_peak_n"] for r in trace),
        "mean_abs_leg_speed_rad_s": float(np.abs([r["leg_velocities"] for r in trace]).mean()),
        "mean_abs_wheel_speed_rad_s": float(np.abs([r["wheel_velocities"] for r in trace]).mean()),
    }
    return record


def plot_traces(traces, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not traces:
        return
    fig, axes = plt.subplots(len(traces), 3, figsize=(11, 1.75 * len(traces)), squeeze=False)
    for row_axes, (name, trace) in zip(axes, traces.items(), strict=True):
        for i, (ax, label) in enumerate(zip(row_axes, AXES, strict=True)):
            t = [r["time_s"] for r in trace]
            ax.plot(t, [r["velocity"][i] for r in trace], label="actual")
            ax.step(t, [r["command"][i] for r in trace], where="post", label="command", linestyle="--")
            ax.set_title(f"{name} {label}", fontsize=8)
            ax.set_ylabel("rad/s" if i == 2 else "m/s")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=130)
    plt.close(fig)


def run(args):
    global_root = args.reference.resolve()
    sys.path[:0] = [str(global_root), str(global_root / "scripts")]
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.policy import load_actor
    from mjlab.envs import ManagerBasedRlEnv

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "go2w-terrain-policy-v1":
        raise ValueError("Expected the Blind terrain policy format")
    if checkpoint.get("actor_input_schema") == "v9_motion_270":
        from go2w_supermimic.core.policy import StatefulActor
        actor = StatefulActor(checkpoint, args.device)
    else:
        actor = load_actor(checkpoint, args.device)
    wheel_noise = checkpoint.get("motion_estimator_config", {}).get("wheel_velocity_noise_amplitude", 0.) if args.training_wheel_noise else 0.
    selected = [case for case in cases(args.compact)
                if not args.select or case.name in args.select]
    if not selected or args.select and set(args.select) != {case.name for case in selected}:
        raise ValueError("Unknown selected case")
    if args.video_case and args.video_case not in {case.name for case in selected}:
        raise ValueError("Video case must be included in the selected cases")
    args.output.mkdir(parents=True, exist_ok=False)
    controls = FixedCommand()
    records, plotted = [], {}
    plot_names = {"stop", "forward_+0.05", "forward_+0.30", "backward_-0.30", "lateral_+0.10",
                  "lateral_-0.10", "yaw_+0.10", "yaw_-0.10", "yaw_+0.40", "yaw_-0.40",
                  "change_mode", "up_L2", "up_L5"}
    with (args.output / "telemetry.jsonl").open("x") as raw:
        for (kind, level), group in groupby(selected, key=lambda case: (case.terrain, case.level)):
            group = list(group)
            render = any(case.name == args.video_case for case in group)
            env = ManagerBasedRlEnv(cfg=configure(checkpoint, kind, level, controls, 0. if args.native else wheel_noise), device=args.device,
                                    render_mode="rgb_array" if render and not args.native else None)
            try:
                bridge = Go2WBridge(env)
                if checkpoint["env_action_order"] != bridge.to_env or abs(checkpoint["dt"] - env.step_dt) > 1e-8:
                    raise ValueError("Checkpoint action order or control timestep differs")
                if args.native:
                    from native import NativeEnvironment

                    env = NativeEnvironment(env, bridge, render, args.shared_flat)
                    env.wheel_noise_amplitude = wheel_noise
                for case in group:
                    for seed in args.seeds:
                        if render and case.name == args.video_case and seed == args.seeds[0]:
                            import mediapy

                            with mediapy.VideoWriter(str(args.output / f"{case.name}.mp4"),
                                                      (480, 640), fps=round(.5 / env.step_dt)) as writer:
                                record, trace = run_episode(env, bridge, actor, controls, case, seed, writer)
                        else:
                            record, trace = run_episode(env, bridge, actor, controls, case, seed, None)
                        records.append(record)
                        raw.write(json.dumps({"case": case.name, "seed": seed, "trace": trace}, allow_nan=False) + "\n")
                        raw.flush()
                        print(f"{case.name} seed={seed} pass={record['pass']} "
                              f"seconds={record['duration_s']:.2f}", flush=True)
                        if seed == args.seeds[0] and case.name in plot_names:
                            plotted[case.name] = trace
            finally:
                env.close()
    output = {"checkpoint": str(args.checkpoint.resolve()), "step": checkpoint["step"],
              "configuration": checkpoint["config"], "wheel_velocity_noise_amplitude": wheel_noise,
              "backend": "native MuJoCo from MJLab scene" if args.native else "MJLab/Warp play config",
              "device": args.device, "execution": args.execution,
              "shared_flat_reset": args.shared_flat,
              "trials": records}
    (args.output / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    with (args.output / "episodes.csv").open("x") as file:
        columns = [key for key in records[0] if key != "phases"]
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    plot_traces(plotted, args.output / "tracking.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--aligned", action="store_true", help="Evaluate the pinned training package")
    parser.add_argument("--optimization-config", type=Path,
                        help="Apply the precision post-training task and collision configuration")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--execution", choices=("reference", "queued"), default="reference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--select", nargs="+")
    parser.add_argument("--video-case")
    parser.add_argument("--native", action="store_true",
                        help="Use native MuJoCo against the compiled MJLab model")
    parser.add_argument("--training-wheel-noise", action="store_true", help="Apply checkpoint wheel sensor noise during evaluation")
    parser.add_argument("--shared-flat", action="store_true",
                        help="Use common deterministic flat starts for the cross-project comparison")
    args = parser.parse_args()
    if args.optimization_config is not None and (not args.aligned or
                                                (args.execution != "queued" and not args.native)):
        parser.error("--optimization-config requires --aligned with queued or native execution")
    if args.optimization_config is not None and not args.optimization_config.is_file():
        parser.error("--optimization-config must name an existing JSON file")
    if args.shared_flat and not args.native:
        parser.error("--shared-flat requires --native")
    if args.native and (args.device != "cpu" or args.execution != "reference"):
        parser.error("--native uses CPU reference execution")
    if args.execution == "queued" and not args.aligned:
        parser.error("Queued evaluation requires --aligned")
    from training_acceleration import ordered_physics

    with ordered_physics(args.execution, args.device):
        if args.aligned:
            from reference_source import aligned_source

            accelerated = args.execution == "queued" or args.optimization_config is not None
            import torch
            header = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            motion_config = Path(__file__).with_name("motion_estimation_config.json") if header.get("actor_input_schema") == "v9_motion_270" else None
            del header
            with aligned_source(args.reference, accelerated=accelerated,
                                optimization_config=args.optimization_config, motion_estimation_config=motion_config) as source:
                args.reference = source
                run(args)
        else:
            run(args)


if __name__ == "__main__":
    main()
