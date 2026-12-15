"""Generate and physically verify stationary goals without supplying training resets."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from ..brace_plant import hold, longest
from ..climbing import command_limits
from ..configuration_bank import TaskKey
from ..contact_planning.cli import read, write
from ..contact_planning.equilibrium import Equilibrium
from ..contact_planning.plant import UP, ContactPlant
from ..scene import CONFIGS, GROUND, ROOT, WALL, load_config
from ..unilab.env import make_env
from ..unilab.model import fixtures

SLOPES = tuple(range(20, 91, 10))
SETTINGS = CONFIGS / "ppo_contact_tracker.yaml"
BANK = ROOT / "results/push_elevator_configuration/low_button_preview/brace_bank.json.gz"


def scene_config():
    scene = load_config(CONFIGS / "low_button_preview.yaml")
    scene["scene"].update(front_foot_ramp_friction=0.65, support_surface_only=True)
    scene["curriculum"]["slopes"] = list(SLOPES)
    return scene


def make_plant(slope, cfg):
    key = TaskKey(slope, 0.75, 0.0, "FL")
    scene = scene_config()
    _, surface, _, _, _, _ = fixtures(scene, key)
    env = make_env(
        config=scene,
        phase="brace",
        num_envs=1,
        backend_type="mujoco",
        fixed_key=key,
        bank_path=BANK,
        force_mani=True,
        full_start=True,
        sim_dt=cfg["physics_dt"],
    )
    try:
        task = env.task
        # Equilibrium uses the region frame, and rollouts check the actual goal sphere.
        task.region = SimpleNamespace(
            origin=torch.zeros((1, 3)),
            frame=torch.tensor(surface.frame)[None],
            lower=torch.tensor([[[0.04, -0.5], [0.04, -0.5]]]),
            upper=torch.tensor([[[1.10, 0.5], [1.10, 0.5]]]),
        )
        task.targets = command_limits(env.render_model, task, cfg["joint_margin_rad"])
        task.climbing = {"normal_tolerance": cfg["position_tolerance_m"]}
        task.full_start = True
        env.reset()
        plant = ContactPlant(env)
    except BaseException:
        env.close()
        raise
    return env, plant


def verify(plant, pose, torque, goal, normals, cfg, *, noise=0.0, target=None):
    if target is None:
        target = pose[7:] + torque / plant.kp
    if (np.abs(target - plant.offset) > cfg["action_scale_rad"]).any() or (
        (target < plant.command_limits[:, 0]) | (target > plant.command_limits[:, 1])
    ).any():
        return None
    if noise == 0:
        _, trace = hold(plant, pose, target, np.array([WALL, WALL, GROUND, GROUND]), 6)
    else:
        plant.place(pose)
        feet = plant.data.geom_xpos[plant.foot].copy()
        rng = np.random.default_rng(2026)
        trace = []
        for _ in range(round(6 / plant.dt)):
            commanded = np.clip(target + noise * rng.normal(size=12), *plant.command_limits.T)
            invalid = plant.step(commanded)
            trace.append(plant.observe(feet, invalid, commanded))
            feet = np.asarray(trace[-1]["feet"])
            if invalid:
                break
    errors = np.linalg.norm(
        np.array([row["feet"] for row in trace]) - plant.radius[None, :, None] * normals - goal,
        axis=-1,
    )
    good = []
    for row, error in zip(trace, errors, strict=True):
        good.append(
            not row["pairs"]
            and min(row["force_wall"][:2]) >= cfg["front_load_n"]
            and min(row["force_ground"][2:]) >= cfg["rear_load_n"]
            and max(error) <= cfg["position_tolerance_m"]
            and max(row["slip"]) < cfg["slip_mps"]
            and row["base_speed"] < cfg["base_speed_mps"]
            and row["angular_speed"] < cfg["angular_speed_rad_s"]
        )
    stable = longest(good) * plant.dt
    return {
        "target": target.tolist(),
        "stable_seconds": stable,
        "collision": bool(trace[-1]["pairs"]),
        "terminal_seconds": len(trace) * plant.dt,
        "max_command_residual_rad": float(abs(target - plant.offset).max()),
        "end_error_m": errors[-1].tolist(),
        "end_load_n": trace[-1]["force_wall"][:2] + trace[-1]["force_ground"][2:],
    }


def candidates(plant, slope):
    old = ROOT / "results/go2_contact_planning_v1/configurations/wall_candidates.json"
    if slope == 90:
        for case in read(old)["cases"]:
            if case["passed"]:
                item = case["candidate"]
                yield (
                    np.array(item["contact_positions"]),
                    np.array(item["base_pose"] + item["joint_positions"]),
                )
    plant.place(plant.bank_pose)
    feet = plant.data.geom_xpos[plant.foot].copy()
    normals = np.array([plant.normal, plant.normal, UP, UP])
    goal = feet - plant.radius[:, None] * normals
    goal[:2] -= ((goal[:2] - plant.origin) @ plant.normal)[:, None] * plant.normal
    goal[2:, 2] = 0
    # Lower contact heights keep the feet nearer to the junction on shallow slopes.
    for shift in (-0.18, -0.28, -0.11, 0.0, -0.04, 0.04, -0.08, 0.08):
        if slope >= 80 and shift < -0.10:
            continue
        reference = plant.bank_pose.copy()
        reference[:3] += 0.45 * shift * plant.frame[:, 0]
        forward = shift
        for rear in (0.0, -0.04, 0.04):
            points = goal.copy()
            points[:2] += forward * plant.frame[:, 0]
            points[2:, 0] += rear
            yield points, reference


def generate(cfg, path, slopes=SLOPES):
    rows = []
    for slope in slopes:
        env, plant = make_plant(slope, cfg)
        try:
            normals = np.array([plant.normal, plant.normal, UP, UP])
            solver = Equilibrium(plant)
            accepted = []
            for goal, reference in candidates(plant, slope):
                for item in solver.solve(
                    goal, normals, np.ones(4, bool), reference, power=7, budget=20
                ):
                    ref = item.configuration
                    physical = verify(plant, ref.pose, ref.feedforward_torques, goal, normals, cfg)
                    if physical is None or physical["collision"]:
                        continue
                    pose, points = ref.pose, goal
                    target = np.asarray(physical["target"])
                    if physical["stable_seconds"] < 5:
                        # Center the command within the actual sustained support footprint.
                        _, settle = hold(
                            plant, pose, target, np.array([WALL, WALL, GROUND, GROUND]), 6
                        )
                        midpoint = settle[len(settle) // 2]
                        center = np.asarray(midpoint["feet"]) - plant.radius[:, None] * normals
                        center[:2] -= ((center[:2] - plant.origin) @ plant.normal)[
                            :, None
                        ] * plant.normal
                        center[2:, 2] = 0
                        if np.linalg.norm(center - goal, axis=1).max() < 0.10:
                            rerun = verify(plant, pose, None, center, normals, cfg, target=target)
                            if rerun["stable_seconds"] >= 5:
                                physical, points = rerun, center
                    if physical["stable_seconds"] < 5:
                        # Use the stationary pose the native PD plant actually converges to.
                        _, settle = hold(
                            plant, pose, target, np.array([WALL, WALL, GROUND, GROUND]), 10
                        )
                        if settle[-1]["pairs"] or max(settle[-1]["slip"]) >= cfg["slip_mps"]:
                            continue
                        pose = np.asarray(settle[-1]["pose"])
                        points = np.asarray(settle[-1]["feet"]) - plant.radius[:, None] * normals
                        points[:2] -= ((points[:2] - plant.origin) @ plant.normal)[
                            :, None
                        ] * plant.normal
                        points[2:, 2] = 0
                        physical = verify(plant, pose, None, points, normals, cfg, target=target)
                    if physical["stable_seconds"] >= 5 and not physical["collision"]:
                        accepted.append(
                            {
                                "goal": points.tolist(),
                                "normal": normals.tolist(),
                                "pose": pose.tolist(),
                                "hold": physical,
                                "disturbances": {
                                    str(noise): verify(
                                        plant,
                                        pose,
                                        None,
                                        points,
                                        normals,
                                        cfg,
                                        noise=noise,
                                        target=target,
                                    )
                                    for noise in (0.003, 0.01, 0.04)
                                },
                            }
                        )
                        break
                if len(accepted) >= 1:
                    break
            if not accepted:
                raise RuntimeError(f"No validated {slope}° goals. Solver counts {solver.count}")
            rows.append({"slope": slope, "goals": accepted})
            print(
                slope,
                len(accepted),
                [entry["hold"]["stable_seconds"] for entry in accepted],
                flush=True,
            )
        finally:
            env.close()
    write(path, {"slopes": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SETTINGS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slope", type=int, choices=SLOPES)
    args = parser.parse_args()
    if args.slope is not None and args.output is None:
        parser.error("--slope requires a separate --output")
    cfg = yaml.safe_load(args.config.read_text())
    generate(
        cfg, args.output or ROOT / cfg["data"], SLOPES if args.slope is None else (args.slope,)
    )


if __name__ == "__main__":
    main()
