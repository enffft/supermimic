"""Generate and physically verify stationary goals without supplying training resets."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from ..brace_plant import hold, longest
from ..climbing import command_limits
from ..configuration_bank import TaskKey
from ..contact_planning.cli import read, write
from ..contact_planning.equilibrium import Equilibrium
from ..contact_planning.plant import UP, ContactPlant
from ..contact_planning.reverse_search import ReverseSearch
from ..scene import CONFIGS, GROUND, ROOT, WALL, load_config
from ..unilab.env import make_env
from ..unilab.model import fixtures

SLOPES = tuple(range(20, 91, 10))
SETTINGS = CONFIGS / "ppo_contact_tracker.yaml"
BANK = ROOT / "results/push_elevator_configuration/low_button_preview/brace_bank.json.gz"


def scene_config():
    scene = load_config(CONFIGS / "low_button_preview.yaml")
    scene["scene"].update(
        front_foot_ramp_friction=0.65, support_surface_only=True, disable_radar_proxy=True
    )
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
    tail = trace[50:] or trace
    feet = np.asarray([row["feet"] for row in tail])
    torque = np.asarray([row["torque"] for row in trace])
    return {
        "target": target.tolist(),
        "tail_slip_mps": max(max(row["slip"]) for row in tail),
        "tail_drift_m": float(np.linalg.norm(feet - feet[0], axis=-1).max()),
        "max_effort_fraction": float((np.abs(torque) / plant.torque_bounds[:, 1]).max()),
        "minimum_tail_load_n": np.min(
            [row["force_wall"][:2] + row["force_ground"][2:] for row in tail], axis=0
        ).tolist(),
        "stable_seconds": stable,
        "collision": bool(trace[-1]["pairs"]),
        "terminal_seconds": len(trace) * plant.dt,
        "max_command_residual_rad": float(abs(target - plant.offset).max()),
        "end_error_m": errors[-1].tolist(),
        "end_load_n": trace[-1]["force_wall"][:2] + trace[-1]["force_ground"][2:],
    }


def candidates(plant, slope, normals):
    solver = Equilibrium(plant)
    reference = plant.bank_pose.copy()
    # Put the low-slope front feet near the junction. Raise them continuously.
    front_height = np.interp(slope, [20, 40, 60, 90], [0.075, 0.18, 0.32, 0.51])
    pitch = -np.deg2rad(0.72 * slope)
    points = qmc.Sobol(8, scramble=True, seed=709).random_base2(11)
    front_u = front_height / plant.frame[2, 0] + (points[:, 0] - 0.5) * 0.21
    front_u = front_u.clip(0.09, 1.0)
    rear_x = front_u * plant.frame[0, 0] - 0.39 + (points[:, 1] - 0.5) * 0.24
    rear_x = np.minimum(rear_x, -0.065)
    front_width = 0.12 + (points[:, 2] - 0.5) * 0.09
    rear_width = 0.125 + (points[:, 3] - 0.5) * 0.09
    goals = np.zeros((len(points), 4, 3))
    goals[:, :2] = front_u[:, None, None] * plant.frame[:, 0]
    goals[:, 0, 1], goals[:, 1, 1] = front_width, -front_width
    goals[:, 2:, 0] = rear_x[:, None]
    goals[:, 2, 1], goals[:, 3, 1] = rear_width, -rear_width
    x = (rear_x + goals[:, 0, 0]) * 0.5 - 0.055 + (points[:, 4] - 0.5) * 0.22
    z = 0.30 + front_height * 0.32 + (points[:, 5] - 0.5) * 0.23
    angle = pitch + (points[:, 6] - 0.5) * 0.6
    for relaxed in (False, True):
        # The narrow asymmetric search is only needed where symmetry loses physical support.
        lateral = (points[:, 7] - 0.5) * 0.06 if relaxed else np.zeros(len(points))
        bases = np.column_stack((x - (0.06 if relaxed and slope >= 70 else 0), lateral, z))
        rotations = Rotation.from_euler("xyz", np.column_stack((lateral, angle, lateral)))
        centers = goals + (plant.radius - 0.001)[:, None] * normals
        joints, valid = plant.ik.solve(bases, rotations.as_matrix(), centers, reference[7:])
        joints = joints.reshape(-1, 12)
        priority = (
            1.5 * abs(goals[:, 0, 2] - front_height)
            + 0.2 * abs(angle - pitch)
            + 0.12 * np.linalg.norm(joints - plant.offset, axis=1)
            + 0.5 * abs(front_width - 0.12)
            + 0.5 * abs(rear_width - 0.125)
        )
        ids = np.flatnonzero(valid.all(-1))
        for i in ids[np.argsort(priority[ids])[:100]]:
            pose = np.r_[bases[i], rotations[i].as_quat(scalar_first=True), joints[i]]
            result = solver.check(goals[i], normals, np.ones(4, bool), pose, centers[i])
            if result is not None:
                yield result, float(priority[i])
    # Search around previously verified support geometry, retaining mirror symmetry.
    archive = ROOT / "results/go2_mani_contact_tracker/slope_goals.json"
    old = next(row["goals"][0] for row in read(archive)["slopes"] if row["slope"] == slope)
    pose = np.asarray(old["pose"])
    old_angles = Rotation.from_quat(pose[3:7], scalar_first=True).as_euler("xyz")
    symmetric = np.asarray(old["goal"]).copy()
    for pair in (symmetric[:2], symmetric[2:]):
        pair[:, 0] = pair[:, 0].mean()
        pair[:, 2] = pair[:, 2].mean()
        pair[:, 1] = [np.ptp(pair[:, 1]) / 2, -np.ptp(pair[:, 1]) / 2]
    for shorten in (0.0, -0.04, 0.04):
        for rear in (0.0, -0.05, 0.05):
            goal = symmetric.copy()
            goal[:2] += shorten * plant.frame[:, 0]
            goal[2:, 0] += rear
            seed = pose.copy()
            seed[1] = 0
            seed[3:7] = Rotation.from_euler("y", old_angles[1]).as_quat(scalar_first=True)
            for item in solver.solve(
                goal,
                normals,
                np.ones(4, bool),
                seed,
                power=7,
                spread=(0.22, 0.035, 0.15, 0.14, 0.40, 0.14),
                budget=20,
            ):
                yield item, 0.30


def select_course(choices):
    """Find a low-cost sequence across physically validated per-slope candidate sets."""
    scores = np.zeros(1)
    paths = [[]]
    for options in choices:
        next_paths, next_scores = [], []
        for item in options:
            pose, goal = np.asarray(item["pose"]), np.asarray(item["goal"])
            costs = []
            for score, path in zip(scores, paths, strict=True):
                if not path:
                    costs.append(score)
                    continue
                prev = path[-1]
                previous = np.asarray(prev["pose"])
                pitch_delta = item["pitch_deg"] - prev["pitch_deg"]
                costs.append(
                    score
                    + 1.4 * np.linalg.norm(pose[:3] - previous[:3])
                    + 0.30 * np.linalg.norm(pose[7:] - previous[7:])
                    + 1.0 * np.linalg.norm(goal - prev["goal"])
                    + 0.012 * abs(pitch_delta + 7.2)
                    + 0.02 * max(0, pitch_delta)
                )
            best = int(np.argmin(costs))
            next_scores.append(costs[best] + item["score"])
            next_paths.append([*paths[best], item])
        scores, paths = next_scores, next_paths
    return paths[int(np.argmin(scores))]


def standing_pose(plant, height):
    """Settle the default position command on the horizontal ground."""
    pose = plant.start.copy()
    pose[:7] = (-0.70, 0, height, 1, 0, 0, 0)
    pose[7:] = plant.offset
    plant.place(pose)
    for _ in range(round(2.0 / plant.dt)):
        if plant.step(plant.offset):
            raise RuntimeError("Default standing command caused a collision")
    floor, ramp, _ = plant.contacts()
    if floor.min() <= 2.5 or ramp.any():
        raise RuntimeError("Standing pose needs four loaded ground contacts")
    pose = plant.data.qpos[:19].copy()
    pose[0] = 0
    return pose.tolist()


def generate(cfg, path, slopes=SLOPES, *, shortlist=False):
    choices = []
    reset_pose = None
    for slope in slopes:
        env, plant = make_plant(slope, cfg)
        try:
            if reset_pose is None:
                reset_pose = standing_pose(plant, env.task.standing_z)
            normals = np.array([plant.normal, plant.normal, UP, UP])
            accepted = []
            for item, priority in candidates(plant, slope, normals):
                ref = item.configuration
                goal, pose = ref.contact_positions, ref.pose
                physical = verify(plant, pose, ref.feedforward_torques, goal, normals, cfg)
                if physical is None or physical["collision"]:
                    continue
                if physical["stable_seconds"] < 5:
                    # Retain symmetry by adjusting only along the slope and floor.
                    target = np.asarray(physical["target"])
                    _, settle = hold(plant, pose, target, np.array([WALL, WALL, GROUND, GROUND]), 6)
                    mid = (
                        np.asarray(settle[len(settle) // 2]["feet"])
                        - plant.radius[:, None] * normals
                    )
                    delta = (mid[:2] - goal[:2]).mean(0) @ plant.frame[:, 0]
                    rear_delta = (mid[2:, 0] - goal[2:, 0]).mean()
                    if max(abs(delta), abs(rear_delta)) > 0.09:
                        continue
                    goal = goal.copy()
                    goal[:2] += delta * plant.frame[:, 0]
                    goal[2:, 0] += rear_delta
                    if goal[2:, 0].max() >= -0.035:
                        continue
                    physical = verify(plant, pose, None, goal, normals, cfg, target=target)
                if physical["stable_seconds"] < 5 or physical["collision"]:
                    continue
                roll, pitch, yaw = Rotation.from_quat(pose[3:7], scalar_first=True).as_euler(
                    "xyz", degrees=True
                )
                score = (
                    priority
                    + 1.8 * physical["tail_drift_m"]
                    + 0.3 * physical["tail_slip_mps"]
                    + 0.009 * (abs(roll) + abs(yaw))
                    + 0.02 / max(item.joint_margin_rad, 0.03)
                    + 0.06 * item.score
                )
                accepted.append(
                    {
                        "goal": goal.tolist(),
                        "normal": normals.tolist(),
                        "pose": pose.tolist(),
                        "hold": physical,
                        "score": score,
                        "pitch_deg": float(pitch),
                        "joint_margin_rad": float(item.joint_margin_rad),
                    }
                )
                if len(accepted) >= 12:
                    break
            if not accepted:
                raise RuntimeError(f"No validated {slope}° goal after the historical-seed search")
            choices.append(accepted)
            print(slope, len(accepted), "validated candidates", flush=True)
        finally:
            env.close()
    selected = select_course(choices)
    write(
        path,
        {
            "standing_pose": reset_pose,
            "slopes": [
                {
                    "slope": slope,
                    "goals": pool if shortlist else [item],
                    "validated_candidates": len(pool),
                }
                for slope, pool, item in zip(slopes, choices, selected, strict=True)
            ],
        },
    )


def plan_ground_bridge(plant, cfg, bank):
    search = ReverseSearch(Equilibrium(plant))
    start = np.asarray(bank["standing_pose"]).copy()
    start[0] = -sum(cfg["stand_distance_m"]) / 2
    plant.place(start)
    feet = plant.data.geom_xpos[plant.foot].copy()
    feet[:, 2] = 0
    normal = np.tile(UP, (4, 1))
    first = search.fit_stance(feet, normal, start)[0].configuration
    for x in (-0.36, -0.39, -0.42):
        end = start.copy()
        end[0] = x
        for fit in search.fit_stance(feet + [x - start[0], 0, 0], normal, end)[:2]:
            edges, connected = search.floor_bridge(first, fit.configuration)
            if connected:
                return start, first, edges
    raise RuntimeError("No floor bridge for the given terrain")


def ground_sequence(slope, cfg, bank):
    """Check a forward floor bridge on this slope's actual MuJoCo geometry."""
    env, plant = make_plant(slope, cfg)
    try:
        start, first, edges = plan_ground_bridge(plant, cfg, bank)
        moves = [edge for edge in edges if edge.swing_leg >= 0]
        nodes = []
        for configuration in [first, *(edge.end for edge in moves)]:
            target = configuration.joint_positions + configuration.feedforward_torques / plant.kp
            plant.place(configuration.pose)
            for _ in range(round(1 / plant.dt)):
                if plant.step(target):
                    raise RuntimeError(f"Collision in {slope}° ground stance")
            ground, ramp, _ = plant.contacts()
            if ground.min() < cfg["rear_load_n"] or ramp.max() > 0.1:
                raise RuntimeError(f"Invalid ground support at {slope}°")
            nodes.append(
                {
                    "position": configuration.contact_positions.tolist(),
                    "pose": configuration.pose.tolist(),
                    "target": target.tolist(),
                    "minimum_terminal_ground_load_n": float(ground.min()),
                    "maximum_terminal_ramp_load_n": float(ramp.max()),
                }
            )
        return {
            "slope": slope,
            "start_x": float(start[0]),
            "nodes": nodes,
            "minimum_path_clearance_m": float(min(edge.clearance for edge in moves)),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SETTINGS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slope", type=int, choices=SLOPES)
    parser.add_argument("--shortlist", action="store_true")
    parser.add_argument("--ground-sequences", action="store_true")
    args = parser.parse_args()
    if args.slope is not None and args.output is None:
        parser.error("--slope requires a separate --output")
    cfg = yaml.safe_load(args.config.read_text())
    slopes = SLOPES if args.slope is None else (args.slope,)
    if args.ground_sequences:
        bank = read(ROOT / cfg["data"])
        write(
            args.output or ROOT / cfg["ground_sequences"],
            {"slopes": [ground_sequence(slope, cfg, bank) for slope in slopes]},
        )
        return
    generate(
        cfg,
        args.output or ROOT / cfg["data"],
        slopes,
        shortlist=args.shortlist,
    )


if __name__ == "__main__":
    main()
