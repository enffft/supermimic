"""Generate and release rule-based Go2 transition poses in the UniLab MuJoCo model."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.brace_plant import Plant, good, hold, longest, target_angles
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.scene import GROUND, LEGS, WALL

STAGES = (
    "stand",
    "toe",
    "weight shift",
    "first foot reach",
    "single load",
    "second foot reach",
    "dual placement",
    "dual hold",
)


def search(plant, front, bank_pose, seed_feet):
    """Sample base, ground footholds and target positions within the exact task region."""
    samples = qmc.Sobol(15, scramble=True, seed=709 + int(front.sum())).random_base2(15)
    n = len(samples)
    pose = bank_pose.copy()
    bank_rpy = Rotation.from_quat(pose[3:7], scalar_first=True).as_euler("xyz")
    base = pose[:3] + (samples[:, :3] - 0.5) * [0.44, 0.36, 0.27]
    rot = Rotation.from_euler("xyz", bank_rpy + (samples[:, 3:6] - 0.5) * [0.64, 0.8, 0.24])
    feet = np.broadcast_to(seed_feet, (n, 4, 3)).copy()
    kinds = np.where(np.r_[front, False, False], WALL, GROUND)
    for i in range(4):
        u, v = samples[:, 6 + 2 * i : 8 + 2 * i].T
        if i < 2 and front[i]:
            uv = plant.lower[i] + np.column_stack((0.04 + 0.7 * u, 0.1 + 0.8 * v)) * (
                plant.upper[i] - plant.lower[i]
            )
            feet[:, i] = (
                plant.origin
                + np.column_stack((uv, np.full(n, plant.radius[i] - 0.0010))) @ plant.frame.T
            )
        else:
            feet[:, i, 0] = (-0.26 + 0.23 * u) if i < 2 else (-0.62 + 0.53 * u)
            feet[:, i, 1] += 0.14 * (v - 0.5)
            feet[:, i, 2] = plant.radius[i] - 0.0010
    angles, ok = plant.ik.solve(base, rot.as_matrix(), feet, previous=pose[7:])
    candidates = ok.all(1).nonzero()[0]
    score = np.linalg.norm(base - pose[:3], axis=1) + 0.15 * np.linalg.norm(
        angles.reshape(n, 12) - pose[7:], axis=1
    )
    quats = rot.as_quat(scalar_first=True)
    best = None
    failure = None
    counts = {"sampled": n, "ik": len(candidates), "collision_free": 0, "qp": 0, "tested": 0}
    for idx in candidates[np.argsort(score[candidates])][:500]:
        q = np.r_[base[idx], quats[idx], angles[idx].flatten()]
        geo = plant.check(q, feet[idx])
        if failure is None:
            failure = (q.copy(), feet[idx].copy())
        if geo["forbidden"] or min(geo["clearance_m"].values()) < 0:
            continue
        counts["collision_free"] += 1
        fit = plant.forces.evaluate(kinds, 2.5)
        if not fit.valid:
            if best is None:
                best = (0.0, q, feet[idx], np.zeros(12), None)
            continue
        counts["qp"] += 1
        target = target_angles(plant, q, fit.torque)
        seconds, _ = hold(plant, q, target, kinds, 2.3)
        counts["tested"] += 1
        if best is None or best[-1] is None or seconds > best[0]:
            best = (seconds, q, feet[idx], fit.torque, fit)
        if seconds >= 2.3 - 1e-8 or counts["tested"] >= 32:
            break
    if best is None and failure is not None:
        q, goal = failure
        best = (0.0, q, goal, np.zeros(12), None)
    return best, kinds, counts


def waypoint(plant, base_pose, desired):
    r = Rotation.from_quat(base_pose[3:7], scalar_first=True)
    pose, ok = plant.ik.qpos(base_pose[:3], r, desired, previous=base_pose[7:])
    return pose, bool(ok.all())


def mark(scene, point, rgb, radius):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_SPHERE,
        np.full(3, radius),
        point,
        np.eye(3).ravel(),
        np.array([*rgb, 1], dtype=np.float32),
    )
    scene.ngeom += 1


def image(plant, renderer, pose, goal, subtitle, angle, measured=None):
    plant.place(pose)
    cam = mj.MjvCamera()
    cam.lookat[:] = [max(-0.43, min(0.12, pose[0] + 0.06)), -0.06, 0.31]
    cam.distance = 1.53
    cam.azimuth = angle
    cam.elevation = -14 if angle == 90 else -20
    renderer.update_scene(plant.data, camera=cam)
    for i, color in enumerate(((0.2, 0.7, 1), (1, 0.55, 0.18))):
        lo, hi = plant.lower[i], plant.upper[i]
        for u, v in [(lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])]:
            mark(renderer.scene, plant.surface_point(u, v, 0.007), color, 0.009)
        mark(renderer.scene, goal[i], color, 0.015)
        actual = plant.data.geom_xpos[plant.foot[i]]
        mark(renderer.scene, actual + np.array([0, 0, 0.034]), color, 0.010)
    if measured is not None:
        for i, (ground, wall) in enumerate(
            zip(measured["force_ground"], measured["force_wall"], strict=True)
        ):
            if max(ground, wall) > 0.1:
                mark(
                    renderer.scene,
                    plant.data.geom_xpos[plant.foot[i]] + [0, 0, 0.013],
                    (0.95, 0.95, 0.15),
                    0.018,
                )
    com = plant.data.subtree_com[plant.root].copy()
    mark(renderer.scene, com, (0.12, 1, 0.35), 0.020)
    mark(renderer.scene, com + [0, 0, 0.12], (0.12, 1, 0.35), 0.013)
    geom = renderer.scene.geoms[renderer.scene.ngeom]
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        com,
        np.eye(3).ravel(),
        np.array([0.12, 1, 0.35, 0.8], dtype=np.float32),
    )
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.003, com, com + [0, 0, 0.12])
    renderer.scene.ngeom += 1
    im = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width, 24), fill=(16, 22, 32))
    draw.text((8, 5), subtitle, fill="white")
    return im


def montage(images, columns=4):
    width, height = images[0].size
    canvas = Image.new("RGB", (columns * width, ((len(images) + columns - 1) // columns) * height))
    for i, frame in enumerate(images):
        canvas.paste(frame, (i % columns * width, i // columns * height))
    return canvas


def plan(plant, slope, first_leg, dual, single):
    reference = plant.task.bank.qpos[0].numpy()
    plant.place(reference)
    bank_feet = plant.data.geom_xpos[plant.foot].copy()
    # Use a near-toe stance with the native default joints, centered in yaw.
    s0 = np.r_[[-0.75, reference[1], 0.32, 1.0, 0.0, 0.0, 0.0], plant.offset]
    plant.place(s0)
    s0[2] -= (plant.data.geom_xpos[plant.foot, 2] - plant.radius).mean() + 0.001
    s1 = s0.copy()
    s1[0] = min(-0.35, -0.36 - slope / 1800)
    plant.place(s1)
    flat = plant.data.geom_xpos[plant.foot].copy()
    plant.place(s0)
    initial = plant.data.geom_xpos[plant.foot].copy()
    single_pose, single_goal, single_tau = (
        single[1:4] if single else (reference, bank_feet, np.zeros(12))
    )
    dual_pose, dual_goal, dual_tau = dual[1:4] if dual else (reference, bank_feet, np.zeros(12))
    shift = s1.copy()
    shift[1] += (-1 if first_leg == 0 else 1) * 0.04
    shift, shift_ok = waypoint(plant, shift, flat)
    raise_first = single_goal.copy()
    raise_first[first_leg] += 0.065 * plant.normal + 0.035 * plant.frame[:, 0]
    first, first_ok = waypoint(plant, single_pose, raise_first)
    raise_second = single_goal.copy()
    raise_second[1 - first_leg] = dual_goal[1 - first_leg] + 0.08 * plant.normal
    second, second_ok = waypoint(plant, single_pose, raise_second)
    return [
        (s0, initial, np.zeros(12), True),
        (s1, flat, np.zeros(12), True),
        (shift, flat, np.zeros(12), shift_ok),
        (first, raise_first, single_tau, first_ok),
        (single_pose, single_goal, single_tau, single is not None),
        (second, raise_second, single_tau, second_ok),
        (dual_pose, dual_goal, dual_tau, dual is not None),
        (dual_pose, dual_goal, dual_tau, dual is not None),
    ]


def continuous(plant, stages, first_leg, start_stage=1, *, explicit_feedforward=False):
    # Start once at the safe toe stance. Connect references with world-space foot trajectories.
    # The starting stance is supplied to isolate the wall transition from flat-ground walking.
    initial, _feet, tau, _ok = stages[start_stage]
    plant.place(initial)
    previous = plant.data.geom_xpos[plant.foot].copy()
    target = initial[7:].copy() if explicit_feedforward else target_angles(plant, initial, tau)
    phase_data = []
    for phase in range(start_stage + 1, len(stages)):
        start, feet_a, tau_a, _ = stages[phase - 1]
        goal, feet_b, tau_b, reachable = stages[phase]
        rows = []
        phase_data.append({"phase": phase, "rows": rows, "ik_fail_steps": 0})
        if not reachable:
            phase_data[-1]["stop"] = "target IK invalid"
            break
        qa = Rotation.from_quat(start[3:7], scalar_first=True)
        qb = Rotation.from_quat(goal[3:7], scalar_first=True)
        relative = (qa.inv() * qb).as_rotvec()
        samples = 100 if phase == 7 else 36
        for i in range(samples):
            t = (i + 1) / samples
            t = t * t * (3 - 2 * t)
            feet = (1 - t) * feet_a + t * feet_b
            # Swing towards the face from the outside, lifting away from both boundaries.
            if phase in (3, 5):
                swing = first_leg if phase == 3 else 1 - first_leg
                feet[swing] += np.sin(np.pi * t) * (0.04 * plant.normal + np.array([0, 0, 0.055]))
            base = (1 - t) * start[:3] + t * goal[:3]
            rotation = qa * Rotation.from_rotvec(t * relative)
            joints, ok = plant.ik.solve(base, rotation.as_matrix(), feet, previous=target)
            q = np.r_[base, rotation.as_quat(scalar_first=True), joints.ravel()]
            phase_data[-1]["ik_fail_steps"] += int((~ok).any())
            tau = (1 - t) * tau_a + t * tau_b
            desired = (
                q[7:].clip(plant.limit[:, 0], plant.limit[:, 1])
                if explicit_feedforward
                else target_angles(plant, q, tau)
            )
            desired = np.where(ok.repeat(3), desired, target)
            # Bound transition discontinuities in the experimental trajectory only.
            target += (desired - target).clip(-0.10, 0.10)
            invalid = plant.step(target, tau if explicit_feedforward else None)
            rows.append(plant.observe(previous, invalid, target))
            previous = np.asarray(rows[-1]["feet"])
            if invalid or plant.data.qpos[2] < 0.13:
                phase_data[-1]["stop"] = "collision" if invalid else "base height"
                return phase_data
    return phase_data


def run(args):
    payload = ppo.read_checkpoint(args.checkpoint)
    cfg = payload["run_config"]
    env = ppo.build_env(
        cfg,
        backend="mujoco",
        num_envs=1,
        visual=True,
        reset=0,
        key=TaskKey(args.slope, 0.75, 0.0, "FL"),
    )
    plant = Plant(env)
    output = args.output
    folders = {kind: output / kind for kind in ("figures", "snapshots", "metrics", "trajectories")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    reference = plant.task.bank.qpos[0].numpy()
    plant.place(reference)
    feet = plant.data.geom_xpos[plant.foot].copy()
    dual, dual_kinds, dual_count = search(plant, np.array([True, True]), reference, feet)
    print(args.slope, "dual", dual_count, flush=True)
    all_results = {}
    try:
        with mj.Renderer(plant.model, 270, 420) as renderer:
            for first_leg in (0, 1):
                name = f"{args.slope}_{LEGS[first_leg]}"
                single, single_kinds, single_count = search(
                    plant, np.arange(2) == first_leg, reference, feet
                )
                print(args.slope, name, single_count, flush=True)
                stages = plan(plant, args.slope, first_leg, dual, single)
                result = {"single_search": single_count, "dual_search": dual_count, "stages": []}
                trace = {"holds": {}}
                for i, (pose, goal, tau, ok) in enumerate(stages):
                    geo = plant.check(pose, goal)
                    result["stages"].append(
                        {
                            "stage": i,
                            "label": STAGES[i],
                            "pose": pose.tolist(),
                            "goal": goal.tolist(),
                            "ik": ok,
                            "qp_torque_Nm": tau.tolist(),
                            **geo,
                        }
                    )
                    if i not in (4, 7):
                        continue
                    kinds = single_kinds if i == 4 else dual_kinds
                    entry = single if i == 4 else dual
                    if entry is not None and entry[-1] is not None:
                        fit = entry[-1]
                        result["stages"][i]["qp"] = {
                            "friction_utilization": fit.friction_utilization.tolist(),
                            "normal_N": fit.normal_force.tolist(),
                            "residual": fit.residual.tolist(),
                        }
                    seconds, rows = hold(plant, pose, target_angles(plant, pose, tau), kinds, 2.3)
                    result["stages"][i]["longest_hold_s"] = seconds
                    trace["holds"][str(i)] = rows
                    best = next((row for row in reversed(rows) if good(row, kinds)), rows[-1])
                    label = "HOLD sample" if seconds > 0 else "HOLD failed"
                    if not ok:
                        label = "no candidate (bank fallback)"
                    image(
                        plant,
                        renderer,
                        np.asarray(best["pose"]),
                        goal,
                        f"{args.slope} deg {LEGS[first_leg]} S{i} {label} {seconds:.2f}s",
                        45,
                        best,
                    ).save(folders["snapshots"] / f"{name}_S{i}.jpg", quality=86)
                trace["continuous"] = continuous(plant, stages, first_leg)
                if result["stages"][4]["longest_hold_s"] >= 0.3 and single is not None:
                    second = continuous(plant, stages, first_leg, start_stage=4)
                    trace["continuous_from_single"] = second
                    second_rows = [row for phase in second for row in phase["rows"]]
                    result["continuous_from_single"] = {
                        "phases": [
                            {k: v for k, v in phase.items() if k != "rows"}
                            | {"steps": len(phase["rows"])}
                            for phase in second
                        ],
                        "dual_hold_s": longest(good(row, dual_kinds) for row in second_rows)
                        * plant.task.dt,
                        "end_pairs": second_rows[-1]["pairs"] if second_rows else [],
                    }
                live = [row for phase in trace["continuous"] for row in phase["rows"]]
                result["continuous"] = [
                    {k: v for k, v in phase.items() if k != "rows"} | {"steps": len(phase["rows"])}
                    for phase in trace["continuous"]
                ]
                result["continuous_peak_wall_N"] = (
                    np.max([r["force_wall"][:2] for r in live], axis=0).tolist() if live else [0, 0]
                )
                result["continuous_single_load_s"] = (
                    longest(good(row, single_kinds) for row in live) * plant.task.dt
                )
                result["continuous_dual_hold_s"] = (
                    longest(good(row, dual_kinds) for row in live) * plant.task.dt
                )
                result["continuous_peak_target_step_rad"] = (
                    float(
                        np.max(
                            np.abs(
                                np.diff(
                                    [stages[1][0][7:], *[row["target"] for row in live]], axis=0
                                )
                            )
                        )
                    )
                    if live
                    else 0.0
                )
                result["continuous_failure_pairs"] = live[-1]["pairs"] if live else []
                for angle, view in ((90, "side"), (45, "oblique")):
                    images = [
                        image(
                            plant,
                            renderer,
                            pose,
                            goal,
                            f"{args.slope} deg {LEGS[first_leg]} S{i} FK {STAGES[i]}"
                            + ("" if ok else " INVALID"),
                            angle,
                        )
                        for i, (pose, goal, _, ok) in enumerate(stages)
                    ]
                    montage(images).save(folders["figures"] / f"{name}_{view}.jpg", quality=83)
                if live:
                    failure = live[-1]
                    image(
                        plant,
                        renderer,
                        np.array(failure["pose"]),
                        stages[4][1],
                        f"{args.slope} deg {LEGS[first_leg]} continuous end",
                        45,
                        failure,
                    ).save(folders["snapshots"] / f"{name}_end.jpg", quality=86)
                if first_leg == 0 and live:
                    frames = [
                        image(
                            plant,
                            renderer,
                            np.array(row["pose"]),
                            stages[4][1],
                            f"{args.slope} deg FL - continuous t={step * 0.02:.2f}s",
                            45,
                            row,
                        ).quantize(colors=96)
                        for step, row in enumerate(live)
                        if step % 4 == 0 or step == len(live) - 1
                    ]
                    frames[0].save(
                        folders["trajectories"] / f"{name}.gif",
                        save_all=True,
                        append_images=frames[1:],
                        duration=80,
                        loop=0,
                    )
                (folders["trajectories"] / f"{name}.json").write_text(
                    json.dumps(trace, separators=(",", ":")) + "\n"
                )
                all_results[LEGS[first_leg]] = result
    finally:
        env.close()
    (folders["metrics"] / f"{args.slope}_poses.json").write_text(
        json.dumps(all_results, indent=2) + "\n"
    )


def replay_without_offset(args):
    """Release the selected poses under the unmodified initial joint command."""
    path = args.output / "metrics" / f"{args.slope}_poses.json"
    poses = json.loads(path.read_text())
    cfg = ppo.read_checkpoint(args.checkpoint)["run_config"]
    env = ppo.build_env(
        cfg, backend="mujoco", num_envs=1, reset=0, key=TaskKey(args.slope, 0.75, 0.0, "FL")
    )
    result = {}
    try:
        plant = Plant(env)
        for leg, name in enumerate(LEGS[:2]):
            for stage in (4, 7):
                entry = poses[name]["stages"][stage]
                if not entry["ik"]:
                    continue
                kinds = np.full(4, GROUND)
                kinds[leg if stage == 4 else slice(0, 2)] = WALL
                pose = np.array(entry["pose"])
                seconds, rows = hold(plant, pose, pose[7:], kinds, 2.3)
                result[f"{args.slope}_{leg}_{stage}"] = {
                    "longest_s": seconds,
                    "end_pairs": rows[-1]["pairs"],
                }
    finally:
        env.close()
    print(json.dumps(result, indent=2))


def replay_feedforward(args):
    """Test explicit bounded actuator feedforward on the saved poses and paths."""
    path = args.output / "metrics" / f"{args.slope}_poses.json"
    poses = json.loads(path.read_text())
    cfg = ppo.read_checkpoint(args.checkpoint)["run_config"]
    env = ppo.build_env(
        cfg, backend="mujoco", num_envs=1, reset=0, key=TaskKey(args.slope, 0.75, 0.0, "FL")
    )
    results = {}
    try:
        plant = Plant(env)
        model = plant.model
        if not (
            (model.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE).all()
            and (model.actuator_biasprm[:, 0] == 0).all()
            and (model.actuator_gear[:, 0] == 1).all()
            and model.actuator_forcelimited.all()
        ):
            raise ValueError("Expected native affine PD actuators with bounded joint torque")
        for leg, name in enumerate(LEGS[:2]):
            nominal = poses[name]["stages"]
            stages = [
                (np.array(s["pose"]), np.array(s["goal"]), np.array(s["qp_torque_Nm"]), s["ik"])
                for s in nominal
            ]
            outcomes = {}
            for stage in (4, 7):
                pose, _goals, tau, valid = stages[stage]
                if not valid:
                    continue
                kinds = np.full(4, GROUND)
                kinds[leg if stage == 4 else slice(0, 2)] = WALL
                model.actuator_biasprm[:, 0] = 0
                seconds, trace = hold(plant, pose, pose[7:], kinds, 2.3, feedforward=tau)
                outcomes[f"stage_{stage}"] = {
                    "longest_s": seconds,
                    "collision": trace[-1]["pairs"],
                    "mean_wall_load_N": np.mean(
                        [r["force_wall"][:2] for r in trace], axis=0
                    ).tolist(),
                    "peak_total_torque_Nm": float(np.abs([r["torque"] for r in trace]).max()),
                }
            for start in (1, 4):
                if start == 4 and outcomes.get("stage_4", {}).get("longest_s", 0) < 0.3:
                    continue
                model.actuator_biasprm[:, 0] = 0
                phases = continuous(
                    plant, stages, leg, start_stage=start, explicit_feedforward=True
                )
                frames = [frame for phase in phases for frame in phase["rows"]]
                end = phases[-1]
                outcomes[f"from_{start}"] = {
                    "last_stage": end["phase"],
                    "stop": end.get("stop", "completed"),
                    "end_pairs": frames[-1]["pairs"] if frames else [],
                    "peak_wall_load_N": np.max(
                        [r["force_wall"][:2] for r in frames], axis=0
                    ).tolist()
                    if frames
                    else [0, 0],
                    "dual_stable_s": longest(
                        good(r, np.array([WALL, WALL, GROUND, GROUND])) for r in frames
                    )
                    * plant.task.dt,
                }
            results[name] = outcomes
    finally:
        env.close()
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("slope", type=int)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--neutral-hold",
        action="store_true",
        help="Check selected poses with q_des=q and print metrics without rendering",
    )
    mode.add_argument(
        "--torque-feedforward",
        action="store_true",
        help="Replay selected poses and paths with explicit joint torque feedforward",
    )
    args = parser.parse_args()
    if args.neutral_hold:
        replay_without_offset(args)
    elif args.torque_feedforward:
        replay_feedforward(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
