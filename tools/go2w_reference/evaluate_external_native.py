"""Record fixed Go2W trials using the pinned author's unmodified MuJoCo player."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

EXTERNAL_SHA = "94636af2718b60d6d4202e2655b4fd1533a6df8c"


def trial(native, policy, output, name, command, seconds, terrain):
    args = SimpleNamespace(robot="go2w", map=terrain, gui=False, terrain_xml=None, output_dir=output)
    scene, _, _ = native.build_scene(args)
    model = mujoco.MjModel.from_xml_path(str(scene))
    player = native.Player(model, policy, native.SPAWNS[terrain])
    observations, actions, velocities, poses = [], [], [], []
    build = player.obs.build
    widths = (3, 3, 3, 2, 12, 12, 4, 16)

    def capture(**kwargs):
        value = build(**kwargs)[0]
        for term, block in zip(player.obs.names, np.split(value, np.cumsum(widths)[:-1] * native.HISTORY)):
            frames = block.reshape(native.HISTORY, -1)
            if not observations:
                np.testing.assert_array_equal(frames, np.broadcast_to(frames[-1], frames.shape))
            elif term in ("wheel_vel", "action", "command"):
                index = player.obs.names.index(term)
                old = np.split(observations[-1], np.cumsum(widths)[:-1] * native.HISTORY)[index]
                np.testing.assert_array_equal(frames[:-1], old.reshape(frames.shape)[1:])
                np.testing.assert_array_equal(frames[-1], np.asarray(kwargs[term], dtype=np.float32))
        observations.append(value.copy())
        return value[None]

    player.obs.build = capture
    contact_steps = 0
    wheel_geom_ids = {model.geom(n).id for n in native.WHEEL_GEOMS}
    stair_top = set()
    stair_exit_s = None
    wheel_bodies = [model.geom_bodyid[i] for i in wheel_geom_ids]
    for _ in range(round(seconds / native.POLICY_DT)):
        player.step(np.asarray(command, np.float32))
        if not player.finite():
            raise FloatingPointError(f"Non-finite physics in {name}")
        linear = native.inverse_rotate(player.data.qpos[3:7], player.data.qvel[:3])
        velocities.append((*linear[:2], player.data.qvel[5]))
        actions.append(player.last_action.copy())
        poses.append(player.data.qpos[:7].copy())
        hit = False
        for contact in player.data.contact:
            if (contact.geom1 in wheel_geom_ids or contact.geom2 in wheel_geom_ids):
                x, _, z = contact.pos
                if 3.0 < x < 9.0 and z > .12:
                    hit = True
                    stair_top.add(round(float(z), 1))
        contact_steps += hit
        if terrain == "all_terrain" and stair_exit_s is None and np.min(player.data.xpos[wheel_bodies, 0]) > 9.:
            stair_exit_s = player.steps * native.POLICY_DT
    velocities = np.asarray(velocities)
    poses = np.asarray(poses)
    actual = velocities[round(2. / native.POLICY_DT):]
    return {
        "case": name, "terrain": terrain, "command": command, "seconds": seconds,
        "mean_after_2s": actual.mean(0).tolist(),
        "rmse_after_2s": np.sqrt(np.mean((actual - command) ** 2, axis=0)).tolist(),
        "final_pose": poses[-1].tolist(), "minimum_base_z": float(poses[:, 2].min()),
        "max_abs_raw_action": float(np.max(np.abs(actions))),
        "stair_support_steps": contact_steps, "stair_contact_heights_m": sorted(stair_top),
        "stair_region_exit_s": stair_exit_s,
    }, dict(obs=observations, action=actions, velocity=velocities, pose=poses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-reference", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", str(args.external_reference), "rev-parse", "HEAD"], text=True).strip()
    if revision != EXTERNAL_SHA:
        parser.error(f"Expected external source {EXTERNAL_SHA}, got {revision}")
    sys.path.insert(0, str(args.external_reference.resolve()))
    from sim2sim.go2w import player as native

    args.output_dir.mkdir(parents=True)
    cases = (
        ("stand", (0., 0., 0.), 10., "flat"),
        ("forward", (.3, 0., 0.), 10., "flat"),
        ("reverse", (-.2, 0., 0.), 10., "flat"),
        ("lateral", (0., .2, 0.), 10., "flat"),
        ("yaw", (0., 0., .5), 10., "flat"),
        ("stairs_20cm", (.5, 0., 0.), 26., "all_terrain"),
    )
    results, traces = [], {}
    for name, command, seconds, terrain in cases:
        row, trace = trial(native, args.policy, args.output_dir, name, command, seconds, terrain)
        print(row, flush=True)
        results.append(row)
        traces.update({f"{name}_{key}": value for key, value in trace.items()})
    manifest = {"source": EXTERNAL_SHA, "physics_dt_s": native.PHYSICS_DT, "controller_dt_s": native.POLICY_DT,
                "mujoco": mujoco.__version__, "results": results}
    (args.output_dir / "summary.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(args.output_dir / "traces.npz", **traces)


if __name__ == "__main__":
    main()
