#!/usr/bin/env python3
"""Render exact replay poses and compare M1 wheel support around grasp_end."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_task import JAW_NAMES
from supermimic.sugarv2.dynamic_wheels import LEG_INDICES

DT = .02
WHEELS = ("FAR", "FBL", "RAR", "RBL")
LEG_Q = np.asarray(LEG_INDICES).reshape(4, 3) + 13
SEEDS = (91301, 91403)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def close_steps(trace):
    matches = trace["tracking_alive"] & (trace["reference_frame"] == trace["tracking_events"][..., 1])
    return np.where(matches.any(0), matches.argmax(0), -1)


def metrics(trace, close, mask):
    if not mask.any():
        return dict(samples=0, scene_count=0)
    state, ref = trace["tracking_state"], trace["reference_state"]
    feet, target = trace["wheel_position_base_m"][mask], trace["reference_wheel_position_base_m"][mask]
    active = state[mask]
    contacts = trace["wheel_ground_contact"][mask]
    angles = Rotation.from_quat(active[:, 3:7], scalar_first=True).as_euler("xyz", degrees=True)
    angles_ref = Rotation.from_quat(ref[mask][:, 3:7], scalar_first=True).as_euler("xyz", degrees=True)
    angle_error = (angles - angles_ref + 180.) % 360. - 180.
    origins = state[close, np.arange(len(close)), :2]
    drift = np.linalg.norm((state[..., :2] - origins[None])[mask], axis=-1)
    xyz_error = feet - target
    joint_error = np.rad2deg((state[..., LEG_Q] - ref[..., LEG_Q])[mask])
    return dict(samples=int(mask.sum()), scene_count=int(mask.any(0).sum()),
                base_height_m=float(active[:, 2].mean()),
                reference_base_height_m=float(ref[mask][:, 2].mean()),
                base_height_rmse_m=float(np.sqrt(((active[:, 2] - ref[mask][:, 2])**2).mean())),
                base_roll_rms_deg=float(np.sqrt((angles[:, 0]**2).mean())),
                base_pitch_rms_deg=float(np.sqrt((angles[:, 1]**2).mean())),
                reference_roll_rms_deg=float(np.sqrt((angles_ref[:, 0]**2).mean())),
                reference_pitch_rms_deg=float(np.sqrt((angles_ref[:, 1]**2).mean())),
                base_roll_tracking_rmse_deg=float(np.sqrt((angle_error[:, 0]**2).mean())),
                base_pitch_tracking_rmse_deg=float(np.sqrt((angle_error[:, 1]**2).mean())),
                base_xy_drift_mean_m=float(drift.mean()),
                base_xy_drift_p95_m=float(np.quantile(drift, .95)),
                base_xy_tracking_rmse_m=float(np.sqrt(((active[:, :2] - ref[mask][:, :2])**2).sum(-1).mean())),
                wheel_rmse_m=float(np.sqrt((xyz_error**2).sum(-1).mean())),
                wheel_rmse_m_by_leg=np.sqrt((xyz_error**2).sum(-1).mean(0)).tolist(),
                wheel_rmse_m_by_axis=np.sqrt((xyz_error**2).mean((0, 1))).tolist(),
                base_wheel_actual_xyz_mean_m=feet.mean(0).tolist(),
                base_wheel_reference_xyz_mean_m=target.mean(0).tolist(),
                joints_actual_mean_deg=np.rad2deg(active[:, LEG_Q]).mean(0).tolist(),
                joints_reference_mean_deg=np.rad2deg(ref[mask][:, LEG_Q]).mean(0).tolist(),
                joint_rmse_deg=np.sqrt((joint_error**2).mean(0)).tolist(),
                all_four_contact_fraction=float(contacts.all(-1).mean()),
                ground_contact_fraction_by_leg=contacts.mean(0).tolist(),
                at_most_two_contact_fraction=float((contacts.sum(-1) <= 2).mean()))


def compare(before, after, late_wait_start=125):
    np.testing.assert_array_equal(before["reference_ids"], after["reference_ids"])
    a, b = close_steps(before), close_steps(after)
    result = dict(wheel_order=WHEELS, joint_order=("ABAD", "HIP", "KNEE"), control_dt_s=DT)
    for name, (start, stop) in (("closing", (-18, 0)), ("first_second_after_close", (1, 50))):
        offsets = np.arange(start, stop + 1)[:, None]
        cols = np.arange(len(a))
        times = [a + offsets, b + offsets]
        common = np.ones_like(times[0], dtype=bool)
        for trace, close, t in zip((before, after), (a, b), times, strict=True):
            alive = trace["tracking_alive"]
            common &= (close >= 0) & (t >= 0) & (t < len(alive)) & alive[t.clip(0, len(alive) - 1), cols]
        masks = []
        for trace, t in zip((before, after), times, strict=True):
            mask = np.zeros_like(trace["tracking_alive"])
            mask[t[common], np.broadcast_to(cols, common.shape)[common]] = True
            masks.append(mask)
        sets = [metrics(t, f, m) for t, f, m in zip((before, after), (a, b), masks, strict=True)]
        result[name] = dict(before=sets[0], after=sets[1])
    # This interval has no old-policy counterpart, as the old episodes have ended.
    offset = np.arange(len(after["tracking_alive"]))[:, None] - b
    late = after["tracking_alive"] & after["grasp_clock_frozen"] & (after["tracking_task"] == 0) & (offset >= late_wait_start)
    result["after_only_final_half_second"] = metrics(after, b, late)
    return result


def screenshot(renderer, model, data, cam, option, qpos):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam, scene_option=option)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    return renderer.render()


def plot_stance(result, output):
    phase = result["first_second_after_close"]
    fig, (plan, error) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    order = [0, 1, 3, 2, 0]
    poses = (
        ("Reference", phase["after"]["base_wheel_reference_xyz_mean_m"], "#56616e", "--"),
        ("210 min", phase["before"]["base_wheel_actual_xyz_mean_m"], "#a95426", "-"),
        ("270 min", phase["after"]["base_wheel_actual_xyz_mean_m"], "#17678a", "-"),
    )
    for label, xyz, color, style in poses:
        xy = np.asarray(xyz)[:, :2] * 100
        plan.plot(*xy[order].T, color=color, linestyle=style, marker="o", markersize=4, label=label)
    for label, (x, y, _) in zip(WHEELS, poses[-1][1], strict=True):
        plan.annotate(label, (x * 100, y * 100), xytext=(0, -10 if y > 0 else 7),
                      textcoords="offset points", ha="center", fontsize=8)
    plan.set(xlabel="Base forward [cm]", ylabel="Base left [cm]", aspect="equal", title="Mean wheel positions")
    plan.set_ylim(-38, 35)
    plan.legend(frameon=False, fontsize=8, loc="center")
    for i, (label, _, color, _) in enumerate(poses[1:]):
        delta = -.18 + i * .36
        error.bar(np.arange(4) + delta, np.array(phase[("before", "after")[i]]["wheel_rmse_m_by_leg"]) * 100,
                  width=.36, color=color, label=label)
    error.set(xticks=np.arange(4), xticklabels=WHEELS, ylabel="3D wheel position RMSE [cm]",
              title="Deviation from corresponding reference")
    for axis in (plan, error):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#eaedf0", linewidth=.7)
    fig.suptitle("First second after grasp_end · 20 paired scenes")
    fig.savefig(output / "stance_geometry.png", dpi=152)
    plt.close(fig)


def render_sheet(before, after, seed, ref_case, replay, output):
    old, new = (load(replay / f"{label}_{seed}.npz") for label in ("before", "after"))
    ref_id = str(new["reference_id"])
    assert old["reference_id"] == ref_id
    column = before["reference_ids"].tolist().index(ref_id)
    diffs = []
    for clip, trace in ((old, before), (new, after)):
        alive = trace["tracking_alive"][:, column]
        np.testing.assert_array_equal(clip["reference_frame"], trace["reference_frame"][alive, column])
        np.testing.assert_array_equal(clip["wheel_ground_contact"], trace["wheel_ground_contact"][alive, column])
        delta = clip["tracking_state"] - trace["tracking_state"][alive, column]
        diffs.append(dict(root_position_max_abs_m=float(np.abs(delta[:, :3]).max()),
                          leg_joint_max_abs_rad=float(np.abs(delta[:, LEG_Q]).max())))
        assert max(diffs[-1].values()) < 1e-3
    t_old, t_new = (int(np.flatnonzero(t["reference_frame"] == t["tracking_events"][0, 1])[0]) for t in (old, new))
    model = mujoco.MjModel.from_xml_path(str(replay / f"after_{seed}.xml"))
    data = mujoco.MjData(model)
    joint_ids = [model.joint(f"robot/{name}").qposadr.item() for name in (*M1_JOINTS, *JAW_NAMES)]
    obj = model.joint(f"ball_{ref_case['scene']['task_order'][0]}").qposadr.item()
    anchor = new["reference_state"][t_new]
    yaw = Rotation.from_quat(anchor[3:7], scalar_first=True).as_euler("ZYX", degrees=True)[0]
    facing = np.deg2rad(yaw)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = anchor[:3] + [.11 * np.cos(facing), .11 * np.sin(facing), -.10]
    camera.azimuth, camera.elevation, camera.distance = yaw + (125 if seed == 91301 else -110), -34, 1.63
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    offsets = (0, 40, 125) if seed == 91301 else (0, 40)
    fig, axes = plt.subplots(len(offsets), 3, figsize=(12, 2.85 * len(offsets)), layout="constrained")
    rows = []
    with mujoco.Renderer(model, height=400, width=650) as renderer:
        for row, offset in enumerate(offsets):
            u, v = t_old + offset, t_new + offset
            base = new["qpos"][v + 1].copy()
            ref = new["reference_state"][v]
            base[:7] = ref[:7]
            base[joint_ids] = ref[13:37]
            base[obj:obj + 3] = ref[68:71]
            columns = [("Reference", base, int(new["reference_frame"][v]), "")]
            for title, index, clip in (("210 min", u, old), ("270 min", v, new)):
                if index + 1 < len(clip["qpos"]):
                    contacts = int(clip["wheel_ground_contact"][index].sum())
                    phase = ", clock frozen" if clip["grasp_clock_frozen"][index] else ""
                    columns.append((title, clip["qpos"][index + 1], int(clip["reference_frame"][index]),
                                    f" · {contacts}/4 wheels in contact{phase}"))
                else:
                    columns.append((title, None, None, ""))
            for col, (label, pose, frame, note) in enumerate(columns):
                ax = axes[row, col]
                ax.set_axis_off()
                if pose is None:
                    ax.text(.5, .5, "Episode already ended", ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(label, fontsize=10)
                    continue
                ax.imshow(screenshot(renderer, model, data, camera, option, pose))
                ax.set_title(f"{label} · frame {frame}{note}", fontsize=9)
            axes[row, 0].text(.03, .10, f"+{DT * offset:.2f} s", color="white", fontsize=10,
                              transform=axes[row, 0].transAxes, bbox=dict(facecolor="#1b2634", edgecolor="none", alpha=.8))
            rows.append(dict(seconds_after_grasp_end=offset * DT, reference_frames=[c[2] for c in columns],
                             before_control_step=u + 1 if columns[1][2] is not None else None, after_control_step=v + 1))
    fig.suptitle(f"M1 first grasp · {len(ref_case['scene']['balls'])} balls · seed {seed}", fontsize=14)
    fig.savefig(output / f"grasp_posture_{seed}.jpg", dpi=142, pil_kwargs={"quality": 93})
    plt.close(fig)
    return dict(seed=seed, reference=ref_id, replay_parity=diffs, captures=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation-dir", "replay-dir", "bank-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    before, after = (load(args.evaluation_dir / f"{label}.npz") for label in ("before", "after"))
    rows = json.loads((args.evaluation_dir / "after.json").read_text())["episodes"]
    args.output.mkdir(parents=True, exist_ok=True)
    result = compare(before, after)
    plot_stance(result, args.output)
    result["captures"] = []
    for seed in SEEDS:
        scene = next(row for row in rows if row["seed"] == seed)
        record = args.bank_root / f"eval_{scene['ball_count']}" / scene["reference"] / "record.json"
        result["captures"].append(render_sheet(before, after, seed, json.loads(record.read_text()),
                                               args.replay_dir, args.output))
    (args.output / "posture_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
