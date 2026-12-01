"""Refine V3 wheel-leg references in CPU MuJoCo and export eligible PSPI resets."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene
import torch

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.contact_gait import (
    DiagonalTransitions, WHEELS, diagonal_support, gait_command, gait_progress,
)
from supermimic.sugarv2.prior_wbc import configure, load_prior
from supermimic.sugarv2.sampled_wbc import base_twist, environment_config
from supermimic.sugarv2.student import file_sha256


def wheel_loads(model, state, wheel_index, ground):
    wrench = np.zeros(6)
    loads = np.zeros(4)
    for i, contact in enumerate(state.contact):
        if ground not in contact.geom:
            continue
        other = contact.geom[1] if contact.geom[0] == ground else contact.geom[0]
        wheel = wheel_index.get(int(model.geom_bodyid[other]))
        if wheel is not None:
            mujoco.mj_contactForce(model, state, i, wrench)
            loads[wheel] += abs(contact.frame.reshape(3, 3)[:, 2] @ wrench[:3])
    return loads


def motor_targets(model, state, root, joints, velocity, support, qadr, dof, motors, bodies, geoms):
    targets = joints.copy()
    targets[:, 3:16:4] = velocity[:, 3:16:4]
    jacobian = np.empty((3, model.nv))
    kp = model.actuator_gainprm[motors, 0]
    kd = -model.actuator_biasprm[motors, 2]
    legs = np.arange(16).reshape(4, 4)[:, :3]
    weight = model.body_mass.sum() * -model.opt.gravity[2]
    base = model.body("robot/BASE_LINK").id
    for frame, loaded in enumerate(support):
        state.qpos[:7] = root[frame, :7]
        state.qvel[:6] = root[frame, 7:]
        state.qpos[qadr] = joints[frame]
        state.qvel[dof] = velocity[frame]
        mujoco.mj_forward(model, state)
        center = state.geom_xpos[geoms]
        axis = state.geom_xmat[geoms].reshape(4, 3, 3)[:, :, 2]
        down = axis[:, 2:3] * axis - np.eye(3)[2]
        down /= np.linalg.norm(down, axis=1, keepdims=True)
        size = model.geom_size[geoms]
        point = center + size[:, :1] * down - size[:, 1:2] * np.sign(axis[:, 2:3]) * axis
        moment_arm = point[loaded, :2] - state.subtree_com[base, :2]
        shares = np.linalg.lstsq(np.vstack((moment_arm.T, np.ones(loaded.sum()))),
                                 (0., 0., 1.), rcond=None)[0].clip(0., 1.)
        load = np.zeros(4)
        load[loaded] = shares * weight / shares.sum()
        for wheel, leg in enumerate(legs):
            cols = dof[leg]
            mujoco.mj_jac(model, state, jacobian, None, point[wheel], bodies[wheel])
            torque = state.qfrc_bias[cols] - jacobian[2, cols] * load[wheel]
            offset = (torque + kd[leg] * velocity[frame, leg]) / kp[leg]
            targets[frame, leg] += offset.clip(-.22, .22)
            if not loaded[wheel]:
                mujoco.mj_jacBody(model, state, jacobian, None, bodies[wheel])
                jac = jacobian[:, cols]
                targets[frame, leg] += jac.T @ np.linalg.solve(
                    jac @ jac.T + np.eye(3) * .02**2, (0., 0., .025),
                )
    return targets


def build(prior_file, out):
    prior, spec, manifest = load_prior(prior_file, "cpu", reference_resets=True)
    cfg = environment_config(1, seed=42)
    configure(cfg, spec)
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    state = mujoco.MjData(model)
    refs = mujoco.MjData(model)
    joint = np.array([model.joint(f"robot/{name}").id for name in M1_JOINTS])
    qadr, dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    motors = np.array([np.flatnonzero(model.actuator_trnid[:, 0] == j).item() for j in joint])
    bodies = np.array([model.body(f"robot/{wheel}_FOOT_LINK").id for wheel in WHEELS])
    geoms = np.array([model.geom(f"robot/{wheel}_FOOT_LINK_collision").id for wheel in WHEELS])
    wheel_index = {body: index for index, body in enumerate(bodies)}
    ground = model.geom("terrain").id
    scales = np.asarray(cfg.actions["mixed"].action_scales)
    default = np.array(spec.default_joint_pos)
    wheel_joints = np.arange(3, 16, 4)
    default[wheel_joints] = 0.
    lower, upper = default - scales, default + scales
    positional = model.jnt_limited[joint].astype(bool)
    lower[positional] = np.maximum(lower[positional], model.jnt_range[joint[positional], 0])
    upper[positional] = np.minimum(upper[positional], model.jnt_range[joint[positional], 1])
    active = gait_command(prior["twist"])
    quat = prior["root_quat_w"]
    root = torch.cat((prior["root_pos_w"], quat, prior["root_lin_vel_w"],
                      quat_apply_inverse(quat, prior["root_ang_vel_w"])), -1).numpy()
    selected, details = [], []
    qpos, qvel, contacts = [prior[key].numpy() for key in ("joint_pos", "joint_vel", "contact_mask")]
    for clip in (active.sum(dim=1) > 40).nonzero(as_tuple=True)[0].tolist():
        commands = prior["twist"][clip]
        targets = motor_targets(model, refs, root[clip], qpos[clip], qvel[clip], contacts[clip],
                                qadr, dof, motors, bodies, geoms).clip(lower, upper)
        mujoco.mj_resetData(model, state)
        state.qpos[:7] = root[clip, 0, :7]
        state.qvel[:6] = root[clip, 0, 7:]
        state.qpos[qadr], state.qvel[dof] = qpos[clip, 0], qvel[clip, 0]
        records, loads = [], []
        for target in targets:
            state.ctrl[motors] = target
            mujoco.mj_step(model, state, nstep=cfg.decimation)
            if not np.isfinite(state.qpos).all() or state.qpos[2] < .27:
                break
            angular = np.empty(3)
            mujoco.mju_rotVecQuat(angular, state.qvel[3:6], state.qpos[3:7])
            records.append(np.r_[state.qpos[:7], state.qvel[:3], angular, state.qpos[qadr], state.qvel[dof]])
            loads.append(wheel_loads(model, state, wheel_index, ground))
        if len(records) != len(targets):
            details.append(dict(clip=clip, states=0, reason="rollout_did_not_finish"))
            continue
        records = torch.as_tensor(np.stack(records), dtype=torch.float32)
        tilt = torch.acos((1. - 2. * records[:, 4:6].square().sum(1)).clamp(-1., 1.))
        if float(tilt.max()) > .60:
            details.append(dict(clip=clip, states=0, reason="tilt"))
            continue
        actual = base_twist(records[:, 3:7], records[:, 7:10], records[:, 10:13])
        _, supported = diagonal_support(torch.from_numpy(np.stack(loads)))
        transitions = DiagonalTransitions(1, "cpu", .02)
        stable = torch.zeros(len(records), dtype=torch.bool)
        switches = 0
        for i in range(len(records)):
            stance, swap = transitions.update(supported[i:i+1], active[clip, i:i+1])
            stable[i] = stance[0]
            switches += int(swap[0])
        sign_progress = gait_progress(commands, actual)
        correct_motion = ((commands - actual).abs() < commands.new_tensor((.12, .065, .15))).all(1)
        safe = stable & (sign_progress >= .40) & correct_motion & (tilt < .30) & (records[:, 2] > .36)
        frames = safe.nonzero(as_tuple=True)[0][::5]
        if switches < 2 or len(frames) == 0:
            details.append(dict(clip=clip, states=0, confirmed_swaps=switches, reason="support_or_tracking"))
            continue
        rows = torch.cat((records[frames], commands[frames]), -1)
        rows[:, :2] = 0.
        selected.append(rows.numpy())
        details.append(dict(clip=clip, states=len(rows), confirmed_swaps=switches))
    if not selected:
        raise ValueError("No physics-refined states met the wheel load and velocity criteria")
    states = np.concatenate(selected)
    out.mkdir(parents=True, exist_ok=False)
    file = out / "states.npz"
    np.savez_compressed(file, states=states)
    summary = dict(prior_sha256=manifest["references_sha256"], pool_sha256=file_sha256(file),
                   states=len(states), qualified_clips=len(selected), attempted_clips=len(details),
                   external_assistance=False, simulated_on="cpu_mujoco", clips=details)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(args.prior, args.output_dir)


if __name__ == "__main__":
    main()
