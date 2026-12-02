"""Audit the contact mechanism of a deterministic Stage 1 M1 Tracker."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi
from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_manipulation import WHEELS, BallManipulation
from supermimic.sugarv2.ball_reference import DT, WHEEL_NAMES, index_rows, load_split
from supermimic.sugarv2.ball_tracker_config import checkpoint_gait
from supermimic.sugarv2.ball_train import checkpoint_space, verify_inputs
from supermimic.sugarv2.hierarchical import StagedActor

LEG_ACTIONS = tuple(i for i in range(16) if i not in WHEELS)
MODES = ("policy", "hold_leg_targets", "zero_wheel_targets")


class WheelContactProbe:
    """Reconstruct sensor-free tire contacts from published MuJoCo state and control."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ground = model.geom("terrain").id
        self.wheels = [model.geom(f"robot/{name}_FOOT_LINK_collision").id for name in WHEEL_NAMES]
        self.wheel_v = [int(model.joint(f"robot/{M1_JOINTS[i]}").dofadr[0]) for i in WHEELS]
        self.leg_v = [int(model.joint(f"robot/{M1_JOINTS[i]}").dofadr[0]) for i in LEG_ACTIONS]
        self.jac = np.empty((3, model.nv))

    def read(self, qpos, qvel, control):
        model, data = self.model, self.data
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.ctrl[:] = control
        mujoco.mj_forward(model, data)
        axes = data.geom_xmat[self.wheels].reshape(4, 3, 3)[:, :, 2]
        vertical = np.abs(axes[:, 2])
        radius, half_width = model.geom_size[self.wheels, :2].T
        clearance = data.geom_xpos[self.wheels, 2] - data.geom_xpos[self.ground, 2]
        clearance -= radius * np.sqrt(np.maximum(0.0, 1.0 - vertical**2)) + half_width * vertical
        lateral = axes[:, :2] / np.linalg.norm(axes[:, :2], axis=1, keepdims=True)
        forces = np.zeros(4)
        slip = np.zeros(4)
        for i in range(data.ncon):
            contact = data.contact[i]
            first, second = contact.geom
            wheel = second if first == self.ground else first if second == self.ground else -1
            if wheel not in self.wheels or contact.efc_address < 0:
                continue
            k = self.wheels.index(wheel)
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, wrench)
            load = max(0.0, wrench[0])
            forces[k] += load
            mujoco.mj_jac(model, data, self.jac, None, contact.pos, model.geom_bodyid[wheel])
            material_velocity = self.jac @ data.qvel
            slip[k] += load * abs(material_velocity[:2] @ lateral[k])
        return {
            "contacts": forces > 1.0,
            "clearance": clearance,
            "normal": forces,
            "slip_times_load": float(slip.sum()),
            "slip_per_wheel": np.divide(slip, forces, out=np.zeros(4), where=forces > 1.0),
            "wheel_rates": qvel[self.wheel_v].copy(),
            "leg_rms": float(np.sqrt(np.mean(qvel[self.leg_v] ** 2))),
        }


def summarize(frames):
    contact = np.stack([f["contacts"] for f in frames])
    clearance = np.stack([f["clearance"] for f in frames])
    yaw = np.array([f["yaw"] for f in frames])
    yaw_request = np.array([f["yaw_request"] for f in frames])
    diagonal = np.array([[True, False, False, True], [False, True, True, False]])
    clearance_step = clearance > 0.015
    lifted_diagonal = (
        (clearance_step[:, None, :] == diagonal).all(axis=-1)
        & (contact[:, None, :] == ~diagonal).all(axis=-1)
    ).any(axis=-1)
    slip = np.stack([f["slip_per_wheel"] for f in frames])
    normal_load = sum(float(f["normal"].sum()) for f in frames)
    return {
        "frames": len(frames),
        "actual_four_loaded": float(contact.all(axis=1).mean()),
        "actual_exactly_two_loaded": float((contact.sum(axis=1) == 2).mean()),
        "actual_three_or_four_loaded": float((contact.sum(axis=1) >= 3).mean()),
        "actual_any_wheel_clear_over_15mm": float(clearance_step.any(axis=1).mean()),
        "actual_two_wheels_clear_over_15mm": float((clearance_step.sum(axis=1) >= 2).mean()),
        "actual_confirmed_clearance_diagonal": float(lifted_diagonal.mean()),
        "actual_max_wheel_clearance_m": float(clearance.max()),
        "mean_yaw_abs_rad_s": float(np.abs(yaw).mean()),
        "mean_requested_direction_yaw_rad_s": float((np.sign(yaw_request) * yaw).mean()),
        "mean_wheel_rates_in_requested_direction_rad_s": (
            np.stack([f["wheel_rates"] for f in frames]) * np.sign(yaw_request)[:, None]
        )
        .mean(axis=0)
        .tolist(),
        "mean_abs_lateral_slip_of_loaded_wheel_m_s": float(slip[contact].mean()) if contact.any() else None,
        "mean_leg_rms_rad_s": float(np.mean([f["leg_rms"] for f in frames])),
        "normal_weighted_lateral_slip_m_s": (
            sum(f["slip_times_load"] for f in frames) / normal_load if normal_load else None
        ),
    }


def reference_rows(dataset, names):
    metadata = {r["episode_id"]: r for r in index_rows(dataset)}
    data = {}
    used = ("contact_mask", "wheel_clearance", "lateral_slip_residual", "leg_qd", "base_command_body")
    for name in names:
        with np.load(dataset / metadata[name]["npz_path"], allow_pickle=False) as clip:
            data[name] = {key: clip[key] for key in used}
    return data


def add_reference(stats, frames):
    contact = np.stack([f["reference_contact"] for f in frames])
    slip = np.stack([f["reference_slip"] for f in frames])
    stats.update(
        reference_four_support=float(contact.all(axis=1).mean()),
        reference_exactly_two_support=float((contact.sum(axis=1) == 2).mean()),
        reference_any_wheel_clear_over_15mm=float(
            np.mean([f["reference_clearance"].max() > 0.015 for f in frames])
        ),
        reference_two_wheels_clear_over_15mm=float(
            np.mean([(f["reference_clearance"] > 0.015).sum() >= 2 for f in frames])
        ),
        reference_max_clearance_m=float(max(f["reference_clearance"].max() for f in frames)),
        reference_support_mean_abs_lateral_slip_m_s=float(np.abs(slip[contact]).mean()),
        reference_mean_leg_rms_rad_s=float(np.mean([f["reference_leg_rms"] for f in frames])),
        mean_reward_groups_per_s=np.stack([f["reward_groups"] for f in frames]).mean(axis=0).tolist(),
    )
    return stats


def make_task(refs, scene, xml, commands, metadata, cpus):
    config = metadata["config"]
    return BallManipulation(
        refs,
        scene,
        xml,
        commands,
        (metadata["motor_center"], metadata["motor_scale"]),
        count=len(refs),
        seed=config["seed"],
        cpu_ids=cpus,
        training=False,
        pickup=True,
        stage="tracker",
        clock_mode=config["reference_clock"],
        wait_seconds=config["wait_seconds"],
        assist_hold=False,
    )


@torch.no_grad()
def audit_reference_turns(task, actor, reference):
    env = task.env
    probe = WheelContactProbe(env.sim.mj_model)
    frames = []
    seen = set()
    before_prepare = torch.tensor([ref.events["prepare_start"] for ref in task.refs])
    try:
        env.reset()
        active = torch.ones(len(task.refs), dtype=torch.bool)
        for _ in range(int(task.clock.deadline.max())):
            _, obs, _, cmd, _ = task.observations()
            command = task.commands.physical(cmd).numpy()
            frame_ids = task.clock.progress.long()
            sample = active & (frame_ids < before_prepare) & (torch.from_numpy(command[:, 2]).abs() >= 0.15)
            step_action = actor.tracker(obs, cmd)[0].tanh()
            _, _, term, timeout, info = task.step(step_action, cmd)
            state = task.measure(env)
            for lane in sample.nonzero(as_tuple=True)[0].tolist():
                name = task.refs[lane].episode
                frame = int(frame_ids[lane])
                source = reference[name]
                real = probe.read(
                    env.sim.data.qpos[lane].numpy(), env.sim.data.qvel[lane].numpy(), env.ctrl[lane].numpy()
                )
                real.update(
                    episode=name,
                    yaw=float(state.motion[lane, 2]),
                    yaw_request=float(command[lane, 2]),
                    reference_contact=source["contact_mask"][frame],
                    reference_clearance=source["wheel_clearance"][frame],
                    reference_slip=source["lateral_slip_residual"][frame],
                    reference_leg_rms=float(np.sqrt(np.mean(source["leg_qd"][frame] ** 2))),
                    near_pivot=np.linalg.norm(source["base_command_body"][frame, :2]) <= 0.08,
                    reward_groups=info["reward_groups"][lane].numpy().copy(),
                )
                frames.append(real)
                seen.add(name)
            active &= ~(term | timeout)
            if not active.any():
                break
    finally:
        env.close()
    groups = {
        "all_turn_commands": frames,
        "reference_swing": [f for f in frames if not f["reference_contact"].all()],
        "nominal_near_pivot": [f for f in frames if f["near_pivot"]],
    }
    return {
        "episodes_with_turn_samples": len(seen),
        **{name: add_reference(summarize(items), items) for name, items in groups.items() if items},
        "per_episode": {
            name: add_reference(summarize(group), group)
            for name in sorted(seen)
            if (group := [f for f in frames if f["episode"] == name])
        },
    }


@torch.no_grad()
def audit_constant_yaw(refs, scene, xml, commands, actor, metadata, cpus):
    selected = [ref for ref in refs if ref.episode in ("ep_000", "ep_075", "ep_124")]
    if not selected:
        raise ValueError("The constant-yaw audit expects the three documented validation scenes")
    lanes = [(mode, sign, ref) for mode in MODES for sign in (-1, 1) for ref in selected]
    task = make_task([ref for _, _, ref in lanes], scene, xml, commands, metadata, cpus)
    env = task.env
    probe = WheelContactProbe(env.sim.mj_model)
    records = {mode: [] for mode in MODES}
    try:
        env.reset()
        starting_yaw = heading_yaw(task.measure(env).quat)
        leg_targets = env.action_manager.action[:, LEG_ACTIONS].clone()
        original = [i for i, (mode, _, _) in enumerate(lanes) if mode == "policy"]
        start_qpos = env.sim.data.qpos[original].numpy().copy()
        start_qvel = env.sim.data.qvel[original].numpy().copy()
        leg_actuators = [env.actuators[i] for i in LEG_ACTIONS]
        wheel_actuators = [env.actuators[i] for i in WHEELS]
        target_rows = leg_targets[original]
        leg_targets_physical = (
            (env.center[list(LEG_ACTIONS)] + env.scale[list(LEG_ACTIONS)] * target_rows)
            .clamp(env.lower[list(LEG_ACTIONS)], env.upper[list(LEG_ACTIONS)])
            .numpy()
        )
        controls = []
        physical = torch.tensor(np.stack([ref.command[0] for _, _, ref in lanes]), dtype=torch.float32)
        physical[:, :2] = 0.0
        physical[:, 2] = torch.tensor([sign * 0.28 for _, sign, _ in lanes])
        command = commands.project(commands.normalize(physical))
        active = torch.ones(len(lanes), dtype=torch.bool)
        for tick in range(200):
            _, obs, *_ = task.observations()
            action = actor.tracker(obs, command)[0].tanh()
            for lane, (mode, _, _) in enumerate(lanes):
                if mode == "hold_leg_targets":
                    action[lane, LEG_ACTIONS] = leg_targets[lane]
                elif mode == "zero_wheel_targets":
                    action[lane, WHEELS] = 0.0
            _, _, term, timeout, _ = task.step(action, command)
            state = task.measure(env)
            controls.append(env.ctrl[original].numpy().copy())
            if tick >= 25:
                for i in active.nonzero(as_tuple=True)[0].tolist():
                    mode, sign, ref = lanes[i]
                    sample = probe.read(
                        env.sim.data.qpos[i].numpy(), env.sim.data.qvel[i].numpy(), env.ctrl[i].numpy()
                    )
                    sample.update(
                        episode=ref.episode, yaw=float(state.motion[i, 2]), yaw_request=sign * 0.28
                    )
                    records[mode].append(sample)
            active &= ~(term | timeout)
        yaw_change = wrap_to_pi(heading_yaw(task.measure(env).quat) - starting_yaw)
        closed_loop = {
            mode: {
                **summarize(records[mode]),
                "signed_yaw_change_rad": [
                    {
                        "episode": ref.episode,
                        "direction": sign,
                        "radians": float(sign * yaw_change[i]),
                        "finished_4s": bool(active[i]),
                    }
                    for i, (mode_i, sign, ref) in enumerate(lanes)
                    if mode == mode_i
                ],
            }
            for mode in MODES
        }
    finally:
        env.close()
    return {
        "closed_loop": closed_loop,
        "matched_control_replay": audit_control_replay(
            xml,
            np.stack(controls),
            start_qpos,
            start_qvel,
            [lanes[i] for i in original],
            leg_actuators,
            wheel_actuators,
            leg_targets_physical,
        ),
    }


def audit_control_replay(xml, controls, qpos, qvel, lanes, leg_ids, wheel_ids, leg_targets):
    """Execute the same recorded controls with independent interventions."""
    result = {}
    for mode in ("original_controls", "hold_leg_targets", "passive_wheels"):
        model = mujoco.MjModel.from_xml_path(str(xml))
        if mode == "passive_wheels":
            model.actuator_gainprm[wheel_ids] = 0.0
            model.actuator_biasprm[wheel_ids] = 0.0
        probe = WheelContactProbe(model)
        physics = mujoco.MjData(model)
        frames, yaw_changes = [], []
        peak_wheel_torque = 0.0
        for i, (_, sign, ref) in enumerate(lanes):
            mujoco.mj_resetData(model, physics)
            physics.qpos[:] = qpos[i]
            physics.qvel[:] = qvel[i]
            mujoco.mj_forward(model, physics)
            start = heading_yaw(torch.from_numpy(qpos[i : i + 1, 3:7]))
            for step, control in enumerate(controls[:, i]):
                physics.ctrl[:] = control
                if mode == "hold_leg_targets":
                    physics.ctrl[leg_ids] = leg_targets[i]
                mujoco.mj_step(model, physics, nstep=round(DT / model.opt.timestep))
                peak_wheel_torque = max(
                    peak_wheel_torque, float(np.abs(physics.actuator_force[wheel_ids]).max())
                )
                if step >= 25:
                    sample = probe.read(physics.qpos, physics.qvel, physics.ctrl)
                    world_omega = np.empty(3)
                    mujoco.mju_rotVecQuat(world_omega, physics.qvel[3:6], physics.qpos[3:7])
                    sample.update(yaw=float(world_omega[2]), yaw_request=sign * 0.28)
                    frames.append(sample)
            end = heading_yaw(torch.from_numpy(physics.qpos[None, 3:7]))
            yaw_changes.append(
                {
                    "episode": ref.episode,
                    "direction": sign,
                    "radians": float(sign * wrap_to_pi(end - start)),
                }
            )
        result[mode] = {
            **summarize(frames),
            "peak_abs_wheel_motor_torque_nm": peak_wheel_torque,
            "signed_yaw_change_rad": yaw_changes,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    metadata = saved["metadata"]
    if metadata.get("stage") != "tracker":
        raise ValueError("This audit expects a Stage 1 Tracker checkpoint")
    if checkpoint_gait(metadata):
        raise ValueError("The historical constant-yaw audit requires an absolute-jaw Tracker without gait inputs")
    verify_inputs(metadata, args.dataset, args.scene)
    refs, scene, _ = load_split(args.dataset, "validation")
    reference = reference_rows(args.dataset, {ref.episode for ref in refs})
    commands = checkpoint_space(saved)
    actor = StagedActor(commands, metadata["config"]["latent_dim"], "tracker").eval()
    actor.load_state_dict(saved["actor"])
    cpus = metadata["config"]["cpu_ids"]
    task = make_task(refs, scene, args.scene, commands, metadata, cpus)
    model = task.env.sim.mj_model
    geometry = {
        "wheel_radius_m": float(model.geom("robot/FAR_FOOT_LINK_collision").size[0]),
        "plane_friction": model.geom("terrain").friction.tolist(),
        "wheel_friction": model.geom("robot/FAR_FOOT_LINK_collision").friction.tolist(),
        "contact_dimension": int(model.geom("terrain").condim[0]),
        "solver_step_s": model.opt.timestep,
        "control_step_s": DT,
    }
    result = {
        "checkpoint_training_commit": metadata["commit"],
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "iteration": saved["iteration"],
        "geometry": geometry,
        "reference_turns": audit_reference_turns(task, actor, reference),
        "constant_yaw": audit_constant_yaw(refs, scene, args.scene, commands, actor, metadata, cpus),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({k: v for k, v in result["reference_turns"].items() if k != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
