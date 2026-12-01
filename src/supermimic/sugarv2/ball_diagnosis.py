"""Measure unassisted finger contact at alignment, lift and historical policy states."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.robots.spec import M1_JOINTS
from supermimic.sugarv2.ball_reference import DT, load_split
from supermimic.sugarv2.ball_task import (
    JAW_LINKS,
    JAW_NAMES,
    JAW_TRAVEL,
    unilab_environment_factory,
)
from supermimic.sugarv2.ball_teacher import (
    Teacher,
    TeacherTask,
    motor_envelope,
    reference_motor_targets,
    reference_split,
    teacher_action,
)
from supermimic.sugarv2.control import TCP_BODY, TCP_OFFSET


class Probe:
    def __init__(self, scene):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        model = self.model
        if model.neq:
            raise ValueError("The diagnostic requires the unassisted scene")
        self.tool = model.body(f"robot/{TCP_BODY}").id
        self.ball = model.body("ball/ball").id
        self.sphere = model.geom("ball/sphere").id
        self.pads = [model.geom(f"robot/{link}_pad").id for link in JAW_LINKS]
        joints = [model.joint(f"robot/{name}").id for name in M1_JOINTS + JAW_NAMES]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.motors = [
            np.flatnonzero(model.actuator_trnid[:, 0] == joint).item() for joint in joints
        ]
        self.steps = round(DT / model.opt.timestep)

    def local_ball(self, state):
        rotation = state.xmat[self.tool].reshape(3, 3)
        return rotation.T @ (state.xpos[self.ball] - state.xpos[self.tool]) - TCP_OFFSET

    def contacts(self, state):
        result = np.zeros(2, dtype=bool)
        normal = np.zeros(2)
        for index in range(state.ncon):
            geoms = set(state.contact[index].geom)
            if self.sphere not in geoms:
                continue
            for i, pad in enumerate(self.pads):
                if pad in geoms:
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(self.model, state, index, wrench)
                    result[i] = True
                    normal[i] += wrench[0]
        return result, normal

    def sample(self, state, previous):
        physical = self.local_ball(state)
        contact, normal = self.contacts(state)
        return {
            "contact": contact,
            "normal_n": normal,
            "local_ball_m": physical,
            "slip_m_s": (physical - previous) / DT,
            "jaw_m": state.qpos[self.q[-2:]].copy(),
            "jaw_target_m": state.ctrl[self.motors[-2:]].copy(),
            "ball_height_m": state.xpos[self.ball, 2],
            "base_height_m": state.qpos[2],
        }

    def run(self, state, controls):
        records = []
        mujoco.mj_forward(self.model, state)
        local = self.local_ball(state)
        for control in controls:
            state.ctrl[self.motors] = control
            mujoco.mj_step(self.model, state, nstep=self.steps)
            # Refresh kinematics and contact forces at the published qpos/qvel.
            mujoco.mj_forward(self.model, state)
            row = self.sample(state, local)
            local = row["local_ball_m"]
            records.append(row)
        return {key: np.stack([row[key] for row in records]) for key in records[0]}

    def reference_control(self, reference, envelope):
        center, scale = map(np.asarray, envelope)
        normalized = reference_motor_targets(self.model, [reference], center, scale)[0]
        joint = center + normalized[:, :22] * scale
        jaw = (normalized[:, 22:] + 1.0) * (JAW_TRAVEL / 2.0)
        return np.column_stack((joint, jaw, jaw))

    def aligned(self, reference, frame, moving):
        model = self.model
        data = mujoco.MjData(model)
        data.qpos[:7] = reference.root[frame, :7]
        data.qpos[self.q] = reference.joints[frame]
        if moving:
            data.qvel[:3] = reference.root[frame, 7:10]
            rotated = data.qpos[3:7].copy()
            rotated[1:] *= -1
            mujoco.mju_rotVecQuat(data.qvel[3:6], reference.root[frame, 10:13].copy(), rotated)
            data.qvel[self.v] = reference.velocities[frame]
        # Place the ball once at reset, centered between the pads at floor height.
        mujoco.mj_forward(model, data)
        rotation = data.xmat[self.tool].reshape(3, 3)
        start = data.xpos[self.tool] + rotation @ TCP_OFFSET
        start[2] = model.geom_size[self.sphere, 0]
        address = model.jnt_qposadr[model.body_jntadr[self.ball]]
        data.qpos[address : address + 3] = start
        return data


def summarize(trace, radius):
    dual = trace["contact"].all(-1)
    airborne = trace["ball_height_m"] > radius + 0.028
    edges = np.flatnonzero(np.diff(np.r_[False, dual, False].astype(int)))
    airborne_edges = np.flatnonzero(np.diff(np.r_[False, dual & airborne, False].astype(int)))
    return {
        "duration_s": len(dual) * DT,
        "dual_contact_intervals_s": (edges * DT).reshape(-1, 2).tolist(),
        "longest_dual_contact_s": float(
            max(np.diff(edges.reshape(-1, 2), axis=1).flatten(), default=0) * DT
        ),
        "longest_airborne_hold_s": float(
            max(np.diff(airborne_edges.reshape(-1, 2), axis=1).flatten(), default=0) * DT
        ),
        "max_ball_height_m": float(trace["ball_height_m"].max()),
        "final_dual_contact": bool(dual[-1]),
        "max_pad_force_n": trace["normal_n"].max(axis=0).tolist(),
        "max_contact_slip_m_s": float(
            np.linalg.norm(trace["slip_m_s"][dual], axis=-1).max(initial=0.0)
        ),
        "min_base_height_m": float(trace["base_height_m"].min()),
    }


@torch.no_grad()
def historical_probe(path, xml, probe):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    _, scene, _, _, crowd = reference_split(Path(meta["dataset"]), meta["seed"])
    names = set(meta["eval_references"])
    refs = [ref for ref in crowd if ref.episode in names]
    envelope = meta["motor_center"], meta["motor_scales"]
    task = TeacherTask(
        refs,
        scene,
        "cpu",
        meta["seed"],
        len(refs),
        envelope,
        deterministic=True,
        assist_hold=False,
        carry_progress=meta.get("carry_progress_mode", "radial"),
        environment_factory=unilab_environment_factory(xml, None),
    )
    actor = Teacher().eval()
    actor.load_state_dict(checkpoint["teacher"])
    env = task.env
    try:
        env.reset()
        active = torch.ones(len(refs), dtype=torch.bool)
        dual_run = torch.zeros(len(refs), dtype=torch.long)
        for frame in range(min(600, env.steps_max)):
            action = teacher_action(task, actor, task.physical_state())
            _, _, terminated, timeout, _ = env.step(action)
            dual = task.contact(env)
            dual_run = torch.where(dual, dual_run + 1, 0)
            actual_ball = env.scene["ball"].data.root_link_pos_w[:, 2]
            found = (active & (dual_run >= 3) & (actual_ball >= task.radius + 0.01)).nonzero(
                as_tuple=True
            )[0]
            if len(found):
                lane = found[0].item()
                reference = refs[lane]
                data = mujoco.MjData(probe.model)
                data.qpos[:] = env.sim.data.qpos[lane].numpy()
                data.qvel[:] = env.sim.data.qvel[lane].numpy()
                data.ctrl[:] = env.ctrl[lane].numpy()
                # Continue from the policy's physical grasp with its actual controls for
                # one tick, then replay the reference retraction and lift.
                controls = probe.reference_control(reference, envelope)
                start = max(frame + 1, reference.grasp_frame + 18)
                trace = probe.run(
                    data,
                    np.vstack(
                        (data.ctrl[probe.motors], controls[start : min(len(controls), start + 160)])
                    ),
                )
                return trace, {"episode": reference.episode, "capture_s": (frame + 1) * DT}
            active &= ~(terminated | timeout)
            if not active.any():
                break
    finally:
        env.close()
    return None, {"status": "no unassisted physical capture"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", help="Select a training source for the physical probe")
    parser.add_argument("--history", type=Path, help="Optional historical Teacher checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    refs, scene, _ = load_split(args.dataset, "train")
    selected = [ref for ref in refs if not args.episode or ref.episode == args.episode]
    if not selected:
        parser.error("--episode must be a training source")
    ref = selected[0]
    probe = Probe(args.scene)
    controls = probe.reference_control(ref, motor_envelope(refs))
    close, carry = (ref.events[key] for key in ("grasp_end", "carry_ready"))
    static_control = controls[close].copy()
    static_control[[3, 7, 11, 15]] = 0.0
    traces = {
        "static": probe.run(
            probe.aligned(ref, close, moving=False), np.repeat(static_control[None], 125, axis=0)
        ),
        "lift": probe.run(probe.aligned(ref, close, moving=True), controls[close : carry + 1]),
    }
    history = None
    if args.history:
        trace, history = historical_probe(args.history, args.scene, probe)
        if trace is not None:
            traces["historical"] = trace
    result = {
        "reference": ref.episode,
        "physics": "unassisted",
        "historical": history,
        "results": {
            key: summarize(trace, scene["balls"][0]["radius"]) for key, trace in traces.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, trace in traces.items():
        np.savez_compressed(args.output / f"{name}.npz", dt=DT, **trace)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
