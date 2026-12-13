"""Compare paired finite changes to physical and imagined dual-head commands."""

from collections import defaultdict

import mujoco
import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import Q, QD, TCP
from supermimic.sugarv2.dynamic_execution import compose_motor23
from supermimic.sugarv2.dynamic_learning import rollout_model
from supermimic.sugarv2.dynamic_reference import GRASP_END, IMPACT, PLACE


def response_examples(archive, rng):
    alive = archive["tracking_alive"]
    gate = archive["control_gate"]
    frame = archive["control_frame"]
    events = archive["tracking_events"]
    phase = np.where(gate[..., PLACE].astype(bool), 3, np.where(frame < events[..., IMPACT], 0,
                                                                np.where(frame <= events[..., GRASP_END], 1, 2)))
    valid = alive & ~archive["control_target_switch"] & ~archive["control_done"]
    stable_segment = np.logical_and.reduce([valid[i:i + len(valid) - 3] for i in range(4)])
    qpos, qvel = archive["control_qpos"], archive["control_qvel"]
    state, commands = archive["control_state"], archive["exec41"]
    examples = []
    for row in range(alive.shape[1]):
        for group in range(4):
            choices = np.flatnonzero(stable_segment[:, row] & (phase[:-3, row] == group))
            if len(choices):
                step = int(rng.choice(choices))
                examples.append((group, state[step, row], qpos[step, row], qvel[step, row],
                                 commands[step:step + 4, row]))
    return examples


@torch.no_grad()
def paired_action_response(lane, bank, model, examples, *, grouped=False):
    """Perturb control for one step, then apply the same recorded suffix."""
    data = mujoco.MjData(lane.model)
    tool = lane.model.body(lane.body_names[0]).id
    motor_ids = np.asarray(lane.motors)
    robot_q = lane.robot_q.numpy()
    robot_v = lane.robot_v.numpy()
    tcp_offset = lane.tcp_offset.numpy().astype(np.float64)
    spec = bank.execution_spec
    # Express each intervention in the units saved in exec41.
    if grouped:
        groups = (
            ("leg", bank.legs.tolist(), .003, bank.legs.tolist()),
            ("wheel", bank.wheels.tolist(), .04, bank.wheels.tolist()),
            ("arm", bank.arms.tolist(), .003, bank.arms.tolist()),
            ("jaw", [22], .00030, [22, 23]),
        )
        directions = [(f"{name}_{label}", inputs, factor * amp, [QD.start + i for i in outputs],
                       .02 if name == "jaw" else .2)
                      for name, inputs, amp, outputs in groups for label, factor in (("small", 1), ("medium", 4))]
    else:
        directions = [
            ("leg", [1, 5], .01, [QD.start + 1, QD.start + 5], .2),
            ("wheel", bank.wheels.tolist(), .15, [QD.start + i for i in bank.wheels.tolist()], .2),
            ("arm", [16], .01, [QD.start + 16], .2),
            ("torque", [24], 1., [QD.start + 1], .2),
        ]
    summaries = defaultdict(list)
    if not examples:
        return {}

    for group, state, qpos, qvel, commands in examples:
        initial = torch.as_tensor(state, device=bank.device).expand(2 * len(directions), -1)
        decomposed = torch.as_tensor(commands, device=bank.device).unsqueeze(1).repeat(1, len(initial), 1)
        for direction, (_, control_index, amplitude, _, _) in enumerate(directions):
            decomposed[0, 2 * direction, control_index] += amplitude
            decomposed[0, 2 * direction + 1, control_index] -= amplitude
        actions = compose_motor23(decomposed, spec)
        prediction = rollout_model(bank, model, initial, actions).cpu().numpy()
        motors = actions.cpu().numpy()
        physical = np.zeros_like(prediction)
        saturated = 0
        limited = lane.model.actuator_forcelimited[motor_ids].astype(bool)
        force_lo, force_hi = lane.model.actuator_forcerange[motor_ids].T
        for row in range(len(initial)):
            mujoco.mj_resetData(lane.model, data)
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            mujoco.mj_forward(lane.model, data)
            for step in range(4):
                action = motors[step, row]
                target = np.clip(lane.center.numpy() + lane.scale.numpy() * action[:-1],
                                 lane.lower.numpy(), lane.upper.numpy())
                data.ctrl[motor_ids[:-2]] = target
                data.ctrl[motor_ids[-2:]] = (action[-1] + 1.) * .025
                for _ in range(lane.decimation):
                    mujoco.mj_step(lane.model, data)
                    force = data.actuator_force[motor_ids]
                    saturated += int((limited & ((force <= force_lo + 1e-6) | (force >= force_hi - 1e-6))).sum())
                y = physical[step, row]
                y[:3] = data.qpos[:3]
                y[7:10] = data.qvel[:3]
                y[Q] = data.qpos[robot_q]
                y[QD] = data.qvel[robot_v]
                y[TCP] = data.xpos[tool] + data.xmat[tool].reshape(3, 3) @ tcp_offset

        summaries[group, "force"].append(saturated / (len(initial) * 4 * lane.decimation * len(motor_ids)))
        for step in (0, 3):
            for direction, (name, _, _, output_index, scale) in enumerate(directions):
                plus, minus = 2 * direction, 2 * direction + 1
                command_delta = np.linalg.norm(motors[0, plus] - motors[0, minus])
                if command_delta < 1e-6:
                    continue
                channels = [*output_index, 7, 8, TCP.start, TCP.start + 1, TCP.start + 2]
                normalizer = [scale] * len(output_index) + [.1, .1, .02, .02, .02]
                real = (physical[step, plus, channels] - physical[step, minus, channels]) / normalizer
                imagined = (prediction[step, plus, channels] - prediction[step, minus, channels]) / normalizer
                magnitude = np.linalg.norm(real)
                if magnitude < 1e-4:
                    continue
                gain = np.linalg.norm(imagined) / magnitude
                cosine = np.dot(real, imagined) / max(magnitude * np.linalg.norm(imagined), 1e-12)
                channel = np.argmax(np.abs(real[:len(output_index)]))
                agreed = real[channel] * imagined[channel] > 0
                summaries[group, step + 1].append((cosine, gain, agreed))
                summaries[group, step + 1, name].append((cosine, gain, agreed))

    phases = ("approach", "closing", "lift", "carry")
    report = {}
    for group, name in enumerate(phases):
        rates = summaries[group, "force"]
        metrics = {"sampled_actuator_force_limit_rate": float(np.mean(rates)) if rates else None}
        for step in (1, 4):
            rows = summaries[group, step]
            if rows:
                cosine, gain, signs = np.asarray(rows).T
                metrics[str(step)] = dict(samples=len(rows), cosine=float(np.median(cosine)),
                                          gain=float(np.median(gain)), sign_rate=float(signs.mean()))
                if grouped:
                    metrics[str(step)]["controls"] = {}
                    for name, *_ in directions:
                        control = summaries[group, step, name]
                        if control:
                            cosine, gain, signs = np.asarray(control).T
                            metrics[str(step)]["controls"][name] = dict(samples=len(control),
                                cosine=float(np.median(cosine)), gain=float(np.median(gain)),
                                sign_rate=float(signs.mean()))
        report[name] = metrics
    return report
