"""Compare one-control Motor23 perturbations from identical real snapshots."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply, quat_from_yaw, quat_mul
from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, QD, TCP, Q
from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    ObservationHistory,
    motor_coordinates,
    physical_observation,
)
from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, capture, restore
from supermimic.sugarv2.dynamic_kinematics import TcpKinematics
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, TCP_VEL, TOOL
from supermimic.sugarv2.interaction_reference import DT
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_rollout import Demonstrations
from supermimic.sugarv2.tracking_control import (
    GRIPPER_CONTROL, PD_CONTROL, POLICY_ACTION_CONTRACT, policy_action_bounds,
)
from supermimic.sugarv2.tracking_model_train import (
    MODEL_CONTRACT,
    bank_on,
    contact_labels,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import PHASES, DifficultStarts, phases
from supermimic.sugarv2.tracking_train import load_snapshot_pool
from supermimic.sugarv2.tracking_world_model import TrackingWorldModel

HORIZONS = (1, 4, 8, 16, 32)
AMPLITUDES = {"leg": 0.003, "wheel": 0.15, "arm": 0.003, "jaw": 0.0003}


def setup_probes(lane, reward, args, identity):
    if not args.snapshots:
        return
    start = DifficultStarts(lane, ObservationHistory(lane.count), reward, (0.3, 0.3, 0.4))
    load_snapshot_pool(args.snapshots, identity, start, subset=True, historical_motor=True)
    groups = [[] for _ in PHASES]
    for bucket in start.pool.values():
        for phase, _, handle in bucket:
            groups[phase].append(handle)
    available = [group for group in groups if group]
    chosen = [available[i % len(available)] for i in range(lane.count)]
    handles = [group[int(torch.randint(len(group), (), generator=lane.rng))] for group in chosen]
    snapshot = {
        key: torch.stack([start.seed_shards[chunk][key][row] for chunk, row in handles])
        for key in start.seed_shards[0]
    }
    restore(lane, lane.rows, snapshot)


def physical_path(lane, commands):
    alive = torch.ones(lane.count, dtype=torch.bool)
    rows, valid = [], []
    for motor in commands:
        following, _, done, switch, _, _ = lane.step(motor)
        rows.append(following)
        valid.append(alive)
        alive = alive & ~(done | switch)
    return torch.stack(rows), torch.stack(valid)


def model_path(model, bank, state, contacts, previous, gate, commands):
    rows = []
    for motor in commands:
        controlled, _, _ = bank.assist_control(state, motor, gate)
        prediction = model(state, motor, previous, contacts, controlled[:, ASSIST_ACTIVE].bool())
        # The probe measures physical sensitivity to a fixed tape. It keeps
        # the active object's identity and updates the existing release rule.
        state, contacts, previous, gate = prediction.state, prediction.contacts, motor, controlled
        rows.append(state)
    return torch.stack(rows)


def response_metrics(real, predicted, valid, groups):
    result = {}
    for name, indices in groups.items():
        group = {}
        for horizon in HORIZONS:
            measured = real[horizon - 1, valid[horizon - 1]][:, indices]
            modeled = predicted[horizon - 1, valid[horizon - 1]][:, indices]
            magnitude = measured.norm(dim=-1)
            keep = magnitude > 1e-7
            group[horizon] = {
                "samples": len(measured),
                "measurable": int(keep.sum()),
                "real_rms": float(measured.square().mean().sqrt()) if len(measured) else None,
                "wm_rms": float(modeled.square().mean().sqrt()) if len(modeled) else None,
                "gain_median": float((modeled[keep].norm(dim=-1) / magnitude[keep]).median())
                if keep.any()
                else None,
                "cosine_median": float(
                    torch.nn.functional.cosine_similarity(measured[keep], modeled[keep]).median()
                )
                if keep.any()
                else None,
                "positive_direction_fraction": float(
                    (torch.nn.functional.cosine_similarity(measured[keep], modeled[keep]) > 0).float().mean()
                ) if keep.any() else None,
            }
        result[name] = group
    return result


@torch.no_grad()
def diagnose(args):
    device = torch.device(args.device)
    expert = Demonstrations(args.controller, "cpu")
    catalog = balanced_layouts(args.clean, "train", args.per_count, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    lane = expert.open(
        [Path(row["path"]) for row in catalog],
        args.output / "scene.xml",
        args.cpus,
        replicas=args.probes,
        with_tables=False,
        evaluation=True,
        seed=args.seed,
    )
    try:
        return diagnose_lane(args, expert, lane, device)
    finally:
        lane.close()


def diagnose_lane(args, expert, lane, device):
    cpu_bank = lane.bank
    spec = cpu_bank.execution_spec
    control = cpu_bank.prior_identity["control"]
    identity = {"controller": digest(args.controller), "control": control, "execution": PD_CONTROL}
    saved, contract_saved = None, None
    if args.checkpoint:
        path = args.checkpoint
        if path.is_dir():
            path = path / ("state.pt" if (path / "state.pt").exists() else "learner.pt")
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        contract_saved = saved["contract"].get("model_contract", saved["contract"])
    contract = MODEL_CONTRACT
    if args.historical_protocol:
        revision = contract_saved["revision"] if contract_saved else 2
        if revision not in (2, 3):
            raise ValueError("Expected the recorded historical pure-PD control contract")
        contract = {key: value for key, value in MODEL_CONTRACT.items()
                    if key in ("name", "revision", "rate_hz", "control")}
        contract["revision"] = revision
        if revision == 3:
            contract["gripper"] = GRIPPER_CONTROL
    cpu_bank.reference_gripper = "gripper" in contract
    bank = bank_on(cpu_bank, device)
    if cpu_bank.reference_gripper:
        identity["gripper"] = GRIPPER_CONTROL
    if not args.historical_protocol:
        identity["policy_action"] = POLICY_ACTION_CONTRACT
    reward = ReferenceTrackingReward(lane)
    setup_probes(lane, reward, args, identity)
    if saved is not None:
        identity_saved = saved.get("identity", saved["contract"].get("assets"))
        if contract_saved != contract or identity_saved != identity:
            raise ValueError("Incompatible M1 world model checkpoint")
    projected = cpu_bank.reference_gripper and not getattr(args, "unprojected_diagnostic", False)
    model = TrackingWorldModel(
        bank.execution_spec, lane.floor, TcpKinematics(lane, device),
        joint_limits=projected,
    ).to(device)
    if saved is not None:
        model.load_state_dict(saved["models"]["world_model"])
    seed = capture(lane, lane.rows)
    previous, gate, clip, frame = (seed[name] for name in ("last", "gate", "reference", "frame"))
    ball = cpu_bank.target(clip, gate)
    initial, contacts = lane.state(ball), contact_labels(lane, ball)
    phase = phases(cpu_bank, clip, frame, gate).bincount(minlength=len(PHASES))
    tcp, tool, tcp_velocity = TcpKinematics(lane, "cpu")(
        initial[:, :3],
        initial[:, 3:7],
        initial[:, 7:10],
        initial[:, 10:13],
        initial[:, Q],
        initial[:, QD],
    )
    velocity_check = []
    data = mujoco.MjData(lane.model)
    body = lane.model.body(lane.body_names[0]).id
    jacobian = np.empty((3, lane.model.nv))
    for row in range(lane.count):
        data.qpos[:] = seed["qpos"][row].numpy()
        data.qvel[:] = seed["qvel"][row].numpy()
        mujoco.mj_forward(lane.model, data)
        mujoco.mj_jac(lane.model, data, jacobian, None, tcp[row].double().numpy(), body)
        velocity_check.append(jacobian @ data.qvel)
    native_velocity = torch.as_tensor(np.stack(velocity_check)).to(tcp_velocity)
    normed = model.local_state(initial.to(device), contacts.to(device))
    moved = initial.clone()
    yaw = quat_from_yaw(torch.full((len(initial),), 0.79))
    shift = torch.tensor([1.3, -0.7, 0.0])
    for field in (slice(0, 3), BALL, TCP):
        moved[:, field] = quat_apply(yaw, initial[:, field]) + shift
    for field in (slice(7, 10), slice(10, 13), BALL_VEL, TCP_VEL):
        moved[:, field] = quat_apply(yaw, initial[:, field])
    for field in (slice(3, 7), TOOL):
        moved[:, field] = -quat_mul(yaw, initial[:, field])
    equivariance = (model.local_state(moved.to(device), contacts.to(device)) - normed).abs().max()
    center, scale = motor_coordinates(spec)
    if args.historical_protocol:
        low, high = torch.full_like(center, -1), torch.ones_like(center)
    else:
        _, lower, upper = policy_action_bounds(spec)
        low, high = ((lower - center) / scale).clamp(-1, 1), ((upper - center) / scale).clamp(-1, 1)
    commands, nominal_states, nominal_frames = [], [], []
    for _ in range(max(HORIZONS)):
        state = lane.state()
        inputs = cpu_bank.condition(state, lane.last, lane.reference, lane.frame, lane.gate)
        motor = cpu_bank.execute(
            expert.actor(*inputs),
            lane.reference,
            lane.frame,
            gate=lane.gate,
            state=state,
            feedforward=state.new_zeros(len(state), 18),
        )
        if cpu_bank.reference_gripper:
            jaw = cpu_bank.reference_jaw(lane.reference, lane.frame, lane.gate)
            motor[:, -1:] = ((jaw - center[-1]) / scale[-1]).clamp(-1, 1)
        motor = motor.clamp(low, high)
        commands.append(motor)
        following, ref_frame, _, _, _, _ = lane.step(motor)
        nominal_frames.append(ref_frame)
        nominal_states.append(following)
    commands = torch.stack(commands)
    nominal_states = torch.stack(nominal_states)
    before = torch.cat((initial[None], nominal_states[:-1]), dim=0)
    integrated = {}
    for name, position, velocity in (("base", slice(0, 3), slice(7, 10)), ("joints", Q, QD)):
        displacement = nominal_states[..., position] - before[..., position]
        after_velocity = nominal_states[..., velocity]
        if name == "joints":
            displacement = displacement[..., cpu_bank.positions]
            after_velocity = after_velocity[..., cpu_bank.positions]
            before_velocity = before[..., velocity][..., cpu_bank.positions]
        else:
            before_velocity = before[..., velocity]
        integrated[name] = {
            "trapezoid_rmse": float(
                (DT * 0.5 * (before_velocity + after_velocity) - displacement)
                .square()
                .mean()
                .sqrt()
            ),
            "semi_implicit_rmse": float(
                (DT * after_velocity - displacement).square().mean().sqrt()
            ),
        }
    result = {
        "gripper_control": GRIPPER_CONTROL if cpu_bank.reference_gripper else "historical_actor",
        "world_model": "checkpoint" if saved is not None else "random_initialization",
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "phase_counts": dict(zip(PHASES, phase.tolist(), strict=True)),
        "connected_starts": int(gate[:, ASSIST_ACTIVE].sum()),
        "checks": {
            "maximum_tcp_position_error_m": float((tcp - initial[:, TCP]).norm(dim=-1).max()),
            "maximum_tcp_quaternion_alignment_error": float(
                (1.0 - (tool * initial[:, TOOL]).sum(-1).abs()).abs().max()
            ),
            "maximum_tcp_velocity_vs_mujoco_jacobian_m_s": float(
                (tcp_velocity - native_velocity).norm(dim=-1).max()
            ),
            "maximum_tcp_velocity_vs_finite_difference_m_s": float(
                (tcp_velocity - initial[:, TCP_VEL]).norm(dim=-1).max()
            ),
            "maximum_local_state_rigid_transform_error": float(equivariance),
            "reference_progress_frames": [
                int((nominal_frames[-1] - frame).min()),
                int((nominal_frames[-1] - frame).max()),
            ],
        },
        "integration_rmse": integrated,
        "response": {},
        "per_channel_response": {},
        "per_channel_physical_response": {},
        "joint_projection": projected,
        "amplitudes_si": AMPLITUDES if getattr(args, "amplitudes", None) is None else dict(zip(ACTION_GROUPS, args.amplitudes, strict=True)),
    }
    restore(lane, lane.rows, seed)
    replay, nominal_valid = physical_path(lane, commands)
    result["checks"]["fixed_tape_restore_max_state_error"] = float(
        (replay - nominal_states).abs().max()
    )
    actual = lane.controls[:, lane.motors]
    expected = center + commands[-1] * scale
    expected = torch.cat((expected, expected[:, -1:]), dim=-1)
    result["checks"]["max_motor_si_error"] = float((actual - expected).abs().max())
    result["checks"]["nominal_finite_state"] = bool(torch.isfinite(nominal_states).all())
    result["checks"]["observation_width"] = physical_observation(
        initial, previous, lane.floor
    ).shape[-1]
    nominal_prediction = model_path(
        model, bank, initial.to(device), contacts.to(device),
        previous.to(device), gate.to(device), commands.to(device),
    ).cpu()
    result["nominal_prediction_rmse"] = {}
    groups = {
        "base_position_m": slice(0, 3), "base_linear_m_s": slice(7, 10),
        "base_angular_rad_s": slice(10, 13), "tcp_position_m": TCP,
        "ball_position_m": BALL, "ball_velocity_m_s": BALL_VEL,
        "leg_position_rad": [Q.start + i for i in ACTION_GROUPS["leg"]],
        "arm_position_rad": [Q.start + i for i in ACTION_GROUPS["arm"]],
        "wheel_speed_rad_s": [QD.start + i for i in ACTION_GROUPS["wheel"]],
        "leg_speed_rad_s": [QD.start + i for i in ACTION_GROUPS["leg"]],
        "arm_speed_rad_s": [QD.start + i for i in ACTION_GROUPS["arm"]],
    }
    for horizon in HORIZONS:
        valid = nominal_valid[horizon - 1]
        actual = replay[horizon - 1, valid]
        predicted = nominal_prediction[horizon - 1, valid]
        error = predicted - actual
        attitude = 2 * (predicted[:, 3:7] * actual[:, 3:7]).sum(-1).abs().clamp(0, 1).acos()
        result["nominal_prediction_rmse"][horizon] = {
            "samples": len(actual),
            "base_orientation_rad": float(attitude.square().mean().sqrt()) if len(actual) else None,
            **{name: float(error[:, index].square().mean().sqrt()) if len(actual) else None
               for name, index in groups.items()},
        }

    def paired_response(channels, offset):
        physical, valid, predicted = [], [], []
        for sign in (1, -1):
            restore(lane, lane.rows, seed)
            actions = commands.clone()
            actions[0, :, channels] += sign * offset
            actions.clamp_(low, high)
            real, mask = physical_path(lane, actions)
            physical.append(real)
            valid.append(mask)
            predicted.append(
                model_path(
                    model,
                    bank,
                    initial.to(device),
                    contacts.to(device),
                    previous.to(device),
                    gate.to(device),
                    actions.to(device),
                ).cpu()
            )
        return physical[0] - physical[1], predicted[0] - predicted[1], valid[0] & valid[1]

    for name, channels in ACTION_GROUPS.items():
        channels = list(channels)
        amplitude = result["amplitudes_si"][name]
        direction = amplitude * (1 - 2 * (torch.arange(len(channels)) % 2)) / scale[channels]
        group_qd = (
            [QD.start + i for i in channels] if name != "jaw" else list(range(QD.stop - 2, QD.stop))
        )
        fields = {
            "joint_speed": group_qd,
            "base_velocity_m_s": list(range(7, 10)),
            "base_orientation_quaternion": list(range(3, 7)),
            "tcp_position_m": list(range(TCP.start, TCP.stop)),
            "jaw_position_m": list(range(Q.stop - 2, Q.stop)),
        }
        if name != "wheel":
            fields["joint_position"] = (
                list(range(Q.stop - 2, Q.stop)) if name == "jaw"
                else [Q.start + i for i in channels]
            )
        result["response"][name] = response_metrics(*paired_response(channels, direction), fields)
        for channel in channels:
            qd = QD.start + channel if name != "jaw" else QD.stop - 2
            response_fields = {
                "joint_speed": [qd], "base_velocity_m_s": list(range(7, 10)),
                "base_orientation_quaternion": list(range(3, 7)),
                "tcp_position_m": list(range(TCP.start, TCP.stop)),
            }
            if name != "wheel":
                response_fields["joint_position"] = [Q.start + channel]
            measured = response_metrics(*paired_response([channel], amplitude / scale[channel]), response_fields)
            result["per_channel_response"][channel] = measured["joint_speed"]
            result["per_channel_physical_response"][channel] = measured
    write_json(args.output / "results.json", result)
    print(result["checks"], flush=True)
