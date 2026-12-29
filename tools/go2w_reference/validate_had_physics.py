"""Record MJLab Go2W transitions and test a pinned HAD build against them."""

import argparse
from copy import copy
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from benchmark_tracking import BatchCommands, sha256
from had_physics import Go2WActuatorTargets, Go2WState, HADPhysics, PhysicsState, deterministic_constraints
from reference_source import TOOL_DIR, aligned_source
from training_acceleration import ordered_physics


CASES = ("standing", "shallow_lateral", "diagonal_lateral", "expert_rsi")
STATE_FIELDS = ("qpos", "qvel", "qacc_warmstart", "time", "qfrc_applied", "xfrc_applied")

# Maximum absolute deviations from the repeatable stock-MJLab path.
# State tolerances are in m, rad, m/s or rad/s as named below.
LIMITS = {
    1: (.0003, .001, .002, .03, .08, .10, .20, .00),
    8: (.002, .004, .010, .05, .15, .35, .60, .05),
    32: (.006, .017, .035, .10, .35, .80, 2.0, .05),
}


def make_env(args, checkpoint):
    from go2w_supermimic.core.policy import checkpoint_wheel_vel
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg
    from mjlab.envs import ManagerBasedRlEnv

    physics = load_config(TOOL_DIR / "precision_post_training_config.json")
    cfg = go2w_velocity_terrain_env_cfg(
        play=True, history=checkpoint["history"], seed=0,
        revision=checkpoint["config"]["terrain_revision"],
        actor_wheel_vel=checkpoint_wheel_vel(checkpoint),
        disable_front_sensor_collision=physics["collision"]["disable_front_sensor_collision"],
    )
    cfg.scene.num_envs = len(CASES)
    cfg.episode_length_s = 15.
    cfg.rewards = {}
    cfg.curriculum = {}
    if args.surface == "training":
        generator = cfg.scene.terrain.terrain_generator
        flat = generator.sub_terrains["flat"]
        flat.proportion = 1.
        generator.sub_terrains = {"flat": flat}
        generator.num_rows = generator.num_cols = 1
        generator.size = (128., 128.)
    else:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    cfg.terminations.pop("course_exit", None)
    control = BatchCommands()
    control.value = torch.tensor([[0., args.lateral_sign * v, 0.] for v in (0., .05, .40, .05)], device=args.device)
    cfg.commands["twist"] = control.config()
    return ManagerBasedRlEnv(cfg=cfg, device=args.device), control.value


def run_mjlab(env, bridge, commands, args, ckpt, baseline):
    from go2w_supermimic.core.policy import StatefulActor, frame, push_history
    from go2w_supermimic.core.reference_tracking import COMMAND, ReferenceBank
    from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows, motion_features

    model = env.sim.mj_model
    actor = StatefulActor(ckpt, args.device)
    robot = bridge.robot
    default_q = robot.data.default_joint_pos[0, bridge.legs]
    bank = ReferenceBank.load(args.motion_bank, default_q, args.device)
    tracking = ckpt["reference_tracking_config"]
    bank.configure_episodes(tracking, "C", 32, env.step_dt)
    ids = torch.tensor([bank.lookup(command) for command in commands.cpu()], device=args.device)
    frames = torch.zeros_like(ids)
    obs, _ = env.reset(seed=args.seed)
    if baseline is None:
        for _ in range(115):
            action = actor(obs["actor"])
            obs, _, ended, truncated, _ = env.step(bridge.env_action(action))
            if (ended | truncated).any():
                raise RuntimeError("Unexpected termination in snapshot collection")
        expert = torch.tensor([len(CASES) - 1], device=args.device)
        frames[expert] = bank.sample_reset_frames(ids[expert], 32)
        if not frames[expert].item():
            raise RuntimeError("Missing legal RSI snapshot")
        bank.reset_state(robot, expert, ids[expert], frames[expert], bridge.pose()[expert, :2],
                         bridge.legs, bridge.wheels)
        env.sim.data.qacc_warmstart[expert] = 0.
        env.sim.forward()
        env.sim.sense()
        env.observation_manager.reset(expert)
        obs = env.observation_manager.compute(update_history=True, env_ids=expert)
        actor.reset(torch.arange(len(CASES), device=args.device) == expert)
        for i in range(len(CASES) - 1):
            # Align the reference window with the plateau for fixed-command probes.
            active_commands = (bank.data[ids[i], :, COMMAND] == commands[i]).all(-1)
            hits = active_commands.nonzero().flatten()
            frames[i] = hits[0] if len(hits) else 0
        start_obs = obs["actor"].clone()
        start_recurrent = actor.recurrent.cpu().numpy()
        saved = PhysicsState.capture(env.sim.data)
    else:
        for field in STATE_FIELDS:
            getattr(env.sim.data, field).copy_(torch.from_numpy(baseline["start_" + field]))
        env.sim.forward()
        env.sim.sense()
        frames = torch.as_tensor(baseline["frames"], device=args.device)
        start_obs = torch.as_tensor(baseline["start_obs"], device=args.device)
        start_recurrent = baseline.get("start_recurrent")
        saved = PhysicsState.capture(env.sim.data)

    expected_history = start_obs
    # Record actual MuJoCo target and force at each substep. The same function
    # runs on the stock assembly and the HAD fork's normal MJLab path.
    sim_step = env.sim.step
    controls, forces, iterations, actuator_predictions = [], [], [], []
    encode_action = Go2WActuatorTargets(env, bridge)
    decode_state = Go2WState(bridge)
    contact_pairs = set()
    geom_types = model.geom_type

    def step_and_measure():
        controls.append(env.sim.data.ctrl.clone())
        sim_step()
        forces.append(env.sim.data.actuator_force.clone())
        iterations.append(env.sim.data.solver_niter.clone())
        count = int(env.sim.data.nacon.reshape(-1)[0])
        contacts = env.sim.data.contact.geom[:count].cpu().numpy()
        types = np.sort(geom_types[contacts], axis=-1)
        contact_pairs.update(map(tuple, types.tolist()))

    env.sim.step = step_and_measure
    joint_ids = model.actuator_trnid[:, 0]
    qadr = model.jnt_qposadr[joint_ids]
    vadr = model.jnt_dofadr[joint_ids]
    states, qpos, qvel, contacts, actions, histories = [], [], [], [], [], []
    observation_errors, state_conversion_errors = [], []
    bias = robot.data.encoder_bias[:, bridge.legs]
    for t in range(32):
        canonical = (actor(obs["actor"]) if baseline is None else
                     torch.as_tensor(baseline["actions"][t], device=args.device))
        env_action = bridge.env_action(canonical)
        actuator_predictions.extend([encode_action(canonical)] * env.cfg.decimation)
        obs, _, ended, truncated, _ = env.step(env_action)
        if (ended | truncated).any():
            raise RuntimeError("Unexpected termination in forward comparison")
        state = bridge.state()
        decoded, pose = decode_state(env.sim.data.qpos, env.sim.data.qvel)
        state_conversion_errors.append(torch.stack(((state - decoded).abs().max(),
                                                    (bridge.pose() - pose).abs().max())))
        expected_history = push_history(
            expected_history, frame(state, env_action, commands, bias, actor_wheel_vel=True),
            ckpt["history"], actor_wheel_vel=True,
        )
        if baseline is None:
            actual_history = obs["actor"]
            observation_errors.append((expected_history - actual_history).abs().max().item())
        states.append(state)
        qpos.append(env.sim.data.qpos.clone())
        qvel.append(env.sim.data.qvel.clone())
        contacts.append(bridge.contacts()[:, :4])
        actions.append(canonical)
        histories.append(expected_history)
    env.sim.step = sim_step
    motion = motion_features(torch.stack(states, dim=1))
    matcher = PhaseWindows(bank, tracking, env.step_dt)
    weights = (ckpt["config"]["gamma"] ** matcher.frames)[None].expand(len(CASES), -1)
    motion_terms, phases = matcher.loss(motion, ids, frames + 1, weights)
    traces = dict(qpos=qpos, qvel=qvel, states=states, contacts=contacts, actions=actions,
                  controls=controls, forces=forces, histories=histories, iterations=iterations,
                  actuator_predictions=actuator_predictions, state_conversion_errors=state_conversion_errors)
    result = {key: torch.stack(values).cpu().numpy() for key, values in traces.items()}
    result.update(start_obs=start_obs.cpu().numpy(), frames=frames.cpu().numpy(),
                  motion_terms=motion_terms.cpu().numpy(), phases=phases.cpu().numpy(),
                  qadr=qadr, vadr=vadr, ctrl_order=np.asarray(bridge.to_env),
                  observation_errors=observation_errors, contact_pairs=sorted(contact_pairs),
                  commands=commands.cpu().numpy())
    if start_recurrent is not None:
        result["start_recurrent"] = start_recurrent
    for field, tensor in zip(STATE_FIELDS, vars(saved).values(), strict=True):
        result["start_" + field] = tensor.cpu().numpy()
    return result


def compare(a, b):
    qadr, vadr = a["qadr"], a["vadr"]
    assert np.array_equal(qadr, b["qadr"]) and np.array_equal(vadr, b["vadr"])
    result = {}
    for i, case in enumerate(CASES):
        result[case] = {}
        for horizon, limits in LIMITS.items():
            q0, q1 = a["qpos"][:horizon, i], b["qpos"][:horizon, i]
            qerr = np.abs(q0 - q1)
            dq = np.linalg.norm(q0[:, 3:7] - q1[:, 3:7], axis=-1)
            dq_flipped = np.linalg.norm(q0[:, 3:7] + q1[:, 3:7], axis=-1)
            angle = 4 * np.arcsin(np.minimum(dq, dq_flipped) / 2)
            verr = np.abs(a["qvel"][:horizon, i] - b["qvel"][:horizon, i])
            diff_state = np.abs(a["states"][:horizon, i] - b["states"][:horizon, i])
            stats = dict(zip(
                ("base_position_m", "base_angle_rad", "joint_position_rad", "base_velocity_m_s",
                 "base_angular_velocity_rad_s", "joint_velocity_rad_s", "wheel_velocity_rad_s",
                 "contact_disagreement"),
                (qerr[:, :3].max(), angle.max(), diff_state[:, 10:22].max(),
                 verr[:, :3].max(), verr[:, 3:6].max(), diff_state[:, 22:34].max(),
                 diff_state[:, 34:38].max(),
                 np.mean(a["contacts"][:horizon, i] != b["contacts"][:horizon, i])),
                strict=True,
            ))
            result[case][str(horizon)] = {k: float(v) for k, v in stats.items()}
            result[case][str(horizon)]["passed"] = bool(np.all(np.asarray(list(stats.values())) <= limits))
    return result


def test_vjp(env, bridge, commands, baseline, args, physics=None):
    device = args.device
    if physics is None:
        physics = HADPhysics(env)
    state = PhysicsState(*(torch.as_tensor(baseline["start_" + k], device=device) for k in STATE_FIELDS))
    hmax = max(args.horizons)
    if args.observables == "go2w":
        from go2w_supermimic.core.motion_estimator import horizontal_velocity
        from go2w_supermimic.core.reference_tracking import LEG_Q, ReferenceBank
        from go2w_supermimic.core.wheel_axial_slip import wheel_kinematics

        controls = torch.as_tensor(baseline["actions"][:hmax], device=device)
        decode = Go2WState(bridge)
        encode = Go2WActuatorTargets(env, bridge)
        bank = ReferenceBank.load(args.motion_bank, decode.default_q, device)
        ids = torch.tensor([bank.lookup(command) for command in commands.cpu()], device=device)
        frames = torch.as_tensor(baseline["frames"], device=device)

        def loss(qpos, qvel, horizon):
            s, _ = decode(qpos, qvel)
            centre, axle, _, _ = wheel_kinematics(s, decode.default_q)
            ground_normal = -s[:, None, 1:4]
            axle_z = (axle * ground_normal).sum(dim=-1)
            clearance = (s[:, :1] + (centre * ground_normal).sum(dim=-1) - .026 * axle_z.abs()
                         - .086 * (1. - axle_z.square()).clamp_min(1e-8).sqrt())
            reference = bank.frame(ids, frames + horizon)[:, LEG_Q]
            joint_loss = (s[:, 10:22] - reference).square().mean(dim=-1)
            return torch.stack((horizontal_velocity(s)[:, 1], clearance[:, 0], s[:, 34],
                                joint_loss), dim=-1)

        names = ("heading_aligned_vy", "FL_clearance", "FL_wheel_speed", "joint_mse")
    else:
        controls = torch.as_tensor(baseline["controls"], device=device)
        controls = controls.reshape(32, physics.decimation, len(CASES), -1)[:hmax, 0].clone()
        encode = torch.nn.Identity()

        def loss(qpos, qvel, horizon):
            return torch.stack((qvel[:, 1], qpos[:, 2], qvel[:, -1]), dim=-1)

        names = ("world_vy", "base_height", "last_wheel_speed")
    rng = torch.Generator(device=device).manual_seed(args.seed)
    directions = torch.randn((args.directions, *controls.shape), generator=rng, device=device)
    directions = directions / directions.square().sum(dim=(1, 3), keepdim=True).sqrt()

    records = {}
    for horizon in args.horizons:
        mutable = controls[:horizon].clone().requires_grad_(True)
        differentiable = state
        for ctrl in mutable.unbind():
            differentiable = physics.step(differentiable, encode(ctrl))
        outputs = loss(differentiable.qpos, differentiable.qvel, horizon)
        grads = torch.stack([torch.autograd.grad(component.sum(), mutable, retain_graph=i + 1 < len(names))[0]
                             for i, component in enumerate(outputs.unbind(dim=-1))])
        proj = torch.einsum("mtnu,dtnu->dnm", grads, directions[:, :horizon])

        @torch.no_grad()
        def rollout(inputs):
            terminal = state
            for ctrl in inputs.unbind():
                terminal = physics.step(terminal, encode(ctrl))
            return loss(terminal.qpos, terminal.qvel, horizon)

        values = []
        fd_previous = None
        for eps in (1e-3, 3e-3, 1e-2):
            fd = torch.stack([(rollout(mutable + eps * d) - rollout(mutable - eps * d)) / (2 * eps)
                              for d in directions[:, :horizon]])
            cosine = torch.nn.functional.cosine_similarity(proj, fd, dim=0, eps=1e-10)
            fd_cosine = (None if fd_previous is None else
                         torch.nn.functional.cosine_similarity(fd_previous, fd, dim=0, eps=1e-10).tolist())
            values.append(dict(eps=eps, cosine=cosine.tolist(), fd_cosine_previous_eps=fd_cosine,
                               fd_norm=fd.norm(dim=0).tolist(), had_norm=proj.norm(dim=0).tolist()))
            fd_previous = fd
        records[str(horizon)] = values
    return dict(observables=names, horizons=records)


def audit_solver(env, bridge, commands, baseline, args):
    """Audit Warp controls and convergence on identical saved MJLab steps."""
    from mujoco_warp._src.support import mul_m

    model = env.sim.mj_model
    if int(model.opt.integrator) not in (int(mujoco.mjtIntegrator.mjINT_EULER),
                                        int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)):
        raise ValueError("The residual requires the pre-integration mass matrix and forces")
    physics = HADPhysics(env)
    physics.model = copy(physics.model)
    if args.stable_constraints:
        deterministic_constraints(physics.model, mjw)
    else:
        physics.model.opt = copy(physics.model.opt)
    physics.model.opt.warn_overflow = 0
    data = physics.outputs
    initial = PhysicsState(*(torch.as_tensor(baseline["start_" + key], device=args.device)
                             for key in STATE_FIELDS))
    controls = torch.as_tensor(baseline["controls"], device=args.device)
    controls = controls.reshape(-1, physics.decimation, len(CASES), model.nu)
    stock_qpos = torch.as_tensor(baseline["qpos"], device=args.device)
    stock_qvel = torch.as_tensor(baseline["qvel"], device=args.device)
    with physics.stream():
        ma = wp.empty_like(data.qacc)
    ls_limit = int(mjw.OverflowType.LS_ITERATIONS)
    iteration_limit = int(mjw.OverflowType.ITERATIONS)
    results = {}
    base_qpos, base_qvel = None, None
    for iterations in args.solver_audit:
        physics.model.opt.iterations = iterations
        states, records = [], []
        with torch.no_grad(), physics.stream():
            state = initial
            for step in controls:
                for control in step:
                    state = physics.substep(state, control)
                    mul_m(physics.model, data, ma, data.qacc)
                    smooth = wp.to_torch(data.qfrc_smooth)
                    constraint = wp.to_torch(data.qfrc_constraint)
                    residual = (wp.to_torch(ma) - smooth - constraint).norm(dim=-1)
                    relative = residual / (smooth.norm(dim=-1) + constraint.norm(dim=-1)).clamp_min(1.)
                    records.append(torch.stack((residual, relative, wp.to_torch(data.solver_niter),
                                                wp.to_torch(data.overflow)), -1))
                states.append((state.qpos, state.qvel))
            qpos, qvel = (torch.stack(values) for values in zip(*states, strict=True))
            if base_qpos is None:
                base_qpos, base_qvel = qpos, qvel
            residual, relative, used, overflow = torch.stack(records).unbind(-1)
            overflow = overflow.long()
            timing = []
            for _ in range(3):
                torch.cuda.synchronize(args.device)
                start = perf_counter()
                state = initial
                for step in controls:
                    for control in step:
                        state = physics.substep(state, control)
                torch.cuda.synchronize(args.device)
                timing.append((perf_counter() - start) / len(controls))
            results[str(iterations)] = dict(
                residual_median=residual.median(0).values.tolist(), residual_max=residual.amax(0).tolist(),
                relative_residual_median=relative.median(0).values.tolist(),
                relative_residual_max=relative.amax(0).tolist(),
                mean_iterations=used.mean(0).tolist(),
                fraction_at_newton_budget=(used >= iterations).float().mean(0).tolist(),
                fraction_newton_warning=((overflow & iteration_limit) != 0).float().mean(0).tolist(),
                fraction_linesearch_warning=((overflow & ls_limit) != 0).float().mean(0).tolist(),
                qpos_max_delta=(qpos - base_qpos).abs().amax(dim=(0, 2)).tolist(),
                qvel_max_delta=(qvel - base_qvel).abs().amax(dim=(0, 2)).tolist(),
                stock_base_position_max_m=(qpos[..., :3] - stock_qpos[..., :3]).norm(dim=-1).amax(0).tolist(),
                stock_joint_position_max_rad=(qpos[..., 7:] - stock_qpos[..., 7:]).abs().amax(dim=(0, 2)).tolist(),
                stock_qvel_max_delta=(qvel - stock_qvel).abs().amax(dim=(0, 2)).tolist(),
                control_step_seconds=timing,
            )
        results[str(iterations)]["gradients"] = test_vjp(env, bridge, commands, baseline, args, physics)
        summary = dict(cases=CASES, baseline_iterations=args.solver_audit[0],
                       linesearch_iterations=int(model.opt.ls_iterations),
                       determinism_bits=int(physics.model.opt.deterministic), iterations=results)
        (args.output / "solver_audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def benchmark(env, baseline, args):
    """Time mechanical H32 BPTT with identical starting lanes and controls."""
    dt = env.step_dt
    rows = []
    for batch in args.benchmark:
        torch.cuda.empty_cache()
        free_before, total = torch.cuda.mem_get_info(args.device)
        started = perf_counter()
        physics = HADPhysics(env, batch=batch)
        lanes = torch.arange(batch, device=args.device) % len(CASES)
        physics.select_worlds(lanes)
        initial = PhysicsState(*(torch.as_tensor(baseline["start_" + key], device=args.device)[lanes]
                                 for key in STATE_FIELDS))
        data = torch.as_tensor(baseline["controls"], device=args.device)
        controls = data.reshape(32, round(dt / env.physics_dt), len(CASES), -1)[:, 0, lanes]
        samples = []
        for _ in range(3):
            action = controls.detach().requires_grad_(True)
            state = initial
            torch.cuda.synchronize(args.device)
            begin = perf_counter()
            for control in action.unbind():
                state = physics.step(state, control)
            objective = state.qpos.square().mean() + state.qvel.square().mean()
            torch.cuda.synchronize(args.device)
            forward = perf_counter() - begin
            begin = perf_counter()
            gradient = torch.autograd.grad(objective, action)[0]
            torch.cuda.synchronize(args.device)
            backward = perf_counter() - begin
            if not torch.isfinite(gradient).all():
                raise RuntimeError(f"Nonfinite gradient at batch {batch}")
            free_now, _ = torch.cuda.mem_get_info(args.device)
            samples.append(dict(forward_s=forward, backward_s=backward,
                                gpu_in_use_mib=(total - free_now) / 2**20))
            del state, objective, action, gradient
        rows.append(dict(batch=batch, setup_and_runs_s=perf_counter() - started,
                         baseline_gpu_in_use_mib=(total - free_before) / 2**20, samples=samples))
        del physics
        gc.collect()
        (args.output / "benchmark.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--motion-bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gradient-probe", action="store_true")
    modes.add_argument("--solver-audit", type=int, nargs="+", choices=(10, 20, 50))
    modes.add_argument("--benchmark", type=int, nargs="+", choices=(16, 32, 64, 128))
    parser.add_argument("--observables", choices=("raw", "go2w"), default="raw")
    parser.add_argument("--horizons", type=int, nargs="+", choices=(1, 4, 8, 16, 32), default=(1, 4))
    parser.add_argument("--stable-constraints", action="store_true",
                        help="Compare canonical constraint ordering in the isolated solver audit")
    parser.add_argument("--directions", type=int, default=12)
    parser.add_argument("--surface", choices=("training", "plane"), default="training")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lateral-sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()
    if (args.gradient_probe or args.benchmark or args.solver_audit) and args.baseline is None:
        parser.error("HAD diagnostic modes require --baseline")
    if args.stable_constraints and not args.solver_audit:
        parser.error("Stable constraint ordering is an option of --solver-audit")
    if args.directions < 2:
        parser.error("Use at least two gradient probe directions")
    args.output.mkdir(parents=True, exist_ok=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    baseline = dict(np.load(args.baseline, allow_pickle=False)) if args.baseline else None
    if baseline is not None and "commands" in baseline:
        args.lateral_sign = int(np.sign(baseline["commands"][1, 1]))
    with aligned_source(args.reference, accelerated=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        from go2w_supermimic.core.bridge import Go2WBridge

        with ordered_physics("queued", args.device):
            env, commands = make_env(args, ckpt)
            try:
                bridge = Go2WBridge(env)
                if bridge.to_env != ckpt["env_action_order"] or env.step_dt != ckpt["dt"]:
                    raise ValueError("Checkpoint action order or period does not match the simulation")
                with torch.no_grad():
                    result = run_mjlab(env, bridge, commands, args, ckpt, baseline)
                np.savez_compressed(args.output / "trajectory.npz", **result)
                model = env.sim.mj_model
                summary = dict(checkpoint_sha256=sha256(args.checkpoint),
                               mujoco=mujoco.__version__, warp=wp.__version__,
                               mjwarp_path=mjw.__file__, torch=torch.__version__,
                               cuda_torch=torch.version.cuda, physics_dt=env.physics_dt,
                               decimation=env.cfg.decimation, cases=CASES,
                               surface=args.surface, contact_pairs=[
                                   [mujoco.mjtGeom(v).name for v in pair] for pair in result["contact_pairs"]],
                               actuator_mapping_max_error=float(np.abs(
                                   result["actuator_predictions"] - result["controls"]).max()),
                               state_conversion_max_error=result["state_conversion_errors"].max(axis=0).tolist(),
                               solver=int(model.opt.solver), integrator=int(model.opt.integrator),
                               cone=int(model.opt.cone), iterations=int(model.opt.iterations),
                               linesearch_iterations=int(model.opt.ls_iterations),
                               fraction_at_solver_iteration_limit=(result["iterations"] >= model.opt.iterations).mean(axis=0).tolist())
                if baseline is not None:
                    summary.update(forward=compare(baseline, result),
                                   ctrl_max_error=float(np.abs(baseline["controls"] - result["controls"]).max()),
                                   force_max_error=float(np.abs(baseline["forces"] - result["forces"]).max()),
                                   observation_max_error=float(np.abs(baseline["histories"] - result["histories"]).max()),
                                   motion_terms_max_error=float(np.abs(baseline["motion_terms"] - result["motion_terms"]).max()))
                else:
                    summary["stock_observation_max_error"] = max(result["observation_errors"])
                (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
                if args.gradient_probe:
                    gradients = test_vjp(env, bridge, commands, baseline, args)
                    (args.output / "gradients.json").write_text(json.dumps(gradients, indent=2, allow_nan=False) + "\n")
                if args.solver_audit:
                    audit_solver(env, bridge, commands, baseline, args)
                if args.benchmark:
                    benchmark(env, baseline, args)
            finally:
                env.close()


if __name__ == "__main__":
    main()
