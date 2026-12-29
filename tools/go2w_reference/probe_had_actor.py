"""Frozen H32 Actor directional derivatives from captured Go2W physics states."""

import argparse
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import sys

import numpy as np
import torch

from had_physics import Go2WActuatorTargets, Go2WState, HADPhysics, PhysicsState
from reference_source import TOOL_DIR, aligned_source
from training_acceleration import ordered_physics
from validate_had_physics import CASES, STATE_FIELDS, make_env


def run(args, checkpoint, snapshot, env, commands):
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.had_training import HADRollout
    from go2w_supermimic.core.imagine import frozen, make_imagined_step, rollout
    from go2w_supermimic.core.motion_estimator import latest_frame
    from go2w_supermimic.core.phase_invariant_tracking import PhaseWindows
    from go2w_supermimic.core.policy import Network, StatefulActor
    from go2w_supermimic.core.precision_optimization import load_config
    from go2w_supermimic.core.reference_tracking import COMMAND, ReferenceBank
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from go2w_supermimic.core.terrain_world_model import TerrainWorldModel

    env.reset(seed=args.seed)
    field = TerrainField.from_env(env)
    bridge = TerrainBridge(env, field)
    decode = Go2WState(bridge)
    encode = Go2WActuatorTargets(env, bridge)
    initial = PhysicsState(*(torch.as_tensor(snapshot["start_" + key], device=args.device)
                             for key in STATE_FIELDS))
    history = torch.as_tensor(snapshot["start_obs"], device=args.device)
    wrapper = StatefulActor(checkpoint, args.device)
    actor, estimator = wrapper.policy.actor, wrapper.policy.estimator
    with torch.no_grad():
        prev_recurrent = torch.as_tensor(snapshot["start_recurrent"], device=args.device)
        recurrent, _, _ = estimator(latest_frame(history), prev_recurrent, history.new_zeros(len(history)))
    config = checkpoint["config"]
    target_state = checkpoint["target_critic"]
    critic = Network(target_state["net.0.weight"].shape[1], 1, tuple(config["critic_hidden"])).to(args.device)
    critic.load_state_dict(target_state)
    wm = TerrainWorldModel.from_checkpoint(checkpoint["world_model"], device=args.device)
    constants = dict(default_q=decode.default_q,
                     limits=bridge.robot.data.soft_joint_pos_limits[0, bridge.legs],
                     nonwheel_collision=True)
    constants["precision_optimization"] = load_config(TOOL_DIR / "precision_post_training_config.json")
    constants["reference_tracking"] = checkpoint["reference_tracking_config"]
    constants["reference_gamma"] = config["gamma"]
    bank = ReferenceBank.load(args.motion_bank, decode.default_q, args.device)
    bank.configure_episodes(constants["reference_tracking"], "C", 32, env.step_dt)
    constants["phase_windows"] = PhaseWindows(bank, constants["reference_tracking"], env.step_dt)
    ids = torch.tensor([bank.lookup(command) for command in commands.cpu()], device=args.device)
    frames = torch.as_tensor(snapshot["frames"], device=args.device)
    state, pose = decode(initial.qpos, initial.qvel)
    seed = dict(state=state, previous=latest_frame(history)[:, 34:50][:, bridge.to_canonical],
                history=history, command=commands, world_pose=pose, recurrent=recurrent,
                context=bridge.context(), bias=bridge.robot.data.encoder_bias[:, bridge.legs],
                reference=bank.sequence(ids, frames, 33), reference_id=ids[:, None],
                reference_frame=frames[:, None], reference_nominal=bank.commands[ids],
                reference_remaining=bank.episode_steps(ids, frames)[:, None],
                reference_origin_pose=bank.origin_pose(ids, frames, pose),
                reference_error=state.new_zeros((len(state), 3)))
    seed.update({f"physics_{item.name}": getattr(initial, item.name) for item in fields(initial)})
    seed["physics_env_ids"] = torch.arange(len(state), device=args.device)
    replay_only = args.replay_actions is not None or args.replay_actors is not None
    physics = None if replay_only or args.segments else HADPhysics(env)
    segmented = HADRollout(env, bridge, stable_order=args.stable_constraints) if args.segments and not replay_only else None
    methods = ("world_model", *(f"had_h{n}" for n in args.segments)) if args.segments else ("world_model", "had")
    model = env.sim.mj_model
    world_geometry = torch.as_tensor(model.body_rootid[model.geom_bodyid] != bridge.base.item(),
                                     device=args.device)
    wheels = torch.zeros_like(world_geometry)
    wheels[bridge.geoms.long()] = True

    def evaluate(policy, backend):
        physical = initial
        safety_flags = []
        measurements = []

        def had_step(action, old_pose):
            nonlocal physical
            target = encode(action)
            for _ in range(physics.decimation):
                physical = physics.substep(physical, target)
                # The check-only objective accepts contact-free bodies and
                # wheel-ground contact. Flag other collisions for the report.
                wp = physics.wp
                contacts = physics.outputs.contact
                geometry = wp.to_torch(contacts.geom).long().clamp(0, len(wheels) - 1)
                world = wp.to_torch(contacts.worldid).long().clamp(0, len(CASES) - 1)
                count = wp.to_torch(physics.outputs.nacon).reshape(-1)[0]
                enabled = torch.arange(len(geometry), device=args.device) < count
                support = (world_geometry[geometry] & ~wheels[geometry]).any(-1) & wheels[geometry].any(-1)
                other = enabled & ~support
                unsafe = torch.zeros(len(CASES), dtype=torch.long, device=args.device).scatter_add_(
                    0, world, other.long()).bool()
                safety_flags.append(unsafe)
            next_state, next_pose = decode(physical.qpos, physical.qvel)
            return next_state, pose_delta(old_pose, next_pose), None, None

        def real_step(action, old_pose):
            _, _, failure, timeout, _ = env.step(bridge.env_action(action))
            if (failure | timeout).any():
                raise RuntimeError("Action-sequence probe crossed a physical reset")
            next_state = bridge.state()
            axle_z = env.sim.data.geom_xmat[:, bridge.geoms].reshape(-1, 4, 3, 3)[..., 2, 2]
            lift = (env.sim.data.geom_xpos[:, bridge.geoms, 2] - .026 * axle_z.abs()
                    - .086 * (1. - axle_z.square()).clamp_min(0.).sqrt())
            from go2w_supermimic.core.motion_estimator import horizontal_velocity
            roll = torch.atan2(-next_state[:, 2], -next_state[:, 3])
            measurements.append(torch.cat((horizontal_velocity(next_state)[:, 1:2],
                                           bridge.contacts()[:, :4], lift, roll[:, None]), dim=-1))
            return next_state, pose_delta(old_pose, bridge.pose()), None, None

        if backend == "physical_reference":
            expected = commands[:, None].expand(-1, 33, -1)
            torch.testing.assert_close(seed["reference"][..., COMMAND], expected)
            env.reset(seed=args.seed)
            for key, value in zip(STATE_FIELDS, vars(initial).values(), strict=True):
                getattr(env.sim.data, key).copy_(value)
            env.sim.forward()
            env.sim.sense()
        rollout_kwargs = dict(horizon=32, dt=env.step_dt, gamma=config["gamma"], lam=config["lam"],
                              field=field, estimator=estimator, noise=False)
        if backend.startswith("had_h"):
            segmented.segment_length = int(backend.removeprefix("had_h"))
            loss, _, _ = segmented(wm, policy, critic, seed, constants, {}, bridge.to_env, **rollout_kwargs)
            return loss, None
        dynamics = {"had": had_step, "world_model": None, "physical_reference": real_step}[backend]
        measure_objective = backend == "physical_reference" and bool(args.segments)
        step = make_imagined_step(wm, policy, constants, {}, bridge.to_env, dt=env.step_dt,
                                  noise=False, field=field, estimator=estimator,
                                  dynamics=dynamics, objective_diagnostics=measure_objective)
        result = rollout(wm, policy, critic, seed, constants, {}, bridge.to_env,
                         step_fn=step, objective_diagnostics=measure_objective, **rollout_kwargs)
        loss = result[0]
        unsafe = bool(torch.stack(safety_flags).any().item()) if backend == "had" else None
        if backend == "physical_reference":
            from evaluate_had_checkpoints import support_metrics

            trace = torch.stack(measurements).cpu().numpy()
            unsafe = {
                name: dict(mean_vy_m_s=float(column[:, 0].mean()),
                           vy_rmse=float(np.sqrt(np.mean((column[:, 0] - float(command[1]))**2))),
                           roll_rms_deg=float(np.rad2deg(np.sqrt(np.mean(column[:, 9]**2)))),
                           **support_metrics(column[:, 1:5] > .5, column[:, 0], column[:, 5:9],
                                             env.step_dt, float(command[1])))
                for name, column, command in zip(CASES, trace.transpose(1, 0, 2), commands.cpu(), strict=True)
            }
            if measure_objective:
                for lane, name in enumerate(CASES):
                    unsafe[name]["costs"] = {k: float(v[lane]) for k, v in result[3]["components"].items()}
        return loss, unsafe

    class ActionSequence:
        actor_wheel_vel = True
        scan_dim = 0
        history = checkpoint["history"]

        def __init__(self, actions):
            self.sequence = iter(actions.unbind())

        def __call__(self, _observation):
            return next(self.sequence)

    if args.replay_actions is not None:
        trajectories = {}
        with torch.no_grad(), np.load(args.replay_actions, allow_pickle=False) as actions:
            for name in actions.files:
                sequence = torch.as_tensor(actions[name], device=args.device)
                score, measures = evaluate(ActionSequence(sequence), "physical_reference")
                trajectories[name] = dict(actor_objective=float(score), physical=measures)
        args.output.write_text(json.dumps(trajectories, indent=2, allow_nan=False) + "\n")
        return

    if args.replay_actors is not None:
        trajectories = {}
        models = torch.load(args.replay_actors, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, weights in models.items():
                actor.load_state_dict(weights)
                score, measures = evaluate(actor, "physical_reference")
                trajectories[name] = dict(actor_objective=float(score), physical=measures)
        args.output.write_text(json.dumps(trajectories, indent=2, allow_nan=False) + "\n")
        return

    if args.optimization_steps:
        trajectories, results = {}, {}
        base_actions = torch.as_tensor(snapshot["actions"], device=args.device)
        trajectories["initial"] = base_actions.cpu().numpy()
        with frozen(wm, critic, estimator):
            for backend in methods:
                actions = torch.nn.Parameter(base_actions.clone())
                optimizer = torch.optim.Adam([actions], lr=.003)
                results[backend] = []
                for i in range(args.optimization_steps + 1):
                    objective, unsafe = evaluate(ActionSequence(actions), backend)
                    results[backend].append(dict(iteration=i, actor_objective=float(objective.detach()),
                                                 nonwheel_contacts=unsafe))
                    trajectories[f"{backend}_{i}"] = actions.detach().cpu().numpy().copy()
                    if i < args.optimization_steps:
                        optimizer.zero_grad()
                        objective.backward()
                        if not torch.isfinite(actions.grad).all():
                            raise RuntimeError("Nonfinite action gradient")
                        optimizer.step()
                        with torch.no_grad():
                            actions.clamp_(-1., 1.)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(args.output.with_suffix(".npz"), **trajectories)
        return

    if args.actor_optimization_steps:
        from go2w_supermimic.core.train import finish_update

        results, models = {}, {}
        start = deepcopy(actor.state_dict())
        params = tuple(actor.parameters())
        with frozen(wm, critic, estimator):
            for backend in methods:
                actor.load_state_dict(start)
                optimizer = torch.optim.Adam(params)
                if not args.fresh_actor_adam:
                    optimizer.load_state_dict(deepcopy(checkpoint["optimizers"][1]))
                else:
                    optimizer.param_groups[0]["lr"] = checkpoint["scheduler_state"]["actor_lr"]
                results[backend] = []
                for iteration in range(args.actor_optimization_steps + 1):
                    models[f"{backend}_{iteration}"] = {name: value.detach().cpu().clone()
                                                          for name, value in actor.state_dict().items()}
                    row = dict(iteration=iteration)
                    results[backend].append(row)
                    if iteration == args.actor_optimization_steps:
                        break
                    optimizer.zero_grad(set_to_none=True)
                    objective, _ = evaluate(actor, backend)
                    objective.backward()
                    gradient = [p.grad.detach().flatten().clone() for p in params]
                    before = [p.detach().clone() for p in params]
                    if not finish_update(optimizer, params, config["actor_grad_clip_element"]):
                        raise RuntimeError(f"{backend} optimizer rejected a probe update")
                    update = torch.cat([(p.detach() - value).flatten() for p, value in zip(params, before, strict=True)])
                    row.update(training_loss=float(objective.detach()), update_norm=float(update.norm()),
                               descent_cosine=float(torch.nn.functional.cosine_similarity(-torch.cat(gradient), update, dim=0)))
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        torch.save(models, args.output.with_suffix(".pt"))
        return

    directions = []
    weight = actor.net[-1].weight
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    for _ in range(args.directions):
        direction = torch.randn(weight.shape, generator=rng, device=args.device)
        directions.append(direction / direction.norm())
    start_weight = weight.detach().clone()
    results = {}
    try:
        with frozen(wm, critic, estimator):
            for backend in methods:
                loss, unsafe = evaluate(actor, backend)
                gradient = torch.autograd.grad(loss, weight)[0]
                projected = torch.stack([(gradient * direction).sum() for direction in directions])
                measurements = []
                with torch.no_grad():
                    for eps in (.001, .003, .01):
                        differences, failures = [], []
                        for direction in directions:
                            weight.copy_(start_weight + eps * direction)
                            plus, plus_failed = evaluate(actor, backend)
                            weight.copy_(start_weight - eps * direction)
                            minus, minus_failed = evaluate(actor, backend)
                            differences.append((plus - minus) / (2 * eps))
                            failures.append(bool(plus_failed or minus_failed))
                        fd = torch.stack(differences)
                        measurements.append(dict(eps=eps, finite_difference=fd.tolist(),
                                                 nonwheel_contacts=failures,
                                                 cosine=float(torch.nn.functional.cosine_similarity(projected, fd, dim=0))))
                    weight.copy_(start_weight)
                results[backend] = dict(actor_objective=float(loss.detach()), base_nonwheel_contacts=unsafe,
                                        gradient_norm=float(gradient.norm()), projected=projected.tolist(),
                                        measurements=measurements)
                args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    finally:
        with torch.no_grad():
            weight.copy_(start_weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--directions", type=int, default=4)
    parser.add_argument("--segments", nargs="+", type=int, choices=(4, 8, 16, 32))
    parser.add_argument("--fresh-actor-adam", action="store_true")
    parser.add_argument("--stable-constraints", action="store_true",
                        help="Probe canonical contact and constraint ordering in the isolated HAD workspace")
    probe_mode = parser.add_mutually_exclusive_group()
    probe_mode.add_argument("--optimization-steps", type=int, default=0)
    probe_mode.add_argument("--actor-optimization-steps", type=int, default=0)
    probe_mode.add_argument("--replay-actions", type=Path)
    probe_mode.add_argument("--replay-actors", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.directions < 2 or min(args.optimization_steps, args.actor_optimization_steps) < 0:
        parser.error("Use a new report path and at least two random directions")
    if (args.actor_optimization_steps or args.replay_actors) and not args.segments:
        parser.error("Use --segments for the controlled Actor update and replay probes")
    if args.segments and not (args.actor_optimization_steps or args.optimization_steps or
                             args.replay_actions or args.replay_actors):
        parser.error("Use the trainer's Replay gradient audit for segmented finite differences")
    if args.stable_constraints and not (args.segments and (args.actor_optimization_steps or args.optimization_steps)):
        parser.error("Stable ordering is a diagnostic option for the optimization probes")
    args.surface = "training"
    args.lateral_sign = 1
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with np.load(args.snapshot, allow_pickle=False) as file:
        snapshot = dict(file)
    if "commands" in snapshot:
        args.lateral_sign = int(np.sign(snapshot["commands"][1, 1]))
    if "start_recurrent" not in snapshot:
        parser.error("Capture fresh stock trajectories including the Estimator recurrent state")
    with aligned_source(args.reference, accelerated=True, had_probe=True,
                        optimization_config=TOOL_DIR / "precision_post_training_config.json",
                        motion_estimation_config=TOOL_DIR / "motion_estimation_config.json") as source:
        sys.path.insert(0, str(source))
        with ordered_physics("queued", args.device):
            env, commands = make_env(args, checkpoint)
            try:
                run(args, checkpoint, snapshot, env, commands)
            finally:
                env.close()


if __name__ == "__main__":
    main()
