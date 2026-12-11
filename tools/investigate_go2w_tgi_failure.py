"""CPU-only actuator, saved Warp transition, and imagination probes for the Dec 11 run."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import torch

from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
from unisupermimic.rl.algos.supermimic.learner import SuperMimicConfig, SuperMimicLearner
from unisupermimic.rl.algos.supermimic.networks import Policy
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.contract import JOINTS, LAYOUT, mixed_torque
from unisupermimic.tasks.velocity.go2w.env import make_go2w_env
from unisupermimic.tasks.velocity.go2w.tgi_atlas import flat_atlas_boundary


def actuator_order(model):
    joints = {model.joint(name).id: name for name in JOINTS}
    return tuple(joints[int(joint)] for joint in model.actuator_trnid[:, 0])


def position_indices(model):
    return [int(model.joint(name).qposadr[0]) for name in JOINTS]


def velocity_indices(model):
    return [int(model.joint(name).dofadr[0]) for name in JOINTS]


def torque(control, q, v, action):
    return mixed_torque(q, v, action, control.cfg.control, control.default, control.limits)


def load_actor(checkpoint, mdp):
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    actor = Policy(
        50,
        3,
        hist=saved["args"]["hist"],
        hidden=saved["args"]["policy_hidden"],
        num_joints=16,
        goal_mode="direct",
        direct_spec=mdp.policy_spec,
    ).eval()
    actor.load_state_dict(saved["pi"])
    return actor


@torch.no_grad()
def stance_probe(env, model, orders, checkpoints):
    """Use identical Manager physics and replace only the actuator scatter."""
    command = env.command_manager.get_term("velocity")
    control = env.action_manager.get_term("mixed")
    backend_step = env.backend.step_tensor
    order = orders["named"]
    marker = torch.arange(1, len(JOINTS) + 1, dtype=torch.float32)[None, :]
    control._entity.set_joint_effort_target(marker)
    marker_backend = control._entity.data.control_buffer[0].tolist()
    scenarios = [(mode, None) for mode in ("original", "named")]
    scenarios += [("named", checkpoint) for checkpoint in checkpoints]
    cases = {}
    for mode, checkpoint in scenarios:
        command.command_domain.zero_()
        command.curriculum.enabled = False
        command.curriculum.coverage_level.fill_(-1)
        command.curriculum.terrain_level.zero_()
        command.curriculum.terrain_type.zero_()
        env.reset()
        env.set_episode_length_buf(torch.zeros(1, dtype=torch.long))
        command.g.zero_()
        max_error = 0.0
        max_force = 0.0
        first_error = None
        first_collision = None
        substeps = 0
        ctrl_trace = []
        name = mode if checkpoint is None else f"{mode}_{checkpoint.stem}"
        if checkpoint is not None:
            actor = load_actor(checkpoint, command.mdp)
            obs = command.mdp.obs(command.state(), command.a_prev, command.xi, command.f)
            history = obs[:, None].expand(-1, actor.hist, -1).clone()

        def step(ctrl, nsteps=1):
            nonlocal max_error, first_error, substeps
            substeps += 1
            expected = control.tensor_target[:, order]
            if mode == "named":
                ctrl = expected.contiguous()
            error = float((ctrl - expected).abs().max())
            max_error = max(max_error, error)
            if first_error is None and error > 1e-5:
                first_error = substeps
                ctrl_trace.extend((expected[0].tolist(), ctrl[0].tolist()))
            return backend_step(ctrl, nsteps)

        env.backend.step_tensor = step
        try:
            for index in range(250):
                action = (
                    torch.zeros_like(marker) if checkpoint is None else actor(history, command.g)
                )
                output = env.step(action)
                peak = float(env.velocity_terrain_tags["nonwheel_peak_n"][0])
                max_force = max(max_force, peak)
                if first_collision is None and peak >= 60:
                    first_collision = index + 1
                if output.terminated[0] or output.truncated[0]:
                    break
                if checkpoint is not None:
                    obs = command.mdp.obs(command.state(), command.a_prev, command.xi, command.f)
                    history = torch.cat((history[:, 1:], obs[:, None]), 1)
        finally:
            env.backend.step_tensor = backend_step
        state = env.velocity_next_state
        cases[name] = dict(
            steps=index + 1,
            root=state[0][0].tolist(),
            up=float(state[1][0, 2, 2]),
            fallen=bool(env.termination_manager.get_term("fallen")[0]),
            severe=bool(env.velocity_terrain_tags["nonwheel_collision"][0, 1]),
            terminated=bool(output.terminated[0]),
            first_ctrl_error_substep=first_error,
            max_ctrl_error_nm=max_error,
            first_ctrl_error_expected_and_issued_nm=ctrl_trace,
            first_severe_step=first_collision,
            peak_nonwheel_n=max_force,
        )
    return dict(
        logical_order=JOINTS,
        backend_order=actuator_order(model),
        logical_marker=marker[0].tolist(),
        submitted_marker=marker_backend,
        correct_marker=marker[0, order].tolist(),
        cases=cases,
        model_options=dict(
            timestep=model.opt.timestep,
            impratio=model.opt.impratio,
            cone=int(model.opt.cone),
        ),
    )


@torch.no_grad()
def replay_probe(replay, model, control, orders):
    """Use true Warp transitions from the first three airborne control steps."""
    data = replay["data"]
    q_indices = position_indices(model)
    v_indices = velocity_indices(model)
    d = mujoco.MjData(model)
    results = {}
    for ep_step in range(3):
        picks = (
            (data["ep_step"] == ep_step)
            & (data["command_domain"] == 0)
            & ~data["done"]
            & data["contact_valid"]
            & ~data["wheel_contact"].any(-1)
        ).nonzero()
        picks = picks[torch.randperm(len(picks))[:64]]
        errors = {name: [] for name in orders}
        for row, slot in picks.tolist():
            s = data["s"][row, slot]
            s1 = data["s1"][row, slot]
            action = data["a"][row, slot][None]
            rotation = unflatten_state(s, LAYOUT)[1]
            trial = {}
            for name, order in orders.items():
                mujoco.mj_resetData(model, d)
                d.qpos[:7] = s[:7].numpy()
                d.qvel[:3] = s[7:10].numpy()
                d.qvel[3:6] = (rotation.T @ s[10:13]).numpy()
                d.qpos[q_indices[:12]] = s[13:25].numpy()
                d.qvel[v_indices] = s[25:].numpy()
                mujoco.mj_forward(model, d)
                contact_free = True
                for _ in range(4):
                    q = torch.tensor(d.qpos[q_indices[:12]], dtype=torch.float32)[None]
                    v = torch.tensor(d.qvel[v_indices], dtype=torch.float32)[None]
                    d.ctrl[:] = torque(control, q, v, action)[0, order].numpy()
                    mujoco.mj_step(model, d)
                    contact_free &= d.ncon == 0
                if not contact_free:
                    break
                trial[name] = np.concatenate(
                    (
                        d.qvel[v_indices[:12]] - s1[25:37].numpy(),
                        d.qvel[v_indices[12:]] - s1[37:41].numpy(),
                    )
                )
            if len(trial) == len(orders):
                for name in orders:
                    errors[name].append(trial[name])
        results[ep_step] = {
            name: dict(
                n=len(rows),
                leg_velocity_rmse_rad_s=float(np.sqrt(np.square(np.stack(rows)[:, :12]).mean())),
                wheel_velocity_rmse_rad_s=float(np.sqrt(np.square(np.stack(rows)[:, 12:]).mean())),
            )
            for name, rows in errors.items()
            if rows
        }
    return results


def imagination_probe(env, saved, output_dir):
    """Measure the continuation incentive on exactly the saved model and recent Replay."""
    cfg = replace(SuperMimicConfig(**saved["args"]), log_backend="none")
    learner = SuperMimicLearner(env, cfg, output_dir, device="cpu", backend="mujoco")
    learner.pi.load_state_dict(saved["pi"])
    learner.wm.load_state_dict(saved["wm"])
    learner.critic.load_state_dict(saved["critic"])
    for net in (learner.wm, learner.critic):
        net.requires_grad_(False)
    replay = saved["replay"]
    buffer = learner.buffer
    # Bind the memory-mapped ring read-only. No optimizer or replay copy is loaded.
    buffer.data = replay["data"]
    buffer.T, buffer.N = replay["T"], replay["N"]
    buffer.size, buffer.ptr = replay["size"], replay["ptr"]
    start, history = learner._sample_valid_starts(cfg.pi_batch)
    mdp = learner.mdp
    state = learner._unflatten_state(start["s"])
    frames, context, goal = start["f"], start["xi"], start["g"]
    normalized = mdp.normalize_context(context)
    previous_action = start["a_prev"]
    with torch.no_grad():
        obs = mdp.obs(
            learner._unflatten_state(history["s"]), history["a_prev"], history["xi"], history["f"]
        )
    obs = mdp.add_noise(obs)
    states = [state]
    actions, collisions, frame_trace = [], [], []
    for _ in range(cfg.horizon):
        state, action, obs, frames, goal, aux = learner._imag_step(
            state, obs, previous_action, frames, context, normalized, goal
        )
        states.append(state)
        actions.append(action)
        frame_trace.append(frames)
        previous_action = action
        collisions.append(aux["nonwheel_collision"].sigmoid())

    def flatten(stack):
        return torch.stack(stack).flatten(0, 1)

    previous_states = tuple(flatten(group) for group in zip(*states[:-1]))
    next_states = tuple(flatten(group) for group in zip(*states[1:]))
    collision = flatten(collisions)
    rewards = mdp.reward_transition(
        previous_states,
        next_states,
        goal.repeat(cfg.horizon, 1),
        flatten(actions),
        flatten([start["a_prev"], *actions[:-1]]),
        collision=collision[:, 0] * (1 - collision[:, 1]),
        **mdp.imagination_reward_kwargs(start, cfg.horizon),
    ).view(cfg.horizon, cfg.pi_batch)
    geometric = mdp.soft_termination(next_states, flatten(frame_trace))
    boundary = (start["command_domain"] == 0).repeat(cfg.horizon)
    boundary &= flat_atlas_boundary(next_states[0])
    dones = torch.where(boundary, 1.0, torch.maximum(geometric, collision[:, 1]))
    dones = dones.view_as(rewards)
    value = learner.critic(learner._critic_input(state, frames, normalized, goal))
    normalizer = saved["value_normalization"]
    bootstrap = value * normalizer["std"] + normalizer["mean"]
    discount = cfg.gamma ** torch.arange(cfg.horizon).unsqueeze(-1)

    def objective(terminal):
        alive = torch.cumprod(1 - terminal, 0)
        before = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
        return (discount * before * rewards).sum(0) + cfg.gamma**cfg.horizon * alive[-1] * bootstrap

    full = objective(dones)
    d_objective = torch.autograd.grad(full.sum(), dones, retain_graph=True)[0]
    d_collision = torch.autograd.grad(full.sum(), collision, retain_graph=True)[0][:, 1]
    d_collision = d_collision.view_as(rewards)
    params = tuple(learner.pi.parameters())

    def gradient(target, retain_graph=False):
        blocks = torch.autograd.grad(target.mean(), params, retain_graph=retain_graph)
        return torch.cat([block.flatten() for block in blocks])

    full_grad = gradient(full, retain_graph=True)
    detached_grad = gradient(objective(dones.detach()))
    cosine = torch.nn.functional.cosine_similarity(full_grad, detached_grad, dim=0)
    return dict(
        seed=cfg.seed,
        batch=cfg.pi_batch,
        steps=cfg.horizon,
        start_domain_counts=torch.bincount(start["command_domain"], minlength=8).tolist(),
        value_mean=float(bootstrap.detach().mean()),
        negative_value_fraction=float((bootstrap < 0).float().mean()),
        mean_reward_by_step=rewards.detach().mean(-1).tolist(),
        collision_probability_by_step=collision.detach()[:, 1].view_as(rewards).mean(-1).tolist(),
        collision_dominates_fraction=float(
            ((collision[:, 1] > geometric) & ~boundary).float().mean()
        ),
        higher_termination_improves_objective_by_step=(d_objective > 1e-7)
        .float()
        .mean(-1)
        .tolist(),
        higher_severe_probability_improves_objective_by_step=(d_collision > 1e-7)
        .float()
        .mean(-1)
        .tolist(),
        higher_severe_probability_improves_objective_first_3=float(
            (d_collision[:3] > 1e-7).float().mean()
        ),
        actor_gradient_norm=float(full_grad.norm()),
        detached_continuation_actor_gradient_norm=float(detached_grad.norm()),
        gradient_delta_norm=float((full_grad - detached_grad).norm()),
        gradient_cosine=float(cosine),
    )


def mapped_evaluation(env, order, checkpoints):
    from tools.evaluate_go2w_tgi_blind_v1 import cases, rollout

    control = env.action_manager.get_term("mixed")
    backend_step = env.backend.step_tensor

    def step(_ctrl, nsteps=1):
        return backend_step(control.tensor_target[:, order].contiguous(), nsteps)

    env.backend.step_tensor = step
    try:
        scene_cases = list(cases((2026,), compact=True))
        results = {}
        for checkpoint in checkpoints:
            actor = load_actor(checkpoint, env.supermimic_mdp)
            results[checkpoint.stem] = [rollout(actor, env, [case])[0] for case in scene_cases]
        return results
    finally:
        env.backend.step_tensor = backend_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mapped-evaluation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    saved = torch.load(args.run / "last.pt", map_location="cpu", mmap=True, weights_only=True)
    task = load_config(
        "go2w_tgi_blind_v1", json.loads((args.run / "env_overrides.json").read_text())
    )
    task.collector_tensor_device = "cpu"
    env = make_go2w_env(task, 1, "mujoco")
    try:
        if saved["task_contract"] != env.supermimic_contract:
            raise ValueError("Saved training contract differs from the CPU audit scene")
        model = env.get_playback_model(0)
        orders = dict(
            original=list(range(len(JOINTS))),
            named=[JOINTS.index(name) for name in actuator_order(model)],
        )
        checkpoints = [args.run / "best.pt", args.run / "latest_actor.pt"]
        evidence = dict(
            iteration=saved["iteration"],
            stance=stance_probe(env, model, orders, checkpoints),
            warp_replay=replay_probe(
                saved["replay"],
                model,
                env.action_manager.get_term("mixed"),
                orders,
            ),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2) + "\n")
        with TemporaryDirectory(prefix="go2w-tgi-audit-") as learner_logs:
            evidence["imagination"] = imagination_probe(env, saved, learner_logs)
        evidence["historical_actor_start_fraction"] = float(
            saved["extra_state"]["tgi_actor_historical_fraction"]
        )
        evidence["historical_success_windows"] = int(saved["replay"]["history"]["protected"].sum())
        if args.mapped_evaluation:
            evidence["mapped_evaluation"] = mapped_evaluation(env, orders["named"], checkpoints)
        args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    finally:
        env.close()
        env.backend.close()


if __name__ == "__main__":
    main()
