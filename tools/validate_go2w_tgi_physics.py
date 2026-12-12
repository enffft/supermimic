"""Compare TGI MuJoCo and Warp physical transitions from identical controls."""

import argparse
import json
from pathlib import Path

import mujoco
import torch
from unilab.base.process_device import configure_backend_process_device

from tools.validate_go2w_tgi_gpu import confirm_idle
from unisupermimic.rl.algos.supermimic.geometry import flatten_state, matvec
from unisupermimic.rl.contracts.supermimic import SUPERMIMIC_TRANSITION_KEY
from unisupermimic.tasks.velocity.go2.heightfield import TerrainHeightField
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.contract import DEFAULT_Q, JOINTS, mixed_torque
from unisupermimic.tasks.velocity.go2w.env import make_go2w_env
from unisupermimic.tasks.velocity.go2w.tgi import (
    TerrainGroundingCfg,
    adaptive_reward,
    terrain_query,
)
from unisupermimic.tasks.velocity.go2w.tgi_contacts import CONTACT_NAMES

NAMES = (
    "stand",
    "forward",
    "left_perturbation",
    "level0_step_approach",
    "level0_step_edge",
    "level0_stair_edge",
    "shallow_body_impact",
    "body_impact",
    "oblique_body_impact",
    "fast_flat_7.5m",
    "flat_exit",
    "right_perturbation",
    "yaw",
)
DOMAINS = (0, 0, 0, 4, 4, 6, 0, 0, 0, 0, 0, 0, 0)


def prepare(env):
    term = env.command_manager.get_term("velocity")
    cur = term.curriculum
    cur.enabled = False
    cur.coverage_level.fill_(-1)
    term.command_domain.copy_(torch.tensor(DOMAINS, device=env.device))
    cur.terrain_type.copy_((term.command_domain - 1).clamp_min(0))
    cur.terrain_level.zero_()
    env.reset()
    env.set_episode_length_buf(torch.zeros(env.num_envs, dtype=torch.long, device=env.device))
    views = env.backend.get_state_views(("qpos", "qvel"), device=env.device)
    qpos, qvel = views["qpos"].clone(), views["qvel"].clone()
    root = qpos[:, term.root_q].clone()
    root[4:6, 0] += 0.67
    root[6:9, 2] = root.new_tensor([0.13, 0.12, 0.12])
    angles = root.new_tensor([0.7, 1.2, -1.2])
    root[6:9, 3] = (angles / 2).cos()
    root[6:9, 4] = (angles / 2).sin()
    root[9, 0] = 7.5
    root[10, 0] = 23.65
    qpos[:, term.root_q] = root
    qvel[7:9, term.root_v[2]] = qvel.new_tensor([-0.6, -1.5])
    env.backend.set_state_tensor(
        torch.arange(len(NAMES), device=env.device), qpos.contiguous(), qvel.contiguous()
    )
    term.bind_read_phase()
    return term


def install_probes(env, term):
    probes = {}
    action = env.action_manager.get_term("mixed")
    initial_action = action.apply_actions

    def capture_pd():
        view = env.backend.get_state_views(("qpos", "qvel"), device=env.device)
        expected = mixed_torque(
            view["qpos"][:, action.q_indices],
            view["qvel"][:, action.v_indices],
            action.executed_raw,
            action.cfg.control,
            action.default,
            action.limits,
        )
        initial_action()
        probes.setdefault("pd_error", []).append((expected - action.tensor_target).abs().amax())
        probes.setdefault("pd_torque", []).append(action.tensor_target.detach().clone())

    action.apply_actions = capture_pd
    model = env.get_playback_model(0)
    if isinstance(model, (str, Path)):
        model = mujoco.MjModel.from_xml_path(str(model))
    physical_order = [
        JOINTS.index(model.joint(int(joint)).name) for joint in model.actuator_trnid[:, 0]
    ]
    physical_index = torch.tensor(physical_order, device=env.device)
    backend_step = env.backend.step_tensor

    def capture_control(ctrl, nsteps=1):
        expected = action.tensor_target.index_select(1, physical_index)
        probes.setdefault("routing_error", []).append((expected - ctrl).abs().amax())
        return backend_step(ctrl, nsteps)

    env.backend.step_tensor = capture_control
    compute_termination = env._compute_termination_and_reset_flags

    def capture_post():
        packet = env.scene.read_plan.sensor_tensor_views(term.robot, CONTACT_NAMES)
        sensors = torch.stack([packet.values[name] for name in CONTACT_NAMES], -2)
        post = term.state()
        probes["pre_reset_state"] = flatten_state(post)
        probes["wheel_body_force"] = matvec(
            post[1].transpose(-1, -2).unsqueeze(-3), sensors[:, :4, 1:]
        ).flatten(-2)
        compute_termination()

    env._compute_termination_and_reset_flags = capture_post
    return probes


def standing_and_single_motor(env, term, probe):
    term.command_domain.zero_()
    term.curriculum.terrain_level.zero_()
    term.curriculum.terrain_type.zero_()
    env.reset()
    env.set_episode_length_buf(torch.zeros(env.num_envs, dtype=torch.long, device=env.device))
    actions = torch.zeros(env.num_envs, 16, device=env.device)
    # Separate rows exercise a left leg and both signs on different wheels.
    actions[0, 0], actions[1, 12], actions[2, 15] = 0.12, 0.25, -0.25
    probe["routing_error"] = []
    env.step(actions)
    requested = env.action_manager.get_term("mixed").tensor_target
    actual = env.velocity_measured_torque.clone()
    error = (actual - requested).abs().max().item()
    if error > 2e-4 or not (actual[0, 0] > 0 and actual[1, 12] > 0 and actual[2, 15] < 0):
        raise RuntimeError("Named leg/wheel command does not match measured actuator force")
    env.reset()
    markers = torch.linspace(-0.15, 0.15, 16, device=env.device).expand_as(actions)
    env.step(markers)
    marker_error = (
        env.velocity_measured_torque - env.action_manager.get_term("mixed").tensor_target
    ).abs().max().item()
    if marker_error > 2e-4 or torch.stack(probe["routing_error"]).max() > 1e-6:
        raise RuntimeError("Asymmetric sixteen-column control failed the routing check")
    env.reset()
    env.set_episode_length_buf(torch.zeros(env.num_envs, dtype=torch.long, device=env.device))
    actions.zero_()
    for _ in range(250):
        output = env.step(actions)
        if bool((output.terminated | output.truncated).any()):
            raise RuntimeError("Zero-action flat stance reset before 5 seconds")
    upright = float(env.velocity_next_state[1][:, 2, 2].min())
    if upright < 0.95 or torch.stack(probe["routing_error"]).max() > 1e-6:
        raise RuntimeError("Standing posture or physical actuator order mismatch")
    return dict(
        seconds=5.0, rows=env.num_envs, minimum_final_upright=upright,
        pulse_measured_nm=actual[[0, 1, 2], [0, 12, 15]].tolist(),
        pulse_max_torque_error_nm=error, marker_max_torque_error_nm=marker_error,
    )


def controls(device):
    action = torch.zeros(len(NAMES), 16, device=device)
    action[1, 12:] = 0.12
    action[2, :12:3] = 0.10
    action[11, :12:3] = -0.10
    action[3:6, 12:] = 0.13
    action[9, 12:] = 0.57
    action[12, 12:] = action.new_tensor([-0.12, 0.12, -0.12, 0.12])
    return action


def physical_run(steps, profile="go2w_tgi_blind_v1"):
    from contextlib import ExitStack

    names = ("mujoco", "mjwarp")
    configure_backend_process_device("mjwarp", "cuda:0")
    with ExitStack() as cleanup:
        envs = {}
        for name in names:
            cfg = load_config(profile)
            if name == "mujoco":
                cfg.collector_tensor_device = "cpu"
            envs[name] = env = make_go2w_env(cfg, len(NAMES), name)
            cleanup.callback(env.backend.close)
            cleanup.callback(env.close)
        terms = {name: prepare(env) for name, env in envs.items()}
        probes = {name: install_probes(env, terms[name]) for name, env in envs.items()}
        traces = {name: [] for name in names}
        actions = {name: controls(env.device) for name, env in envs.items()}

        for _ in range(steps):
            for name, env in envs.items():
                probe = probes[name]
                probe["pd_error"] = []
                probe["pd_torque"] = []
                probe["routing_error"] = []
                state = env.step(actions[name])
                transition = state.info[SUPERMIMIC_TRANSITION_KEY]
                for key in ("s", "s1", "a", "wheel_force", "r"):
                    if not transition[key].isfinite().all():
                        raise RuntimeError(f"{name} emitted nonfinite {key}")
                torch.testing.assert_close(transition["a"], env.velocity_executed_action)
                torch.testing.assert_close(transition["a"], actions[name])
                torch.testing.assert_close(transition["s1"], probe["pre_reset_state"])
                torch.testing.assert_close(
                    100 * transition["wheel_force"].sinh(),
                    probe["wheel_body_force"],
                    rtol=2e-5,
                    atol=2e-4,
                )
                tags = env.velocity_terrain_tags
                peak, last = tags["nonwheel_peak_n"], tags["nonwheel_last_n"]
                cfg = terms[name].mdp.grounding
                expected = torch.stack(
                    (
                        (peak >= cfg.collision_light_n) & (peak < cfg.collision_severe_n),
                        peak >= cfg.collision_severe_n,
                    ),
                    -1,
                )
                if not torch.equal(transition["nonwheel_collision"], expected):
                    raise RuntimeError("Collision labels differ from the control-period maximum")
                if not (transition["term"] | ~expected[:, 1]).all():
                    raise RuntimeError("Severe collision failed to terminate")
                post_reset = env.current_info()["s"]
                done = transition["done"]
                if (
                    done.any()
                    and torch.isclose(post_reset[done], transition["s1"][done]).all(-1).any()
                ):
                    raise RuntimeError("Terminal replay endpoint was overwritten by reset")
                traces[name].append(
                    dict(
                        state=transition["s1"].cpu(),
                        done=done.cpu(),
                        term=transition["term"].cpu(),
                        peak_n=peak.cpu(),
                        last_n=last.cpu(),
                        force=(100 * transition["wheel_force"].sinh()).cpu(),
                        collision=expected.cpu(),
                        pd_error=torch.stack(probe["pd_error"]).max().item(),
                        routing_error=torch.stack(probe["routing_error"]).max().item(),
                        torque=torch.stack(probe["pd_torque"]).cpu(),
                        earlier_only=(expected[:, 1] & (last < cfg.collision_severe_n)).cpu(),
                        contacts=transition["wheel_contact"].cpu(),
                    )
                )
        atlas = envs["mujoco"].supermimic_mdp.terrain
        atlas_gpu = envs["mjwarp"].supermimic_mdp.terrain
        stairs = torch.tensor([[-22.7, 4.0], [-22.5, 4.0], [17.5, 28.0], [18.4, 28.0]])
        torch.testing.assert_close(
            atlas.ground_height(stairs), atlas_gpu.ground_height(stairs.cuda()).cpu()
        )
        heights = atlas.ground_height(stairs).tolist()

        require = {}
        for name, trace in traces.items():
            first = trace[0]
            if first["term"][10] or not first["done"][10] or first["done"][9]:
                raise RuntimeError(f"{name} misclassified a flat boundary or 7.5m flat sample")
            if max(row["pd_error"] for row in trace) > 1e-6:
                raise RuntimeError(f"{name} PD formula mismatch")
            if max(row["routing_error"] for row in trace) > 1e-6:
                raise RuntimeError(f"{name} physical actuator routing mismatch")
            collision = torch.stack([row["collision"] for row in trace])
            contacts = torch.stack([row["contacts"] for row in trace])
            peaks = torch.stack([row["peak_n"] for row in trace])
            earlier = torch.stack([row["earlier_only"] for row in trace])
            if not collision[..., 1].any() or not contacts.any():
                raise RuntimeError(f"{name} did not exercise physical collision and wheel contact")
            require[name] = {
                "light_count": int(collision[..., 0].sum()),
                "severe_count": int(collision[..., 1].sum()),
                "earlier_only_severe_count": int(earlier.sum()),
                "peak_n": peaks.max().item(),
                "light_peak_examples_n": peaks[collision[..., 0]][:10].tolist(),
                "earlier_only_examples_n": [
                    dict(
                        step=index + 1,
                        case=NAMES[i],
                        peak=float(row["peak_n"][i]),
                        last=float(row["last_n"][i]),
                    )
                    for index, row in enumerate(trace)
                    for i in torch.where(row["earlier_only"])[0].tolist()
                ][:8],
                "reset_count": sum(int(r["done"].sum()) for r in trace),
                "pd_error_max_nm": max(row["pd_error"] for row in trace),
                "routing_error_max_nm": max(row["routing_error"] for row in trace),
            }
        comparisons = {}
        for i, name in enumerate(NAMES):
            rows = []
            for cpu, gpu in zip(traces["mujoco"], traces["mjwarp"]):
                rows.append((cpu, gpu))
                if cpu["done"][i] or gpu["done"][i]:
                    break
            tracks = torch.stack([cpu["state"][i] - gpu["state"][i] for cpu, gpu in rows])
            cpu_force = torch.stack([cpu["force"][i] for cpu, _ in rows])
            gpu_force = torch.stack([gpu["force"][i] for _, gpu in rows])
            force = cpu_force - gpu_force
            torque = torch.stack([cpu["torque"][:, i] - gpu["torque"][:, i] for cpu, gpu in rows])
            comparisons[name] = {
                "steps": len(rows),
                "joint_position_rmse_rad": tracks[:, 13:25].square().mean().sqrt().item(),
                "leg_velocity_rmse_rad_s": tracks[:, 25:37].square().mean().sqrt().item(),
                "wheel_velocity_rmse_rad_s": tracks[:, 37:41].square().mean().sqrt().item(),
                "wheel_force_component_rmse_n": force.square().mean().sqrt().item(),
                "mean_wheel_force_vertical_n": [
                    cpu_force[:, 2::3].mean().item(),
                    gpu_force[:, 2::3].mean().item(),
                ],
                "torque_rmse_nm": torque.square().mean().sqrt().item(),
                "same_nonwheel_labels": sum(
                    torch.equal(cpu["collision"][i], gpu["collision"][i]) for cpu, gpu in rows
                ),
            }
        # Also compare one-step dynamics with native qpos/qvel reseeded from the
        # CPU path. This separates isolated physics agreement from accumulated
        # sliding/contact trajectory divergence over 480 ms.
        for env in envs.values():
            prepare(env)
        cpu_env, gpu_env = (envs[name] for name in names)
        n = len(NAMES)
        joint_errors, wheel_errors = [], []
        for _ in range(steps):
            views = cpu_env.backend.get_state_views(("qpos", "qvel"), device=cpu_env.device)
            gpu_env.backend.set_state_tensor(
                torch.arange(n, device=gpu_env.device),
                views["qpos"].to(gpu_env.device).contiguous(),
                views["qvel"].to(gpu_env.device).contiguous(),
            )
            terms["mjwarp"].bind_read_phase()
            cpu_env.step(actions["mujoco"])
            gpu_env.step(actions["mjwarp"])
            cpu = cpu_env.velocity_next_state
            gpu = gpu_env.velocity_next_state
            joint_errors.append((cpu[4] - gpu[4].cpu()).square().mean(-1))
            wheel_errors.append((cpu[5][:, 12:] - gpu[5][:, 12:].cpu()).square().mean(-1))
        q_error = torch.stack(joint_errors).mean(0).sqrt()
        wheel_error = torch.stack(wheel_errors).mean(0).sqrt()
        for i, name in enumerate(NAMES):
            comparisons[name]["common_start_joint_rmse_rad"] = q_error[i].item()
            comparisons[name]["common_start_wheel_rmse_rad_s"] = wheel_error[i].item()
        stable = ("stand", "forward", "left_perturbation", "level0_step_approach")
        failures = [
            name
            for name in stable
            if comparisons[name]["common_start_joint_rmse_rad"] >= 0.05
            or comparisons[name]["common_start_wheel_rmse_rad_s"] >= 2.0
        ]
        for name, env in envs.items():
            require[name]["stance_and_single_motor"] = standing_and_single_motor(
                env, terms[name], probes[name]
            )
        return dict(
            steps=steps,
            stair_heights_m=heights,
            per_backend=require,
            cases=comparisons,
            common_start_failures=failures,
        )


def force_threshold_probe(include_warp):
    """Measure the same native force sensor around both configured thresholds."""
    import mujoco

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><geom name="ground" type="plane" size="1 1 .1"/>
        <body pos="0 0 .10"><freejoint/>
        <geom name="body_geom" type="sphere" size=".10" mass="1"/></body>
        </worldbody><sensor><contact name="load" body1="world" geom2="body_geom"
        data="found force" reduce="maxforce"/></sensor></mujoco>
    """)
    names = ["mujoco"]
    if include_warp:
        from unilab.base.process_device import configure_backend_process_device

        configure_backend_process_device("mjwarp", "cuda:0")
        import mujoco_warp
        import warp

        warp_model = mujoco_warp.put_model(model)
        names.append("mjwarp")
    values = {name: [] for name in names}
    for height in (0.105, 0.099, 0.097, 0.095, 0.09, 0.08, 0.075):
        for name in names:
            data = mujoco.MjData(model)
            data.qpos[2] = height
            if name == "mujoco":
                mujoco.mj_forward(model, data)
                force = torch.as_tensor(data.sensordata[1:4]).norm().item()
            else:
                warp_data = mujoco_warp.put_data(model, data)
                mujoco_warp.forward(warp_model, warp_data)
                force = warp.to_torch(warp_data.sensordata)[0, 1:4].norm().item()
            cfg = TerrainGroundingCfg()
            category = (
                "severe"
                if force >= cfg.collision_severe_n
                else ("light" if force >= cfg.collision_light_n else "below_light")
            )
            values[name].append(dict(height_m=height, force_n=force, class_name=category))
    for name, rows in values.items():
        if {row["class_name"] for row in rows} != {"below_light", "light", "severe"}:
            raise RuntimeError(f"{name} physical force sweep did not cross both thresholds: {rows}")
    return values


def rolling_report():
    p = torch.tensor([[0.0, 0.0, 0.42]])
    state = (
        p,
        torch.eye(3)[None],
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor(DEFAULT_Q)[None],
        torch.zeros(1, 16),
    )
    flat = TerrainHeightField.flat()
    slope = TerrainHeightField(torch.tensor([[-0.24, 0.24], [-0.24, 0.24]]), (0, 0, 0), (2, 2))

    class Step(TerrainHeightField):
        def ground_height(self, xy):
            return (xy[..., 0] >= 0.09) * 0.12

    stair = Step.flat()
    result = {}
    for label, terrain in (("flat", flat), ("slope_12_percent", slope), ("step_12cm", stair)):
        result[label] = {}
        for mode in ("raw", "plane_residual"):
            cfg = TerrainGroundingCfg(relief_mode=mode)
            q = terrain_query(state, terrain, cfg)
            goals = [
                (0.35, 0.0, 0.0),
                *((0.0, v, 0.0) for v in (0.05, 0.10, 0.20, 0.30)),
                (0.0, 0.0, 0.8),
                (0.0, 0.0, -0.8),
            ]
            result[label][mode] = dict(
                relief_m=float(q[1][0]),
                gate=[
                    float(
                        adaptive_reward(
                            state,
                            p.new_tensor([goal]),
                            state[4][0],
                            q,
                            p.new_zeros(1),
                            cfg,
                            0.35,
                            2.5,
                        )[2][0]
                    )
                    for goal in goals
                ],
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profile", default="go2w_tgi_blind_v1",
        choices=("go2w_tgi_blind_v1", "go2w_tgi_blind_v2_actions", "go2w_tgi_blind_v2"),
    )
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cpu-probes-only", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if not args.cpu_probes_only:
        confirm_idle(args.output.parent)
    result = dict(
        rolling=rolling_report(), thresholds=force_threshold_probe(not args.cpu_probes_only)
    )
    if not args.cpu_probes_only:
        result["physics"] = physical_run(args.steps, args.profile)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result.get("physics", {}).get("common_start_failures"):
        raise RuntimeError("Stable common-start physics exceeded validation tolerances")


if __name__ == "__main__":
    main()
