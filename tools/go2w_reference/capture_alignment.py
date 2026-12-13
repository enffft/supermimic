"""Capture paired fixed-action physics and real Replay windows for learner validation."""

import argparse
import json
import sys
from pathlib import Path

import torch
from reference_source import aligned_source
from training_acceleration import ordered_physics


@torch.no_grad()
def capture(source, checkpoint, output, tape=None, *, execution="reference", device="cpu", detailed=False):
    sys.path.insert(0, str(source))
    from go2w_supermimic.core.bridge import pose_delta
    from go2w_supermimic.core.command_curriculum import set_command_stage
    from go2w_supermimic.core.policy import FRAME_DIM, load_actor
    from go2w_supermimic.core.replay import Replay
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from go2w_supermimic.core.train import constants_from_bridge
    from go2w_supermimic.env.terrain import go2w_velocity_terrain_env_cfg
    from mjlab.envs import ManagerBasedRlEnv

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = load_actor(data, device)
    cfg = go2w_velocity_terrain_env_cfg(seed=0, revision=data["config"]["terrain_revision"])
    set_command_stage(cfg.commands["twist"], 0, stage=data["curriculum_state"]["stage"])
    cfg.seed, cfg.scene.num_envs = 2026, 18
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        field = TerrainField.from_env(env)
        bridge = TerrainBridge(env, field)
        env._go2w_posture_bridge = bridge
        terrain = env.scene.terrain
        terrain.terrain_levels.fill_(5)
        terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
        obs, _ = env.reset(seed=2026)
        diagnostic = {}
        if detailed:
            qpos, qvel = env.sim.data.qpos, env.sim.data.qvel
            diagnostic["initial"] = {
                "qpos": qpos.clone(), "qvel": qvel.clone(), "context": bridge.context(),
                "encoder_bias": bridge.robot.data.encoder_bias.clone(),
                "terrain_levels": terrain.terrain_levels.clone(), "terrain_types": terrain.terrain_types.clone(),
            }
            diagnostic["contact_capacity"] = {
                name: int(getattr(env.sim.wp_data, name)) for name in ("naconmax", "naccdmax", "njmax")
            }
            if torch.device(device).type == "cuda":
                import warp as wp

                diagnostic["streams"] = {
                    "warp": wp.get_stream(device).cuda_stream,
                    "torch": torch.cuda.current_stream(device).cuda_stream,
                    "cached_qpos_writer": qpos._torch_stream.cuda_stream,
                    "cached_ctrl_writer": env.sim.data.ctrl._torch_stream.cuda_stream,
                    "zero_copy_ctrl": env.sim.data.ctrl.wp_array.ptr == env.sim.data.ctrl.data_ptr(),
                }
            reset_rows = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device=device)
            reset_qpos = torch.zeros_like(qpos)
            reset_qvel = torch.zeros_like(qvel)
            original_pre_reset = env.recorder_manager.record_pre_reset

            def record_pre_reset(ids):
                reset_rows[ids] = True
                reset_qpos[ids] = qpos[ids]
                reset_qvel[ids] = qvel[ids]
                return original_pre_reset(ids)

            env.recorder_manager.record_pre_reset = record_pre_reset
        # Flat probes and stair approaches are evaluated side by side on the same backend.
        twist = env.command_manager.get_term("twist")
        stairs = (terrain.terrain_types == 1) | (terrain.terrain_types == 2)
        replay = Replay(320, cfg.scene.num_envs, device, FRAME_DIM * actor.history,
                        terrain=True, contacts=True, courses=True, collisions=True)
        replay.queued = execution == "queued"
        previous = torch.zeros(cfg.scene.num_envs, 16, device=device)
        random_tape = torch.rand((320, *previous.shape), generator=torch.Generator().manual_seed(44)).to(device)
        tape = tape.to(device) if tape is not None else None
        trace = []
        first_obs = obs["actor"].clone()
        first_action = actor(first_obs)
        steps = 320
        for step in range(steps):
            twist.vel_command_b[stairs] = previous.new_tensor([0.50, 0., 0.])
            command = twist.vel_command_b.clone()
            state, pose, context = bridge.state(), bridge.pose(), bridge.context()
            history = obs["actor"].clone()
            bias = bridge.robot.data.encoder_bias[:, bridge.legs].clone()
            action = actor(history)
            # Prefix of deterministic probes in canonical actuator order.
            probe = action[~stairs]
            if step < 8:
                probe.zero_()
            elif step < 32:
                probe.zero_()
                probe[:, (step - 8) // 12] = 0.15 if step % 12 < 6 else -0.15
            elif step < 48:
                probe.zero_()
                probe[:, 12:] = 0.20
            elif step < 64:
                probe.zero_()
                probe[:, 12:] = previous.new_tensor([0.20, -0.20, 0.20, -0.20])
            elif step < 104:
                probe.copy_((random_tape[step, ~stairs] * 2 - 1) * 0.25)
            action[~stairs] = probe
            if 240 <= step < 280:
                action[stairs, :12] = (random_tape[step, stairs, :12] * 2 - 1)
            if tape is not None:
                action = tape[step]
            if detailed:
                reset_rows.zero_()
                reset_qpos.zero_()
                reset_qvel.zero_()
            obs, reward, term, trunc, _ = env.step(bridge.env_action(action))
            nxt, end, contacts = bridge.state(), bridge.pose(), bridge.contacts()
            course = torch.stack((terrain.terrain_types, terrain.terrain_levels), -1)
            course = torch.cat((course.float(), torch.zeros_like(course).float()), -1)
            replay.add(state=state, action=action, previous=previous, context=context, next=nxt,
                       pose=pose_delta(pose, end), valid=(~(term | trunc))[:, None], history=history,
                       command=command, bias=bias, world_pose=pose, next_contacts=contacts,
                       collision=env._nonwheel_hit[:, None].float(),
                       collision_valid=env._nonwheel_label_valid[:, None].float(), course=course)
            robot = bridge.robot.data
            trace.append({
                "canonical_action": action.clone(),
                "leg_target": robot.joint_pos_target[:, bridge.legs].clone(),
                "wheel_target": robot.joint_vel_target[:, bridge.wheels].clone(),
                "actuator_force": env.sim.data.actuator_force.clone(),
                "ctrl": env.sim.data.ctrl.clone(),
                "state": nxt.clone(), "pose": end.clone(), "contacts": contacts.clone(),
                "termination": term.clone(), "truncation": trunc.clone(), "reward": reward.clone(),
                "nonwheel_peak": env._nonwheel_peak.clone(),
            })
            if detailed:
                replay_slot = (replay.cursor - 1) % replay.length
                trace[-1].update({f"replay.{key}": value[replay_slot].clone() for key, value in replay.data.items()})
                trace[-1].update(
                    next_observation=obs["actor"].clone(),
                    qpos=qpos.clone(), qvel=qvel.clone(),
                    reset_rows=reset_rows.clone(), reset_qpos=reset_qpos.clone(), reset_qvel=reset_qvel.clone(),
                    normalizer_context=torch.cat((context, field.scan(state, pose)), dim=-1),
                    nacon=env.sim.data.nacon.clone(),
                )
                if torch.device(device).type == "cuda" and execution == "queued":
                    actual = (wp.get_stream(device).cuda_stream, torch.cuda.current_stream(device).cuda_stream,
                              qpos._torch_stream.cuda_stream, env.sim.data.ctrl._torch_stream.cuda_stream)
                    if len(set(actual)) != 1:
                        raise RuntimeError(f"Stream mismatch at control step {step}: {actual}")
            previous = action.clone()
            previous[term | trunc] = 0
        wm = replay.sample_world_model(256, 8, capacity=2048)
        start = {k: v[:, 0] for k, v in replay.sample(256, 1).items()}
        model = env.sim.mj_model
        wheel = bridge.geoms.tolist()
        torch.save({
            "wm": wm, "seed": start, "first_observation": first_obs, "first_action": first_action,
            "execution": execution, "device": device,
            "field": (field.h, tuple(map(float, field.origin)), field.res),
            "constants": constants_from_bridge(bridge), "weights": {k: v.weight for k, v in cfg.rewards.items()},
            "order": bridge.to_env, "dt": env.step_dt,
            "trace": {k: torch.stack([row[k] for row in trace]) for k in trace[0]},
            "physics": {
                "mass_kg": float(model.body_mass.sum()), "physics_timestep_s": model.opt.timestep,
                "impratio": model.opt.impratio, "wheel_radius_m": model.geom_size[wheel, 0].tolist(),
                "wheel_condim": model.geom_condim[wheel].tolist(),
                "wheel_friction": model.geom_friction[wheel].tolist(),
                "actions": list(cfg.actions),
                "wheel_action_scale": cfg.actions["wheel_vel"].scale,
                "leg_action_scale": cfg.actions["joint_pos"].scale,
                "default_joint_pos": robot.default_joint_pos[0].tolist(),
                "actuator_gain": model.actuator_gainprm[:, 0].tolist(),
                "actuator_bias": model.actuator_biasprm[:, :3].tolist(),
                "force_range": model.actuator_forcerange.tolist(),
                "joint_names": list(bridge.robot.joint_names),
            },
            "stair_envs": stairs,
            **diagnostic,
        }, output)
    finally:
        env.close()


def compare(original, aligned, output):
    a, b = (torch.load(path, map_location="cpu", weights_only=True) for path in (original, aligned))
    differences = {}
    first_differences = {}
    for k, x in a["trace"].items():
        y = b["trace"][k]
        error = (x.float() - y.float()).abs()
        differences[k] = error.max().item()
        unequal = (x != y).nonzero()
        if len(unequal):
            index = tuple(unequal[0].tolist())
            first_differences[k] = {"index": index, "reference": x[index].item(), "candidate": y[index].item()}
    differences["first_observation"] = (a["first_observation"] - b["first_observation"]).abs().max().item()
    differences["first_action"] = (a["first_action"] - b["first_action"]).abs().max().item()
    for sample in ("wm", "seed"):
        for key in a[sample]:
            differences[f"{sample}.{key}"] = (a[sample][key].float() - b[sample][key].float()).abs().max().item()
    wm = b["wm"]
    prefix = wm["valid"].squeeze(-1).cumprod(1)
    include = torch.cat((torch.ones_like(prefix[:, :1]), prefix[:, :-1]), 1)
    labels = wm["collision"].squeeze(-1) * wm["collision_valid"].squeeze(-1) * include
    stairs = b["stair_envs"]
    pose_x = b["trace"]["pose"][:, stairs, 0]
    forward = (pose_x - pose_x[:1]).abs()
    done = (b["trace"]["termination"] | b["trace"]["truncation"])[:, stairs]
    before_reset = (~done).cumprod(0).bool()
    contacts = b["trace"]["contacts"][:, stairs, :4].any(-1)
    stair_contacts = before_reset & contacts & (forward >= .80) & (forward <= 2.80)
    result = {
        "steps": len(a["trace"]["state"]), "environments": len(stairs),
        "stair_environments": int(stairs.sum()),
        "max_stair_travel_before_first_reset_m": forward[before_reset].max().item(),
        "stair_contact_env_steps_before_first_reset": int(stair_contacts.sum()),
        "max_absolute_difference": differences, "compiled_physics": b["physics"],
        "first_trace_differences": first_differences,
        "compiled_physics_equal": a["physics"] == b["physics"],
        "execution": b.get("execution", "reference"), "device": b.get("device", "cpu"),
        "sampled_wm_collision_positives_after_mask": int(labels.sum()),
        "sampled_wm_valid_steps_after_mask": int(prefix.sum()),
        "physical_nonwheel_peak_over_10n_samples": int((a["trace"]["nonwheel_peak"] > 10).sum()),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    if any(differences.values()) or not result["compiled_physics_equal"]:
        raise SystemExit("Paired traces differ")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--execution", choices=("reference", "queued"), default="reference")
    p.add_argument("--detailed", action="store_true", help="Save Replay rows, reset states and CUDA stream handles")
    p.add_argument("--action-tape", type=Path, help="Replay the canonical actions from an earlier capture")
    p.add_argument("--compare", type=Path, nargs=2, metavar=("ORIGINAL", "ALIGNED"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a new output path")
    if a.compare:
        compare(*a.compare, a.output)
    elif not a.reference or not a.checkpoint:
        p.error("Capture requires --reference and --checkpoint")
    else:
        tape = (torch.load(a.action_tape, map_location="cpu", weights_only=True)["trace"]["canonical_action"]
                if a.action_tape else None)
        if a.execution == "queued" and not a.aligned:
            p.error("Queued capture requires --aligned")
        with ordered_physics(a.execution, a.device):
            if a.aligned:
                with aligned_source(a.reference, accelerated=a.execution == "queued") as source:
                    capture(source, a.checkpoint, a.output, tape, execution=a.execution, device=a.device,
                            detailed=a.detailed)
            else:
                capture(a.reference, a.checkpoint, a.output, tape, device=a.device, detailed=a.detailed)


if __name__ == "__main__":
    main()
