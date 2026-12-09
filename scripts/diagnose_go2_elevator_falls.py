"""Replay Go2 elevator initial states with controlled action-map interventions."""

import argparse
import json
import math
from pathlib import Path

import torch

from supermimic.kinematics.rotations import projected_gravity
from supermimic.push_elevator.configuration_bank import TaskKey
from supermimic.push_elevator.imagination import reward_step
from supermimic.push_elevator.scene import SPEC
from supermimic.push_elevator.terrain import TerrainContext, terrain_table
from supermimic.push_elevator.terrain_training import read_checkpoint, restore_actor
from supermimic.push_elevator.unilab.env import make_env
from supermimic.push_elevator.world_model import ImpulseWorldModel

RESET_KINDS = {"standing": 0, "wall_front": 1, "brace": 2}


def configurations(reset):
    cases = {
        "baseline": (1.0, "actor"),
        "narrow": (0.0, "actor"),
        "no_action": (1.0, "zero"),
    }
    if reset == "standing":
        cases.update(
            {
                "alpha_0.10": (0.10, "actor"),
                "alpha_0.25": (0.25, "actor"),
                "alpha_0.50": (0.50, "actor"),
                "wide_hips_only": ((1.0, 0.0, 0.0) * 4, "actor"),
                "wide_thighs_only": ((0.0, 1.0, 0.0) * 4, "actor"),
                "wide_calves_only": ((0.0, 0.0, 1.0) * 4, "actor"),
                "narrow_thighs_only": ((1.0, 0.0, 1.0) * 4, "actor"),
                "hold_first_action": (1.0, "first"),
                "loco_observation": (1.0, "loco_obs"),
            }
        )
    return cases


@torch.no_grad()
def run_case(actor, backend, worlds, seed, reset, alpha, source, steps, wm=None):
    env = make_env(
        backend_type=backend,
        num_envs=worlds,
        phase="button",
        seed=seed,
        force_mani=True,
        fixed_key=TaskKey(30, 1.0, 0.0, "FL"),
        full_start=True,
        reset_kind=RESET_KINDS[reset],
    )
    try:
        task = env.task
        task.mani_action_alpha = (
            torch.as_tensor(alpha, device=env.device) if isinstance(alpha, tuple) else alpha
        )
        env.reset()
        alive = torch.ones(worlds, dtype=torch.bool, device=env.device)
        init = task.pose_state().clone()
        i = task.key_index + 1
        context = TerrainContext(*(value[i] for value in terrain_table(env)))
        normal = context.normal
        original_reward = task.compute_reward
        original_qpos, original_qvel = task.qstate()
        model_input = {
            "s": init.clone(),
            "button": torch.stack((original_qpos[:, 19:], original_qvel[:, 18:]), -1),
            "progress": init.new_zeros(worlds, 8),
            "loading": init.new_zeros(worlds, 4),
            "previous_target": task.previous_target.clone(),
            "previous_action": task.previous_action.clone(),
            "survival": init.new_ones(worlds),
        }
        physical = init.new_zeros(worlds, 16)
        physical[:, 0] = context.friction[:, 0]
        totals = init.new_zeros(worlds)
        first_fall = init.new_full((worlds,), -1.0)
        max_forward = init.new_zeros(worlds)
        min_z = init[:, 2].clone()
        max_button = init.new_zeros(worlds)
        max_tilt = init.new_zeros(worlds)
        ever_braced = torch.zeros_like(alive)
        ever_dual_load = torch.zeros_like(alive)
        fall_causes = {"height": 0, "tilt": 0, "both": 0}
        frames = []
        motion = None

        def capture():
            reward = original_reward()
            s = task.current_state
            tilt = torch.rad2deg((-projected_gravity(s[:, 3:7])[:, 2]).clamp(-1, 1).acos())
            foot_z = task.contact_force[:, 0, :, 2]
            wall_n = (task.contact_force[:, 1] * normal[:, None]).sum(-1).clamp_min(0)
            max_forward.copy_(
                torch.maximum(max_forward, torch.where(alive, s[:, 0] - init[:, 0], 0.0))
            )
            max_button.copy_(
                torch.maximum(max_button, torch.where(alive, task.displacement[:, 0], 0.0))
            )
            min_z.copy_(torch.minimum(min_z, torch.where(alive, s[:, 2], min_z)))
            max_tilt.copy_(torch.maximum(max_tilt, tilt * alive))
            ever_braced.logical_or_(alive & task.braced)
            ever_dual_load.logical_or_(
                alive & (wall_n[:, :2] >= task.cfg["mani"]["minimum_normal_force"]).all(-1)
            )
            totals.add_(reward * alive)
            fallen = task.fall & alive
            first_fall[fallen] = tick * task.dt
            below = s[:, 2] < 0.17
            overturn = tilt > 105
            fall_causes["height"] += int((fallen & below & ~overturn).sum())
            fall_causes["tilt"] += int((fallen & overturn & ~below).sum())
            fall_causes["both"] += int((fallen & overturn & below).sum())
            if len(frames) < 32 and bool(alive[0]):
                frame = {
                    "time_s": round(tick * task.dt, 6),
                    "base_xyz_m": s[0, :3].tolist(),
                    "base_vz_m_s": float(s[0, 21]),
                    "base_tilt_deg": float(tilt[0]),
                    "ground_foot_load_n": foot_z[0].tolist(),
                    "wall_foot_load_n": wall_n[0].tolist(),
                    "action": task.action[0].tolist(),
                    "joint_target_rad": task.previous_target[0].tolist(),
                    "joint_pos_rad": s[0, 7:19].tolist(),
                    "joint_torque_nm": task.torque[0].tolist(),
                    "button_mm": float(task.displacement[0, 0]) * 1000,
                    "fall": bool(task.fall[0]),
                    "reward": float(reward[0]),
                    "reward_terms": {
                        name: float(value[0]) for name, value in task.last_terms.items()
                    },
                }
                if wm is not None:
                    m = model_input
                    pred = wm(
                        m["s"],
                        task.previous_target,
                        m["previous_target"],
                        m["button"],
                        physical,
                        context,
                    )
                    terms, progress, loading, ended = reward_step(
                        m["s"],
                        pred,
                        context,
                        m["progress"],
                        task.command,
                        task.action,
                        m["previous_action"],
                        task.previous_target,
                        m["loading"],
                        task.velocity_params,
                        task.config,
                        task.cfg,
                        task.standing_z,
                    )
                    m.update(
                        s=pred.state,
                        button=pred.button,
                        progress=progress,
                        loading=loading,
                        previous_target=task.previous_target.clone(),
                        previous_action=task.action.clone(),
                        survival=m["survival"] * (1 - ended),
                    )
                    frame.update(
                        model_base_height_m=float(pred.state[0, 2]),
                        model_ground_foot_load_n=pred.force[0, 0, :4, 2].tolist(),
                        model_reward=float(sum(v[0] for v in terms.values())),
                        model_soft_fall=float(ended[0]),
                        model_survival=float(m["survival"][0]),
                    )
                frames.append(frame)
            return reward

        task.compute_reward = capture
        for tick in range(1, steps + 1):
            obs = env.get_teacher_observation()
            goal = torch.zeros_like(obs["task"]) if source == "loco_obs" else obs["task"]
            action = actor(obs["proprio"], goal)
            if tick == 1:
                loco_action = actor(obs["proprio"], torch.zeros_like(obs["task"]))
                motion = action.clone()
                goal_mae = (actor(obs["proprio"], obs["task"]) - loco_action).abs().mean(-1)
            if source == "zero":
                action = torch.zeros_like(action)
            if source == "first":
                action = motion
            result = env.step(action.contiguous())
            alive &= ~(result.terminated | result.truncated)
            if not alive.any():
                break
        terminal = first_fall >= 0
        return {
            "reset": reset,
            "alpha": alpha,
            "action_source": source,
            "worlds": worlds,
            "step_dt_s": task.dt,
            "initial_z_m": init[:, 2].tolist(),
            "initial_x_m": init[:, 0].tolist(),
            "default_rad": task.default.tolist(),
            "limits_rad": task.limits.tolist(),
            "effort_limits_nm": task.velocity_params.effort_limits.tolist(),
            "fall_causes": fall_causes,
            "fall_count": int(terminal.sum()),
            "first_fall_s": first_fall.tolist(),
            "min_z_m": min_z.tolist(),
            "max_tilt_deg": max_tilt.tolist(),
            "max_forward_m": max_forward.tolist(),
            "max_button_mm": (1000 * max_button).tolist(),
            "ever_braced": int(ever_braced.sum()),
            "ever_dual_load": int(ever_dual_load.sum()),
            "reward_sum": totals.tolist(),
            "initial_mani_vs_loco_action_mae": goal_mae.tolist(),
            "representative_world": frames,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.worlds < 1 or args.seconds <= 0:
        parser.error("Specify positive worlds and seconds")
    torch.set_num_threads(2)
    device = "cpu" if args.backend == "mujoco" else "cuda:0"
    actor, _, _ = restore_actor(args.checkpoint, device, SPEC.joint_names)
    actor.eval()
    payload = read_checkpoint(args.checkpoint)
    settings = payload["resolved"]["training"]
    wm = ImpulseWorldModel(device, 0.02, settings["wm_widths"], settings["response_rank"])
    wm.load_state_dict(payload["wm"])
    wm.eval()
    results = {}
    for reset in RESET_KINDS:
        for name, (alpha, source) in configurations(reset).items():
            case = run_case(
                actor,
                args.backend,
                args.worlds,
                args.seed,
                reset,
                alpha,
                source,
                math.ceil(args.seconds / 0.02),
                wm if reset == "standing" and name == "baseline" else None,
            )
            results[f"{reset}/{name}"] = case
            print(reset, name, case["fall_count"], case["fall_causes"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "updates": payload["updates"],
                "phase": payload["phase"],
                "backend": args.backend,
                "seed": args.seed,
                "horizon_s": args.seconds,
                "joint_names": SPEC.joint_names,
                "step_trace_world": 0,
                "cases": results,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
