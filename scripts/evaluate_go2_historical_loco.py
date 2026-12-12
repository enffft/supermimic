"""Matched real-physics replay of the original, UniLab and restored Dual-Head Loco."""

import argparse
import hashlib
import json
import time
from pathlib import Path, PosixPath

import torch

from supermimic.kinematics.rotations import quat_apply_inverse

ROOT = Path(__file__).resolve().parents[1]
FIXED = {
    "standing": (0.0, 0.0, 0.0),
    "forward_02": (0.2, 0.0, 0.0),
    "forward_05": (0.5, 0.0, 0.0),
    "forward_08": (0.8, 0.0, 0.0),
    "backward": (-0.3, 0.0, 0.0),
    "left": (0.0, 0.25, 0.0),
    "right": (0.0, -0.25, 0.0),
    "yaw_left": (0.0, 0.0, 0.5),
    "yaw_right": (0.0, 0.0, -0.5),
    "mixed": (0.45, -0.15, 0.4),
}


def cases():
    baseline = json.loads((ROOT / "results/go2_loco_stage0/evaluation.json").read_text())
    reference = baseline["runs"]["source900"]
    for name, target in FIXED.items():
        yield name, torch.tensor(target).view(1, 1, 3).repeat(1, 8, 1), 5
    yield "random", torch.tensor(reference["random_commands"])[None], 5
    knots = torch.tensor(reference["variable_knots"])
    time = torch.arange(500) / 62.5
    left = time.long()
    yield "variable", torch.lerp(knots[left], knots[left + 1], (time - left)[:, None, None]), 10


class Native:
    """Run inside the original SuperMimic worktree and its conda environment."""

    def __init__(self, checkpoint, worlds, device):
        from scripts.evaluate_go2_velocity import (
            Go2GaitCfg,
            StateIO,
            SuperMimicEnvCfgArgs,
            make_env,
        )
        from supermimic.kinematics.go2_fk import go2_feet_world
        from supermimic.policy.nets import Policy, PolicyCfg

        self.feet = go2_feet_world
        with torch.serialization.safe_globals([PosixPath]):
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings = payload["config"]["env"]
        self.actor = Policy(PolicyCfg(**payload["config"]["policy"])).to(device)
        self.actor.load_state_dict(payload["policy"], strict=True)
        self.actor.eval()
        self.env = make_env(
            SuperMimicEnvCfgArgs(
                npz_files=[],
                robot_name="go2",
                task_name="velocity_command",
                num_envs=worlds,
                history_length=settings["history_length"],
                episode_length_s=settings["episode_length_s"],
                action_noise_std=0.0,
                obs_noise=False,
                reset_noise=False,
                domain_randomization=False,
                record_transitions=True,
                replay_capacity=520,
                velocity_gaussian_noise_std=0.0,
                velocity_ou_env_fraction=0.0,
                velocity_ou_noise_std=0.0,
                velocity_curriculum=False,
                velocity_fixed_command=(0.0, 0.0, 0.0),
                velocity_fall_height=settings["velocity_fall_height"],
                velocity_fall_tilt_deg=settings["velocity_fall_tilt_deg"],
                go2_gait=Go2GaitCfg(**settings["go2_gait"]),
                seed=2026,
            ),
            device=device,
        )
        self.state_io = StateIO(self.env)
        self.action = self.env.action_manager.get_term("joint_pos")
        self.command = self.env.command_manager.get_term("velocity").command
        self.recorder = self.env.recorder_manager.get_term("replay")
        self.obs, _ = self.env.reset()
        self.initial = self.state_io.read()
        self.dt = self.env.step_dt
        self.info = {"physics_dt": self.env.physics_dt, "device": device}
        torch.testing.assert_close(self.action._scale, torch.full_like(self.action._scale, 0.25))

        self.target_prev = self.action._offset.expand(worlds, -1).clone()

    def step(self, command):
        self.command.copy_(command)
        action = self.actor(self.obs["policy"], command)
        target = self.action._offset + self.action._scale * action.clamp(-1, 1)
        self.obs, _, failed, truncated, _ = self.env.step(action)
        done = failed | truncated
        actual = self.action.physical_setpoint
        torch.testing.assert_close(actual[~done], target[~done], atol=1e-6, rtol=0)
        delta = (target - self.target_prev).abs()
        self.target_prev.copy_(target)
        state = self.state_io.read()
        rows = done.nonzero().flatten()
        if rows.numel():
            buf = self.recorder.buffer
            state[rows] = buf.s[rows, (buf.ptr[rows] - 1) % buf.T]
        return state, action, delta, failed, done

    def close(self):
        self.env.close()


class UniLab:
    def __init__(self, checkpoint, worlds, mode, backend, visualize=False, sim_dt=None):
        from supermimic.push_elevator import ppo_dual_head as ppo
        from supermimic.push_elevator.terrain_cli import policy_loader
        from supermimic.push_elevator.unilab.env import RslGo2Env, make_env
        from supermimic.push_elevator.unilab.feet import go2_feet_world
        from supermimic.push_elevator.unilab.evaluate import PlaybackView
        from supermimic.push_elevator.teacher import locomotion_targets

        self.feet = go2_feet_world
        physics = {} if sim_dt is None else {"sim_dt": sim_dt}
        if mode == "unilab":
            self.env = make_env(
                backend_type=backend,
                phase="loco",
                fixed_command=(0.0, 0.0, 0.0),
                num_envs=worlds,
                full_start=True,
                visual=visualize,
                **physics,
            )
            self.env.reset()
            self.vec = RslGo2Env(self.env)
            loader = policy_loader(legacy=True)
            self.actor = loader(self.vec, checkpoint)
            self.targets = lambda action: locomotion_targets(
                action.clamp(-1, 1), self.env.task.velocity_params
            )
        else:
            payload = ppo.read_checkpoint(checkpoint)
            cfg = payload["run_config"]
            self.env = ppo.build_env(
                cfg,
                backend=backend,
                command=(0.0, 0.0, 0.0),
                num_envs=worlds,
                visual=visualize,
                **physics,
            )
            self.vec = ppo.DualHeadVector(self.env)
            self.actor = ppo.load_policy(self.env, cfg, payload)
            self.targets = self.env.task.decode_targets
        self.task = self.env.task
        self.initial = self.task.pose_state().clone()
        self.dt = self.env.step_dt
        self.info = {"physics_dt": self.env.physics_dt, "backend": backend}
        self.obs = self.vec.get_observations()
        self.view = PlaybackView(self.env) if visualize else None

    def step(self, command):
        self.task.command.copy_(command)
        self.obs["task"][:, :3] = command
        action = self.actor(self.obs)
        delta = (self.targets(action) - self.task.previous_target).abs()
        self.obs, _, done, _ = self.vec.step(action)
        return self.task.current_state, action, delta, self.task.last_stats["fall"], done

    def close(self):
        self.env.close()


def score(state, feet, radius, command, delta, action, initial):
    quat = state[:, 3:7]
    body = quat_apply_inverse(quat, state[:, 19:22])
    actual = torch.cat((body[:, :2], state[:, 24:25]), -1)
    pos, velocity = feet(state)
    clearance = (pos[..., 2] - radius).clamp_min(0.0)
    stance = clearance < 0.015
    sole_speed = velocity[..., :2].norm(dim=-1)
    diagonal = (stance.sum(-1) == 2) & (
        (stance[:, 0] & stance[:, 3]) | (stance[:, 1] & stance[:, 2])
    )
    normalized = torch.cat(
        (
            (actual - command).square(),
            actual,
            delta.mean(-1, keepdim=True),
            (action.abs() >= 1 - 1e-6).float().mean(-1, keepdim=True),
        ),
        -1,
    )
    drift = (state[:, :2] - initial[:, :2]).norm(dim=-1)
    return normalized, clearance, stance, sole_speed, diagonal, drift


@torch.inference_mode()
def rollout(driver, commands, seconds, video=None, *, interactive=False):
    import numpy as np
    from contextlib import ExitStack

    initial = driver.initial
    worlds = initial.shape[0]
    sequence = commands.to(initial.device)
    ones = initial.new_ones(worlds)
    alive = ones.bool()
    falls = torch.zeros_like(alive)
    count = torch.zeros_like(ones)
    sum_metrics = initial.new_zeros(worlds, 8)
    peak_clearance = initial.new_zeros(worlds, 4)
    duty = torch.zeros_like(peak_clearance)
    gait_time, slip, stance_steps, diagonal_steps, drift = [
        torch.zeros_like(ones) for _ in range(5)
    ]
    frames = []
    try:
        with ExitStack() as stack:
            renderer = None
            window = None
            if video:
                import mujoco

                renderer = stack.enter_context(
                    mujoco.Renderer(driver.view.model, width=640, height=400)
                )
            if interactive:
                from mujoco import viewer

                window = stack.enter_context(
                    viewer.launch_passive(driver.view.model, driver.view.data)
                )
                window.cam.azimuth = driver.view.camera.azimuth
                window.cam.elevation = driver.view.camera.elevation
                window.cam.distance = driver.view.camera.distance
            for step in range(round(seconds / driver.dt)):
                if window and not window.is_running():
                    break
                since = time.monotonic()
                command = sequence[min(step, len(sequence) - 1)]
                state, action, delta, failed, done = driver.step(command)
                per_step, clearance, stance, sole_speed, diag, offset = score(
                    state, driver.feet, 0.022, command, delta, action, initial
                )
                sum_metrics += per_step * alive[:, None]
                drift = torch.maximum(drift, offset * alive)
                count += alive
                valid_gait = alive & (step >= round(1.0 / driver.dt))
                peak_clearance = torch.maximum(peak_clearance, clearance * valid_gait[:, None])
                contact = stance & valid_gait[:, None]
                duty += contact
                gait_time += valid_gait
                slip += (sole_speed * contact).sum(-1)
                stance_steps += contact.sum(-1)
                diagonal_steps += diag & valid_gait
                falls |= failed & alive
                record = renderer is not None and step % 2 == 0
                if (record or window) and alive[0]:
                    p, v = driver.task.qstate()
                    pp, vv = p.cpu().numpy().copy(), v.cpu().numpy().copy()
                    pp[0, :19], vv[0, :18] = (
                        state[0, :19].cpu().numpy(),
                        state[0, 19:].cpu().numpy(),
                    )
                    if window:
                        with window.lock():
                            driver.view.snapshot(pp, vv, 0)
                            window.cam.lookat[:] = driver.view.camera.lookat
                        window.sync()
                    else:
                        driver.view.snapshot(pp, vv, 0)
                    if record:
                        renderer.update_scene(
                            driver.view.data,
                            camera=driver.view.camera,
                            scene_option=driver.view.option,
                        )
                        frames.append(np.asarray(renderer.render()).copy())
                    if window:
                        time.sleep(max(0.0, driver.dt - (time.monotonic() - since)))
                alive &= ~done
                if not alive.any():
                    break
        per_world = (sum_metrics / count[:, None].clamp_min(1)).mean(0)
        if frames:
            import imageio.v2 as imageio

            video.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimwrite(video, frames, fps=round(1 / (driver.dt * 2)), macro_block_size=1)
        return {
            "worlds": worlds,
            "falls": int(falls.sum()),
            "mean_steps": float(count.mean()),
            "xy_rmse": float(per_world[:2].sum().sqrt()),
            "yaw_rmse": float(per_world[2].sqrt()),
            "axis_rmse": per_world[:3].sqrt().tolist(),
            "velocity_mean": per_world[3:6].tolist(),
            "mean_target_delta_rad": float(per_world[6]),
            "saturation_fraction": float(per_world[7]),
            "slip_mps": float((slip / stance_steps.clamp_min(1)).mean()),
            "foot_peak_clearance_m": peak_clearance.mean(0).tolist(),
            "duty_factor": (duty / gait_time[:, None].clamp_min(1)).mean(0).tolist(),
            "diagonal_fraction": float((diagonal_steps / gait_time.clamp_min(1)).mean()),
            "drift_m": float(drift.mean()),
            "initial_world0": initial[0].tolist(),
            "fall_worlds": falls.nonzero().flatten().tolist(),
        }
    finally:
        driver.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=("native", "unilab", "dual_head"), required=True)
    parser.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
    parser.add_argument("--native-device", default="cpu")
    parser.add_argument(
        "--sim-dt", type=float, help="override the UniLab physics step for comparison"
    )
    parser.add_argument("--case", choices=(*FIXED, "random", "variable"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--interactive", action="store_true", help="play the first world in a real-time viewer"
    )
    args = parser.parse_args()
    if (args.video or args.interactive) and (args.mode == "native" or not args.case):
        parser.error("Playback requires one UniLab case")
    if args.sim_dt is not None and args.mode == "native":
        parser.error("--sim-dt is a UniLab option")
    results = {}
    for key, commands, seconds in cases():
        if args.case and key != args.case:
            continue
        driver = (
            Native(args.checkpoint, commands.shape[1], args.native_device)
            if args.mode == "native"
            else UniLab(
                args.checkpoint,
                commands.shape[1],
                args.mode,
                args.backend,
                bool(args.video or args.interactive),
                args.sim_dt,
            )
        )
        results[key] = {
            "simulation": driver.info,
            **rollout(driver, commands, seconds, args.video, interactive=args.interactive),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    "mode": args.mode,
                    "cases": results,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print(
            key,
            results[key]["xy_rmse"],
            results[key]["yaw_rmse"],
            results[key]["falls"],
            flush=True,
        )


if __name__ == "__main__":
    main()
