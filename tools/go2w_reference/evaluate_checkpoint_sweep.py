"""Single-seed, batched flat checkpoint screening for the Go2W Blind policy."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch


class BatchCommand:
    speed, lateral_speed, turn_speed = 1.0, 0.3, 0.8

    def __init__(self, value):
        self.value = value

    def clear(self):
        pass

    def command(self):
        return tuple(self.value[:, i] for i in range(3))


def make_commands(device):
    rows = []
    for axis, values in ((0, (-.30, -.05, .05, .30)),
                         (1, (-.10, -.05, .05, .10)),
                         (2, (-.20, -.10, -.05, .05, .10, .20))):
        for value in values:
            row = [0., 0., 0.]
            row[axis] = value
            rows.append(row)
    rows.append([0., 0., 0.])
    return torch.tensor(rows, device=device), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimization-config", type=Path,
                        default=Path(__file__).with_name("precision_optimization_config.json"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)
    from training_acceleration import ordered_physics
    from reference_source import aligned_source

    with ordered_physics("queued", args.device):
        with aligned_source(args.reference, accelerated=True,
                            optimization_config=args.optimization_config) as source:
            sys.path[:0] = [str(source), str(source / "scripts")]
            import evaluate
            from go2w_supermimic.core.bridge import Go2WBridge
            from go2w_supermimic.core.policy import load_actor
            from mjlab.envs import ManagerBasedRlEnv

            first = torch.load(args.checkpoints[0], map_location="cpu", weights_only=True)
            commands, command_rows = make_commands(args.device)
            controls = BatchCommand(commands)
            cfg = evaluate.configure(first, "flat", 0, controls)
            cfg.scene.num_envs = len(command_rows)
            cfg.episode_length_s = 35.
            env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
            try:
                bridge = Go2WBridge(env)
                if first["env_action_order"] != bridge.to_env or abs(first["dt"] - env.step_dt) > 1e-8:
                    raise RuntimeError("Checkpoint action order or timestep mismatch")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                records = []
                trace_path = args.output.with_suffix(".traces.jsonl")
                with trace_path.open("w") as trace_file:
                    for checkpoint_path in args.checkpoints:
                        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                        actor = load_actor(checkpoint, args.device)
                        obs, _ = env.reset(seed=args.seed)
                        actual_command = env.command_manager.get_command("twist")
                        if not torch.allclose(actual_command, commands, atol=1e-6, rtol=0):
                            raise RuntimeError(f"Command batch mismatch: {actual_command[:3]} vs {commands[:3]}")

                        vel_hist, valid_hist = [], []
                        done = torch.zeros(len(command_rows), dtype=torch.bool, device=args.device)
                        fallen = done.clone()
                        collision = done.clone()
                        n_steps = round(10. / env.step_dt)
                        # MJLab contact sensor reset mutates buffers; inference tensors
                        # created during step() cannot be mutated by the next reset.
                        with torch.no_grad():
                            for step in range(n_steps):
                                action = actor(obs["actor"])
                                action[done] = 0
                                obs, _, terminated, truncated, _ = env.step(bridge.env_action(action))
                                data = bridge.robot.data
                                velocity = torch.cat((data.root_link_lin_vel_b[:, :2],
                                                      data.root_link_ang_vel_b[:, 2:3]), dim=1)
                                vel_hist.append(velocity)
                                done_now = terminated.bool() | truncated.bool()
                                valid_hist.append(~done)
                                fallen |= env.termination_manager.get_term("fell_over").bool()
                                collision |= env._nonwheel_hit.bool()
                                done |= done_now
                        velocities = torch.stack(vel_hist).transpose(0, 1).cpu()
                        valid = torch.stack(valid_hist).transpose(0, 1).cpu()
                        fallen = fallen.cpu().tolist()
                        collision = collision.cpu().tolist()
                        for index, target in enumerate(command_rows):
                            times = torch.arange(n_steps) * env.step_dt
                            mask = valid[index] & (times >= 5.) & (times < 10.)
                            samples = velocities[index, mask]
                            err = samples - torch.tensor(target)
                            if len(samples):
                                mean = samples.mean(0)
                                bias = err.mean(0)
                                rmse = err.square().mean(0).sqrt()
                                std = samples.std(0, unbiased=False)
                            else:
                                mean = bias = rmse = std = torch.full((3,), float("nan"))
                            names = ("vx", "vy", "wz")
                            condition = "stop" if not any(target) else ",".join(
                                f"{names[i]}={target[i]:+.2f}" for i in range(3) if target[i])
                            row = {"step": checkpoint["step"], "checkpoint": str(checkpoint_path),
                                   "seed": args.seed, "condition": condition,
                                   "target_vx": target[0], "target_vy": target[1], "target_wz": target[2],
                                   "steady_samples": len(samples), "fall": fallen[index],
                                   "nonwheel_collision": collision[index]}
                            for j, name in enumerate(names):
                                row.update({f"steady_mean_{name}": float(mean[j]),
                                            f"steady_bias_{name}": float(bias[j]),
                                            f"steady_rmse_{name}": float(rmse[j]),
                                            f"steady_std_{name}": float(std[j])})
                            target_axis = next((i for i, v in enumerate(target) if v), None)
                            row["target_response_ratio"] = (float(mean[target_axis] / target[target_axis])
                                                               if target_axis is not None and len(samples) else None)
                            records.append(row)
                            trace_file.write(json.dumps({"step": checkpoint["step"], "condition": condition,
                                                        "target": target, "time_s": times.tolist(),
                                                        "valid": valid[index].tolist(),
                                                        "velocity": velocities[index].tolist()},
                                                       allow_nan=False) + "\n")
                        trace_file.flush()
                        print(f"step={checkpoint['step']} rows={len(command_rows)} "
                              f"fall={sum(fallen)} collision={sum(collision)}", flush=True)
                with args.output.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
                args.output.with_suffix(".json").write_text(json.dumps({
                    "seed": args.seed, "steps": [torch.load(p, map_location="cpu", weights_only=True)["step"]
                                                  for p in args.checkpoints],
                    "conditions": command_rows, "dt": env.step_dt, "rows": len(records),
                    "backend": "MJLab/Warp queued", "source_commit": first.get("source_sha")},
                    indent=2) + "\n")
            finally:
                env.close()


if __name__ == "__main__":
    main()
