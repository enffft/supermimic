"""Check Mani reward ordering, snapshot restoration and backend contact drift."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES
from supermimic.push_elevator.contact_tracker.task import final_contact_rewards
from supermimic.push_elevator.ppo_climbing import ClimbingVector
from supermimic.push_elevator.unilab.feet import go2_feet_world


def reward_cases(cfg):
    """Compare complete discounted traces from a shared initial state."""
    gamma, dt = cfg["ppo"]["gamma"], cfg["control_dt"]
    horizon = round(cfg["episode_seconds"] / dt)
    hold_steps = round(5 / dt)
    weights = cfg["rewards"]
    d0 = torch.full((1, 4), 0.60)
    initial, _, _ = final_contact_rewards(
        d0,
        torch.tensor([5.0]),
        torch.tensor([0.2]),
        torch.zeros_like(d0, dtype=torch.bool),
        weights,
    )
    returns = {}
    for case in (
        "idle",
        "reach_without_load",
        "partial_load",
        "whole_body_adjust",
        "successful_hold",
        "delayed_success",
    ):
        move = case != "idle"
        success = case.endswith("success") or case == "successful_hold"
        approach = 400 if case == "delayed_success" else 125
        length = approach + hold_steps if success else horizon
        prev = initial.item()
        reward = 0.0
        for t in range(length):
            f = min(1.0, (t + 1) / approach) if move else 0.0
            d = torch.full((1, 4), 0.60 - 0.57 * f)
            adjust = case in ("whole_body_adjust", "successful_hold", "delayed_success")
            body = torch.tensor([5.0 - 4.98 * f if adjust else 5.0])
            qualified = torch.zeros_like(d, dtype=torch.bool)
            if t >= approach and (success or case == "partial_load"):
                qualified[0, 0] = True
                if success:
                    qualified.fill_(True)
            potential, hold, posture = final_contact_rewards(
                d, body, torch.tensor([0.02]), qualified, weights
            )
            terminal = t == length - 1
            score = gamma * (0.0 if terminal else potential.item()) - prev
            score += dt * (hold.item() + posture.item()) - (0.001 if move and t < approach else 0)
            if terminal:
                score += weights["success"] if success else -weights["timeout"]
            reward += gamma**t * score
            prev = potential.item()
        returns[case] = reward
    assert min(returns["successful_hold"], returns["delayed_success"]) > max(
        returns[k] for k in ("idle", "reach_without_load", "partial_load", "whole_body_adjust")
    )
    return returns


@torch.inference_mode()
def brace_compare(cfg, slope, backend):
    level = SLOPES.index(slope)
    env = ppo.build_env(cfg, num_envs=1, backend=backend, evaluation=(level, 0))
    try:
        task = env.task
        case = json.loads(ppo.data_path(cfg).read_text())["slopes"][level]["goals"][0]
        original = task.write_snapshot
        pose = task.default.new_tensor(case["pose"])
        target = task.default.new_tensor(case["hold"]["target"])
        state = torch.cat((pose, pose.new_zeros(18)))
        reference_feet, _ = go2_feet_world(state[None])
        normals = task.default.new_tensor(case["normal"])

        def set_diagnostic_pose(rows, states, history, targets, force):
            original(
                rows, state.expand(len(rows), -1), history, target.expand(len(rows), -1), force
            )

        task.write_snapshot = set_diagnostic_pose
        env.reset()
        task.write_snapshot = original
        task.age.zero_()
        vector = ClimbingVector(env)
        action = task.targets.encode(target)[None]
        drift = 0.0
        peak_slip = 0.0
        tail_slip = 0.0
        min_load = float("inf")
        previous = reference_feet
        for step in range(300):
            _, _, done, _ = vector.step(action)
            feet, velocity = go2_feet_world(task.current_state)
            delta = feet - previous
            tangent = delta - (delta * normals).sum(-1, keepdim=True) * normals
            speed = velocity - (velocity * normals).sum(-1, keepdim=True) * normals
            max_slip = float(speed.norm(dim=-1).max())
            peak_slip = max(peak_slip, max_slip)
            if step >= 50:
                tail_slip = max(tail_slip, max_slip)
                if not done.item():
                    load = task.contact_status()
                    min_load = min(
                        min_load, float(load[0][0, 2:].min()), float(load[1][0, :2].min())
                    )
            drift += float(tangent.norm(dim=-1).mean())
            previous = feet
            if done.item():
                break
        return {
            "steps": step + 1,
            "success": bool(task.last_episode[0, 1]),
            "longest_stable_s": max(
                int(task.hold_peak_steps[0]) * task.dt, float(task.last_episode[0, -1])
            ),
            "collision": bool(task.last_episode[0, 7]),
            "max_slip_mps": peak_slip,
            "max_slip_after_1s_mps": tail_slip,
            "min_load_after_1s_n": min_load if min_load != float("inf") else None,
            "cumulative_tangent_m_per_foot": drift,
            "max_net_foot_displacement_m": float((previous - reference_feet).norm(dim=-1).max()),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mujoco", "mjwarp", "both"), default="mujoco")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(ppo.SETTINGS.read_text())
    backends = ("mujoco", "mjwarp") if args.backend == "both" else (args.backend,)
    result = {
        "discounted_returns": reward_cases(cfg),
        "fixed_pd": {
            backend: {slope: brace_compare(cfg, slope, backend) for slope in SLOPES}
            for backend in backends
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
