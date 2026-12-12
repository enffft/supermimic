"""Fixed real-physics Go2W V1 review using only the saved Actor."""

import argparse
import json
from pathlib import Path

import torch

from unisupermimic.rl.algos.supermimic.geometry import matvec
from unisupermimic.rl.algos.supermimic.networks import Policy
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.contract import TGI_PROFILES
from unisupermimic.tasks.velocity.go2w.curriculum import DOMAINS
from unisupermimic.tasks.velocity.go2w.env import make_go2w_env

PROFILE = "go2w_tgi_blind_v1"


def cases(seeds, compact):
    flat = [
        ("stop", (0.0, 0.0, 0.0)),
        ("forward", (0.30, 0.0, 0.0)),
        ("backward", (-0.25, 0.0, 0.0)),
        ("left", (0.0, 0.20, 0.0)),
        ("right", (0.0, -0.20, 0.0)),
        ("yaw_left", (0.0, 0.0, 0.5)),
        ("yaw_right", (0.0, 0.0, -0.5)),
        ("coupled_left", (0.30, 0.15, 0.35)),
        ("coupled_right", (0.30, -0.15, -0.35)),
    ]
    if not compact:
        flat.extend(
            [
                ("fast_forward", (0.75, 0.0, 0.0)),
                ("fast_backward", (-0.35, 0.0, 0.0)),
                ("fast_left", (0.0, 0.35, 0.0)),
                ("fast_right", (0.0, -0.35, 0.0)),
                ("fast_yaw_left", (0.0, 0.0, 0.8)),
                ("fast_yaw_right", (0.0, 0.0, -0.8)),
                ("diagonal_left", (-0.30, 0.25, 0.0)),
                ("diagonal_right", (-0.30, -0.25, 0.0)),
            ]
        )
    for seed in seeds:
        for name, goal in flat:
            yield dict(name=name, domain=0, level=0, goal=goal, seed=seed)
        for name, goal in (("switch_left", (0.0, 0.2, 0.0)), ("switch_right", (0.0, -0.2, 0.0))):
            yield dict(name=name, domain=0, level=0, goal=goal, switch=(0.30, 0.0, 0.0), seed=seed)
        for domain in range(1, 8):
            for level in (0, 2) if compact else range(6):
                yield dict(
                    name=DOMAINS[domain],
                    domain=domain,
                    level=level,
                    goal=(0.30, 0.0, 0.0),
                    seed=seed,
                )


@torch.no_grad()
def rollout(actor, env, batch):
    command = env.command_manager.get_term("velocity")
    curriculum = command.curriculum
    curriculum.enabled = False
    curriculum.coverage_level.fill_(-1)
    domain = torch.tensor([case["domain"] for case in batch], device=env.device)
    curriculum.terrain_level.copy_(
        torch.tensor([case["level"] for case in batch], device=env.device)
    )
    curriculum.terrain_type.copy_((domain - 1).clamp_min(0))
    command.command_domain.copy_(domain)
    env.reset()
    env.set_episode_length_buf(torch.zeros(len(batch), dtype=torch.long, device=env.device))
    goals = command.g.new_tensor([case["goal"] for case in batch])
    changed = command.g.new_tensor([case.get("switch", case["goal"]) for case in batch])
    # Signed yaw jitter is deterministic across checkpoints and mirrored trials.
    yaw = goals.new_tensor([0.0125 * (case["seed"] % 5 - 2) for case in batch])
    mirror = (goals[:, 1] + goals[:, 2]) < 0
    yaw = torch.where(mirror, -yaw, yaw)
    root = goals.new_zeros((len(batch), 13))
    root[:, :3] = command._origins
    root[:, 2] = command.mdp.terrain.ground_height(root[:, :2]) + command.cfg.spawn_height
    root[:, 3], root[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
    views = env.backend.get_state_views(("qpos", "qvel"), device=env.device)
    qpos = views["qpos"].clone()
    qpos[:, command.root_q] = root[:, :7]
    env.backend.set_state_tensor(
        torch.arange(len(batch), device=env.device),
        qpos.contiguous(),
        views["qvel"].clone().contiguous(),
    )
    command.bind_read_phase()
    obs = command.mdp.obs(command.state(), command.a_prev, command.xi, command.f)
    history = obs[:, None].expand(-1, actor.hist, -1).clone()
    counts = torch.zeros(len(batch), 2, device=env.device)
    squared_error = goals.new_zeros((len(batch), 2, 3))
    velocity_sum = torch.zeros_like(squared_error)
    active = torch.ones(len(batch), dtype=torch.bool, device=env.device)
    falls, success, illegal = (
        active.clone().fill_(False),
        active.clone().fill_(False),
        active.clone().fill_(False),
    )
    steps = torch.where(
        domain == 0,
        torch.where((goals != changed).any(-1), 240, 200),
        torch.where(domain < 4, 500, env.max_episode_length),
    )
    for index in range(int(steps.max())):
        phase = int(index >= 120)
        current = changed if phase else goals
        command.g.copy_(current)
        action = actor(history, current)
        output = env.step(action)
        post = env.velocity_next_state
        inverse = post[1].transpose(-1, -2)
        actual = torch.cat((matvec(inverse, post[2])[:, :2], matvec(inverse, post[3])[:, 2:3]), -1)
        squared_error[:, phase] += (current - actual).square() * active[:, None]
        velocity_sum[:, phase] += actual * active[:, None]
        counts[:, phase] += active
        falls |= active & env.termination_manager.get_term("fallen")
        tags = env.velocity_terrain_tags
        success |= active & tags["traversal_success"]
        illegal |= active & tags["nonwheel_collision"][:, 1]
        active &= ~(output.terminated | output.truncated) & (index + 1 < steps)
        if not active.any():
            break
        obs = command.mdp.obs(command.state(), command.a_prev, command.xi, command.f)
        history = torch.cat((history[:, 1:], obs[:, None]), 1)
    total = counts.sum(-1)
    rmse = (squared_error.sum(1) / total[:, None].clamp_min(1)).sqrt()
    phase_rmse = (squared_error / counts[..., None].clamp_min(1)).sqrt()
    phase_mean = velocity_sum / counts[..., None].clamp_min(1)
    targets = torch.stack((goals, changed), 1)
    tolerance = torch.maximum(targets.abs() * 0.35, goals.new_tensor([0.05, 0.05, 0.10]))
    signed = (targets.abs() < 0.05) | (phase_mean * targets >= 0.40 * targets.square())
    tracking = ((phase_rmse <= tolerance) & signed).all((-1, -2)) & (total == steps)
    moving_terrain = (
        (total == steps)
        & (rmse.amax(-1) <= 0.15)
        & (velocity_sum[..., 0].sum(-1) / total.clamp_min(1) > 0.4 * goals[:, 0])
    )
    passed = torch.where(domain == 0, tracking, torch.where(domain < 4, moving_terrain, success))
    passed &= ~falls & ~illegal
    return [
        case
        | dict(
            steps=int(total[i]),
            budget_steps=int(steps[i]),
            rmse=rmse[i].tolist(),
            phase_rmse=phase_rmse[i].tolist(),
            phase_mean=phase_mean[i].tolist(),
            fall=bool(falls[i]),
            illegal_collision=bool(illegal[i]),
            traversal_success=bool(success[i]),
            passed=bool(passed[i]),
        )
        for i, case in enumerate(batch)
    ]


def evaluate(checkpoint, output, seeds=(2026, 2027, 2028), compact=False, batch_size=16):
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    contract = saved.get("task_contract", {})
    profile = TGI_PROFILES.get(contract.get("schema"))
    if profile is None or contract["actor"]["goal_dim"] != 3:
        raise ValueError("Evaluation requires a Go2W TGI checkpoint with named actuator routing")
    env_overrides = saved.get("env_overrides", [])
    overrides_path = Path(checkpoint).parent / "env_overrides.json"
    if "env_overrides" not in saved and overrides_path.is_file():
        env_overrides = json.loads(overrides_path.read_text())
    pending = list(cases(seeds, compact))
    rows = []
    # Reuse one environment width. Pad the final batch to avoid rebuilding the atlas.
    width = min(batch_size, len(pending))
    if width < 1:
        raise ValueError("At least one fixed case and positive batch size are required")
    task = load_config(profile, env_overrides)
    task.collector_tensor_device = "cpu"
    env = make_go2w_env(task, width, "mujoco")
    try:
        if contract != env.supermimic_contract:
            raise ValueError("Evaluation terrain, action or observation contract differs")
        cfg = saved["args"]
        actor = Policy(
            50,
            3,
            hist=cfg["hist"],
            hidden=cfg["policy_hidden"],
            num_joints=16,
            goal_mode="direct",
            direct_spec=env.supermimic_mdp.policy_spec,
        )
        actor.load_state_dict(saved["pi"], strict=True)
        actor.eval()
        for offset in range(0, len(pending), width):
            batch = pending[offset : offset + width]
            rows.extend(
                rollout(actor, env, batch + [batch[-1]] * (width - len(batch)))[: len(batch)]
            )
    finally:
        env.close()
        env.backend.close()
    groups = {
        name: [row for row in rows if row["domain"] == index] for index, name in enumerate(DOMAINS)
    }
    rates = {
        name: sum(row["passed"] for row in group) / len(group) for name, group in groups.items()
    }
    by_name = {(row["seed"], row["name"]): row for row in groups["flat"]}
    symmetry = []
    for seed in seeds:
        for left, right in (
            ("left", "right"),
            ("yaw_left", "yaw_right"),
            ("coupled_left", "coupled_right"),
        ):
            a = torch.tensor(by_name[seed, left]["phase_mean"])
            b = torch.tensor(by_name[seed, right]["phase_mean"]) * torch.tensor([1.0, -1.0, -1.0])
            symmetry.append(
                dict(
                    seed=seed,
                    left=left,
                    right=right,
                    rms_mirror_difference=(a - b).square().mean(0).sqrt().tolist(),
                )
            )
    result = {
        "checkpoint": str(checkpoint),
        "iteration": saved["iteration"],
        "score": 0.5 * rates["flat"] + 0.5 * sum(rates[name] for name in DOMAINS[1:]) / 7,
        "domain_success": rates,
        "mirror": symmetry,
        "cases": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    print(
        evaluate(args.checkpoint, args.output, tuple(args.seeds), args.compact, args.batch_size)[
            "score"
        ]
    )


if __name__ == "__main__":
    main()
