"""Check Mani reward ordering, snapshot restoration and backend contact drift."""

import argparse
import gzip
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
import yaml
from PIL import Image

from supermimic.push_elevator.contact_tracker import ppo
from supermimic.push_elevator.contact_tracker.data import SLOPES, make_plant
from supermimic.push_elevator.contact_tracker.task import (
    TASK_REWARDS,
    final_contact_rewards,
    operation_gap,
)
from supermimic.push_elevator.ppo_climbing import ClimbingVector
from supermimic.push_elevator.unilab.feet import GO2_FOOT_RADIUS, go2_feet_world


def reward_cases(cfg):
    gamma, dt = cfg["ppo"]["gamma"], cfg["control_dt"]
    scores = {}
    cases = (
        "idle",
        "approach",
        "adjust",
        "reach_air",
        "single",
        "dual",
        "stable",
        "delayed_stable",
    )
    for case in cases:
        commit = case in ("stable", "delayed_stable")
        begin = 400 if case == "delayed_stable" else 125
        n = begin + 250 if commit else round(cfg["episode_seconds"] / dt)
        step = torch.arange(n)
        phase = ((step + 1) / begin).clamp_max(1)
        advances = case not in ("idle", "reach_air")
        gap = 0.38 - 0.32 * phase * advances
        previous = torch.cat((torch.tensor([0.38]), gap[:-1]))
        distances = torch.full((n, 4), 0.65)
        if case != "idle":
            distances[:, :2] -= ({"approach": 0.32, "adjust": 0.42}.get(case, 0.49)) * phase[
                :, None
            ]
            if advances:
                distances[:, 2:] -= 0.20 * phase[:, None]
        front = torch.zeros_like(distances[:, :2], dtype=torch.bool)
        front[:, 0] = (step >= begin) & (case in ("single", "dual", "stable", "delayed_stable"))
        front[:, 1] = (step >= begin) & (case in ("dual", "stable", "delayed_stable"))
        quality = torch.full_like(gap, 0.30 if case == "dual" else 1.0)
        terms = final_contact_rewards(
            gap,
            previous,
            distances,
            front,
            torch.ones_like(front),
            quality,
            torch.full_like(gap, 0.05),
            cfg["rewards"],
            dt,
        )
        running = (torch.stack(terms).sum(0) - ((step < begin) & advances) * 0.15) * dt
        dense = float((running * gamma**step).sum())
        terminal = cfg["rewards"]["success"] if commit else -cfg["rewards"]["timeout"]
        scores[case] = {"dense": dense, "total": dense + terminal * gamma ** (n - 1)}
    order = ("idle", "approach", "adjust", "single", "dual", "stable")
    # The dense-only comparison makes a success bonus insufficient to pass this test.
    assert scores["approach"]["dense"] > scores["idle"]["dense"]
    assert scores["stable"]["dense"] > scores["single"]["dense"]
    assert scores["delayed_stable"]["total"] > scores["single"]["total"]
    assert all(scores[b]["total"] > scores[a]["total"] for a, b in itertools.pairwise(order))
    return scores


def historical_returns(cfg):
    file = Path("results/go2_brace_transition_review/trajectories/policy_676_30.json.gz")
    source = json.loads(gzip.decompress(file.read_bytes()))
    goal = json.loads(ppo.data_path(cfg).read_text())["slopes"][1]["goals"][0]
    comparison = {}
    for example in source["examples"]:
        frames = example["frames"]
        state = torch.tensor([row["state"] for row in frames])
        feet, velocity = go2_feet_world(state)
        normal = torch.tensor(goal["normal"])
        distance = (feet - GO2_FOOT_RADIUS * normal - torch.tensor(goal["goal"])).norm(dim=-1)
        front = torch.tensor([row["region_force"] for row in frames]) >= cfg["front_load_n"]
        # The archive stores rear ground-contact bits, without force magnitude.
        rear = torch.tensor([row["ground"][2:] for row in frames], dtype=torch.bool)
        actual = torch.cat((front, rear), dim=-1)
        slip = (velocity - (velocity * normal).sum(-1, keepdim=True) * normal).norm(dim=-1)
        quality = (
            -(slip.amax(-1) / cfg["slip_mps"]).square()
            - (state[:, 19:22].norm(dim=-1) / cfg["base_speed_mps"]).square()
            - (state[:, 22:25].norm(dim=-1) / cfg["angular_speed_rad_s"]).square()
        ).exp()
        gap = operation_gap(state[:, 0], torch.tensor(goal["goal"])[:2, 0].mean())
        target = torch.tensor([row["target"] for row in frames])
        joint = (state[:, 7:19] - torch.tensor(goal["pose"][7:])).square().mean(-1)
        terms = final_contact_rewards(
            gap,
            torch.cat((gap[:1], gap[:-1])),
            distance,
            front,
            rear,
            quality,
            joint,
            cfg["rewards"],
            source["dt"],
        )
        safe = ~torch.tensor([row["collision"] for row in frames])
        discount = cfg["ppo"]["gamma"] ** torch.arange(len(frames))
        parts = torch.stack(terms) * safe * discount * source["dt"]
        change = torch.diff(target, dim=0, prepend=target[:1]).square().mean(-1)
        slip_cost = (slip * actual).sum(-1) / actual.sum(-1).clamp_min(1)
        cost = cfg["rewards"]["action_rate"] * change + cfg["rewards"]["slip"] * slip_cost
        comparison[example["label"]] = {
            "frames": len(frames),
            "historical_hold_s": example["best_hold_s"],
            "dual_frames": int(actual.all(-1).sum()),
            "reward_components": dict(zip(TASK_REWARDS, parts.sum(-1).tolist(), strict=True)),
            "partial_discounted_return": float(
                parts.sum() - (cost * discount).sum() * source["dt"]
            ),
        }
    return comparison


def check_spawn(cfg, slope):
    env, plant = make_plant(slope, cfg)
    try:
        tests = []
        for radius in np.linspace(*cfg["near_stand_distance_m"][SLOPES.index(slope)], 5):
            pose = np.asarray(json.loads(ppo.data_path(cfg).read_text())["standing_pose"])
            pose[0] = -radius
            plant.place(pose)
            minimum = float("inf")
            for _ in range(15):
                assert not plant.step(plant.offset)
                floor, ramp, _ = plant.contacts()
                assert not ramp.any()
                assert floor.min() >= cfg["rear_load_n"]
                minimum = min(minimum, float(floor.min()))
            tests.append({"distance_m": radius, "min_floor_load_n": minimum})
        return tests
    finally:
        env.close()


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
                int(task.hold_peak_steps[0]) * task.dt, float(task.last_episode[0, 12])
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
    parser.add_argument("--montage", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(ppo.SETTINGS.read_text())
    backends = ("mujoco", "mjwarp") if args.backend == "both" else (args.backend,)
    result = {
        "discounted_returns": reward_cases(cfg),
        "historical_rollouts": historical_returns(cfg),
        "near_spawn": {slope: check_spawn(cfg, slope) for slope in SLOPES},
        "fixed_pd": {
            backend: {slope: brace_compare(cfg, slope, backend) for slope in SLOPES}
            for backend in backends
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.montage:
        render_course(cfg, args.montage)


def render_course(cfg, path):
    from supermimic.push_elevator.contact_planning import visualization
    from supermimic.push_elevator.unilab.model import FEET

    goals = json.loads(ppo.data_path(cfg).read_text())["slopes"]
    sheet = Image.new("RGB", (1600, 520))
    for index, record in enumerate(goals):
        slope = record["slope"]
        case = record["goals"][0]
        env = ppo.build_env(
            cfg, num_envs=1, backend="mujoco", visual=True, evaluation=(SLOPES.index(slope), 0)
        )
        try:
            model = env.render_model
            data = mj.MjData(model)
            plant = SimpleNamespace(data=data, foot=[model.geom(name).id for name in FEET])
            data.qpos[:] = case["pose"]
            data.ctrl[:] = np.array(case["hold"]["target"])[env.task.actuator_order.numpy()]
            mj.mj_forward(model, data)
            goal = SimpleNamespace(
                contact_positions=np.array(case["goal"]), contact_mask=np.ones(4, bool)
            )
            with mj.Renderer(model, 260, 400) as renderer:
                image = visualization.render_frame(
                    plant,
                    renderer,
                    goal,
                    goal,
                    goal.contact_mask,
                    f"{slope} deg | pitch {case['pitch_deg']:+.1f} deg",
                    1,
                )
                sheet.paste(image, (400 * (index % 4), 260 * (index // 4)))
        finally:
            env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


if __name__ == "__main__":
    main()
