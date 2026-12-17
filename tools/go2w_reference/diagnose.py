"""Compare real and structured WM response to paired Go2W action pulses."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
from evaluate import FixedCommand, configure

HORIZONS = (1, 8, 16, 32)
EPSILONS = (.01, .03)


@dataclass(frozen=True)
class Scenario:
    name: str
    goal: tuple
    direction: dict
    terrain: str = "flat"
    level: int = 0


def scenarios():
    wheels = {i: 1. for i in range(12, 16)}
    differential = {12: -1., 13: 1., 14: -1., 15: 1.}
    hips = {0: 1., 3: 1., 6: 1., 9: 1.}
    diagonal = {1: .4, 2: -1., 10: .4, 11: -1.}
    front = {1: .4, 2: -1., 4: .4, 5: -1.}
    return (
        Scenario("forward", (.3, 0., 0.), wheels),
        Scenario("backward", (-.25, 0., 0.), wheels),
        Scenario("left", (0., .2, 0.), hips),
        Scenario("right", (0., -.2, 0.), hips),
        Scenario("yaw_left", (0., 0., .5), differential),
        Scenario("yaw_right", (0., 0., -.5), differential),
        Scenario("diagonal_transfer", (0., .15, 0.), diagonal),
        Scenario("step_1_approach", (.5, 0., 0.), front, "up", 0),
        Scenario("step_2_approach", (.5, 0., 0.), front, "up", 1),
        Scenario("step_3_approach", (.5, 0., 0.), front, "up", 2),
    )


@dataclass(frozen=True)
class Snapshot:
    physical: np.ndarray
    state: object
    pose: object
    history: object
    previous: object
    context: object
    command: object
    contact: int
    anchor_step: int


class Diagnostic:
    def __init__(self, plant, bridge, field, checkpoint):
        import torch
        from go2w_supermimic.core.policy import load_actor
        from go2w_supermimic.core.terrain_world_model import TerrainWorldModel

        self.plant, self.field = plant, field
        self.context = bridge.context().detach().clone()
        self.actor = load_actor(checkpoint).requires_grad_(False)
        self.model = TerrainWorldModel.from_checkpoint(checkpoint["world_model"]).eval().requires_grad_(False)
        self.dt = plant.step_dt
        self.bias = torch.zeros(1, 12)

    def measured(self):
        import torch

        offset, gravity, linear, angular, q, qd = self.plant.state()
        position = offset + self.plant.origin
        matrix = self.plant.data.xmat[self.plant.base].reshape(3, 3)
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
        pose = torch.tensor([[position[0], position[1], yaw]], dtype=torch.float32)
        height = position[2] - self.field.sample(pose[:, :2]).item()
        state = torch.tensor([np.concatenate(([height], gravity, linear, angular,
                                              q[:12] - self.plant.nominal, qd)).tolist()], dtype=torch.float32)
        return state, pose

    def next_history(self, history, state, action, command):
        from go2w_supermimic.core.policy import frame, push_history

        options = {"actor_wheel_vel": True} if self.actor.actor_wheel_vel else {}
        latest = frame(state, action[:, self.plant.to_env], command, self.bias, **options)
        return push_history(history, latest, self.actor.history, **options)

    def snapshots(self, controls, scenario, expanded=False):
        import torch

        controls.value = scenario.goal
        obs, _ = self.plant.reset(seed=2026)
        history = obs["actor"]
        command = history.new_tensor([scenario.goal])
        contact, previous = 0, history.new_zeros(1, 16)
        seen = set()
        with torch.no_grad():
            for step in range(180):
                x = self.plant.data.xpos[self.plant.base, 0] - self.plant.origin[0]
                if scenario.terrain == "flat":
                    flat_anchors = (15, 28, 42, 58, 73, 100) if expanded else (28, 73)
                    tag = str(step) if step in flat_anchors else None
                elif .55 <= x < .81:
                    tag = "approach"
                elif .86 <= x < 1.22 and contact >= 1:
                    tag = "first_riser"
                else:
                    tag = None
                if tag and tag not in seen:
                    seen.add(tag)
                    state, pose = self.measured()
                    integration = self.plant.integration()
                    yield tag, Snapshot(integration, state, pose, history.clone(), previous,
                                        self.context, command, contact, step)
                    self.plant.restore(integration)
                action = self.actor(history)
                peak, contact = self.plant.step(action[0].numpy())
                state, _ = self.measured()
                if peak > self.plant.collision_threshold or state[0, 3] > -self.plant.fall_cos:
                    break
                history = self.next_history(history, state, action, command)
                previous = action

    def physical(self, start, direction, alpha, duration, fixed=None):
        import torch

        self.plant.restore(start.physical)
        history = start.history
        rows, actions = [], []
        with torch.no_grad():
            for i in range(32):
                base = self.actor(history) if fixed is None else fixed[i]
                action = base + direction * alpha if i < duration else base
                if (action.abs() > 1).any():
                    return rows, actions, "action_clipped"
                peak, wheels = self.plant.step(action[0].numpy())
                state, pose = self.measured()
                alive = peak <= self.plant.collision_threshold and state[0, 3] < -self.plant.fall_cos
                rows.append((state, pose, wheels))
                actions.append(action)
                if not alive:
                    return rows, actions, "termination"
                history = self.next_history(history, state, action, start.command)
        return rows, actions, None

    def imagined(self, start, direction, alpha, duration, horizon, fixed=None):
        import torch
        from go2w_supermimic.core.terrain import advance_pose

        state, pose, history, previous = start.state, start.pose, start.history, start.previous
        command = start.command
        outputs = []
        for i in range(horizon):
            base = self.actor(history) if fixed is None else fixed[i]
            action = base + direction * alpha if i < duration else base
            ground_base = self.field.sample(pose[:, :2])
            features = self.field.features(state, pose, ground_base)
            model_context = torch.cat((start.context, features), -1)
            next_state, delta, _, _ = self.model.forward_all(
                state, action, previous, model_context, pose=pose, field=self.field,
                dt=self.dt, ground_base=ground_base,
            )
            next_pose = advance_pose(pose, delta)
            history = self.next_history(history, next_state, action, command)
            state, pose, previous = next_state, next_pose, action
            outputs.append((state, pose))
        return outputs

    def pair(self, scenario, anchor, start, direction, alpha, n, fixed, mode):
        import torch

        positive, _, plim = self.physical(start, direction, alpha, n, fixed)
        negative, _, nlim = self.physical(start, direction, -alpha, n, fixed)
        imagined_pos = self.imagined(start, direction, alpha, n, 32, fixed)
        imagined_neg = self.imagined(start, direction, -alpha, n, 32, fixed)
        for h in HORIZONS:
            row = {"skill": scenario.name, "terrain": scenario.terrain, "level": scenario.level,
                   "anchor": anchor, "anchor_step": start.anchor_step, "mode": mode,
                   "perturbation_steps": n, "epsilon": alpha, "horizon": h,
                   "valid": min(len(positive), len(negative)) >= h,
                   "physical_positive_end": plim, "physical_negative_end": nlim}
            if row["valid"]:
                a, b = positive[h - 1][0][0], negative[h - 1][0][0]
                ma, pa = imagined_pos[h - 1]
                mb, pb = imagined_neg[h - 1]
                indices = [4, 5, 9]
                real = (a[indices] - b[indices]) / (2 * alpha)
                pred = (ma[0, indices] - mb[0, indices]) / (2 * alpha)
                row.update({f"{key}_real": float(real[j]) for j, key in enumerate(("vx", "vy", "wz"))})
                row.update({f"{key}_wm": float(pred[j]) for j, key in enumerate(("vx", "vy", "wz"))})
                row["cosine"] = (float(torch.nn.functional.cosine_similarity(real, pred, dim=0))
                                 if real.norm() > .01 else None)
                row["response_ratio"] = float(pred.norm() / real.norm()) if real.norm() > .01 else None
                row["velocity_response_rmse"] = float((pred - real).square().mean().sqrt())
                row["velocity_prediction_rmse"] = float(((ma[0, 4:10] - a[4:10]).square().mean()
                                                         + (mb[0, 4:10] - b[4:10]).square().mean()).sqrt() / np.sqrt(2))
                real_wheels = (a[34:38] - b[34:38]) / (2 * alpha)
                predicted_wheels = (ma[0, 34:38] - mb[0, 34:38]) / (2 * alpha)
                row["wheel_response_real_rad_s"] = real_wheels.tolist()
                row["wheel_response_wm_rad_s"] = predicted_wheels.tolist()
                row["wheel_response_rmse_rad_s"] = float((predicted_wheels - real_wheels).square().mean().sqrt())
                real_xy = (positive[h - 1][1][0, :2] - negative[h - 1][1][0, :2]) / (2 * alpha)
                predicted_xy = (pa[0, :2] - pb[0, :2]) / (2 * alpha)
                row["planar_displacement_response_real_m"] = real_xy.tolist()
                row["planar_displacement_response_wm_m"] = predicted_xy.tolist()
                row["gravity_prediction_rmse"] = float(((ma[0, 1:4] - a[1:4]).square().mean()
                                                        + (mb[0, 1:4] - b[1:4]).square().mean()).sqrt() / np.sqrt(2))
                row["network_contact_switch"] = any(r[2] != start.contact for r in positive[:h] + negative[:h])
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expanded", action="store_true",
                        help="Cover both directions, more onset phases and stair levels")
    args = parser.parse_args()
    from reference_source import aligned_source

    optimization = Path(__file__).with_name("precision_optimization_config.json")
    with aligned_source(args.reference, accelerated=True, optimization_config=optimization) as source:
        run_diagnostic(args, source)


def run_diagnostic(args, source):
    sys.path[:0] = [str(source), str(source / "scripts")]
    import torch
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from mjlab.envs import ManagerBasedRlEnv
    from native import NativeEnvironment

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, counts = [], {}
    durations = (1, 8, 32) if args.expanded else (1, 8)
    selected = {"forward", "left", "yaw_left", "step_1_approach"}
    for scenario in (item for item in scenarios() if args.expanded or item.name in selected):
        controls = FixedCommand()
        env = ManagerBasedRlEnv(configure(checkpoint, scenario.terrain, scenario.level, controls), device="cpu")
        env.reset()
        field = TerrainField.from_env(env)
        bridge = TerrainBridge(env, field)
        plant = NativeEnvironment(env, bridge, False)
        try:
            diag = Diagnostic(plant, bridge, field, checkpoint)
            counts[scenario.name] = 0
            for anchor, start in diag.snapshots(controls, scenario, args.expanded):
                counts[scenario.name] += 1
                direction = start.state.new_zeros(1, 16)
                for i, value in scenario.direction.items():
                    direction[0, i] = value
                nominal_rows, actions, _ = diag.physical(start, direction, 0., 1)
                if len(actions) < 32:
                    actions += [actions[-1]] * (32 - len(actions))
                # Keep the perturbation paired within the physical action limits,
                # retaining the intended direction on channels with headroom.
                if args.expanded:
                    headroom = (1. - torch.cat(actions[:max(durations)]).abs()).amin(0).clamp_min(0.)
                    direction = direction.sign() * torch.minimum(direction.abs(), .98 * headroom / max(EPSILONS))
                    if not direction.any():
                        continue
                for n in durations:
                    for eps in EPSILONS:
                        rows.extend(diag.pair(scenario, anchor, start, direction, eps, n, actions, "fixed"))
                print(f"{scenario.name} {anchor}: {len(nominal_rows)} nominal steps, {len(rows)} total paired rows", flush=True)
        finally:
            plant.close()
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (args.output / "paired.csv").open("x") as file:
        output = csv.DictWriter(file, fieldnames=columns)
        output.writeheader()
        output.writerows(rows)
    summary = {"checkpoint": str(args.checkpoint), "anchors": counts, "groups": {}}
    for mode in ("fixed",):
        for n in durations:
            for h in HORIZONS:
                group = [r for r in rows if r["mode"] == mode and r["perturbation_steps"] == n
                         and r["horizon"] == h]
                cosines = [r["cosine"] for r in group if r["valid"] and r["cosine"] is not None]
                summary["groups"][f"{mode}_{n}_H{h}"] = {
                    "total": len(group), "valid": sum(r["valid"] for r in group),
                    "cosine_count": len(cosines), "median_cosine": median(cosines) if cosines else None,
                }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
