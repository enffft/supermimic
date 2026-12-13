"""Pair real V7 MuJoCo action perturbations with the public WM and Critics."""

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
EPSILONS = (.01, .03, .05)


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
        from go2w_supermimic.core.policy import Network, load_actor
        from go2w_supermimic.core.terrain_world_model import TerrainWorldModel
        from go2w_supermimic.core.train import constants_from_bridge

        self.plant, self.field = plant, field
        self.context = bridge.context().detach().clone()
        self.actor = load_actor(checkpoint).requires_grad_(False)
        self.model = TerrainWorldModel.from_checkpoint(checkpoint["world_model"]).eval().requires_grad_(False)
        self.critics = {}
        for name in ("target_critic", "critic"):
            critic = Network(337, 1, checkpoint["config"]["critic_hidden"])
            critic.load_state_dict(checkpoint[name])
            self.critics[name] = critic.eval().requires_grad_(False)
        self.constants = constants_from_bridge(bridge)
        self.weights = {name: term.weight for name, term in plant.env.cfg.rewards.items()}
        self.dt = plant.step_dt
        self.gamma = checkpoint["config"]["gamma"]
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

        latest = frame(state, action[:, self.plant.to_env], command, self.bias)
        return push_history(history, latest, self.actor.history)

    def snapshots(self, controls, scenario):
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
                    tag = str(step) if step in (28, 73) else None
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
        from go2w_supermimic.core.imagine import reward_terms

        self.plant.restore(start.physical)
        history, previous = start.history, start.previous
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
                terms = reward_terms(state, action, previous, start.command, self.constants,
                                     state.new_tensor([float(alive)]), scan=self.field.scan(state, pose))
                effort = self.plant.data.qfrc_actuator[self.plant.dof_ids]
                terms["joint_torques_l2"] = state.new_tensor([effort @ effort])
                weighted = {k: self.dt * self.weights[k] * float(v[0]) for k, v in terms.items()}
                rows.append((state, pose, wheels, weighted))
                actions.append(action)
                if not alive:
                    return rows, actions, "termination"
                history = self.next_history(history, state, action, start.command)
                previous = action
        return rows, actions, None

    def imagined(self, start, direction, alpha, duration, horizon, fixed=None):
        import torch
        from go2w_supermimic.core.imagine import reward_terms, survival
        from go2w_supermimic.core.policy import critic_input
        from go2w_supermimic.core.terrain import advance_pose

        state, pose, history, previous = start.state, start.pose, start.history, start.previous
        command = start.command
        alive = state.new_ones(1)
        weighted = {}
        outputs = []
        for i in range(horizon):
            base = self.actor(history) if fixed is None else fixed[i]
            action = base + direction * alpha if i < duration else base
            scan = self.field.scan(state, pose)
            next_state, delta, _, logit = self.model.forward_all(
                state, action, previous, torch.cat((start.context, scan), -1))
            pose = advance_pose(pose, delta)
            scan = self.field.scan(next_state, pose)
            cont = survival(next_state) * (1 - logit.squeeze(-1).sigmoid())
            for name, term in reward_terms(next_state, action, previous, command, self.constants, cont, scan).items():
                piece = self.gamma**i * alive * self.dt * self.weights[name] * term
                weighted[name] = weighted.get(name, 0.) + piece
            alive = alive * cont
            history = self.next_history(history, next_state, action, command)
            state, previous = next_state, action
            outputs.append(state)
        critic_features = torch.cat((critic_input(state, command, start.context, previous), scan), -1)
        bootstraps = {name: self.gamma**horizon * alive * critic(critic_features).squeeze(-1)
                      for name, critic in self.critics.items()}
        return outputs, weighted, bootstraps

    def pair(self, scenario, anchor, start, direction, alpha, n, fixed, mode):
        import torch

        positive, _, plim = self.physical(start, direction, alpha, n, fixed)
        negative, _, nlim = self.physical(start, direction, -alpha, n, fixed)
        imagined_pos, pos_rewards, pos_v = self.imagined(start, direction, alpha, n, 32, fixed)
        imagined_neg, neg_rewards, neg_v = self.imagined(start, direction, -alpha, n, 32, fixed)
        for h in HORIZONS:
            row = {"skill": scenario.name, "terrain": scenario.terrain, "level": scenario.level,
                   "anchor": anchor, "anchor_step": start.anchor_step, "mode": mode,
                   "perturbation_steps": n, "epsilon": alpha, "horizon": h,
                   "valid": min(len(positive), len(negative)) >= h,
                   "physical_positive_end": plim, "physical_negative_end": nlim}
            if row["valid"]:
                a, b = positive[h - 1][0][0], negative[h - 1][0][0]
                ma, mb = imagined_pos[h - 1][0], imagined_neg[h - 1][0]
                indices = [4, 5, 9]
                real = (a[indices] - b[indices]) / (2 * alpha)
                pred = (ma[indices] - mb[indices]) / (2 * alpha)
                row.update({f"{key}_real": float(real[j]) for j, key in enumerate(("vx", "vy", "wz"))})
                row.update({f"{key}_wm": float(pred[j]) for j, key in enumerate(("vx", "vy", "wz"))})
                row["cosine"] = (float(torch.nn.functional.cosine_similarity(real, pred, dim=0))
                                 if real.norm() > .01 else None)
                row["response_ratio"] = float(pred.norm() / real.norm()) if real.norm() > .01 else None
                row["velocity_response_rmse"] = float((pred - real).square().mean().sqrt())
                row["velocity_prediction_rmse"] = float(((ma[4:10] - a[4:10]).square().mean()
                                                         + (mb[4:10] - b[4:10]).square().mean()).sqrt() / np.sqrt(2))
                row["gravity_prediction_rmse"] = float(((ma[1:4] - a[1:4]).square().mean()
                                                        + (mb[1:4] - b[1:4]).square().mean()).sqrt() / np.sqrt(2))
                row["network_contact_switch"] = any(r[2] != start.contact for r in positive[:h] + negative[:h])
                def reward(trace):
                    return sum(self.gamma**i * sum(r[3].values()) for i, r in enumerate(trace[:h]))
                row["real_state_reward_fd"] = (reward(positive) - reward(negative)) / (2 * alpha)
                _, p_rewards, p_values = (imagined_pos, pos_rewards, pos_v) if h == 32 else self.imagined(start, direction, alpha, n, h, fixed)
                _, m_rewards, m_values = (imagined_neg, neg_rewards, neg_v) if h == 32 else self.imagined(start, direction, -alpha, n, h, fixed)
                row["wm_reward_fd"] = float((sum(p_rewards.values()) - sum(m_rewards.values())) / (2 * alpha))
                row["target_critic_fd"] = float((p_values["target_critic"] - m_values["target_critic"]) / (2 * alpha))
            knob = torch.tensor(0., requires_grad=True)
            with torch.enable_grad():
                _, terms, boot = self.imagined(start, direction, knob, n, h, fixed)
                objective = sum(terms.values())
                row["wm_reward_ad"] = float(torch.autograd.grad(objective, knob, retain_graph=True)[0])
                row["target_critic_ad"] = float(torch.autograd.grad(boot["target_critic"], knob, retain_graph=True)[0])
                row["online_critic_ad"] = float(torch.autograd.grad(boot["critic"], knob, retain_graph=True)[0])
                row["actor_objective_ad"] = row["wm_reward_ad"] + row["target_critic_ad"]
                for name in ("track_linear_velocity", "track_angular_velocity", "leg_posture",
                             "rolling_leg_motion", "unnecessary_wheel_lift", "terminated"):
                    gradient = torch.autograd.grad(terms[name], knob, retain_graph=True)[0]
                    row[f"ad_{name}"] = float(gradient)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.reference.resolve()), str(args.reference.resolve() / "scripts")]
    import torch
    from go2w_supermimic.core.terrain import TerrainBridge, TerrainField
    from mjlab.envs import ManagerBasedRlEnv
    from native import NativeEnvironment

    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, counts = [], {}
    for scenario in scenarios():
        controls = FixedCommand()
        env = ManagerBasedRlEnv(configure(checkpoint, scenario.terrain, scenario.level, controls), device="cpu")
        env.reset()
        field = TerrainField.from_env(env)
        bridge = TerrainBridge(env, field)
        plant = NativeEnvironment(env, bridge, False)
        try:
            diag = Diagnostic(plant, bridge, field, checkpoint)
            counts[scenario.name] = 0
            for anchor, start in diag.snapshots(controls, scenario):
                counts[scenario.name] += 1
                direction = start.state.new_zeros(1, 16)
                for i, value in scenario.direction.items():
                    direction[0, i] = value
                nominal_rows, actions, _ = diag.physical(start, direction, 0., 1)
                if len(actions) < 32:
                    actions += [actions[-1]] * (32 - len(actions))
                for mode, tape in (("fixed", actions), ("actor", None)):
                    for n in (1, 8):
                        for eps in EPSILONS:
                            rows.extend(diag.pair(scenario, anchor, start, direction, eps, n, tape, mode))
                print(f"{scenario.name} {anchor}: {len(nominal_rows)} nominal steps, {len(rows)} total paired rows", flush=True)
        finally:
            plant.close()
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (args.output / "paired.csv").open("x") as file:
        output = csv.DictWriter(file, fieldnames=columns)
        output.writeheader()
        output.writerows(rows)
    summary = {"checkpoint": str(args.checkpoint), "anchors": counts, "groups": {}}
    for mode in ("fixed", "actor"):
        for n in (1, 8):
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
