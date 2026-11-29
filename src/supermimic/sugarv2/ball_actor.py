"""Train a privileged teacher and student over the sampled M1 WBC."""

import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.sugarv2 import ground_wbc
from supermimic.sugarv2.ball_task import (
    BallTask, coordinated_place_references, ground_pickup_references, load_references,
)
from supermimic.sugarv2.multi_ball import (
    FOUR_BALL_MAX_FORWARD, MultiBallTask, evaluate_multi, load_multi_references,
)
from supermimic.sugarv2.online import advantages
from supermimic.sugarv2.sampled_wbc import FIELDS, MAX_TWIST, VERSION, Policy, PolicyCfg, reachable_targets
from supermimic.sugarv2.student import file_sha256


class CommandRange:
    """Normalize physical command units before policy prediction and distillation."""

    def __init__(self, nominal, device, *, ground=False, place=False, lateral_limit=None):
        self.center = torch.tensor([0., 0., 0., *nominal, 0., 0., 0., .5],
                                   device=device, dtype=torch.float32)
        self.scale = self.center.new_tensor([*MAX_TWIST, .48, .28, .58, .5, .5, .5, .5])
        self.ground = ground
        if ground:
            world_max = ground_wbc.PLACE_WORLD_MAX if place else ground_wbc.WORLD_MAX
            midpoint = (np.array(ground_wbc.WORLD_MIN) + world_max) * .5
            midpoint[2] -= ground_wbc.HEIGHT_REFERENCE
            self.center[3:6] = self.center.new_tensor(ground_wbc.BASE_ROTATION.inv().apply(midpoint))
            self.scale = self.center.new_tensor((.12, 1., 1., .065, .052, .145 if place else .090,
                                                 .20, .20, .25, .5))
            self.lower = self.center.new_tensor(ground_wbc.WORLD_MIN)
            self.upper = self.center.new_tensor(world_max)
            if place:
                self.lower[2] = .017
            self.lower[2] -= ground_wbc.HEIGHT_REFERENCE
            self.upper[2] -= ground_wbc.HEIGHT_REFERENCE
            self.rotation = self.center.new_tensor(ground_wbc.BASE_ROTATION.as_matrix())
            if place:
                self.scale[0] = .26
                self.lower[0] = .665
                self.lower[2] = .005 - ground_wbc.HEIGHT_REFERENCE
                self.upper[2] = .278 - ground_wbc.HEIGHT_REFERENCE
            if lateral_limit is not None:
                self.center[4] = 0.
                self.scale[4] = lateral_limit / .99
                self.lower[1], self.upper[1] = -lateral_limit, lateral_limit

    def encode(self, command):
        return ((command - self.center) / self.scale).clamp(-.99, .99)

    def decode(self, normalized):
        command = self.center + self.scale * normalized
        if self.ground:
            command[:, 1:3] = 0.
            world_relative = command[:, 3:6] @ self.rotation.T
            command[:, 3:6] = world_relative.clamp(self.lower, self.upper) @ self.rotation
        return command


def build_network(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.SiLU(),
                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, output_dim))


class Actor(nn.Module):
    def __init__(self, input_dim, *, teacher, reference_residual=False, residual_bound=None):
        super().__init__()
        self.teacher = teacher
        self.reference_residual = reference_residual
        self.residual_bound = residual_bound
        self.net = build_network(input_dim, 10)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, inputs, base_action):
        residual = self.net(inputs)
        if self.reference_residual:
            if self.residual_bound is not None:
                return base_action.atanh() + self.residual_bound * residual.tanh()
            return base_action.atanh() + .15 * residual
        return base_action.atanh() + residual if self.teacher else residual


def task_inputs(task, limits):
    live, reference, command = task.observations()
    baseline = limits.encode(command)
    teacher_obs = torch.cat((live, baseline, reference[:, 10:]), dim=-1)
    return (live, teacher_obs, baseline)


def load_controller(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["command_version"] != VERSION or tuple(payload["command_fields"]) != FIELDS:
        raise ValueError("The ball actor requires a sampled 9-D WBC checkpoint")
    wbc = Policy(PolicyCfg(**payload["policy_cfg"])).to(device)
    wbc.load_state_dict(payload["policy"])
    if payload.get("workspace") == "ground":
        state = payload["ground_prior"]
        prior = ground_wbc.GroundPrior(state["center"], state["scale"], state["weights"])
        wbc = ground_wbc.GroundController(wbc, prior.to(device))
    return wbc.eval().requires_grad_(False), payload


def train_actor(task, wbc, limits, actor, args, output, metadata, teacher=None):
    obs, _ = task.env.reset()
    live, teacher_obs, _ = task_inputs(task, limits)
    critic = build_network(teacher_obs.shape[-1], 1).to(task.device)
    optimizer = torch.optim.AdamW([
        {"params": actor.parameters(), "lr": 3e-4},
        {"params": critic.parameters(), "lr": 7e-4},
    ])
    std = live.new_tensor((.14, .14, .14, .11, .11, .11, .12, .12, .12, .19))
    if task.place:
        std = live.new_tensor((.07, .05, .05, .034, .035, .035, .07, .07, .07, .075))
    if actor.reference_residual:
        std = live.new_tensor((.015, .015, .015, .012, .012, .012, .025, .025, .025, .015))
    duration = args.teacher_minutes if actor.teacher else args.student_minutes
    phase = "teacher" if actor.teacher else "student"
    if task.place and teacher is not None:
        warm_start_student(task, wbc, limits, actor, teacher, optimizer)
        obs, _ = task.env.reset()
    start = monotonic()
    iteration = 0
    checkpoint_interval = args.checkpoint_minutes * 60.
    next_checkpoint = checkpoint_interval
    multi = isinstance(task, MultiBallTask)
    with (output / f"{phase}_progress.jsonl").open("w", buffering=1) as progress:
        while iteration == 0 or monotonic() - start < duration * 60:
            samples = []
            with torch.no_grad():
                counts = torch.zeros(5 if multi else 3, dtype=torch.long, device=task.device)
                distance = torch.zeros((), device=task.device)
                for _ in range(args.steps):
                    live, critic_obs, baseline = task_inputs(task, limits)
                    actor_obs = critic_obs if actor.teacher else live
                    distribution = torch.distributions.Normal(actor(actor_obs, baseline), std)
                    raw = distribution.sample()
                    normalized = raw.tanh()
                    obs, _, fall, timeout, _ = task.apply(wbc, obs["policy"], limits.decode(normalized))
                    done = fall | timeout
                    counts[:3] += torch.stack((fall.sum(), task.grasp_event.sum(), task.place_event.sum()))
                    if multi:
                        counts[3] += done.sum()
                        counts[4] += (done & task.episode_complete).sum()
                    distance += task.distance.mean()
                    targets = baseline if teacher is None else teacher(critic_obs, baseline).tanh()
                    action_cost = normalized - baseline if actor.reference_residual else normalized
                    reward = task.received_reward - .015 * action_cost.square().mean(dim=-1)
                    samples.append((actor_obs, critic_obs, baseline, raw, distribution.log_prob(raw).sum(-1),
                                    critic(critic_obs).squeeze(-1), reward, done.clone(), targets))
                columns = [torch.stack(column) for column in zip(*samples)]
                _, final_critic_obs, _ = task_inputs(task, limits)
                adv = advantages(columns[6], columns[5], columns[7], critic(final_critic_obs).squeeze(-1)).flatten()
                returns = adv + columns[5].flatten()
                adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)
                batch = [column.flatten(0, 1) for column in columns]
            distill = torch.zeros((), device=task.device)
            for _ in range(4):
                for ids in torch.randperm(len(adv), device=task.device).split(512):
                    mean = actor(batch[0][ids], batch[2][ids])
                    distribution = torch.distributions.Normal(mean, std)
                    ratio = (distribution.log_prob(batch[3][ids]).sum(-1) - batch[4][ids]).clamp(-15., 15.).exp()
                    score = torch.minimum(ratio * adv[ids], ratio.clamp(.8, 1.2) * adv[ids])
                    loss = -score.mean() + .05 * F.mse_loss(critic(batch[1][ids]).squeeze(-1), returns[ids])
                    if teacher is not None:
                        distill = F.mse_loss(mean.tanh(), batch[8][ids])
                        loss += 3. * distill
                    elif actor.reference_residual:
                        loss += 3. * F.mse_loss(mean.tanh(), batch[2][ids])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {phase} objective")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 1.)
                    optimizer.step()
            iteration += 1
            fall, grasp, place, *episodes = counts.tolist()
            report = {"iteration": iteration, "elapsed_s": monotonic() - start,
                      "reward": float(batch[6].mean()), "mean_tcp_ball_m": float(distance / args.steps),
                      "fall_terminations": fall, "new_grasps": grasp, "new_placements": place,
                      "distillation_mse_last_batch": float(distill.detach()) if teacher is not None else None}
            if multi:
                report.update(completed_episodes=episodes[0], full_task_successes=episodes[1])
            progress.write(json.dumps(report, allow_nan=False) + "\n")
            if iteration == 1 or iteration % 10 == 0:
                save_actor(output / f"{phase}.pt", actor, iteration, metadata)
            if checkpoint_interval and report["elapsed_s"] >= next_checkpoint:
                save_actor(output / f"{phase}_{iteration:05d}.pt", actor, iteration, metadata)
                next_checkpoint += checkpoint_interval
    save_actor(output / f"{phase}.pt", actor, iteration, metadata)


def save_actor(path, actor, iteration, metadata):
    temp = path.with_suffix(".tmp")
    torch.save({**metadata, "input_dim": actor.net[0].in_features,
                "teacher": actor.teacher, "reference_residual": actor.reference_residual,
                "iteration": iteration, "actor": actor.state_dict()}, temp)
    temp.replace(path)


def initialize_multi_actor(actor, path, ball_count):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    old_count = payload.get("ball_count", 1)
    if (payload["window"] != "local_full" or not payload.get("reference_residual")
            or not 1 <= old_count <= ball_count or payload["teacher"] != actor.teacher):
        raise ValueError("Expected a compatible residual checkpoint for the same actor role")
    state = payload["actor"]
    old_weight = state["net.0.weight"]
    teacher_width = 17 if actor.teacher else 0
    old_extra = 4 * old_count + 1 if old_count > 1 else 0
    new_extra = 4 * ball_count + 1
    live_width = old_weight.shape[1] - teacher_width - old_extra
    if live_width + new_extra + teacher_width != actor.net[0].in_features:
        raise ValueError("Unexpected observation dimensions in the single-ball checkpoint")
    weight = old_weight.new_zeros(actor.net[0].weight.shape)
    weight[:, :live_width] = old_weight[:, :live_width]
    if old_count > 1:
        old_position_end = live_width + 3 * old_count
        new_position_end = live_width + 3 * ball_count
        weight[:, live_width:old_position_end] = old_weight[:, live_width:old_position_end]
        weight[:, new_position_end:new_position_end + old_count] = old_weight[
            :, old_position_end:old_position_end + old_count
        ]
        weight[:, live_width + new_extra - 1] = old_weight[:, live_width + old_extra - 1]
    weight[:, live_width + new_extra:] = old_weight[:, live_width + old_extra:]
    state["net.0.weight"] = weight
    actor.load_state_dict(state)


def warm_start_student(task, wbc, limits, actor, teacher, optimizer):
    """Distill a full physical teacher rollout before exploring with the student."""
    batch_obs, batch_action, batch_baseline = [], [], []
    with torch.no_grad():
        for _ in range(3):
            obs, _ = task.env.reset()
            for _ in range(int(task.length.max())):
                live, privileged, baseline = task_inputs(task, limits)
                desired = teacher(privileged, baseline).tanh()
                batch_obs.append(live)
                batch_action.append(desired)
                batch_baseline.append(baseline)
                obs, _, _, _, _ = task.apply(wbc, obs["policy"], limits.decode(desired))
    live = torch.cat(batch_obs)
    actions = torch.cat(batch_action)
    baselines = torch.cat(batch_baseline)
    for _ in range(8):
        for ids in torch.randperm(len(live), device=task.device).split(512):
            predicted = actor(live[ids], baselines[ids]).tanh()
            loss = F.mse_loss(predicted, actions[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def evaluate(task, wbc, limits, actor, *, record=None):
    if isinstance(task, MultiBallTask):
        return evaluate_multi(task, wbc, limits, actor, task_inputs, record=record)
    env = task.env
    obs, _ = env.reset()
    active = torch.ones(task.count, dtype=torch.bool, device=task.device)
    falls = torch.zeros_like(active)
    grasped = torch.zeros_like(active)
    placed = torch.zeros_like(active)
    contacts = torch.zeros_like(task.hold)
    basket_collisions = torch.zeros_like(task.hold)
    cleared_rim = torch.zeros_like(active)
    too_far = torch.zeros_like(task.hold)
    steps = torch.zeros_like(task.hold)
    closest = torch.full_like(task.distance, float("inf"))
    clearance = torch.zeros_like(task.distance)
    height = torch.zeros_like(task.distance)
    start_ball = task.objects(env)[2].root_link_pos_w.clone()
    ground_distance = torch.zeros_like(task.distance)
    final_ball = start_ball.clone()
    frames = None
    if record is not None:
        frames = [env.sim.data.qpos.cpu().numpy().copy()]
    for _ in range(int(task.length.max())):
        live, privileged, baseline = task_inputs(task, limits)
        if actor is None:
            normalized = baseline
        else:
            normalized = actor(privileged if actor.teacher else live, baseline).tanh()
        cmd = limits.decode(normalized)
        obs, _, fall, timeout, _ = task.apply(wbc, obs["policy"], cmd)
        done = fall | timeout
        valid = active & ~done
        falls |= active & fall
        grasped |= active & task.grasp_event
        placed |= active & task.place_event
        contacts += active & task.step_contact
        too_far += (cmd[:, 3:6] - limits.center[3:6]).norm(dim=-1).gt(.115) & active
        steps += active
        closest = torch.where(valid, closest.minimum(task.distance), closest)
        _, tcp, ball = task.objects(env)
        final_ball = torch.where(valid[:, None], ball.root_link_pos_w, final_ball)
        if task.place:
            basket_collisions += valid & task.basket_collision
            cleared_rim |= valid & task.cleared_rim
            carried = valid & task.step_contact & task.ever_grasped
            shift = (ball.root_link_pos_w[:, :2] - start_ball[:, :2]).norm(dim=-1)
            ground_distance = torch.where(carried, ground_distance.maximum(shift), ground_distance)
        height = torch.where(valid, height.maximum(ball.root_link_pos_w[:, 2]), height)
        clearance = torch.where(valid, clearance.maximum((tcp[:, 2] - ball.root_link_pos_w[:, 2]).abs()),
                                clearance)
        if frames is not None:
            frames.append(env.sim.data.qpos.cpu().numpy().copy())
        active &= ~done
        if not active.any():
            break
    if frames is not None:
        scores = 4 * placed.int() + 2 * grasped.int() + (~falls).int()
        frame_id = int(scores.argmax())
        frame_count = int(steps[frame_id])
        np.savez_compressed(record.with_suffix(".npz"), qpos=np.stack(frames)[:frame_count, frame_id],
                            dt=env.step_dt, episode_id=task.refs[frame_id].episode)
    results = {
        ref.episode: {"steps": count, "physical_grasp": grip, "physical_place": place, "fell": fall,
                      "both_jaws_contact_frames": jc, "min_tcp_ball_m": near if np.isfinite(near) else None,
                      "max_ball_height_m": high, "max_tcp_ball_vertical_error_m": dz,
                      "commands_outside_wbc_sampling_radius": out}
        for ref, count, grip, place, fall, jc, near, high, dz, out in zip(
            task.refs, steps.tolist(), grasped.tolist(), placed.tolist(), falls.tolist(),
            contacts.tolist(), closest.tolist(), height.tolist(), clearance.tolist(), too_far.tolist(),
        )
    }
    if task.place:
        for ref, collision, rim, distance, settled in zip(
            task.refs, basket_collisions.tolist(), cleared_rim.tolist(), ground_distance.tolist(),
            final_ball.tolist(),
        ):
            results[ref.episode].update(
                robot_basket_contact_frames=collision, cleared_rim_while_held=rim,
                carried_horizontal_m=distance, final_ball_world_m=settled,
            )
            results[ref.episode].pop("commands_outside_wbc_sampling_radius")
    return results


def run(args):
    torch.manual_seed(args.seed)
    wbc, payload = load_controller(args.wbc, args.device)
    ground = payload.get("workspace") == "ground"
    place = args.window == "local_full"
    multi = args.ball_count > 1
    saved_actor = None
    if args.evaluate_actor is not None:
        saved_actor = torch.load(args.evaluate_actor, map_location="cpu", weights_only=True)
        if (saved_actor["window"] != args.window or saved_actor["wbc_sha256"] != file_sha256(args.wbc)
                or saved_actor["seed"] != args.seed or saved_actor.get("ball_count", 1) != args.ball_count):
            raise ValueError("Actor evaluation requires its original window, WBC, seed and ball count")
        args.reference_residual = saved_actor.get("reference_residual", False)
        args.fast_carry = saved_actor.get("fast_carry", False)
        args.residual_bound = saved_actor.get("residual_bound")
    if args.reference_residual and not place:
        raise ValueError("--reference-residual is for the calibrated local_full run")
    if (ground and args.window == "full") or (place and not ground):
        raise ValueError("Use local_full for the low-stance WBC pickup and placement experiment")
    target_sampler = ground_wbc.reachable_targets if ground else reachable_targets
    nominal, _ = target_sampler(payload["seed"], count=1)
    limits = CommandRange(nominal, args.device, ground=ground, place=place,
                          lateral_limit=.085 if multi else None)
    if args.fast_carry:
        limits.scale[0] = .65
    if multi:
        plans, scene = load_multi_references(args.dataset, args.ball_count, fast_carry=args.fast_carry)
        refs = [p.reference for p in plans]
    else:
        refs, scene = load_references(args.dataset, args.window)
    if place:
        if not multi:
            refs = coordinated_place_references(refs)
        max_forward = FOUR_BALL_MAX_FORWARD if args.fast_carry else .2522
        placement_prior = ground_wbc.CoordinatedPlacementController(max_forward=max_forward).to(args.device).eval()
        if saved_actor is not None:
            prior_path = args.evaluate_actor.parent / "placement_prior.pt"
            placement_prior.load_state_dict(torch.load(prior_path, map_location="cpu", weights_only=True))
        wbc = placement_prior
    elif ground:
        refs = ground_pickup_references(refs)
    shuffled = np.random.default_rng(args.seed).permutation(len(refs))
    if ground:
        # The first scene was used to tune the pregrasp compensation.
        shuffled = np.r_[0, shuffled[shuffled != 0]]
    train_refs = [refs[i] for i in shuffled[:-2]]
    held_out = [refs[i] for i in shuffled[-2:]]
    if not train_refs:
        raise ValueError("Need at least one training scene and two held-out scenes")

    def make_task(indices, seed, count, *, deterministic=False, settle_seconds=0.):
        if multi:
            return MultiBallTask([plans[i] for i in indices], scene, args.device, seed, count,
                                 deterministic=deterministic, fast_carry=args.fast_carry,
                                 settle_seconds=settle_seconds)
        return BallTask([refs[i] for i in indices], scene, args.device, seed, count,
                        deterministic=deterministic, ground=ground, place=place)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {"wbc_sha256": file_sha256(args.wbc), "wbc": str(args.wbc.resolve()),
                "dataset": str(args.dataset.resolve()), "window": args.window, "seed": args.seed,
                "workspace": payload.get("workspace", "standing"), "coordinated": place,
                "ball_count": args.ball_count,
                "fast_carry": args.fast_carry,
                "checkpoint_minutes": args.checkpoint_minutes,
                "initialize_from": str(args.initialize_from.resolve()) if args.initialize_from else None,
                "reference_residual": args.reference_residual,
                "residual_bound": args.residual_bound,
                "teacher_minutes": args.teacher_minutes, "student_minutes": args.student_minutes,
                "training_scenes": [r.episode for r in train_refs],
                "held_out_scenes": [r.episode for r in held_out],
                "command_center": limits.center.tolist(), "command_scale": limits.scale.tolist()}
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if multi:
        source = {plan.reference.episode: plan.source for plan in plans}
        (args.output_dir / "reference_sources.json").write_text(json.dumps(source, indent=2) + "\n")
    if place:
        torch.save(placement_prior.state_dict(), args.output_dir / "placement_prior.pt")
    test = make_task(shuffled[-2:], args.seed + 100, len(held_out), deterministic=True,
                     settle_seconds=args.settle_seconds)
    try:
        expected_scales = ground_wbc.ACTION_SCALES if place else test.action_scales
        if tuple(payload["action_scales"]) != expected_scales:
            raise ValueError("WBC and ball environment action scales differ")
        mujoco.mj_saveModel(test.env.sim.mj_model, str(args.output_dir / "scene.mjb"), None)
        if saved_actor is not None:
            actor = Actor(saved_actor["input_dim"], teacher=saved_actor["teacher"],
                          reference_residual=args.reference_residual,
                          residual_bound=args.residual_bound).to(args.device).eval()
            actor.load_state_dict(saved_actor["actor"])
            kind = "teacher" if actor.teacher else "student"
            evaluation = {kind: evaluate(
                test, wbc, limits, actor, record=args.output_dir / f"{kind}_rollout",
            )}
            (args.output_dir / "validation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
            return
        evaluation = {"reference_commands": evaluate(
            test, wbc, limits, None, record=args.output_dir / "reference_rollout",
        )}
        (args.output_dir / "validation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
        if args.baseline_only:
            return
        task = make_task(shuffled[:-2], args.seed, args.num_envs)
        try:
            with torch.no_grad():
                task.env.reset()
                live, privileged, _ = task_inputs(task, limits)
            teacher = Actor(privileged.shape[-1], teacher=True,
                            reference_residual=args.reference_residual,
                            residual_bound=args.residual_bound).to(args.device)
            student = Actor(live.shape[-1], teacher=False,
                            reference_residual=args.reference_residual,
                            residual_bound=args.residual_bound).to(args.device)
            if args.initialize_from is not None:
                initialize_multi_actor(teacher, args.initialize_from / "teacher.pt", args.ball_count)
                initialize_multi_actor(student, args.initialize_from / "student.pt", args.ball_count)
            train_actor(task, wbc, limits, teacher, args, args.output_dir, metadata)
            teacher.eval().requires_grad_(False)
            evaluation["teacher"] = evaluate(test, wbc, limits, teacher)
            (args.output_dir / "validation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
            train_actor(task, wbc, limits, student, args, args.output_dir, metadata, teacher=teacher)
        finally:
            task.env.close()
        evaluation["student"] = evaluate(
            test, wbc, limits, student.eval(), record=args.output_dir / "student_rollout",
        )
        (args.output_dir / "validation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    finally:
        test.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--wbc", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-minutes", type=float, default=10.)
    parser.add_argument("--student-minutes", type=float, default=10.)
    parser.add_argument("--num-envs", type=int, default=48)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--window", choices=("pickup", "local_full", "full"), default="pickup")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--evaluate-actor", type=Path)
    parser.add_argument("--settle-seconds", type=float, default=0.,
                        help="Extra observation time with the final reference in multi-ball evaluation.")
    parser.add_argument("--reference-residual", action="store_true")
    parser.add_argument("--residual-bound", type=float,
                        help="Bound the learned command correction before action squashing.")
    parser.add_argument("--ball-count", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--initialize-from", type=Path,
                        help="Residual run used to initialize both multi-ball actors.")
    parser.add_argument("--checkpoint-minutes", type=float, default=0.,
                        help="Keep separate actor snapshots at this interval in each training stage.")
    parser.add_argument("--fast-carry", action="store_true",
                        help="Use the higher-speed transport profile in the four-ball task.")
    args = parser.parse_args()
    if args.ball_count > 1 and args.window != "local_full":
        parser.error("Multi-ball training uses --window local_full")
    if args.fast_carry and args.ball_count != 4:
        parser.error("--fast-carry is for the four-ball local task")
    if not np.isfinite(args.settle_seconds) or args.settle_seconds < 0 or (
        args.settle_seconds and (args.ball_count == 1 or args.evaluate_actor is None)
    ):
        parser.error("--settle-seconds requires a nonnegative time and multi-ball checkpoint evaluation")
    if args.initialize_from and (args.ball_count == 1 or not args.reference_residual
                                 or args.baseline_only or args.evaluate_actor):
        parser.error("--initialize-from is for multi-ball residual training")
    if min(args.num_envs, args.steps) < 1 or args.num_envs * args.steps < 2:
        parser.error("Training requires at least two transitions per update")
    if not np.isfinite(args.checkpoint_minutes) or args.checkpoint_minutes < 0:
        parser.error("--checkpoint-minutes must be finite and nonnegative")
    if args.residual_bound is not None and (
        not args.reference_residual or not 0. < args.residual_bound <= .15
    ):
        parser.error("--residual-bound requires --reference-residual and a bound in (0, .15]")
    if not np.isfinite([args.teacher_minutes, args.student_minutes]).all() or min(
        args.teacher_minutes, args.student_minutes,
    ) <= 0:
        parser.error("Both training budgets must be finite positive minutes")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
