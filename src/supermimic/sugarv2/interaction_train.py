"""Warm-start one M1 teacher on mixed physical tasks with SuperMimic imagination."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic

import mujoco
import numpy as np
import torch
from torch import nn

from supermimic.kinematics.rotations import quat_normalize
from supermimic.sugarv2.artifacts import publish
from supermimic.sugarv2.ball_teacher import (
    ACTIONS, BALL, CONTACT, FUTURE, GOAL_SIZE, STATE_SIZE, TCP, WHEELS, Teacher,
    TeacherTask, fit_model, imagine, motor_envelope, reference_motor_targets, regularize,
    update_from_rollout,
)
from supermimic.sugarv2.interaction_reference import (
    BUTTON, GRASP, HANDLE, TASKS, USE_LIBCCD, build_scene, holdouts, load_clip,
)
from supermimic.sugarv2.interaction_unilab import Lane
from supermimic.world_model.dynamics import DynamicsMLP, MLP

PROGRESS, FOLLOW = STATE_SIZE, STATE_SIZE + 1
DYNAMIC = STATE_SIZE + 2
CPU_IDS = (0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17)
SCHEMA = "m1_interaction_teacher_v1"


def stamp():
    return datetime.now().astimezone().isoformat()


def prepared(archive, base_scene, output):
    scene_dir = output / "scenes"
    scene_dir.mkdir(exist_ok=True)
    clips, paths, eval_rows = [], [], []

    def add(path, name):
        clip = load_clip(path)
        xml = scene_dir / f"{len(clips):02d}_{name}.xml"
        build_scene(clip, base_scene, xml)
        clips.append(clip)
        paths.append(xml)
        return len(clips) - 1

    for name in TASKS:
        add(archive / "natural_20261130" / name, name)
    for name, folder, split, offset in holdouts(archive):
        index = add(folder, f"{name}_{split}") if split.startswith("variant") else tuple(TASKS).index(name)
        eval_rows.append((index, name, split, offset))
    return clips, paths, eval_rows


class ReferenceBank:
    """Retain the historical actor's 72 state and 252 goal inputs."""
    goals = TeacherTask.goals
    tracking = TeacherTask.tracking
    index = TeacherTask.index
    action_prior = TeacherTask.action_prior

    def __init__(self, clips, paths, source_meta, center, scale):
        self.device = "cpu"
        self.basket = torch.zeros(3)
        self.length = torch.tensor([len(ref.root) for ref in clips])
        width = int(self.length.max())
        old_center = source_meta["motor_center"]
        old_scale = source_meta["motor_scales"]
        self.q_center = torch.tensor((*old_center, .025, .025))
        self.q_scale = torch.tensor((*old_scale, .025, .025))
        self.wheel_idx = torch.tensor(WHEELS)
        self.future = torch.tensor(FUTURE)
        self.position_mask = torch.ones(24)
        self.position_mask[self.wheel_idx] = 0.
        velocity_scale = (5.,) * 16 + (4.,) * 6 + (.3, .3)
        self.state_scale = torch.tensor((
            1., 1., .40, 1., 1., 1., 1., .6, .6, .45, 2., 2., 2.,
            *self.q_scale.tolist(), *velocity_scale, 1., 1., .4, 1., 1., .4, .6, .6, .6, 1., 1.,
        ))
        self.state_origin = torch.zeros_like(self.state_scale)
        self.state_origin[13:37] = self.q_center
        self.model_state_scale = torch.cat((self.state_scale, torch.ones(2 + len(TASKS))))
        fields = {name: [] for name in (
            "root", "joints", "velocities", "tcp", "ball", "attached", "slot", "progress", "control",
            "kind", "impact", "release",
        )}
        # Use the same calibrated position-PD feedforward as the source teacher.
        for clip, path in zip(clips, paths, strict=True):
            model = mujoco.MjModel.from_xml_path(str(path))
            targets = reference_motor_targets(model, [clip], np.asarray(center), np.asarray(scale))[0]
            for key in ("root", "joints", "velocities", "tcp", "ball", "attached", "slot", "progress"):
                fields[key].append(getattr(clip, key))
            fields["control"].append(targets)
            for key in ("kind", "impact", "release"):
                fields[key].append(np.asarray([getattr(t, key) for t in clip.targets])[clip.slot])
        self.data = {
            key: torch.tensor(np.stack([r[np.minimum(np.arange(width), len(r)-1)] for r in values]),
                              dtype=torch.long if key in ("slot", "kind", "impact", "release") else torch.float32)
            for key, values in fields.items()
        }

    def copy_to(self, device):
        out = copy(self)
        out.device = device
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(out, name, value.to(device))
        out.data = {key: value.to(device) for key, value in self.data.items()}
        return out

    def normalize(self, state):
        return (state[..., :STATE_SIZE] - self.state_origin) / self.state_scale

    def dense_reward(self, state, previous, clip, frame, action, last):
        kind = self.data["kind"][clip, frame]
        intended = self.data["attached"][clip, frame]
        pre_release = (frame < self.data["release"][clip, frame]).float()
        near_contact = (frame >= self.data["impact"][clip, frame] - 50).float()
        tcp_ref = self.data["tcp"][clip, frame]
        point_ref = self.data["ball"][clip, frame]
        alignment = (state[:, BALL] - state[:, TCP]) - (point_ref - tcp_ref)
        reach = torch.exp(-alignment.square().sum(-1) / .045**2)
        grip = torch.maximum(state[:, CONTACT].clamp(0., 1.).prod(-1), state[:, FOLLOW].clamp(0., 1.))
        object_tracking = torch.exp(-(state[:, BALL] - point_ref).square().sum(-1) / .09**2)
        goal_joint = self.data["progress"][clip, frame]
        joint_tracking = torch.exp(-(state[:, PROGRESS] - goal_joint).square() / .18**2)
        jointed = (kind == HANDLE) | (kind == BUTTON)
        grasp_task = (kind == HANDLE) | (kind == GRASP)
        shift = (state[:, PROGRESS] - previous[:, PROGRESS]).clamp(-.05, .05)
        advance = shift * ((kind == HANDLE) & (goal_joint > .03)) * 16.
        active = near_contact * (pre_release + (1. - pre_release) * .7)
        return (
            self.tracking(state, clip, frame)
            + reach * near_contact * pre_release
            + 1.4 * intended * grasp_task * grip
            + 1.6 * active * torch.where(jointed, joint_tracking, object_tracking)
            + advance - regularize(action, last)
        )

    def imagined_reward(self, state, previous, clip, frame, action, last, grasped, cleared):
        tilt = 2. * state[:, 4:6].square().sum(-1)
        fall = torch.maximum(torch.sigmoid((.18 - state[:, 2]) / .018),
                             torch.sigmoid((tilt - .293) / .03))
        reward = self.dense_reward(state, previous, clip, frame, action, last) - 7. * fall
        # The assist mode is in the learned state. A missed grasp alone should
        # not terminate a drawer or door episode.
        return reward, torch.zeros_like(fall), cleared


class InteractionWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dynamics = DynamicsMLP(DYNAMIC, ACTIONS, len(TASKS), (384, 384, 256), DYNAMIC)

    def forward(self, task, state, action):
        dynamic = state[:, :DYNAMIC]
        normalized = torch.cat((task.normalize(state), dynamic[:, STATE_SIZE:]), dim=1)
        delta = self.dynamics(normalized, action, state[:, DYNAMIC:]) * task.model_state_scale[:DYNAMIC]
        next_state = dynamic + delta
        return torch.cat((next_state[:, :3], quat_normalize(next_state[:, 3:7]),
                          next_state[:, 7:STATE_SIZE], next_state[:, PROGRESS:FOLLOW],
                          next_state[:, FOLLOW:DYNAMIC].clamp(0., 1.), state[:, DYNAMIC:]), dim=1)


@torch.no_grad()
def collection(bank, lanes, policy, critic, workers, steps, std):
    counts = [x.count for x in lanes]
    clip_id = torch.repeat_interleave(torch.arange(len(lanes)), torch.tensor(counts))
    last = torch.cat([x.last for x in lanes])
    state = torch.cat([x.state() for x in lanes])
    output = {key: [] for key in ("state", "goal", "anchor", "last", "raw", "logp", "action",
                                   "next", "reward", "done", "value", "clip", "frame",
                                   "grasped", "rim_cleared", "drop_frames", "model_valid")}
    metrics = torch.zeros(len(lanes), 4)

    def step_lane(args):
        lane, action = args
        return lane.step(action)

    def reset_lane(args):
        lane, done = args
        ids = done.nonzero(as_tuple=True)[0]
        if len(ids):
            lane.reset(ids)
        return lane.state(), lane.last

    for _ in range(steps):
        frame = torch.cat([lane.frame for lane in lanes])
        goal = bank.goals(state, clip_id, frame)
        anchor = bank.action_prior(clip_id, frame)
        normalized = bank.normalize(state)
        mean = policy(normalized, last, goal, anchor)
        raw = mean + torch.randn_like(mean) * std
        action = raw.tanh()
        logp = torch.distributions.Normal(mean, std).log_prob(raw).sum(-1)
        values = critic(torch.cat((normalized, last, goal), dim=1)).squeeze(-1)
        results = list(workers.map(step_lane, zip(lanes, action.split(counts))))
        _, falls, timeouts, completions, grasps = zip(*results, strict=True)
        fall, timeout, complete, grasp = (torch.cat(items) for items in (falls, timeouts, completions, grasps))
        done = fall | timeout
        following_frame = torch.cat([lane.frame for lane in lanes])
        next_state = torch.cat([lane.state() for lane in lanes])
        reward = bank.dense_reward(next_state, state, clip_id, following_frame, action, last) + 10. * complete + 3. * grasp - 7. * fall
        model_valid = bank.data["slot"][clip_id, frame] == bank.data["slot"][clip_id, following_frame]
        zero = torch.zeros_like(done)
        for key, item in zip(output, (
            state, goal, anchor, last, raw, logp, action, next_state, reward, done, values, clip_id,
            frame, zero, zero, zero.long(), model_valid,
        ), strict=True):
            output[key].append(item)
        for i, (lane, f, g, c) in enumerate(zip(lanes, falls, grasps, completions, strict=True)):
            metrics[i] += torch.tensor([f.sum(), g.sum(), c.sum(), lane.eq_active.sum()])
        if done.any():
            pairs = list(workers.map(reset_lane, zip(lanes, done.split(counts))))
            state, last = (torch.cat(items) for items in zip(*pairs, strict=True))
        else:
            state, last = next_state, action
    frame = torch.cat([lane.frame for lane in lanes])
    goal = bank.goals(state, clip_id, frame)
    bootstrap = critic(torch.cat((bank.normalize(state), last, goal), dim=1)).squeeze(-1)
    return {key: torch.stack(items) for key, items in output.items()}, bootstrap, metrics


def evaluation_step(bank, lane, teacher, clip_id):
    state, frame = lane.state(), lane.frame
    action = teacher(bank.normalize(state), lane.last, bank.goals(state, clip_id, frame),
                     bank.action_prior(clip_id, frame)).tanh()
    return lane.step(action)


@torch.no_grad()
def evaluate_rows(bank, clips, paths, rows, teacher, center, scale, assist, cpu_ids, max_steps=None):
    all_results = []
    for index, name, split, offset in rows:
        clip = clips[index]
        lane = Lane(clip, paths[index], 1, cpu_ids[:1], center, scale,
                    torch.Generator().manual_seed(42), assist=assist, evaluation=True, offset=offset)
        try:
            lane.reset(lane.rows)
            clip_id = torch.tensor([index])
            tcp_error = []
            for _ in range(min(len(clip.root), max_steps) if max_steps is not None else len(clip.root)):
                _, fallen, timeout, _, _ = evaluation_step(bank, lane, teacher, clip_id)
                error = lane.state()[:, TCP] - bank.data["tcp"][clip_id, lane.frame]
                tcp_error.append(float(error.norm()))
                if bool(fallen | timeout):
                    break
            passed = lane.success()[0]
            targets = [{
                "body": target.body, "passed": bool(passed[i]), "qualified_grasp": bool(lane.qualified[0, i]),
                "assisted": bool(lane.assisted[0, i]), "released": bool(lane.released[0, i]),
                "peak_height_gain_m": float(lane.max_height[0, i]),
                "goal_error_m": float((lane.points[0, i] - lane.goal[i, :3]).norm()),
                "peak_joint_fraction": float(lane.peak[0, i]) if target.joint else None,
                "final_joint_fraction": float(lane.progress[0, i]) if target.joint else None,
            } for i, target in enumerate(clip.targets)]
            all_results.append(dict(task=name, reference=str(clip.path), split=split, reset_offset=list(offset),
                                    steps=int(lane.elapsed.item()), assist_enabled=assist,
                                    success=bool(passed.all()), targets_passed=int(passed.sum()), targets=targets,
                                    fallen=bool(lane.fallen.item()), tcp_rmse_m=float(np.sqrt(np.mean(np.square(tcp_error))))))
        finally:
            lane.close()
    by_task = {}
    for name in TASKS:
        cases = [row for row in all_results if row["task"] == name]
        targets = [target for row in cases for target in row["targets"]]
        by_task[name] = dict(cases=len(cases), scenes_completed=sum(row["success"] for row in cases),
                             targets_passed=sum(t["passed"] for t in targets), total_targets=len(targets),
                             qualified_grasps=sum(t["qualified_grasp"] for t in targets),
                             assisted_targets=sum(t["assisted"] for t in targets),
                             fallen=sum(row["fallen"] for row in cases))
    return dict(cases=all_results, by_task=by_task, scenes_completed=sum(item["success"] for item in all_results),
                targets_passed=sum(item["targets_passed"] for item in all_results),
                qualified_grasps=sum(target["qualified_grasp"] for row in all_results for target in row["targets"]))


def save_checkpoint(path, **kwargs):
    tmp = path.with_suffix(".tmp")
    torch.save(kwargs, tmp)
    tmp.replace(path)


def train(args, clips, paths, evaluation, metadata, initial, resume=None):
    out = args.output_dir
    source = initial["metadata"]
    center, scale = map(np.asarray, motor_envelope(clips[:len(TASKS)]))
    old_center = np.asarray(source["motor_center"])
    old_scale = np.asarray(source["motor_scales"])
    low = np.minimum(center - scale, old_center - old_scale)
    high = np.maximum(center + scale, old_center + old_scale)
    center, scale = ((low + high) / 2).tolist(), ((high - low) / 2).tolist()
    bank = ReferenceBank(clips, paths, source, center, scale)
    learner = bank.copy_to(args.device)
    counts = {name: args.envs_per_task or cap for name, cap in TASKS.items()}
    learner.count = sum(counts.values())
    actor = Teacher().to(args.device)
    actor.load_state_dict((resume if resume is not None else initial)["teacher"], strict=True)
    critic = MLP(STATE_SIZE + ACTIONS + GOAL_SIZE, (256, 128), 1).to(args.device)
    world = InteractionWorldModel().to(args.device)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=8e-5)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    wm_opt = torch.optim.AdamW(world.parameters(), lr=3e-4)
    cpu_actor = Teacher().eval()
    cpu_critic = MLP(STATE_SIZE + ACTIONS + GOAL_SIZE, (256, 128), 1).eval()
    std = torch.tensor([.085, .085, .085, .11] * 4 + [.09] * 6 + [.14])
    metadata.update(allocation=counts, motor_center=center, motor_scales=scale, status="initializing")
    start_iteration, prior_elapsed = 0, 0.
    if resume is not None:
        for key in ("source_teacher_sha256", "model_sha256", "training", "training_assist", "steps", "seed",
                    "allocation", "motor_center", "motor_scales"):
            if resume["metadata"][key] != metadata[key]:
                raise ValueError(f"Resume checkpoint's {key} differs from this run")
        critic.load_state_dict(resume["critic"], strict=True)
        world.load_state_dict(resume["world_model"], strict=True)
        for optimizer, state in zip((actor_opt, wm_opt, critic_opt), resume["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        start_iteration = resume["iteration"]
        prior_elapsed = resume.get("cumulative_elapsed_s", resume["elapsed_s"])
        metadata.update(resume_checkpoint=str(args.resume.resolve()), resume_iteration=start_iteration,
                        prior_training_s=prior_elapsed)
    stop = False
    iteration = start_iteration
    elapsed = 0.
    latest = out / "teacher_latest.pt"
    best = out / "teacher_best.pt"
    rank = None
    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def save(path):
        save_checkpoint(path, schema=SCHEMA, metadata=metadata, teacher=actor.state_dict(),
                        critic=critic.state_dict(), world_model=world.state_dict(),
                        optimizers=[actor_opt.state_dict(), wm_opt.state_dict(), critic_opt.state_dict()],
                        iteration=iteration, elapsed_s=elapsed, cumulative_elapsed_s=prior_elapsed + elapsed)

    def assess():
        nonlocal rank
        cpu_actor.load_state_dict(actor.state_dict())
        rows = [(i, name, "training_scene_full_start", (0., 0., 0.)) for i, name in enumerate(TASKS)]
        result = evaluate_rows(bank, clips, paths, rows, cpu_actor, center, scale, True, args.cpu_ids)
        publish(out / f"validation_{iteration:05d}.json", result)
        score = (result["scenes_completed"], result["targets_passed"], result["qualified_grasps"],
                 -float(np.mean([x["tcp_rmse_m"] for x in result["cases"]])))
        if rank is None or score > rank:
            rank = score
            save(best)

    publish(out / "run.json", metadata)
    lanes = []
    try:
        for i, count in enumerate(counts.values()):
            # Every pool has bounded native threads, and task pools step in parallel.
            cpu = [args.cpu_ids[i % len(args.cpu_ids)]]
            if i < len(args.cpu_ids) - len(counts):
                cpu.append(args.cpu_ids[len(counts) + i])
            lane = Lane(clips[i], paths[i], count, cpu, center, scale,
                        torch.Generator().manual_seed(args.seed + i), assist=True)
            lanes.append(lane)
            if USE_LIBCCD and not (lane.backend._model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD):
                raise RuntimeError(f"Native CCD is still active in {paths[i]}")
            lane.reset(lane.rows)
        pool_type = type(lanes[0].backend._pool)
        metadata.update(status="training", started_at=stamp(), device=args.device,
                        collector=f"{pool_type.__module__}.{pool_type.__qualname__}")
        publish(out / "run.json", metadata)
        save(best)
        if not args.smoke:
            assess()
        next_eval = 60. * args.eval_every
        replay = deque(maxlen=4)
        with ThreadPoolExecutor(max_workers=len(lanes)) as workers, (out / "progress.jsonl").open("w", buffering=1) as log:
            while not stop and elapsed < 60. * args.minutes:
                if args.iterations is not None and iteration - start_iteration >= args.iterations:
                    break
                tick = monotonic()
                cpu_actor.load_state_dict(actor.state_dict())
                cpu_critic.load_state_dict(critic.state_dict())
                block, boot, stats = collection(bank, lanes, cpu_actor, cpu_critic, workers, args.steps, std)
                block = {key: tensor.to(args.device) for key, tensor in block.items()}
                boot = boot.to(args.device)
                replay.append(block)
                err, wm_mae = fit_model(learner, world, wm_opt, block, args.batch)
                fit_model(learner, world, wm_opt, replay[iteration % len(replay)], args.batch)
                update_from_rollout(learner, actor, critic, actor_opt, critic_opt, block, boot,
                                    std.to(args.device), update_actor=False)
                imagined, grad = None, None
                if iteration >= args.wm_warmup:
                    imagined, grad = imagine(learner, actor, world, actor_opt, block, critic,
                                             batch_size=args.batch, horizon=12, weight=.12)
                iteration += 1
                elapsed += monotonic() - tick
                report = dict(iteration=iteration, elapsed_training_s=elapsed,
                              transitions=iteration * args.steps * learner.count,
                              segment_transitions=(iteration - start_iteration) * args.steps * learner.count,
                              cumulative_training_s=prior_elapsed + elapsed,
                              mean_reward=float(block["reward"].mean()), wm_loss=err, wm_mae=wm_mae,
                              imagined_return=imagined, imagined_grad=grad,
                              task_counts={name: dict(zip(("falls", "grasp_events", "goal_events", "assist_frames"),
                                                         map(int, row))) for name, row in zip(TASKS, stats.tolist())})
                log.write(json.dumps(report, allow_nan=False) + "\n")
                if iteration == start_iteration + 1 or iteration % 10 == 0:
                    save(latest)
                if not args.smoke and elapsed >= next_eval:
                    assess()
                    next_eval += 60. * args.eval_every
        save(latest)
    finally:
        for lane in lanes:
            lane.close()
    if args.smoke:
        if args.smoke_eval_steps is not None:
            cpu_actor.load_state_dict(actor.state_dict(), strict=True)
            for assisted in (True, False):
                data = evaluate_rows(bank, clips, paths, evaluation, cpu_actor, center, scale,
                                     assisted, args.cpu_ids, max_steps=args.smoke_eval_steps)
                publish(out / f"smoke_eval_{'assist_on' if assisted else 'assist_off'}.json", data)
        metadata.update(status="smoke_complete", elapsed_training_s=elapsed, stop_requested=stop)
        publish(out / "run.json", metadata)
        return
    metadata.update(status="evaluating", elapsed_training_s=elapsed, stop_requested=stop)
    publish(out / "run.json", metadata)
    if not stop:
        assess()
    result = {}
    # Preserve the paired physical results and the geometry vs reset-offset labels.
    for label, path in (("best", best), ("latest", latest)):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        cpu_actor.load_state_dict(weights["teacher"], strict=True)
        result[label] = {}
        for assisted in (True, False):
            mode = "assist_on" if assisted else "assist_off"
            data = evaluate_rows(bank, clips, paths, evaluation, cpu_actor, center, scale, assisted, args.cpu_ids)
            data["iteration"] = weights["iteration"]
            publish(out / f"evaluation_{label}_{mode}.json", data)
            result[label][mode] = {key: v for key, v in data.items() if key != "cases"}
    publish(out / "evaluation_summary.json", result)
    metadata.update(status="interrupted_evaluated" if stop else "complete", finished_at=stamp())
    publish(out / "run.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Continue a saved multi-task checkpoint in a new output directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=300.)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--wm-warmup", type=int, default=12)
    parser.add_argument("--eval-every", type=float, default=30.)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--cpu-ids", type=int, nargs="+", default=CPU_IDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-eval-steps", type=int, help="Exercise the final evaluator with short smoke episodes")
    parser.add_argument("--envs-per-task", type=int, help="Reduce the allocation for smoke only")
    args = parser.parse_args()
    if (not np.isfinite([args.minutes, args.eval_every]).all() or min(args.minutes, args.eval_every) <= 0
            or args.steps < 5 or args.batch < 1 or args.wm_warmup < 0
            or (args.iterations is not None and args.iterations <= 0)
            or (args.smoke_eval_steps is not None and (not args.smoke or args.smoke_eval_steps < 1))
            or (args.envs_per_task is not None and (not args.smoke or args.envs_per_task < 1))):
        parser.error("Invalid budget, rollout length, model batch, or smoke-only allocation")
    allowed = os.sched_getaffinity(0)
    if not set(args.cpu_ids).issubset(allowed):
        parser.error(f"CPU IDs outside current host affinity: {sorted(set(args.cpu_ids) - allowed)}")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    initial = torch.load(args.teacher, map_location="cpu", weights_only=True)
    if tuple(initial["metadata"]["future_offset_frames"]) != FUTURE:
        parser.error("Historical teacher does not have the expected future-reference contract")
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if resume is not None and resume.get("schema") != SCHEMA:
        parser.error("--resume requires a multi-task interaction checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    clips, paths, evaluation = prepared(args.archive.resolve(), args.scene.resolve(), args.output_dir)
    metadata = dict(schema=SCHEMA, algorithm="supermimic", training_assist="physical_grip_then_position_follow",
                    mujoco_version=mujoco.__version__, collision_detection="libccd" if USE_LIBCCD else "scene_default",
                    teacher=str(args.teacher.resolve()), source_iteration=initial["iteration"],
                    source_teacher_sha256=sha256(args.teacher.read_bytes()).hexdigest(),
                    archive=str(args.archive.resolve()), model=str(args.scene.resolve()),
                    model_sha256=sha256(args.scene.read_bytes()).hexdigest(),
                    stamp=stamp(), minutes=args.minutes, steps=args.steps, seed=args.seed, cpu_ids=args.cpu_ids,
                    training={ref.episode: str(ref.path) for ref in clips[:len(TASKS)]},
                    evaluations=[dict(task=name, path=str(clips[index].path), scenario=split, offset=offset)
                                 for index, name, split, offset in evaluation])
    try:
        train(args, clips, paths, evaluation, metadata, initial, resume)
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=stamp())
        publish(args.output_dir / "run.json", metadata)
        raise


if __name__ == "__main__":
    main()
