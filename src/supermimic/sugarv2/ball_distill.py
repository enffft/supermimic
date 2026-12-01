"""Distill the direct-action ball teacher on teacher and student rollouts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from shutil import copyfile
import signal
from time import monotonic

import numpy as np
import torch
from torch import nn

from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse
from supermimic.sugarv2.artifacts import publish
from supermimic.sugarv2.ball_task import unilab_environment_factory
from supermimic.sugarv2.ball_teacher import (
    ACTIONS, BALL, STATE_SIZE, TCP, Teacher, TeacherTask, evaluate, load_resume,
    motor_envelope, reference_split, references_in_split, teacher_action,
)
from supermimic.world_model.dynamics import MLP


OBSERVATION_SIZE = STATE_SIZE + ACTIONS + 11


def student_observation(task, state):
    heading = heading_quat(state[:, 3:7])
    return torch.cat((
        task.normalize(state), task.env.action_manager.action,
        quat_apply_inverse(heading, state[:, BALL] - state[:, TCP]),
        quat_apply_inverse(heading, state[:, BALL] - state[:, :3]),
        quat_apply_inverse(heading, -state[:, BALL]),
        task.ever_grasped[:, None], task.cleared_rim[:, None],
    ), dim=-1)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = MLP(OBSERVATION_SIZE, (256, 192, 128), ACTIONS, last_gain=.035)

    def forward(self, observation):
        return self.actor(observation).tanh()


def student_action(task, student, state):
    return student(student_observation(task, state))


@torch.no_grad()
def collect(task, teacher, student, steps, teacher_fraction, guided):
    env = task.env
    observations, targets, weights = [], [], []
    counts = torch.zeros(4, device=task.device)
    for _ in range(steps):
        state = task.physical_state()
        obs = student_observation(task, state)
        target = teacher_action(task, teacher, state)
        action = torch.where(guided[:, None], target, student(obs))
        phase_weight = 1. + task.ever_grasped.float() + ((state[:, BALL] - state[:, TCP]).norm(dim=-1) < .25)
        observations.append(obs)
        targets.append(target)
        weights.append(phase_weight)
        _, _, terminated, timeout, _ = env.step(action)
        counts += torch.stack((task.grasp_event.sum(), task.ball_drop.sum(), task.rim_event.sum(),
                               task.place_event.sum()))
        reset = (terminated | timeout).nonzero(as_tuple=True)[0]
        if reset.numel():
            env.reset(env_ids=reset)
            guided[reset] = torch.rand(len(reset), device=task.device) < teacher_fraction
    return torch.cat(observations), torch.cat(targets), torch.cat(weights), counts


def train(args, task, test, teacher, metadata, stop, initial_student=None):
    split_devices = args.device != task.device
    student = Student().to(args.device)
    if initial_student is not None:
        student.load_state_dict(initial_student)
    collector_student = Student().to(task.device) if split_devices else student
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)
    control_weight = torch.tensor([1.] * 16 + [1.5] * 6 + [3.], device=args.device)
    env = task.env
    env.reset()
    guided = torch.ones(task.count, dtype=torch.bool, device=task.device)
    out = args.output_dir
    iteration = 0
    rank = None
    start = monotonic()
    interval = args.eval_every * 60.
    next_checkpoint = interval if args.eval_at_end else 0.
    snapshots = []

    def save(name):
        target = out / name
        temporary = target.with_suffix(".tmp")
        torch.save(dict(iteration=iteration, elapsed_s=monotonic() - start,
                        student=student.state_dict(), optimizer=optimizer.state_dict(),
                        metadata=metadata), temporary)
        temporary.replace(target)
        return target

    def assess(policy, index, elapsed):
        nonlocal rank
        result = evaluate(test, policy, action_fn=student_action)
        result.update(iteration=index, elapsed_s=elapsed)
        publish(out / f"evaluation_{index:04d}.json", result)
        score = (result["placed"], result["stable_placed"], result["rim_cleared"], result["grasped"],
                 -result["ball_dropped"], -result["fallen"])
        if rank is None or score > rank:
            rank = score
            return True
        return False

    def assess_current():
        if split_devices:
            collector_student.load_state_dict(student.state_dict())
        if assess(collector_student, iteration, monotonic() - start):
            save("student_best.pt")

    now = datetime.now().astimezone()
    metadata.update(status="training", start=now.isoformat(),
                    estimated_finish=(now + timedelta(minutes=args.minutes)).isoformat())
    publish(out / "run.json", metadata)
    save("student_latest.pt")
    with (out / "progress.jsonl").open("w", buffering=1) as stream:
        while not stop[0] and monotonic() - start < 60. * args.minutes:
            elapsed = monotonic() - start
            teacher_fraction = max(.10, 1. - elapsed / (args.teacher_mix_minutes * 60.))
            if split_devices:
                collector_student.load_state_dict(student.state_dict())
            rollout_start = monotonic()
            obs, targets, weights, counts = collect(
                task, teacher, collector_student, args.steps, teacher_fraction, guided,
            )
            rollout_end = monotonic()
            if split_devices:
                obs, targets, weights = (x.to(args.device, non_blocking=True) for x in (obs, targets, weights))
            total_loss = torch.zeros((), device=args.device)
            updates = 0
            for _ in range(2):
                for indices in torch.randperm(len(obs), device=args.device).split(4096):
                    error = (student(obs[indices]) - targets[indices]).square() * control_weight
                    loss = (error.mean(dim=-1) * weights[indices]).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += loss.detach()
                    updates += 1
            iteration += 1
            elapsed = monotonic() - start
            grasps, drops, rim, places = (int(x) for x in counts.tolist())
            action_mse = float(total_loss) / updates
            guided_fraction = float(guided.float().mean())
            stream.write(json.dumps(dict(iteration=iteration, elapsed_s=elapsed,
                                         weighted_action_mse=action_mse,
                                         rollout_s=rollout_end - rollout_start,
                                         learner_s=monotonic() - rollout_end,
                                         transitions=task.count * args.steps,
                                         teacher_reset_probability=teacher_fraction,
                                         teacher_controlled_fraction=guided_fraction,
                                         mixed_rollout_grasps=grasps, mixed_rollout_drops=drops,
                                         mixed_rollout_rim=rim, mixed_rollout_places=places),
                                    allow_nan=False) + "\n")
            if iteration == 1 or iteration % 10 == 0:
                save("student_latest.pt")
            if elapsed >= next_checkpoint and not stop[0]:
                if args.eval_at_end:
                    if elapsed < 60. * args.minutes:
                        snapshots.append(save(f"student_{iteration:04d}.pt"))
                else:
                    assess_current()
                next_checkpoint = monotonic() - start + interval
    latest = save("student_latest.pt")
    if not stop[0]:
        if args.eval_at_end:
            metadata.update(status="evaluating", training_end=datetime.now().astimezone().isoformat())
            publish(out / "run.json", metadata)
            replay_student = collector_student if split_devices else Student().to(test.device)
            best = None
            for path in (*snapshots, latest):
                saved = torch.load(path, map_location="cpu", weights_only=True)
                replay_student.load_state_dict(saved["student"])
                if assess(replay_student, saved["iteration"], saved["elapsed_s"]):
                    best = path
            temporary = out / "student_best.tmp"
            copyfile(best, temporary)
            temporary.replace(out / "student_best.pt")
        else:
            assess_current()
    return student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=300.)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--eval-every", type=float, default=20., help="Validation or deferred checkpoint interval, in minutes")
    parser.add_argument("--eval-at-end", action="store_true", help="Save periodic checkpoints and only evaluate them after training")
    parser.add_argument("--teacher-mix-minutes", type=float, default=15.)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--initialize-from", type=Path, help="Initialize from an earlier compatible student")
    parser.add_argument("--backend", choices=("unilab", "mjlab"), default="unilab")
    parser.add_argument("--unilab-scene", type=Path, help="Exported MJCF matching the teacher's assist mode")
    parser.add_argument("--unassisted-scene", type=Path, help="Physical MJCF for the unassisted evaluation")
    parser.add_argument("--collector-cpus", type=int, nargs="+")
    args = parser.parse_args()
    intervals = (args.minutes, args.eval_every, args.teacher_mix_minutes)
    if not np.isfinite(intervals).all() or min(intervals) <= 0:
        parser.error("Training and evaluation intervals must be finite and positive.")
    if min(args.envs, args.steps) < 1:
        parser.error("Environment count and rollout length must be positive.")
    if args.backend == "unilab" and args.unilab_scene is None:
        parser.error("UniLab requires --unilab-scene. See docs/TRAINING.md for scene export.")
    if args.backend == "mjlab" and (args.unilab_scene or args.unassisted_scene or args.collector_cpus is not None):
        parser.error("Scene and CPU affinity overrides require --backend unilab")

    torch.set_num_threads(1)
    checkpoint = torch.load(args.teacher, map_location="cpu", weights_only=True)
    source = checkpoint["metadata"]
    assist = source.get("assist_hold", False)
    if args.unilab_scene and assist and not args.unassisted_scene:
        parser.error("An assisted UniLab run requires --unassisted-scene for final physical evaluation")
    collector_device = "cpu" if args.unilab_scene else args.device
    factory = unilab_environment_factory(args.unilab_scene, args.collector_cpus)
    seed = source["seed"]
    torch.manual_seed(seed + 2000)
    _, scene, split, learn, holdout = reference_split(args.dataset, seed)
    validation = references_in_split(holdout, split, "validation")
    center, scales = motor_envelope(learn)
    metadata = dict(status="initializing", dataset=str(args.dataset.resolve()), seed=seed, split=split,
                    train_references=[r.episode for r in learn], eval_references=[r.episode for r in holdout],
                    motor_center=center, motor_scales=scales, actions=source["actions"],
                    future_offset_frames=source["future_offset_frames"], envs=args.envs, steps=args.steps,
                    minutes=args.minutes, teacher_checkpoint=str(args.teacher.resolve()),
                    teacher_iteration=checkpoint["iteration"], teacher_algorithm=source.get("algorithm"),
                    assist_hold=assist,
                    carry_progress_mode=source.get("carry_progress_mode", "radial"),
                    rollout_scope=source["rollout_scope"], student_uses_future_reference=False)
    metadata.update(selection_split="validation", selection_references=[ref.episode for ref in validation],
                    teacher_mix_minutes=args.teacher_mix_minutes, collector_device=collector_device,
                    evaluation_deferred=args.eval_at_end, checkpoint_interval_minutes=args.eval_every,
                    learner_device=args.device, collector_backend="unilab_mujoco" if factory else "mjlab",
                    collector_scene=str(args.unilab_scene.resolve()) if args.unilab_scene else None,
                    unassisted_scene=str(args.unassisted_scene.resolve()) if args.unassisted_scene else None,
                    collector_cpus=args.collector_cpus)
    checkpoint = load_resume(args.teacher, metadata, float("inf"))
    teacher = Teacher().to(collector_device).eval()
    teacher.load_state_dict(checkpoint["teacher"])
    del checkpoint
    initial = None
    if args.initialize_from:
        saved = torch.load(args.initialize_from, map_location="cpu", weights_only=True)
        fields = ("dataset", "seed", "train_references", "motor_center", "motor_scales", "actions",
                  "student_uses_future_reference")
        if any(saved["metadata"].get(name) != metadata.get(name) for name in fields):
            parser.error("The initial student uses a different observation, action, or scene contract")
        initial = saved["student"]
        metadata["initialized_from"] = str(args.initialize_from.resolve())
        metadata["initial_student_iteration"] = saved["iteration"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    publish(args.output_dir / "run.json", metadata)
    stop = [False]

    def request_stop(_signum, _frame):
        stop[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    task = test = None
    task_options = dict(carry_progress=metadata["carry_progress_mode"], assist_hold=assist,
                        environment_factory=factory)
    try:
        test = TeacherTask(validation, scene, collector_device, seed + 1000, len(validation),
                           (center, scales), deterministic=True, **task_options)
        task = TeacherTask(learn, scene, collector_device, seed, args.envs, (center, scales), **task_options)
        train(args, task, test, teacher, metadata, stop, initial)
        task.env.close()
        task = None
        test.env.close()
        test = None
        if not stop[0]:
            student = Student().to(collector_device).eval()
            for assisted in ((True, False) if assist else (False,)):
                mode = "assisted" if assisted else "unassisted"
                evaluation_factory = factory
                if assist and not assisted:
                    evaluation_factory = unilab_environment_factory(args.unassisted_scene, args.collector_cpus)
                test = TeacherTask(holdout, scene, collector_device, seed + 1000, len(holdout), (center, scales),
                                   deterministic=True, carry_progress=task_options["carry_progress"],
                                   assist_hold=assisted, environment_factory=evaluation_factory)
                if initial is not None:
                    student.load_state_dict(initial)
                    baseline = evaluate(test, student, action_fn=student_action)
                    publish(args.output_dir / f"evaluation_{mode}_initial.json", baseline)
                for mark in ("best", "latest"):
                    saved = torch.load(args.output_dir / f"student_{mark}.pt", map_location="cpu", weights_only=True)
                    student.load_state_dict(saved["student"])
                    result = evaluate(test, student, action_fn=student_action)
                    result.update(iteration=saved["iteration"])
                    publish(args.output_dir / f"evaluation_{mode}_{mark}.json", result)
                test.env.close()
                test = None
        metadata["status"] = "interrupted" if stop[0] else "complete"
    except BaseException:
        metadata["status"] = "failed"
        raise
    finally:
        metadata["end"] = datetime.now().astimezone().isoformat()
        publish(args.output_dir / "run.json", metadata)
        for item in (task, test):
            if item is not None:
                item.env.close()


if __name__ == "__main__":
    main()
