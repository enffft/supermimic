"""Re-evaluate teacher and student checkpoints on the recorded scene split."""

import argparse
from pathlib import Path

import torch

from supermimic.sugarv2.artifacts import file_sha256, publish
from supermimic.sugarv2.ball_distill import Student, student_action
from supermimic.sugarv2.ball_teacher import Teacher, TeacherTask, evaluate, reference_split, teacher_action

POLICIES = {"teacher": (Teacher, teacher_action), "student": (Student, student_action)}


def load_evaluation(run_dir, checkpoints, dataset=None):
    saved = {}
    for kind in POLICIES:
        for checkpoint in checkpoints:
            path = run_dir / kind / f"{kind}_{checkpoint}.pt"
            saved[kind, checkpoint] = (path, torch.load(path, map_location="cpu", weights_only=True))
    meta = next(iter(saved.values()))[1]["metadata"]
    fields = ("dataset", "seed", "split", "train_references", "eval_references", "motor_center",
              "motor_scales", "actions", "carry_progress_mode", "assist_hold")
    for path, checkpoint in saved.values():
        if any(meta.get(key) != checkpoint["metadata"].get(key) for key in fields):
            raise ValueError(f"Checkpoint uses a different evaluation contract: {path}")
    _, scene, split, learn, holdout = reference_split(dataset or Path(meta["dataset"]), meta["seed"])
    references = {ref.episode: ref for ref in holdout}
    if (split != meta["split"] or [ref.episode for ref in learn] != meta["train_references"]
            or references.keys() != set(meta["eval_references"])):
        raise ValueError("Dataset scene split differs from checkpoint metadata")
    return saved, meta, scene, [references[name] for name in meta["eval_references"]]


def make_task(meta, scene, refs, device, assist):
    return TeacherTask(refs, scene, device, meta["seed"] + 1000, len(refs),
                       (meta["motor_center"], meta["motor_scales"]), deterministic=True,
                       carry_progress=meta.get("carry_progress_mode", "radial"), assist_hold=assist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Override the dataset path saved in the checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    saved, meta, scene, refs = load_evaluation(args.run_dir, ("best", "latest"), args.dataset)
    checkpoint_info = {
        f"{kind}_{name}": dict(path=path.as_posix(), sha256=file_sha256(path), iteration=data["iteration"],
                               selection_split=data["metadata"].get("selection_split", "validation_and_test"))
        for (kind, name), (path, data) in saved.items()
    }
    results = {}
    for assist in (False, True):
        task = make_task(meta, scene, refs, args.device, assist)
        dt = task.env.step_dt
        try:
            runs = {}
            for (kind, name), (_, data) in saved.items():
                network, action = POLICIES[kind]
                policy = network().to(args.device).eval()
                policy.load_state_dict(data[kind])
                result = evaluate(task, policy, action_fn=action)
                for case in result["cases"]:
                    case["split"] = meta["split"][case["reference"].split("/")[0]]
                print(f"{kind}_{name} assist={assist} grasps={result['grasped']}/{result['total']} "
                      f"placements={result['placed']}/{result['total']}", flush=True)
                runs[f"{kind}_{name}"] = result
            results["assisted" if assist else "physical"] = runs
        finally:
            task.env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, dict(device=args.device, split=meta["split"], seed=meta["seed"],
                              dataset=str(args.dataset or meta["dataset"]), dt_s=dt,
                              checkpoints=checkpoint_info, results=results))


if __name__ == "__main__":
    main()
