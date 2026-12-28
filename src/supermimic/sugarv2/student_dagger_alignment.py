"""Supervised warm start of a CVAE Student from physical Teacher rollouts."""

import json
from pathlib import Path
from time import perf_counter

import torch

from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS, COMMAND_DIM, HISTORY_FRAMES, LATENT_DIM, OBSERVATION_DIM, TASK_DIM,
)
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import (
    CVAE_STUDENT_CONTRACT, LatentStudent, imitation_loss, load_teacher, warm_start_student,
)
from supermimic.sugarv2.student_dagger_train import (
    ALIGNMENT_SCHEMA, open_lane, save_student, student_rank,
)

LABEL_SHAPES = {
    "history": (HISTORY_FRAMES, OBSERVATION_DIM),
    "task": (TASK_DIM,),
    "command": (COMMAND_DIM,),
    "teacher_latent": (LATENT_DIM,),
    "teacher_motion": (23,),
    "phase": (),
}


def load_labels(path, manifest, clean, split, seed):
    catalogue = balanced_layouts(clean, split, None, seed)
    paths = {str(Path(row["path"]).resolve()) for row in catalogue}
    recorded = manifest[split]["references"]
    if not recorded or any(row[0] not in paths for row in recorded):
        raise ValueError(f"Alignment data references do not belong to the current {split} split")
    shards = []
    for entry in manifest[split]["shards"]:
        values = torch.load(path / entry["file"], map_location="cpu", weights_only=True, mmap=True)
        shapes = {key: tuple(value.shape) for key, value in values.items()}
        if not entry["rows"] or shapes != {
            key: (entry["rows"], *shape) for key, shape in LABEL_SHAPES.items()
        }:
            raise ValueError(f"Incompatible alignment shard {entry['file']}")
        shards.append(values)
    if not shards:
        raise ValueError(f"Empty {split} alignment split")
    return shards


@torch.no_grad()
def evaluate_alignment(student, shards, batch_size, device, *, motion_only=False):
    student.eval()
    totals = {}
    for shard in shards:
        for start in range(0, len(shard["phase"]), batch_size):
            batch = {key: values[start:start + batch_size].to(device) for key, values in shard.items()}
            latent, motion, _ = student(batch["history"], batch["task"], batch["command"])
            phase = batch["phase"]
            latent_error = (latent - batch["teacher_latent"]).square().mean(dim=-1)
            motion_error = (motion - batch["teacher_motion"]).square()
            width = student.decoder.action_upper - student.decoder.action_lower
            action = motion_error / width.square()
            action = torch.stack([
                action[:, list(ACTION_GROUPS[key])].mean(dim=-1) for key in ("leg", "wheel", "arm")
            ]).mean(dim=0)
            loss = action + .1 * latent_error
            if not motion_only:
                loss = loss + motion_error[:, -1] / width[-1].square()
            errors = {"loss": loss, "latent_mse": latent_error} | {
                f"{group}_mse": motion_error[:, list(indices)].mean(dim=-1)
                for group, indices in ACTION_GROUPS.items()
            }
            masks = (
                ("all", torch.ones_like(phase, dtype=torch.bool)),
                ("turn", (phase == 1) | (phase == 5)),
                ("carrying", (phase == 4) | (phase == 5)),
            )
            if "turn_entry" in batch:
                masks += (("carry_turn_entry", batch["turn_entry"]),)
            for name, mask in masks:
                summed = totals.setdefault(name, {"rows": 0, **dict.fromkeys(errors, 0.)})
                metrics = torch.stack([
                    mask.sum(), *((value * mask).sum() for value in errors.values())
                ]).tolist()
                for key, metric in zip(summed, metrics, strict=True):
                    summed[key] += metric
    result = {}
    for name, values in totals.items():
        rows = int(values.pop("rows"))
        if rows:
            means = {key: value / rows for key, value in values.items()}
            result[name] = {"rows": rows, **means} | {
                f"{group}_rmse": means[f"{group}_mse"] ** .5 for group in ACTION_GROUPS
            }
    return result


def align(args):
    started = perf_counter()
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != ALIGNMENT_SCHEMA or manifest.get("contract") != CVAE_STUDENT_CONTRACT:
        raise ValueError("Alignment needs CVAE labels from the physical RSI pool command")
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    layout = balanced_layouts(args.clean, "train", 1, args.seed)[0]
    lane = open_lane(args, original, [layout], args.output / "scene.xml")
    try:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    finally:
        lane.close()
    if identity != manifest["identity"]:
        raise ValueError("Alignment labels were generated by a different Teacher")
    student = LatentStudent(teacher).to(args.device)
    if not student.uses_prior or not all(
        torch.equal(value, teacher.prior.state_dict()[name])
        for name, value in student.encoder.state_dict().items()
    ):
        raise RuntimeError("CVAE Student did not inherit the frozen Teacher's Prior")
    frozen_decoder = teacher.decoder.state_dict()
    del teacher
    train = load_labels(args.data, manifest, args.clean, "train", args.seed)
    validation = load_labels(args.data, manifest, args.clean, "validation", args.seed)
    correction = None
    if args.warm_start is not None:
        warm_start_student(student, args.warm_start, identity)
    if args.replay_checkpoint is not None:
        path = args.replay_checkpoint
        path = path / "state.pt" if path.is_dir() else path
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        contract = state["contract"]
        if (contract["student"], contract["identity"], contract["references"]) != (
            student.contract, identity, [tuple(reference) for reference in manifest["train"]["references"]]
        ):
            raise ValueError("Corrective replay must match the Teacher and ordered training references")
        correction = {key: state["replay"]["data"][key] for key in LABEL_SHAPES}
        if not len(correction["phase"]):
            raise ValueError("Corrective replay is empty")
        del state
    correction_count = args.batch // 2 if correction is not None else 0
    sizes = torch.tensor([len(shard["phase"]) for shard in train])
    generator = torch.Generator().manual_seed(args.seed + 1)
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    best, best_step = float("inf"), 0
    log_path = args.output / "training.jsonl"

    def record(row):
        with log_path.open("a") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")

    def save(name, step, metrics):
        if any(not torch.equal(value, frozen_decoder[key])
               for key, value in student.decoder.state_dict().items()):
            raise RuntimeError("Frozen Student Decoder changed during alignment")
        save_student(args.output / f"{name}.pt", student, identity,
                     iteration=step, steps=step * args.batch, validation=metrics)

    metrics = evaluate_alignment(student, validation, args.batch, args.device)
    save("initial", 0, metrics)
    record({"step": 0, "validation": metrics, "elapsed_s": perf_counter() - started})
    for step in range(1, args.steps + 1):
        student.train()
        shard = train[int(torch.multinomial(sizes.float(), 1, generator=generator))]
        index = torch.randint(len(shard["phase"]), (args.batch - correction_count,), generator=generator)
        batch = {key: value[index] for key, value in shard.items()}
        if correction is not None:
            extra = torch.randint(len(correction["phase"]), (correction_count,), generator=generator)
            batch = {key: torch.cat((value, correction[key][extra])) for key, value in batch.items()}
        batch = {key: value.to(args.device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        loss, terms = imitation_loss(student, batch)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        optimizer.step()
        row = {"step": step, "elapsed_s": perf_counter() - started, "gradient_norm": float(grad),
               "loss": float(loss.detach()), **{key: float(value.detach()) for key, value in terms.items()}}
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_alignment(student, validation, args.batch, args.device)
            row["validation"] = metrics
            score = metrics["all"]["loss"]
            if score < best:
                best, best_step = score, step
                save("validation_best", step, metrics)
            print(json.dumps({"step": step, "validation": metrics}, allow_nan=False), flush=True)
        record(row)
    save("final", args.steps, metrics)

    development = balanced_layouts(args.clean, "validation", 1, args.seed)
    closed_loop = {}
    best_closed_loop = None
    candidates = ("initial", "validation_best") if best_step == args.steps else (
        "initial", "validation_best", "final"
    )
    for name in candidates:
        saved = torch.load(args.output / f"{name}.pt", map_location="cpu", weights_only=True)
        student.load_state_dict(saved["student"])
        student.eval()
        folder = args.output / f"development_{name}"
        folder.mkdir()
        rows = physical_evaluate(
            original, student, None, development, args.cpus, folder, args.eval_steps,
            reference_gripper=True, student_policy=True,
        )
        ranked = student_rank(rows)
        write_json(folder / "results.json", {"scenes": rows, "score": ranked})
        closed_loop[name] = {"step": saved["iteration"], "score": ranked}
        if name == "initial":
            continue
        if best_closed_loop is None or ranked > closed_loop[best_closed_loop]["score"]:
            best_closed_loop = name
            save("best", saved["iteration"], saved["validation"])
    write_json(args.output / "summary.json", {
        "best_step": closed_loop[best_closed_loop]["step"], "best_closed_loop": best_closed_loop,
        "validation_best_step": best_step, "best_validation_loss": best, "development": closed_loop,
        "elapsed_s": perf_counter() - started, "steps": args.steps, "batch": args.batch, "lr": args.lr,
        "train_rows": int(sizes.sum()), "validation": metrics, "identity": identity,
        "data_manifest_sha256": digest(manifest_path),
        "warm_start": str(args.warm_start) if args.warm_start else None,
        "replay_checkpoint": str(args.replay_checkpoint) if args.replay_checkpoint else None,
        "correction_rows_per_batch": correction_count,
    })
