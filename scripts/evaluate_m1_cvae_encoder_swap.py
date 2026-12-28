#!/usr/bin/env python3
"""Run a CVAE Student's encoder through a frozen Teacher action decoder."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import CVAE_STUDENT_CONTRACT, SCHEMA
from supermimic.sugarv2.tracking_model_train import development_rank, evaluation_actor


def assemble(args, scene, original):
    source = torch.load(args.source_teacher, map_location="cpu", weights_only=True, mmap=True)
    student = torch.load(args.student, map_location="cpu", weights_only=True, mmap=True)
    decoder_teacher = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if student["schema"] != SCHEMA or student["contract"] != CVAE_STUDENT_CONTRACT:
        raise ValueError("Expected an exported CVAE Student encoder")
    identity = decoder_teacher["identity"]
    if (source["identity"] != identity
            or student["identity"] != identity | {"teacher_sha256": digest(args.source_teacher)}):
        raise ValueError("Student and Teacher execution contracts differ")
    if decoder_teacher["network_contract"] != student["contract"]["decoder_contract"]:
        raise ValueError("Student and Teacher network contracts differ")
    actor = evaluation_actor(args, original, scene, args.output).requires_grad_(False)
    for name, tensor in actor.decoder.named_buffers():
        if not torch.equal(tensor.cpu(), student["student"]["decoder." + name]):
            raise ValueError(f"Student and Teacher normalization buffer differs: {name}")
    old_decoder = {k.removeprefix("decoder."): t for k, t in source["actor"].items() if k.startswith("decoder.")}
    if not all(torch.equal(value, student["student"]["decoder." + k]) for k, value in old_decoder.items()):
        raise ValueError("Student does not carry the source Teacher's frozen decoder")
    prefix = "encoder."
    state = {k.removeprefix(prefix): t for k, t in student["student"].items() if k.startswith(prefix)}
    actor.prior.load_state_dict(state, strict=True)
    if not all(torch.equal(tensor.cpu(), decoder_teacher["actor"]["decoder." + name])
               for name, tensor in actor.decoder.state_dict().items()):
        raise ValueError("Decoder changed during encoder swap")
    return actor


def run(args):
    torch.set_num_threads(1)
    rows = balanced_layouts(args.clean, "validation", 5, args.seed)
    if len(rows) != 20:
        raise ValueError("Encoder swap expects five validation layouts from each ball count")
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    actor = assemble(args, rows[0], original)
    meta = {name: {"path": str(path.resolve()), "sha256": digest(path)} for name, path in (
        ("encoder", args.student), ("decoder", args.checkpoint), ("source_teacher", args.source_teacher))}
    write_json(args.output / "contract.json", dict(meta, encoder_input="history_task_command",
               latent="tanh_student_mean", jaw="reference", seed=args.seed))
    results = []
    for start in range(0, len(rows), args.batch):
        batch = physical_evaluate(original, actor, None, rows[start:start+args.batch], args.cpus, args.output,
                                  11100, reference_gripper=True, prior_policy=True, cvae_diagnostics=True)
        results.extend(batch)
        print(json.dumps({"scenes_finished":len(results), "last_batch_score":development_rank(batch)}), flush=True)
    write_json(args.output / "results.json", dict(policy="student_encoder", score=development_rank(results),
                                                 scenes=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("controller", "clean", "source-teacher", "student", "checkpoint", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
