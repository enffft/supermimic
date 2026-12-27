import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger_train import load_student

controller, clean, source, output = map(Path, sys.argv[1:])
torch.set_num_threads(1)

def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

def identical(original, restored):
    if isinstance(original, dict):
        assert original.keys() == restored.keys()
        for key in original:
            identical(original[key], restored[key])
    elif isinstance(original, torch.Tensor):
        assert torch.equal(original, restored), (original.shape, restored.shape)
    elif isinstance(original, (list, tuple)):
        for a, b in zip(original, restored, strict=True):
            identical(a, b)
    else:
        assert original == restored

initial = output / "smoke/checkpoint_00005349"
old = load(source / "state.pt")
restored = load(initial / "state.pt")
for field in ("student", "optimizer", "replay", "rng"):
    identical(old[field], restored[field])
for field in ("qpos", "qvel", "last", "controls", "reference", "frame", "gate", "eq_active", "observation_history", "history_ready"):
    identical(old["physical"][field], restored["physical"][field])
original = assets(controller)
case = balanced_layouts(clean, "validation", 1, 731)[0]
observations = [old["replay"]["data"][k][:128] for k in ("history", "task", "command")]
outputs = []
folder = output / "smoke_policy_comparison"
folder.mkdir()
for path in (source / "student.pt", initial / "student.pt"):
    args = SimpleNamespace(controller=controller, checkpoint=path, device="cpu", cpus=[0, 2], seed=731)
    student = load_student(args, original, case, folder)
    with torch.inference_mode():
        outputs.append(student(*observations))
identical(*outputs)
checkpoint = load(output / "smoke/latest/state.pt")
resumed = load(output / "smoke_resume/checkpoint_00005351/state.pt")
for field in ("contract", "student", "optimizer", "replay", "expert_rng", "rng"):
    identical(checkpoint[field], resumed[field])
for stage in ("smoke", "smoke_resume"):
    with (output / stage / "training.jsonl").open() as stream:
        for row in map(json.loads, stream):
            assert row["valid_transitions"] > 0
            assert all(c["teacher_executed"] == 0 for c in row["collection"])
            for update in row["losses"]:
                counts = update["sampling"]
                assert (counts["expert_sample_count"], counts["online_sample_count"]) == (1024, 1024)
                assert counts["expert_fraction_actual"] == .5
                assert (counts["recent_draws"], counts["full_ring_draws"]) == (512, 512)
write_json(output / "smoke_checks.json", {
    "source_block": 5349, "mixed_smoke_end_block": checkpoint["iteration"],
    "mixed_resume_end_block": load(output / "smoke_resume/latest/state.pt")["iteration"],
    "source_elapsed_s": old["elapsed_s"], "formal_max_minutes": old["elapsed_s"] / 60 + 30,
    "exact_forward_rows": 128, "exact_online_and_expert_rng_restore": True,
    "exact_replay_optimizer_and_student_restore": True, "exact_core_physical_state_restore": True,
    "expert_and_online_rows_per_update": [1024, 1024], "teacher_execution_count": 0,
    "frozen_teacher_and_decoder": "checked at each checkpoint by training entry point",
})
