"""Check independent Mani smoke-run checkpoints and export compact diagnostics."""

import argparse
import json
from pathlib import Path

import torch

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.configuration_bank import TaskKey


def audit(run):
    resolved = json.loads((run / "resolved.json").read_text())
    first = ppo.read_checkpoint(run / "checkpoint_000000.pt")
    final = ppo.read_checkpoint(run / "checkpoint.pt")
    stats = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert first["update"] == 0 and final["update"] == 3
    origin = resolved["origin"]
    assert origin["initialization"] == "independent_mani_from_scratch"
    if resolved["backend"] == "mjwarp":
        counts = origin["initial_slope_counts"]
        assert {int(slope) for slope, count in counts.items() if count} == {15, 20, 30, 40}
        assert len({count for count in counts.values() if count}) == 1
    changes = {}
    for model in ("actor", "critic"):
        old = first["rsl"][f"{model}_state_dict"]
        new = final["rsl"][f"{model}_state_dict"]
        assert not any("loco" in name for name in new)
        changes[model] = {
            name: float((new[name] - value).abs().max())
            for name, value in old.items()
            if not name.endswith(".scale")
        }
        assert all(change > 0 for change in changes[model].values())
    keys = (
        "update",
        "elapsed_seconds",
        "head/mani_samples",
        "head/mani_action_std_rad",
        "ppo/mani_kl",
        "ppo/attempted_minibatch_kl",
        "ppo/mani_clip_fraction",
        "ppo/mani_value_loss",
        "ppo/learning_rate",
        "ppo/rollback",
        "ppo/kl_early_stop",
        "ppo/minibatches_accepted",
        "performance/contact_overflow",
        "ppo/action_saturation",
        "performance/gpu_peak_allocated_bytes",
    )
    gradients = [key for key in stats[0] if key.startswith("grad/")]
    assert len(gradients) == 10
    for row in stats:
        assert row["head/loco_samples"] == row["performance/contact_overflow"] == 0
        assert all(row[key] > 0 for key in gradients)
    return {
        "origin": origin,
        "architecture": resolved["actor"]["architecture"],
        "backend": resolved["backend"],
        "max_absolute_parameter_changes": changes,
        "updates": [{key: row[key] for key in (*keys, *gradients)} for row in stats],
    }


@torch.inference_mode()
def initial_targets(run):
    path = run / "checkpoint_000000.pt"
    payload = ppo.read_checkpoint(path)
    cfg = payload["run_config"]
    env = ppo.build_env(
        cfg, num_envs=32, backend="mujoco", reset=0, key=TaskKey(15, 0.75, 0.0, "FL")
    )
    try:
        obs = ppo.DualHeadVector(env).get_observations()
        actor = ppo.load_policy(env, cfg, payload)
        torch.manual_seed(2027)
        samples = torch.stack([actor(obs, stochastic_output=True) for _ in range(128)])
        joint_targets = env.task.targets.decode(samples)
        mean_target = env.task.decode_targets(actor(obs))
        return {
            "mean_q_des_max_abs_error_from_default_rad": float(
                (mean_target - env.task.default).abs().max()
            ),
            "sample_q_des_std_rad": (joint_targets - mean_target).flatten(0, 1).std(0).tolist(),
            "sample_raw_action_saturation_fraction": float((samples.abs() >= 1).float().mean()),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs=3, help="CPU32, GPU128 and GPU4096 smoke run dirs")
    parser.add_argument("--resume-run", type=Path, required=True)
    parser.add_argument("--gpu-resume-run", type=Path)
    parser.add_argument("--historical-loco", type=Path, required=True)
    args = parser.parse_args()
    output = {run.name: audit(run) for run in args.runs}
    resume = ppo.read_checkpoint(args.resume_run / "checkpoint.pt")
    assert resume["update"] == 4
    output["cpu_resume_update"] = resume["update"]
    if args.gpu_resume_run:
        rows = [
            json.loads(line)
            for line in (args.gpu_resume_run / "metrics.jsonl").read_text().splitlines()
        ]
        assert [row["update"] for row in rows] == [4, 5, 6]
        output["gpu_resume_updates"] = [
            {
                key: row[key]
                for key in (
                    "update",
                    "ppo/learning_rate",
                    "ppo/attempted_minibatch_kl",
                    "ppo/minibatches_accepted",
                    "ppo/rollback",
                    "performance/contact_overflow",
                )
            }
            for row in rows
        ]
    output["initial_sampled_targets"] = initial_targets(args.runs[0])
    output["historical_loco_sha256"] = ppo.climbing.digest(args.historical_loco)
    assert output["historical_loco_sha256"] == (
        "0b3d8e4bb26173d13a6ce0b99d5eecf43005927a8ab2e01947c4d0311009487a"
    )
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
