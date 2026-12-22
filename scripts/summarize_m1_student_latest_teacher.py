#!/usr/bin/env python3
"""Generate the final local report for the new-Teacher Student run."""
import argparse
import json
from pathlib import Path

from summarize_m1_student_dagger import summarize_evaluation


def main(run):
    def read(path):
        return json.loads((run / path).read_text())

    results = read("results/summary.json")
    test = summarize_evaluation(read("eval_best_test/results.json"))
    preflight = read("preflight/results.json")
    gate = read("train/migration_check.json")
    windows = {}
    for line in (run / "train/training.jsonl").open():
        row = json.loads(line)
        minute = int(row["elapsed_s"] / 900) * 15
        stats = windows.setdefault(minute, {
            "grasp_window_count": 0, "grasp_radius_count": 0,
            "grasp_joint_eligibility_count": 0, "captures": 0, "lifts": 0,
            "placements": 0, "teacher_executed": 0, "valid": 0, "invalid": 0,
            "grasp_samples": 0, "grasp_quota": 0, "lift_release_samples": 0,
            "lift_release_quota": 0, "updates": 0, "grasp_action_sum": 0.,
            "grasp_count": 0,
        })
        for collection in row["collection"]:
            for key in stats.keys() & collection.keys():
                stats[key] += collection[key]
        for loss in row["losses"]:
            stats["updates"] += 1
            stats["grasp_action_sum"] += loss["phase_2_action_sum"]
            stats["grasp_count"] += loss["phase_2_count"]
            for name in ("grasp", "lift_release"):
                stats[name + "_samples"] += loss["sampling"][name]["count"]
                stats[name + "_quota"] += loss["sampling"][name]["quota"]
    (run / "results/long_run_metrics.json").write_text(json.dumps({
        "test": test, "gate": gate, "windows": windows,
    }, indent=2))
    best, final, train = results["best"], results["final"], results["training"]
    lines = [
        "# M1 最新 Teacher Student 长程训练", "",
        f"实验目录 {run}。原 Best Encoder/Jaw 迁移至最新 Teacher 的冻结 Decoder，使用新物理 RSI 池及新 Replay。",
        "",
        f"迁移前固定输入 Teacher latent RMSE {preflight['fixed_input_rmse']['teacher_latent']:.4f}。",
        f"6 分钟检查覆盖率从 {gate['initial_coverage']:.2%} 变为 {gate['coverage']:.2%}，完整成功 {gate['success']}/16。",
        "",
        f"实际训练 {train['elapsed_s']/60:.2f} 分钟，{train['iteration']} 个 Block，{train['valid_labels']:,} 条有效样本。",
        "", "| 固定验证 | Best | Final |", "|---|---:|---:|",
        f"| 成功 | {best['success']}/16 | {final['success']}/16 |",
        f"| 投放 | {best['placements']} | {final['placements']} |",
        f"| 首球抬升 | {best['first_lifts']} | {final['first_lifts']} |",
        f"| TCP RMSE mm | {best['tcp_m']*1000:.2f} | {final['tcp_m']*1000:.2f} |",
        "",
        f"独立测试 Best 完整成功 {test['success']}/{test['scenes']}，投放 {test['placements']} 球，跌倒 {test['falls']}。",
        f"首球抬升 {test['first_lifts']}/{test['scenes']}，TCP RMSE {test['tcp_m']*1000:.2f} mm。",
        "", "![学习曲线](results/learning_curves.png)", "",
        f"Best 权重 {run}/train/best.pt。对应完整状态 {run}/train/best_state/state.pt。",
        "", chr(96)*3+"bash",
        "cd /home/yifeiy/ws_supermimic_sugarv2",
        "conda activate go2_unilab",
        'export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"',
        "python scripts/m1_student_dagger.py play \\",
        "  --controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt \\",
        "  --clean logs/m1_multiball/phase_replay_teacher_20261221_193804/rolled_bank \\",
        f"  --checkpoint {run}/train/best.pt --split validation --episode-id 588 --cpus 0",
        chr(96)*3, "",
        "阶段采样、有效性与抓取窗口统计保存在 [long_run_metrics.json](results/long_run_metrics.json)，固定验证曲线及完整测试结果保存在实验目录。",
    ]
    (run / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args().run)
