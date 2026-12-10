"""Evaluate all milestones of a completed dual-head training run using MuJoCo."""

import argparse
import json
import math
import os
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt

from supermimic.push_elevator import ppo_dual_head as ppo
from supermimic.push_elevator.dual_head_task import DualHeadTask
from supermimic.push_elevator.ppo_climbing_cli import evaluate
from supermimic.push_elevator.ppo_dual_head_viewer import play
from supermimic.push_elevator.unilab.train import write_json

SLOPES = (15, 30, 60, 90)
MINUTES = (30, 60, 120, 180, 240)
CLIMB_WORLDS = 32

evaluate_policy = partial(
    evaluate,
    build_env=ppo.build_env,
    load_policy=ppo.load_policy,
    vector_cls=ppo.DualHeadVector,
    summarize=DualHeadTask.outcome_metrics,
)


def evaluate_checkpoint(path, reached):
    payload = ppo.read_checkpoint(path)
    cfg = payload["run_config"]
    common = {
        "case": None,
        "backend": "mujoco",
        "distance": 0.75,
        "lateral": 0.0,
        "include_worlds": True,
    }
    loco = evaluate_policy(SimpleNamespace(loco=True, envs=8, seconds=5, **common), cfg, payload)
    mani = {}
    for slope in SLOPES:
        args = SimpleNamespace(loco=False, envs=CLIMB_WORLDS, seconds=10, slope=slope, **common)
        mani[str(slope)] = evaluate_policy(args, cfg, payload)["cases"]
    return {
        "update": payload["update"],
        "elapsed_seconds": payload["elapsed"],
        "trained_slopes": reached,
        "loco": loco["cases"],
        "mani": mani,
    }


def experiments(run, destination, metrics):
    results = {}
    by_inode = {}
    checkpoints = {f"{m:03d}min": run / f"checkpoint_{m:03d}min.pt" for m in MINUTES}
    checkpoints["final"] = run / "checkpoint.pt"
    for label, path in checkpoints.items():
        output = destination / f"evaluate_{label}.json"
        inode = path.stat().st_ino
        if output.is_file():
            result = json.loads(output.read_text())
        elif inode in by_inode:
            result = by_inode[inode]
        else:
            payload = ppo.read_checkpoint(path)
            reached = [
                slope
                for slope in payload["contract"]["scene"]["curriculum"]["slopes"]
                if any(
                    row["update"] <= payload["update"]
                    and row[f"curriculum/level_distribution/{slope}deg"] > 0
                    for row in metrics
                )
            ]
            result = evaluate_checkpoint(path, reached)
        by_inode[inode] = results[label] = result
        write_json(output, result)
        print(f"{label} deterministic evaluation complete at update {result['update']}", flush=True)
    return results


def representative_videos(run, destination, final):
    payload = ppo.read_checkpoint(run / "checkpoint.pt")
    scenarios = [
        (int(slope), start, world, result)
        for slope, starts in final["mani"].items()
        if int(slope) in final["trained_slopes"]
        for start, case in starts.items()
        for world, result in enumerate(case["per_world"])
    ]
    examples = {}
    succeeded = [row for row in scenarios if row[3]["brace_success"]]
    failed = [row for row in scenarios if not row[3]["brace_success"]]
    if succeeded:
        examples["success"] = max(succeeded, key=lambda r: (r[1] == "standing", r[0]))
    if failed:
        examples["failure"] = max(
            failed,
            key=lambda r: (
                r[0] == 15,
                r[1] == "standing",
                r[3]["dual_region_support"],
                r[3]["dual_front_support"],
                r[3]["head_switch"],
            ),
        )
    if not succeeded:
        near = [row for row in failed if row[1] == "wall_front" and row[0] == 15]
        if near:
            examples["wall_front_failure"] = max(
                near, key=lambda r: (r[3]["hold_duration"], r[3]["dual_front_support"])
            )
    recorded = {}
    for label, (slope, reset, world, expected) in examples.items():
        video = destination / f"{label}_{slope}deg_{reset}_world{world}.mp4"
        args = SimpleNamespace(
            slope=slope,
            distance=0.75,
            lateral=0.0,
            reset=reset,
            steps=500,
            headless=True,
            screenshot=None,
            video=video,
            envs=CLIMB_WORLDS,
            world=world,
            until_done=True,
        )
        trace = play(args, payload["run_config"], payload)
        result = trace["terminal_outcomes"]
        if result is None or bool(result["brace_success"]) != bool(expected["brace_success"]):
            raise RuntimeError(f"Replayed classification differs for {video}")
        write_json(video.with_suffix(".json"), trace)
        recorded[label] = {"video": str(video), "outcome": result}
    return recorded


def curve(metrics, key):
    values = [row[key] for row in metrics]
    if not key.endswith("_rate") and not key.startswith("mani/fall_"):
        return values
    root = key.rsplit("/", 1)[0]
    if key in ("mani/head_switch_rate", "mani/fall_before_switch"):
        weights = [r["mani/episodes"] * (1 - r["mani/direct_mani_rate"]) for r in metrics]
    elif key in ("mani/fall_after_switch", "mani/fall_within_0.5s_after_switch"):
        weights = [r["mani/head_switch_count"] for r in metrics]
    else:
        weights = [r[root + "/episodes"] for r in metrics]
    values_weighted = [a * b for a, b in zip(values, weights, strict=True)]
    result = []
    for index in range(len(values)):
        window = slice(max(0, index - 9), index + 1)
        count = sum(weights[window])
        result.append(sum(values_weighted[window]) / count if count else math.nan)
    return result


def plot_training(metrics, destination):
    minutes = [row["elapsed_seconds"] / 60 for row in metrics]
    figure, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    panels = (
        ("Locomotion tracking", ["loco/velocity_rmse", "loco/yaw_rmse", "loco/fall_rate"]),
        (
            "Head handoff",
            [
                "mani/head_switch_rate",
                "mani/fall_before_switch",
                "mani/fall_after_switch",
                "mani/fall_within_0.5s_after_switch",
            ],
        ),
        (
            "Contact and bracing",
            [
                "mani/single_front_support_rate",
                "mani/dual_front_support_rate",
                "mani/dual_region_support_rate",
                "mani/brace_success_rate",
            ],
        ),
        (
            "Brace success by reset",
            ["mani/standing/brace_success_rate", "mani/wall_front/brace_success_rate"],
        ),
        ("Exploration (rad)", ["head/loco_action_std_rad", "head/mani_action_std_rad"]),
    )
    for axis, (title, keys) in zip(axes.flat, panels, strict=False):
        for key in keys:
            axis.plot(minutes, curve(metrics, key), label=key.split("/", 1)[-1].replace("_", " "))
        axis.set_title(title)
        axis.legend(fontsize=8)
    axis = axes.flat[-1]
    prefix = "curriculum/level_distribution/"
    keys = [key for key in metrics[0] if key.startswith(prefix)]
    axis.stackplot(
        minutes,
        *[[row[key] for row in metrics] for key in keys],
        labels=[key.removeprefix(prefix) for key in keys],
    )
    axis.set_title("Mani worlds by configured slope")
    axis.legend(ncol=3, fontsize=8, loc="upper left")
    for axis in axes.flat:
        axis.set_xlabel("Active training minutes")
        axis.grid(alpha=0.2)
    figure.savefig(destination / "training_curves.png", dpi=160)
    plt.close(figure)


def mean(cases, key):
    return statistics.mean(row[key] for row in cases.values())


def failure_stages(worlds):
    gaps = [r for r in worlds if not r["brace_success"]]
    return (
        sum(not r["approach_success"] for r in gaps),
        sum(r["approach_success"] and not r["dual_front_support"] for r in gaps),
        sum(r["dual_front_support"] and not r["dual_region_support"] for r in gaps),
        sum(r["dual_region_support"] for r in gaps),
    )


def report(run, destination, metrics, runs, videos, output):
    final = runs["final"]
    status = json.loads((run / "status.json").read_text())
    launch = json.loads((run.with_name(run.name + "_launch") / "launch.json").read_text())
    evidence = os.path.relpath(destination, output.parent)
    last = metrics[-1]
    speed = statistics.median(r["performance/transitions_per_second"] for r in metrics)
    overflow = sum(bool(r["performance/contact_overflow"]) for r in metrics)
    lines = [
        "# Go2 Dual-Head PPO 240 分钟训练复盘",
        "",
        (
            f"提交 {launch['git_commit']} 于 {launch['started_at']} 从零启动。第 {status['update']} 次更新结束时，"
            f"累计训练 {status['elapsed_seconds'] / 60:.2f} 分钟。训练吞吐中位数为 **{speed:,.0f} transitions/s**，"
            f"接触容量溢出次数为 {overflow}。"
        ),
        "",
        (
            "启动前 96 项回归通过，4096 世界完成三次完整 PPO 更新并恢复至第四次，训练进程显存短测峰值为 2,414 MiB。"
            " [GPU 验证及完整训练命令](GO2_PUSH_ELEVATOR_DUAL_HEAD_PPO.md)"
        ),
        "",
        f"[训练曲线]({evidence}/training_curves.png)",
        "",
        "## 学习过程",
        "",
        "| 分钟 | 平地 XY RMSE | 平地跌倒 | 普通起点接管 | 墙前稳定搭墙 | Loco／Mani 探索 rad | 最高坡度 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (0, *MINUTES):
        r = min(metrics, key=lambda row: abs(row["elapsed_seconds"] - m * 60))
        lines.append(
            f"| {r['elapsed_seconds'] / 60:.1f} | {r['loco/velocity_rmse']:.3f} | "
            f"{r['loco/fall_rate']:.1%} | {r['mani/standing/head_switch_rate']:.1%} | "
            f"{r['mani/wall_front/brace_success_rate']:.1%} | {r['head/loco_action_std_rad']:.3f} / "
            f"{r['head/mani_action_std_rad']:.3f} | {r['curriculum/max_slope']}° |"
        )
    distribution = "、".join(
        f"{key.rsplit('/', 1)[-1]} {value} 个世界"
        for key, value in last.items()
        if key.startswith("curriculum/level_distribution/") and value
    )
    lines += [
        "",
        (
            f"最终坡度分布为 {distribution}。全程晋级 {last['curriculum/promotion_count']} 次。"
            "曲线使用近 10 次更新的回合数加权，接管后跌倒用动态接管回合数加权。"
        ),
        "",
        "## 时间节点的确定性闭环",
        "",
        "| Checkpoint | 更新 | 有效分钟 | 平地平均 XY／Yaw RMSE | 平地跌倒 | 15°普通／墙前搭墙 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, result in runs.items():
        loco, mani = result["loco"], result["mani"]["15"]
        lines.append(
            f"| [{label}]({evidence}/evaluate_{label}.json) | {result['update']} | "
            f"{result['elapsed_seconds'] / 60:.2f} | {mean(loco, 'xy_velocity_rmse'):.3f} / "
            f"{mean(loco, 'yaw_rmse'):.3f} | {mean(loco, 'fall'):.1%} | "
            f"{mani['standing']['brace_success_rate']:.1%} / {mani['wall_front']['brace_success_rate']:.1%} |"
        )
    lines += [
        "",
        "## 最终平地表现",
        "",
        "| 指令 vx／vy／ωz | 实测 vx／vy／ωz | XY RMSE | Yaw RMSE | 跌倒 | 饱和 | 对角双足支撑 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in final["loco"].items():
        target = "/".join(f"{v:.2f}" for v in row["command"])
        measured = "/".join(f"{row[k]:.2f}" for k in ("body_vx", "body_vy", "body_yaw_rate"))
        lines.append(
            f"| {label} ({target}) | {measured} | {row['xy_velocity_rmse']:.3f} | "
            f"{row['yaw_rmse']:.3f} | {row['fall']:.1%} | {row['saturation']:.1%} | "
            f"{row['diagonal_only_support_fraction']:.1%} |"
        )
    lines += [
        "",
        "每指令 8 个世界，每个最多 5 秒。逐足接地占空比、足端滑移及有效控制步数保存在闭环明细。",
        "",
        "## 最终搭墙表现",
        "",
        "| 坡度 | 起点 | 范围 | 接近 | 接管 | 接管后跌倒 | 单足／双足承载 | 区内双足承载 | 稳定搭墙 | Ready |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for slope, starts in final["mani"].items():
        coverage = "课程曾覆盖" if int(slope) in final["trained_slopes"] else "泛化诊断"
        for start, row in starts.items():
            name = "普通站立" if start == "standing" else "墙前站立"
            switched = (
                f"{row['head_switch_rate']:.1%}" if row["direct_mani_rate"] < 1 else "直接接管"
            )
            fall = f"{row['fall_after_switch']:.1%}" if row["head_switch_count"] else "无动态交接"
            lines.append(
                f"| {slope}° | {name} | {coverage} | {row['approach_success_rate']:.1%} | "
                f"{switched} | {fall} | {row['single_front_support_rate']:.1%} / "
                f"{row['dual_front_support_rate']:.1%} | {row['dual_region_support_rate']:.1%} | "
                f"{row['brace_success_rate']:.1%} | {row['manipulation_ready_rate']:.1%} |"
            )
    lines += ["", "每坡度每个起点 32 个世界，每个最多 10 秒。", "", "## 失败发生在哪一步", ""]
    for start, name in (("standing", "普通站立"), ("wall_front", "墙前站立")):
        worlds = final["mani"]["15"][start]["per_world"]
        pre, no_dual, outside, unstable = failure_stages(worlds)
        falls = sum(r["fall"] for r in worlds)
        switches = sum(r["head_switch"] for r in worlds)
        early = sum(r["fall_within_0.5s_after_switch"] for r in worlds)
        lines.append(
            f"- 15°{name}组中，{pre} 个未进入接近条件，{no_dual} 个接近后未建立双足载荷，"
            f"{outside} 个建立过双足载荷但未在各自区域同时承载，{unstable} 个曾在区内双足承载而最终未成功。"
            f"跌倒 {falls:.0f} 个，动态切换 {switches:.0f} 个，其中 {early:.0f} 个在切换后 0.5 秒内跌倒。"
        )
    lines += ["", "## 代表性回放", ""]
    if "success" not in videos:
        lines += ["本次确定性评估未出现可录制的成功样例。", ""]
    for label, item in videos.items():
        lines.append(f"- [{label}]({os.path.relpath(item['video'], output.parent)})")
    lines += [
        "",
        "Train、Resume、Play、Evaluate 和 TensorBoard 命令见 [开发报告](GO2_PUSH_ELEVATOR_DUAL_HEAD_PPO.md)。",
        "",
    ]
    temp = output.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines))
    temp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    status = json.loads((run / "status.json").read_text())
    if status["state"] != "finished" or status["elapsed_seconds"] < MINUTES[-1] * 60:
        raise ValueError("Expected a finished 240-minute training run")
    destination = args.output_dir.resolve() if args.output_dir else run / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    runs = experiments(run, destination, metrics)
    plot_training(metrics, destination)
    videos = representative_videos(run, destination, runs["final"])
    write_json(destination / "videos.json", videos)
    report(run, destination, metrics, runs, videos, args.report.resolve())


if __name__ == "__main__":
    main()
