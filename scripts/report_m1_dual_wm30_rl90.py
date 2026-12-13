#!/usr/bin/env python3
"""Update the M1 experiment report from saved training and assisted evaluation results."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.dynamic_dual_head import DualHeadTeacher
from supermimic.sugarv2.dynamic_execution import learned_torque
from supermimic.sugarv2.dynamic_supervision import CONDITION_WIDTHS

MARKER = "## World Model 独立预热"
RUN_COMMANDS = "## 运行命令与产物"
HEAD_UPDATES = ("action_head_grad", "torque_head_grad", "action_head_weight_delta", "torque_head_weight_delta")


def read(path):
    return json.loads(path.read_text())


def read_checkpoint(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def torque_validation(root, checkpoints):
    artifact = read_checkpoint(root / "supervised.pt")
    label_scale = artifact["torque_scale"]
    meta = artifact["metadata"]
    calibration = meta["torque_calibration"]
    bound, default, scale = (torch.tensor(calibration[key]) for key in
                             ("torque_bound", "torque_default", "torque_residual_scale"))
    networks = {}
    for name, data in checkpoints.items():
        model = DualHeadTeacher().eval()
        model.load_state_dict(data["teacher"])
        networks[name] = model
    totals = dict.fromkeys(networks, 0.)
    rows = 0
    for path in sorted((root / "supervision").glob("[0-9][0-9].npz")):
        with np.load(path, allow_pickle=False) as archive:
            mask = np.isin(archive["layout"], meta["validation_layouts"])
            inputs = torch.from_numpy(archive["condition"][mask]).split(CONDITION_WIDTHS, dim=-1)
            labels = torch.from_numpy(archive["torque"][mask])
            weight = torch.from_numpy(archive["weight"][mask])
        rows += len(labels)
        for name, model in networks.items():
            _, logits = model(*inputs)
            normalized = ((learned_torque(logits, bound, default, scale) - labels) / label_scale).square()
            normalized *= weight[:, None]
            totals[name] += float((normalized[:, :12].mean(-1) + normalized[:, 12:].mean(-1)).sum()) * .5
    if not rows:
        raise ValueError("No held-out supervision records")
    return {name: value / rows for name, value in totals.items()}


def warmup_section(train):
    start = read(train / "wm_initial.json")
    report = read(train / "wm_stage.json")
    end = report["validation"]
    timing = report["timing"]
    totals = report["totals"]
    if timing["warmup_s"] < timing["warmup_budget_s"] or totals["actor_optimizer_steps"]:
        raise ValueError("Expected a completed warmup with zero Actor updates")
    phase = [
        MARKER, "",
        f"独立预热用时 {timing['warmup_s'] / 60:.2f} 分钟，WM 更新 {totals['world_model_optimizer_steps']:,} 步。"
        f"Actor 更新 0 步。进入联合 RL 前用真实回放和冻结 Actor 的想象回放共完成 {totals['critic_optimizer_steps']} 次 Critic 更新。",
        "",
        "下表使用同一批物理记录配对。双指预测的判定阈值为 0.5。箭头左侧为新初始化 WM，右侧为预热结束。",
        "",
        "| 预测步数 | 底盘位置 mm | 底盘姿态 ° | 腿位置 ° | 臂位置 ° | TCP mm | 球位置 mm | 双指精确率 / 召回率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step in ("1", "4", "8"):
        before, after = start[step], end[step]
        fields = (("root_position", 1000.), ("root_orientation", 180 / np.pi),
                  ("leg_position", 180 / np.pi), ("arm_position", 180 / np.pi),
                  ("tcp_position", 1000.), ("ball_position", 1000.))
        errors = [f"{before['group_rmse'][key] * scale:.3f} → {after['group_rmse'][key] * scale:.3f}"
                  for key, scale in fields]
        c1, c2 = before["bilateral_contact"], after["bilateral_contact"]

        def rate(value):
            return "缺分母" if value is None else f"{value:.1%}"

        contact = f"{rate(c1['precision'])} / {rate(c1['recall'])} → {rate(c2['precision'])} / {rate(c2['recall'])}"
        phase.append(f"| {step} | " + " | ".join(errors + [contact]) + " |")
    d = end["1"]["bilateral_contact"]
    phase += ["", f"1 步验证有 {d['positives']} 个双指正例、{d['negatives']} 个负例。首触命中 {d['touch_hits']}/{d['touch']}，"
              f"脱离命中 {d['leave_hits']}/{d['leave']}。这部分是 WM 的训练分布诊断。", "",
              "| 物理扰动相位 | 1 步方向一致率 / 增益 | 4 步方向一致率 / 增益 |",
              "|---|---:|---:|"]
    for name, phase_name in (("approach", "接近"), ("closing", "闭爪"), ("lift", "抬升"), ("carry", "携带")):
        data = end.get("paired_response", {}).get(name, {})
        values = [f"{data[k]['sign_rate']:.1%} / {data[k]['gain']:.2f}" if k in data else "缺样本"
                  for k in ("1", "4")]
        phase.append(f"| {phase_name} | " + " | ".join(values) + " |")
    return phase


def evaluation(root, policy, group):
    data = read(root / "paired" / f"{policy}.{group}.assisted.json")
    if not data["assist_hold"] or len(data["episodes"]) != {"fixed": 20, "random": 40}[group]:
        raise ValueError(f"Unexpected assisted evaluation contract for {policy} {group}")
    return data


def totals(data):
    names = ("first_ball_bilateral", "first_ball_lifted", "hold_2s", "holds_5s", "carried_above_basket",
             "placements", "retained_placements", "successes", "falls")
    return {key: sum(row[key] for row in data["episodes"]) for key in names}


def selection(data):
    t = totals(data)
    return (t["successes"], t["retained_placements"], t["placements"], t["carried_above_basket"],
            t["holds_5s"], t["hold_2s"], t["first_ball_lifted"], -t["falls"], -data["tracking"]["tcp_rmse_m"])


def delta_norm(origin, model, prefix):
    return sum(float((origin[k] - model[k]).double().square().sum()) for k in origin if k.startswith(prefix)) ** .5


def training_updates(train):
    rows = (train / "progress.jsonl").read_text().splitlines()
    try:
        readings = [json.loads(line) for line in rows]
    except json.JSONDecodeError:
        # A live append may still be writing the last record.
        readings = [json.loads(line) for line in rows[:-1]]
    updates = [row for row in readings if row["phase"] == "joint_rl" and row["actor_optimizer_steps"]]
    if not updates or not all(np.isfinite(updates[0][key]) and updates[0][key] > 0 for key in HEAD_UPDATES):
        raise ValueError("No validated joint update for both heads")
    return readings, updates


def final_section(root, train):
    summary = read(train / "summary.json")
    timing = summary["timed_stages"]
    if summary["stop_reason"] != "time_budget" or timing["rl_s"] < timing["rl_budget_s"]:
        raise ValueError("Training did not complete the requested RL budget")
    origin = read_checkpoint(train / "wm_030min.pt")
    checkpoints = {minute: read_checkpoint(train / f"rl_{minute:03d}min.pt") for minute in (30, 60, 90)}
    steps = summary["learning_totals"]
    readings, actual_updates = training_updates(train)
    errors = torque_validation(root, checkpoints)
    candidates = {minute: evaluation(root, f"rl_{minute:03d}", "fixed") for minute in (15, 30, 45, 60, 75, 90)}
    best = max(candidates, key=lambda minute: selection(candidates[minute]))
    answer = ["", "## 90 分钟联合 RL", "",
              f"联合 RL 实际用时 {timing['rl_s'] / 60:.2f} 分钟。"
              f"共 {steps['actor_optimizer_steps']:,} 次 Actor 更新，累计 {steps['world_model_optimizer_steps']:,} 次 WM 更新，"
              f"{steps['critic_optimizer_steps']:,} 次 Critic 更新，{summary['cumulative_steps']:,} 个实际环境控制步。",
              "权重变化量从 WM 阶段末尾计算。前馈误差在固定监督验证集上计算，RL 奖励保持原定义。",
              "",
              "| RL 快照 | Encoder ΔL2 | Backbone ΔL2 | Action Head ΔL2 | Torque Head ΔL2 | 前馈监督 MSE |",
              "|---:|---:|---:|---:|---:|---:|"]
    for minute, data in checkpoints.items():
        values = [delta_norm(origin["teacher"], data["teacher"], prefix)
                  for prefix in ("encoder.", "trunk.", "action_head.", "torque_head.")]
        answer.append(f"| {minute} 分钟 | " + " | ".join(f"{x:.5f}" for x in values + [errors[minute]]) + " |")
    first, last = actual_updates[0], actual_updates[-1]
    answer += [
        "",
        "| 联合 RL 记录 | 首个更新块 | 末个更新块 |",
        "|---|---:|---:|",
    ]
    for label, key in (
        ("Action Head 梯度范数", "action_head_grad"), ("Torque Head 梯度范数", "torque_head_grad"),
        ("前馈饱和率", "torque_logit_saturation_rate"), ("WM loss", "model_loss"),
        ("Actor loss", "actor_loss"), ("Critic loss", "critic_loss"),
        ("实际每步奖励", "reward"), ("想象回报", "imagined_return"),
    ):
        answer.append(f"| {label} | {first[key]:.6g} | {last[key]:.6g} |")
    warmup = [row for row in readings if row["phase"] == "wm_warmup"]
    wm_start, wm_end = warmup[0]["model_loss"], warmup[-1]["model_loss"]
    answer += ["", f"独立预热第一个和最后一个记录块的 WM 训练损失为 {wm_start:.6g} 和 {wm_end:.6g}。"
               "前馈饱和率统计采样命令进入 tanh 饱和区或触及原前馈上限的比例。",
               "", "| WM 8 步验证 | 底盘位置 mm | TCP mm | 球位置 mm |",
               "|---|---:|---:|---:|"]
    for name, metrics in (("预热结束", read(train / "wm_stage.json")["validation"]),
                          ("RL 末次验证", summary["validation"])):
        errors = metrics["8"]["group_rmse"]
        values = [1000 * errors[key] for key in ("root_position", "tcp_position", "ball_position")]
        answer.append(f"| {name} | " + " | ".join(f"{value:.3f}" for value in values) + " |")
    answer += ["", "| 关节 | 首个 RL 块预测前馈 RMS N·m | 末个 RL 块预测前馈 RMS N·m |", "|---|---:|---:|"]
    for key in first:
        if key.startswith("predicted_feedforward_") and key.endswith("_rms_nm"):
            joint = key.removeprefix("predicted_feedforward_").removesuffix("_rms_nm")
            answer.append(f"| {joint} | {first[key]:.3f} | {last[key]:.3f} |")
    answer += ["", "## RL 快照的有辅助闭环结果", "",
               "| RL 快照 | 场景 | 首球双指 / 抬升 | 持球 2 秒 / 5 秒 | 到框 / 投放 / 留框 / 完整成功 | 跌倒 |",
               "|---:|---|---:|---:|---:|---:|"]
    for minute in checkpoints:
        for group, label in (("fixed", "固定 20"), ("random", "旧随机 40")):
            d = totals(evaluation(root, f"rl_{minute:03d}", group))
            answer.append(f"| {minute} 分钟 | {label} | {d['first_ball_bilateral']} / {d['first_ball_lifted']} | "
                          f"{d['hold_2s']} / {d['holds_5s']} | {d['carried_above_basket']} / {d['placements']} / "
                          f"{d['retained_placements']} / {d['successes']} | {d['falls']} |")
    answer += ["", "| 策略 | 场景 | 底盘 XY / Z cm | Yaw / Roll / Pitch ° | 轮心 / 转向抬轮 cm | 转向侧滑 RMS m/s | 臂角 ° | TCP cm |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
    for policy, name in (("historical", "#513"), ("c1", "C1"), ("supervised", "监督"),
                         ("rl_030", "RL 30"), ("rl_060", "RL 60"), ("rl_090", "RL 90")):
        for group, label in (("fixed", "固定 20"), ("random", "旧随机 40")):
            m = evaluation(root, policy, group)["tracking"]
            angle = [m[k] * 180 / np.pi for k in ("base_yaw_rmse_rad", "base_roll_rmse_rad", "base_pitch_rmse_rad")]
            lift = m["turn_wheel_lift_rmse_m"]
            lift_text = f"{100*lift:.2f}" if lift is not None else "缺样本"
            yaw, roll, pitch = angle
            answer.append(f"| {name} | {label} | {100*m['base_xy_rmse_m']:.2f} / {100*m['base_z_rmse_m']:.2f} | "
                          f"{yaw:.2f} / {roll:.2f} / {pitch:.2f} | {100*m['wheel_position_rmse_m']:.2f} / {lift_text} | "
                          f"{m['turn_ground_slip']['rms_m_s']:.3f} | {180*m['arm_rmse_rad']/np.pi:.2f} | {100*m['tcp_rmse_m']:.2f} |")
    answer += ["", f"按固定集的完整成功、留框、投放、到框、持球、抬升、跌倒和 TCP 误差顺序选出 RL {best} 分钟快照。"
               "随机集用于复核。完整回放的误差也会受到等待和掉球终止时间影响。", ""]
    for group, label in (("fixed", "固定集"), ("random", "旧随机集")):
        nominal = totals(evaluation(root, "c1", group))
        supervised = totals(evaluation(root, "supervised", group))
        final = totals(evaluation(root, "rl_090", group))
        answer.append(f"{label}的 C1、监督和最终 RL 首球抬升分别为 {nominal['first_ball_lifted']}、"
                      f"{supervised['first_ball_lifted']}、{final['first_ball_lifted']}，"
                      f"完整成功分别为 {nominal['successes']}、{supervised['successes']}、{final['successes']}。")
        before = evaluation(root, "supervised", group)["tracking"]
        after = evaluation(root, "rl_090", group)["tracking"]
        answer.append(f"{label}从监督到最终 RL 的底盘 XY RMSE 为 {100 * before['base_xy_rmse_m']:.2f} → "
                      f"{100 * after['base_xy_rmse_m']:.2f} cm，TCP RMSE 为 {100 * before['tcp_rmse_m']:.2f} → "
                      f"{100 * after['tcp_rmse_m']:.2f} cm。最终 RL 持球 5 秒、到框、留框分别记录 "
                      f"{final['holds_5s']}、{final['carried_above_basket']}、{final['retained_placements']} 次。")
    answer += ["", "结果来自单训练种子。监督与查表的对照可以检验学习式力矩能否复现基准。"
               "联合 RL 的变化同时包含两个 Head 和共享网络的更新。持球和投放结果按开启辅助的任务条件解读。", ""]
    return answer, train / f"rl_{best:03d}min.pt"


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--report", type=Path, default=Path("docs/M1_DUAL_HEAD_TRAINING_RESULTS.md"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    train = args.root / "train"
    sections = warmup_section(train)
    best = None
    if args.warmup_only:
        _, updates = training_updates(train)
        first = updates[0]
        action_grad, torque_grad, action_delta, torque_delta = (first[key] for key in HEAD_UPDATES)
        sections += ["", f"联合 RL 首个记录块执行 {first['actor_optimizer_steps']} 次 Actor 更新。"
                     f"Action 和 Torque Head 的梯度范数分别为 {action_grad:.6g}、{torque_grad:.6g}，"
                     f"权重变化范数分别为 {action_delta:.6g}、{torque_delta:.6g}。"]
    else:
        final, best = final_section(args.root, train)
        sections += final
    original = args.report.read_text()
    text = original[:original.index(MARKER if MARKER in original else RUN_COMMANDS)].rstrip()
    text = text.replace("联合 RL 阶段的指标将在对应快照完成后追加。", "")
    suffix = original[original.index(RUN_COMMANDS):]
    args.output.write_text(f"{text}\n\n" + "\n".join(sections).rstrip() + f"\n\n{suffix}")
    if best is not None:
        best_path = train / "best_task.pt"
        if not best_path.exists():
            os.link(best, best_path)
        elif not best_path.samefile(best):
            raise ValueError(f"Existing {best_path} differs from selected {best}")


if __name__ == "__main__":
    main()
