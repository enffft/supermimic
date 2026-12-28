# M1 CVAE Student 持球转向起步窗口续训

[多球阶段报告与采样窗复算](m1_cvae_student_multiball_report.md)

从 90 分钟 DAgger 完整存档恢复模型、优化器、物理状态、History、在线环、随机数与困难采样统计。每个池的 10% 名额优先采样参考第一组对角支撑前后 10 帧，要求真实 Task 已进入放置模式。总批与各池配额仍为 2048、614／410／1024，在线名额不足时先从在线环中其它有效窗口补足。沿用原动作和 latent 损失、冻结权重、RSI、参考时钟与夹爪协议。 [原诊断](m1_cvae_student_adaptive_dagger.md#目标切换与纠偏采样追查)

续训 30.02 分钟，更新 13,400 次，采集 27,443,200 条有效转移，Teacher 执行 0 步。三个池每批实际平均命中 66.4／42.3／109.0 条起步样本。1024 环境的 6 块完整恢复短测及 32 项回归通过。

续训后的冻结 Decoder 和 Jaw 与 90 分钟权重逐张量一致。Best 和 Final 的策略权重逐张量一致，来自同一个 120 分钟更新点。

![训练曲线](results/m1_cvae_student_turn_entry/training.png)

## 完整闭环与原实际状态对照

| 策略／条件 | 完整成功 | 投放 | 首球捕获 | 第二球捕获／投放 | TCP RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline90／normal | 1/20 | 2/50 | 11/20 | 0／0（共 15） | 96.7 mm |
| baseline90／light | 0/20 | 0/50 | 11/20 | 0／0（共 15） | 99.2 mm |
| baseline90／moderate | 2/20 | 4/50 | 13/20 | 0／0（共 15） | 91.5 mm |
| turn_final／normal | 4/20 | 4/50 | 20/20 | 0／0（共 15） | 57.7 mm |
| turn_final／light | 4/20 | 4/50 | 20/20 | 0／0（共 15） | 56.6 mm |
| turn_final／moderate | 4/20 | 4/50 | 20/20 | 0／0（共 15） | 56.6 mm |

| 固定专家验证 | 续训前／后腿 RMSE | 续训前／后 latent MSE |
| --- | ---: | ---: |
| all（13,612 条） | 0.00833／0.00698 rad | 0.001635／0.001430 |
| carry_turn_entry（130 条） | 0.00939／0.00996 rad | 0.003324／0.002881 |

| 同状态转向 | 原策略／续训后投放 | 前两秒航向 RMSE | 前两秒对角支撑 |
| --- | ---: | ---: | ---: |
| 730481 | 0／0 | 3.3°／3.3° | 20.0%／48.0% |
| 730578 | 1／0 | 3.8°／5.4° | 23.0%／21.0% |
| 730917 | 0／0 | 6.0°／5.8° | 6.0%／21.0% |

同状态续跑保留原 Student 快照的 History、动作、Gate、约束及球状态。现有接口未序列化原生 solver warmstart。固定正常及扰动评估均无接管。跟踪误差按有效执行段计算。

三种扰动条件下的四次完整成功都来自相同的四场单球任务。正常组的 15 场多球任务均抓起首球，最后全部在首球投放前因严重跟踪偏差终止。730481 同状态下的对角支撑增加，航向误差未降，投放仍为零。730578 在同状态对照中从能投首球退化为零投放。固定专家验证的起步窗口里，轮速目标 RMSE 从 0.151 降至 0.118 rad/s，腿部误差从 0.00939 增至 0.00996 rad。这次续训提高了抓取和整体跟踪精度，持球转向的动作精度与闭环恢复尚未达到多球任务要求。

![同状态转向](results/m1_cvae_student_turn_entry/same_state.png)

[训练详情](results/m1_cvae_student_turn_entry/training.json) · [全量闭环汇总](results/m1_cvae_student_turn_entry/evaluation.json) · [逐场结果](results/m1_cvae_student_turn_entry/per_scene.json) · [同状态对照](results/m1_cvae_student_turn_entry/same_state.json)

## 复现

- Final /home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_student_turn_entry_20261228_192440/train/final.pt
- 完整恢复点 /home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_student_turn_entry_20261228_192440/train/checkpoint_00014167/state.pt
- 布局 730200 的中度扰动回放 [Teacher](results/m1_cvae_student_turn_entry/teacher_episode_730200_moderate.mp4) · [120 分钟 Student](results/m1_cvae_student_turn_entry/turn_final_episode_730200_moderate.mp4)。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball/cvae_student_adaptive_20261228_162612
ref=logs/m1_multiball/cvae_teacher_transfer_20261228_104101
out=logs/m1_multiball/cvae_student_turn_entry_20261228_192440
assets=(--controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
        --clean "$ref/catalog" --teacher "$ref/rl/best/teacher.pt")
budget=$("$py" -c 'import sys, torch
s = torch.load(sys.argv[1], map_location="meta", weights_only=True, mmap=True)
print(s["elapsed_s"]/60 + 30)' "$base/online/checkpoint_00010817/state.pt")
"$py" -u scripts/m1_student_dagger.py train "${assets[@]}" \
  --per-count 32 --envs 1024 --dev-per-count 5 --pool "$base/normal" \
  --adaptive-normal "$base/normal/alignment" --adaptive-disturbed "$base/disturbed" \
  --batch 2048 --lr 0.0001 --collect-steps 8 --updates 4 --replay-capacity 131072 \
  --recent-fraction 0.5 --teacher-probability 0.2 --teacher-decay-steps 25000000 \
  --no-online-pool --turn-entry-fraction 0.10 --resume "$base/online/checkpoint_00010817" \
  --max-minutes "$budget" --eval-every-minutes "$budget" --checkpoint-every-minutes "$budget" \
  --output "$out/train"
"$py" -u scripts/m1_student_dagger.py assess "${assets[@]}" --batch 10 --videos \
  --student "baseline90=$base/online/final.pt" --student "turn_final=$out/train/final.pt" \
  --output "$out/evaluation"
```

本实验对比从同一来源演化的两个时间点，未运行等时长普通采样对照。

## 持球转向中后段复核

按原 90 分钟策略在 730481 的第 925 帧保存的同一快照对齐。续训策略前两秒在参考要求对角支撑的 80 帧里，有 40 帧组别匹配，原策略有 11 帧；接下来的两秒，续训策略只匹配 2 帧。续训策略在第 3–4 秒的平均航向速度为 −0.087 rad/s，同段参考为 −0.398 rad/s。对角支撑占比提高主要发生在起步，后续的对角交替仍会消失。

两场从原 90 分钟策略的同一持球快照分别起跑。以下接管只替换腿部目标，其余运动目标仍由 120 分钟 Student 输出，参考夹爪及原终止机制照常执行。每一步 Teacher 都按该分支的真实物理状态重新计算标签。到参考转向结束后，所有运动目标交还 Student。

| 介入区间 | 730481 投放 | 730917 投放 |
| --- | ---: | ---: |
| 120 分钟 Student | 0/2 | 0/3 |
| 转向前两秒 Teacher 腿部目标 | 1/2 | 1/3 |
| 从转向第二秒结束后替换腿部目标 | 1/2 | 0/3 |
| 整段 Teacher 腿部目标 | 1/2 | 1/3 |

从 120 分钟 Student 自己到达的转向入段状态再做对照，也得到相同的整段结果，两场均由零投放变为首球投放。两秒后接管仅在 730481 有效。起步和持续换腿需要一起验收；即使旋转通过，切回 Student 后下一颗球仍会遇到独立的跟踪或抓取问题。 [分段支撑、同状态接管与终止原始统计](results/m1_cvae_student_turn_entry/turn_followthrough.json)
