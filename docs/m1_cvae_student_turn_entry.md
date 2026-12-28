# M1 CVAE Student 持球转向起步窗口续训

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
- 布局 730200 的中度扰动视频保存在实验目录的 evaluation/teacher/replay_moderate 和 evaluation/turn_final/replay_moderate。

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
