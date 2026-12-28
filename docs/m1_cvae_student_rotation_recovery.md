# M1 CVAE Student 步态失配采样与纠偏续训

2026-12-28。使用 120 分钟 Student 的完整训练状态，额外运行一次 20 分钟 DAgger。前 5 分钟用于核对数据和执行合同，通过后从该 checkpoint 继续剩余 15 分钟。单独评估固定 20 场和原有真实物理快照。 [上一轮持球旋转专项诊断](m1_cvae_student_rotation_diagnosis.md)

**局部步态有改善，完整任务退化。** 730481 从同一旧 Student 快照恢复后，连续对角交替从 0 次增至 2 次，但最终仍严重失跟。固定 20 场无扰动评测由 4/20 降到 3/20，首球抓取由 20/20 降到 11/20。两版均未在 15 场多球任务中投放首球。保留 120 分钟策略为当前基线，训练在本轮预算结束后停止。

## 步态事件和真实纠偏数据

1. **对齐参考接触边沿。** 按实际对角支撑掩码的变化定位各次摆动，覆盖起步和后续换腿。参考支撑段至少 9 帧，首尾各排除 3 帧，避免将抬腿、落地过渡误报为拖地。检测要求参考段内有转向，并且网络实际收到的指令满足 `|ωz| ≥ 0.10 rad/s`、平动速度小于 `0.05 m/s`。空爪、持球和两种方向统一处理。
2. **以动作差异确认失配。** 从同一 Student 物理状态复用 Teacher 标签。连续 3 帧满足全腿 RMSE ≥ 0.08 rad 且预定摆动腿 RMSE ≥ 0.10 rad，或者出现预定摆动两轮仍接地 / 实际落入反向对角组且摆动腿 RMSE ≥ 0.075 rad，记为一次事件。阈值参考既有 730481 诊断数据，空爪腿 RMSE 的 P90 约 0.075 rad，早期持球腿和摆动腿 RMSE 的 P75 约 0.119 rad。该布局仅用于阈值校准与评估。
3. **保留真实 Student 窗口。** 以确认帧为锚点，回标前 25 个控制步并继续标记后 100 步，50 Hz 下约为 `[-0.5 s, +2.0 s]`。用 Replay 的绝对序号和物理环境索引回标仍有效的样本，记录环境、回合和物理步号。环境重置和目标切换清空该行窗口。窗口仍属于在线 Student 数据。原 XY/Yaw/TCP 难度指标、失败 EMA、参考窗口采样和真实 RSI 继续生效。
4. **独立分支筛选可恢复轨迹。** 从训练布局上早期事件中选取候选，要求 XY ≤ 0.13 m、Yaw ≤ 0.21 rad、TCP ≤ 0.14 m。每 64 个更新块最多开 8 个并行物理分支，按空爪/持球、正/反向轮询。恢复物理状态、History、参考帧与 Gate、上一动作、控制量及抓持约束，并核对第一帧 Command 与 Posterior latent。原快照接口未序列化 MuJoCo solver warmstart。Teacher 用各分支当前真实状态重新推理，最多执行 125 步。只有无物理失败、出现至少 2 次有效对角交替、后段至少有 25 个有效转向步、角速度 RMSE ≤ 0.16 rad/s，且曾同时返回 XY < 0.09 m、Yaw < 0.12 rad、TCP < 0.10 m 的分支才入池。隔一帧保存一条标签。FK 只针对入队的少量候选计算目标轮高，接触掩码和 FK 均未加入部署观测。
5. **保持损失和执行合同。** 每批按正常专家、扰动专家、常规在线、失配窗口、Teacher 纠偏的顺序分配 614 / 410 / 512 / 256 / 256 条，专项不足由常规在线补齐。真实 Teacher 纠偏数据单独标记并抽样。训练只更新 Conditional Prior，损失仍为腿、轮、臂分组损失的均值加 `0.1 × latent MSE`。维持 790D Condition、64D latent、共享 Decoder、参考夹爪、PD、50 Hz 及原辅助抓持。

实现见 [步态事件和物理纠偏](../src/supermimic/sugarv2/student_gait_recovery.py)、[在线 DAgger 集成](../src/supermimic/sugarv2/student_dagger_train.py)、[同状态评估脚本](../scripts/compare_m1_gait_recovery.py)。

## 训练和采样结果

- 起始状态为第 14167 个更新块。恢复核对覆盖位置、速度、Gate、参考帧、控制量和历史；继续使用保存的 Replay、RSI、AdamW 和随机状态。5 分钟短测写出第 14632 块，继续到第 16321 块。Final 完整状态记录的累计训练时间比起点增加 **1201.10 秒**，完成训练输出时的汇总为 **1202.05 秒**，差额来自最后一个采集块与收尾计时。全程 1024 个环境，8 个采集步和 4 次梯度更新构成一个块，LR 为 `1e-4`。两阶段均通过冻结权重校验。新增 **17,645,568** 条有效在线转移，日志中的无效转移和主环境 Teacher 控制均为 **0**。短测和续训吞吐中位数分别为 **16,126**、**15,846** 条有效转移/秒。
- 共检测到 **40,881** 次失配事件，其中 **34,373** 次伴随物理接触失配。确认时绝对航向误差分箱为 **31,680 / 7,203 / 1,911 / 87**（≤5°、5–12°、12–20°、>20°）。**77.5%** 的事件在 5° 以内发现。按空爪正向、空爪反向、持球正向、持球反向分布为 **8,250 / 7,262 / 11,801 / 13,568**。这些是事件次数；同一回合可有多个事件。
- Teacher 在受限候选中恢复 **213/272（78.3%）**，四类分别为 **44/68、51/68、58/68、60/68**。短测为 **47/56**。累计新增 **13,419** 条真实纠偏标签，四类分别为 **2,782 / 3,203 / 3,654 / 3,780**，覆盖 **100** 个训练布局，成功分支的起始球序为 **108 / 68 / 27 / 10**。分支采集共 **25.6 秒**。恢复率只适用于通过候选门槛的状态。 [Teacher 纠偏明细](results/m1_cvae_student_rotation_recovery/teacher_recovery_cases.json)
- **8,452/8,616** 次更新实际达到 `614/410/512/256/256`。首次分支数据入池前的 164 次为 `614/410/768/256/0`。全程平均实际配额 **614 / 410 / 516.9 / 256 / 251.1**。
- 固定正常专家验证样本为 13,612 条。起始、短测和 Final 的确定性 Latent MSE 为 **0.001430 / 0.001214 / 0.000977**，腿部目标 RMSE 为 **0.00698 / 0.00659 / 0.00594 rad**。短测时固定场景首球抓取明显下滑。无扰动由 **20/20** 降到 **5/20**，中度扰动降到 **10/20**。短测的物理采集、标签、损失和保存检查通过，继续使用同一个 20 分钟预算观察后续闭环表现。 [训练统计和分组损失](results/m1_cvae_student_rotation_recovery/training.json)

![训练损失、样本配额和采集吞吐](results/m1_cvae_student_rotation_recovery/training.png)

## 固定 20 场完整闭环

同一组验证布局，每种球数 5 场。所有策略使用相同评估批量（10）、参考夹爪与辅助抓持，全程无接管。单球和多球分别统计，避免用单球完成率掩盖多球停滞。

| 条件与策略 | 完整任务 /20 | 首球抓取 /20 | 首球抬升 /20 | 首球投放 /20 | 多球首投 /15 | 第二球抓取 /15 | 总投放 /50 | 多球完整 /15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 无扰动 · 120 分钟 Student | 4 | 20 | 20 | 4 | 0 | 0 | 4 | 0 |
| 无扰动 · 新 Best/Final | 3 | 11 | 11 | 3 | 0 | 0 | 3 | 0 |
| 轻度 · 120 分钟 Student | 4 | 20 | 20 | 4 | 0 | 0 | 4 | 0 |
| 轻度 · 新 Best/Final | 2 | 16 | 16 | 2 | 0 | 0 | 2 | 0 |
| 中度 · 120 分钟 Student | 4 | 20 | 20 | 4 | 0 | 0 | 4 | 0 |
| 中度 · 新 Best/Final | 3 | 16 | 16 | 3 | 0 | 0 | 3 | 0 |
| Teacher · 三种条件各自 | 20 | 20 | 20 | 20 | 15 | 15 | 50 | 15 |
| Teacher 原始 Prior · 三种条件各自 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

无扰动场景平均跟踪误差（底盘 XY、Yaw、TCP）从 **0.0241 m / 0.1105 rad / 0.0577 m** 变化到 **0.0376 m / 0.0922 rad / 0.0651 m**。整场误差受访问阶段和终止时刻影响，需与同快照的等阶段统计一起读。训练内开发评估一次并行 20 场；使用相同布局时，新权重在其中两场无扰动多球任务实现首投（730481、730821），在 10 场一批的正式评估中两场均未实现首投。不同并行批量下结果存在差异，原因未独立控制。完整任务表采用相同正式批量下的新旧结果。 [逐场记录](results/m1_cvae_student_rotation_recovery/per_scene.json) · [完整评测统计](results/m1_cvae_student_rotation_recovery/evaluation.json)

## 同状态旋转对比

四个持球验证布局从 120 分钟 Student 原始访问的 C 快照恢复。两个空爪布局是训练集对照，两版从相同出生状态自主到达旋转窗口。沿用参考速度曲线，显著旋转区间的平均角速度指令绝对值约 0.33–0.35 rad/s。各 C 对照核对了恢复状态，首帧轮接触与快照一致。

每格为旧 → 新。全窗取已执行的有效旋转步，最多 6 秒，提前终止时按实际时长统计。最大抬升是四轮中的最大实测轮缘净空，逐腿结果见原始数据。交替要求每个对角支撑持续至少 3 个控制步，相邻有效支撑组之间超过 45 步会截断连续计数。

| 布局与旋转 | 全窗时长 s | 交替次数 | 对角支撑率 | 最大抬升 mm | 腿目标对 Teacher RMSE rad | Yaw 速度 RMSE rad/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 730481 持球反向 | 4.52 → 5.90 | 0 → 2 | 16% → 26% | 14.7 → 15.6 | 0.090 → 0.103 | 0.238 → 0.184 |
| 730578 持球反向 | 3.82 → 5.22 | 0 → 2 | 6% → 18% | 10.1 → 18.7 | 0.094 → 0.079 | 0.266 → 0.216 |
| 730917 持球反向 | 3.90 → 5.36 | 0 → 2 | 4% → 19% | 7.4 → 14.6 | 0.089 → 0.077 | 0.267 → 0.214 |
| 730200 持球正向 | 4.46 → 4.46 | 0 → 0 | 7% → 5% | 20.0 → 10.1 | 0.106 → 0.113 | 0.224 → 0.216 |
| 730204 空爪反向 | 3.92 → 4.70 | 0 → 2 | 9% → 25% | 5.7 → 18.7 | 0.123 → 0.083 | 0.278 → 0.128 |
| 730755 空爪正向 | 4.32 → 4.70 | 0 → 6 | 1% → 31% | 1.5 → 13.8 | 0.090 → 0.110 | 0.233 → 0.085 |

| 布局 | 前 2 秒交替 | 前 2 秒对角率 | 前 2 秒 Yaw 速度 RMSE | 后段交替 | 后段对角率 | 后段 Yaw 速度 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 730481 | 0 → 0 | 37% → 41% | 0.058 → 0.091 | 0 → 2 | 0% → 18% | 0.314 → 0.217 |
| 730578 | 0 → 2 | 12% → 30% | 0.092 → 0.106 | 0 → 0 | 0% → 11% | 0.373 → 0.262 |
| 730917 | 0 → 2 | 8% → 34% | 0.095 → 0.097 | 0 → 0 | 0% → 10% | 0.370 → 0.259 |
| 730200 | 0 → 0 | 15% → 11% | 0.068 → 0.062 | 0 → 0 | 0% → 1% | 0.295 → 0.285 |
| 730204 | 0 → 2 | 17% → 42% | 0.140 → 0.080 | 0 → 0 | 0% → 12% | 0.370 → 0.154 |
| 730755 | 0 → 3 | 3% → 43% | 0.107 → 0.072 | 0 → 2 | 0% → 21% | 0.302 → 0.093 |

前后段各自计数，跨越 2 秒边界的交替会计入全窗。四个持球 C 对照的新版均仍触发严重跟踪终止。两个空爪训练布局新版均走完测试转向窗，730755 在后段仍能换腿。 [分段统计及逐腿抬升](results/m1_cvae_student_rotation_recovery/rotation_comparison.json)

![730481 同状态下的 Yaw 速度和四轮支撑](results/m1_cvae_student_rotation_recovery/contact_comparison_730481.png)

[730481 持球旋转视频，参考与新策略同步回放](results/m1_cvae_student_rotation_recovery/gait_recovery_730481.mp4)

## 判断

- **已验证。** 新检测能在大航向偏差之前识别摆腿误差，且训练池里的部分真实偏离状态可由 Teacher 恢复。此次续训在 730481 带来两次后段交替，在 730578、730917 带来两次早期交替。两个空爪训练布局改善更明显。730200 在旧 Student 自身的访问状态上仍无法建立交替。
- **已验证。** 当前改善没有转化为多球任务完成。最终所有持球 C 都严重失跟，固定 20 场的抓取和完成率也下降。采集阶段被接受的 Teacher 轨迹有 7,431 条来自持球对准、5,507 条来自转向、478 条来自接近、3 条来自运输。专项数据已经覆盖了持球对准，分布集中于转向。
- **尚待验证。** 本轮同时引入了事件窗口和 Teacher 纠偏池，且常规在线份额从 1,024 条降到 512 条。还无法分辨哪项改变使新策略在局部获得更多换腿，以及首球抓取变差是否由这种数据配比导致。持球动作误差在同状态对照中有升有降，继续增加现有专项采样权重的收益缺乏证据。

## 复现命令

以下从仓库根目录执行。用新目录重跑实验。 `--max-minutes` 是累计训练时间，按原状态的时间戳计算。表征和物理合同核对、评估及 checkpoint 写入在训练预算外计时。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
ref="$base/cvae_teacher_transfer_20261228_104101"
pool="$base/cvae_student_adaptive_20261228_162612"
old="$base/cvae_student_turn_entry_20261228_192440"
state="$old/train/checkpoint_00014167/state.pt"
run="$base/cvae_student_gait_recovery_repro"

assets=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt"
  --clean "$ref/catalog" --teacher "$ref/rl/best/teacher.pt")
train=("${assets[@]}" --envs 1024 --per-count 32 --dev-per-count 5
  --pool "$pool/normal" --adaptive-normal "$pool/normal/alignment"
  --adaptive-disturbed "$pool/disturbed" --batch 2048 --lr 0.0001
  --collect-steps 8 --updates 4 --replay-capacity 131072 --recent-fraction 0.5
  --teacher-probability 0.2 --teacher-decay-steps 25000000
  --no-online-pool --gait-recovery)
budget() {
  "$py" -c 'import sys, torch
s = torch.load(sys.argv[1], map_location="meta", mmap=True, weights_only=True)
print(s["elapsed_s"] / 60 + float(sys.argv[2]))' "$state" "$1"
}

stop=$(budget 5)
"$py" -u scripts/m1_student_dagger.py train "${train[@]}" --resume "$state" \
  --max-minutes "$stop" --eval-every-minutes "$stop" \
  --checkpoint-every-minutes "$stop" --output "$run/smoke"

# 确认 smoke 的 frozen_verified、迁移核验、分池配额与纠偏分支后恢复。
stop=$(budget 20)
"$py" -u scripts/m1_student_dagger.py train "${train[@]}" --resume "$run/smoke/latest" \
  --max-minutes "$stop" --eval-every-minutes "$stop" \
  --checkpoint-every-minutes "$stop" --output "$run/train"

# 对已完成的实际运行，也可以将 run 指向下方资产表中的目录。
compare=(--student "baseline120=$old/train/final.pt" --student "gait_final=$run/train/final.pt")
if [[ -f "$run/train/best.pt" && "$(readlink -f "$run/train/best_state")" != "$(readlink -f "$run/train/latest")" ]]; then
  compare+=(--student "gait_best=$run/train/best.pt")
fi
"$py" -u scripts/m1_student_dagger.py assess "${assets[@]}" --batch 10 --videos \
  "${compare[@]}" --output "$run/evaluation_repro"
"$py" -u scripts/compare_m1_gait_recovery.py "${assets[@]}" \
  --baseline "$old/train/final.pt" --candidate "$run/train/final.pt" \
  --snapshots docs/results/m1_cvae_student_rotation_diagnosis/physical_snapshots.pt \
  --output "$run/rotation_repro" --video
```

## Checkpoint 和原始结果路径

运行目录为 `logs/m1_multiball/cvae_student_gait_recovery_20261228_214449/`。

| 资产 | 运行目录内路径 |
|---|---|
| 5 分钟短测完整状态 | `smoke/checkpoint_00014632/state.pt` |
| Best 策略 | `train/best.pt` |
| Final 策略 | `train/final.pt` |
| Best 和 Final 完整状态 | `train/checkpoint_00016321/state.pt` |
| 逐更新块日志 | `smoke/training.jsonl`、`train/training.jsonl` |
| Teacher 分支原始日志 | `smoke/teacher_gait_recovery.jsonl`、`train/teacher_gait_recovery.jsonl` |
| 固定任务逐场结果 | `evaluation/<policy>/<condition>/results.json` |
| 同状态旋转逐帧轨迹 | `rotation/paired/*.npz`、`rotation/birth/*.npz` |

Best 按开发评估集的完整任务数、投放数、扰动恢复表现，再按固定数据损失排序。Final 排名高于 5 分钟短测 checkpoint，两份导出权重逐张量一致。原 120 分钟 checkpoint 作为独立比较基线。

验证运行通过 `test_m1_student_dagger.py`、`test_m1_cvae_command_latent.py`、`test_m1_tracking_validity.py` 共 34 项测试，覆盖窗口跨环形覆盖追溯、回合边界及抽样来源约束。
