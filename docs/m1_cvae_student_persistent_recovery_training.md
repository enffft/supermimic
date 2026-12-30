# CoMotive M1 持久化 Recovery Replay 与动态 RSI 联合训练

正式训练从 30856 到 33662，共 1,800.14 秒。八个固定难例在三个正式评测点分别通过 2、2、1 个，8599 三次均通过。本轮无扰动 Best 为 32728，投放 17/50、完整任务 6/20。Final 投放 7/50、完整任务 5/20。30499 历史基线为 23/50、7/20。

## 实现与数据来源

训练从第 30499 块完整恢复 Conditional Prior、AdamW、原在线 Replay、随机状态和活动环境。51162 仅提供由 Teacher 验证过的 Failure RSI 物理资产。导入时为当前运行分配 Failure RSI ID，保留来源 ID 与历史统计，当前练习计数从零开始。恢复合同仍比较完整的 Teacher、参考、固定专家、物理池与训练参数，只接受显式导入的动态 RSI、既有 Anchor 引用和持久化 Recovery Replay。Anchor 继续指向从 30499 冻结的原文件，数据 SHA-256 为 `547655f11aca17c498d8341de429508c61a76c2b8a0ba96332ba6394226cc050`。网络、PD、Motor23、50 Hz、夹爪、抓持与动作加 0.1 latent 监督沿用原合同。 [动态 RSI 训练报告](m1_cvae_student_dynamic_rsi_training.md) · [局部诊断](m1_cvae_student_local_learning_diagnosis.md)

Teacher 的原独立分支仍用 8 路、125 步、每 64 块验证真实困难快照。通过后以实际入池的 Failure RSI ID 关联案例，并以张量相等核对案例原始快照。近似去重得到的 ID 只有原始物理状态完全一致时才能用于该轨迹。训练时每 256 块最多取一个本轮 Teacher 分支验证通过的旋转候选，重新独立回放至该参考旋转结束，最多 300 步。Student 访问行需要在相应物理快照通过独立 Teacher 接管验证。监督目标均来自 Teacher。候选没有完整 Teacher 窗口或未建立首摆时不进入案例池。普通步态分支和 Failure RSI 的采集继续工作。 [案例存储](../src/supermimic/sugarv2/student_recovery_replay.py) · [闭环采集与复测](../scripts/m1_student_recovery_cases.py)

独立案例库容量 128，每案例至多 768 行，同时学习 8 个 Active 案例。普通 Replay 写入和 RSI 快照淘汰均不覆盖案例经验。容量满时先替换未练习的 Pending 案例，优先从库存较多的球序和方向中轮转，再考虑非固定面板的 Mastered。Active、固定面板和已复测仍失败的 Pending 保留。连续两次 10 分钟边界真实物理回放通过后晋级 Mastered。通过要求覆盖完整对应旋转窗口、正常首摆、至少两次对角交替、角速度 RMSE ≤0.16 rad/s。Mastered 后续复测失败可重新进入 Active。固定八例及四个对照始终复测，Student 回放只执行自己的动作。快照使用原恢复接口，首帧 Teacher 标签逐项校验。MuJoCo solver warmstart 的既有恢复限制仍适用。

每个 2,048 行训练批使用 **614 正常专家／410 扰动专家／384 普通在线／256 步态窗口／256 持久化纠偏／128 Anchor**。有 Mastered 时纠偏分为 224 Active、32 Mastered，其余情况下 Active 使用全部 256 行。各组内均衡案例，每例按来源等分，缺少来源时由已验证来源补齐。有首摆标记时预留约 30% 的抽样机会，剩余样本从该来源全窗口抽取。每次成功完成优化后才累计案例、来源、首摆和唯一行的真实暴露量。 [六源批混合](../src/supermimic/sugarv2/student_gait_recovery.py) · [优化与状态保存](../src/supermimic/sugarv2/student_dagger_train.py)

## 初始固定状态

95 个训练来源的新候选完成双策略筛选，其中 46 个满足 Teacher 通过且 30499 失败。最终从中选择四个同时具备至少 12 条经独立回放判定可恢复的 Student 访问行的候选，另复核前次四个已诊断案例。初始八例共 2,339 条监督行，包括 1,805 条 Teacher 实际轨迹行与 534 条 Student 实际访问行。新四例均为反向旋转，正向样本来自已诊断组，分组结果应连同这个差异阅读。未重点拟合的训练难例 67191、8598 和正常对照 279435、910182 均从持久化案例采集中排除。验证布局 730481、730578、730744 仅用于最终只读回放。 [筛选和种子资产校验](results/m1_cvae_student_persistent_recovery_training/assets_manifest.json)

| Failure RSI 来源 ID | 训练布局 | 球序 | 阶段 | 方向 | Teacher／Student 行 | 30499 失败方式 |
| ---: | ---: | ---: | --- | --- | ---: | --- |
| 127751 | 730900 | 1 | 持球对准 | 反向 | 189／14 | 提前失跟 |
| 8599 | 730469 | 2 | 首投后再次接近 | 正向 | 228／113 | 到末帧，未通过转向判据 |
| 576684 | 730887 | 3 | 接近转向 | 反向 | 206／16 | 提前失跟 |
| 55082 | 730614 | 4 | 接近转向 | 正向 | 291／45 | 提前失跟 |
| 91397 | 730994 | 3 | 接近转向 | 反向 | 152／86 | 到末帧，未通过转向判据 |
| 346233 | 730669 | 1 | 转向 | 反向 | 288／232 | 到末帧，未通过转向判据 |
| 582753 | 730549 | 2 | 持球对准 | 反向 | 165／12 | 提前失跟 |
| 643327 | 730050 | 3 | 持球对准 | 反向 | 286／16 | 提前失跟 |

## 技术验收

5 项新增用例覆盖 Failure RSI 精确关联、旧在线环形覆盖后的案例保留、完整六源配额、有效监督的来源检查、有界存储、掌握后保留、验证隔离、已验证物理资产迁移，以及续跑后的采样与计数一致性。相关 pytest 共 **48 项通过**。

从 30499 恢复后，技术训练至 30856，新增 **240.42 秒**，共 **1,428 次更新**和 **2,924,544 次有效物理转移**。无无效转移或数值故障。每次更新实际使用完整六源配额。固定八例各获得 45,696 次监督抽样，其中 Teacher 和 Student 来源各 22,848 次。固定 Anchor 贡献 182,784 条抽样，原 126,762 条冻结行与 30499 的 Teacher 标签逐张量一致。起点物理现场逐张量匹配。旧 Failure RSI 库存 1,217 个全部导入，短测结束后库存为 1,232 个。

四类实际起点依次为 856／930／259／676。动态 Visited 259 次、Failure 675 次已完成 Teacher 首帧标签核对。停止时另有一条刚从 Failure RSI 恢复的环境尚未执行首帧标签查询，随 checkpoint 保存。重复抽到 Failure RSI 状态 215 次。旧 Teacher 分支 48 个候选通过 36 个，额外完整回放的候选因当前 Student 也已通过而未进入持久化案例库。有效吞吐中位数约 13,513 步/秒，进程峰值 RSS 约 9.92 GiB，CUDA 张量分配峰值 88.6 MiB。峰值 RSS 较上一轮技术训练的约 8.57 GiB 增加。训练过程中未发现资源错误。 [正式与技术验收审计](results/m1_cvae_student_persistent_recovery_training/audit.json.gz)

## 正式训练

从第 30856 块额外训练 **1,800.14 秒**，完成 **11,224 次更新**及 **22,986,752 次有效物理转移**。无效物理转移 0 次，数值异常 0 次。正式训练有效吞吐中位数 13,703 步/秒，进程峰值 RSS 10.71 GiB。
四类实际起点（完整任务／Teacher Reference／Visited／Failure）为 5,732（29.98%）／6,678（34.92%）／1,935（10.12%）／4,777（24.98%）。Failure RSI 重复初始化 3,926 次。Teacher 普通分支通过 239/344 个候选。
正式库存从 8 个案例增长到 14 个，其中 1 个 Mastered、8 个 Active。正式阶段独立复核了 8 个新旋转，6 个加入案例库。训练、候选和固定面板均使用训练布局，训练验证布局交集为空。结束时动态 Visited 与 Failure 库存分别为 2,815 和 1,381。正式段核对了 6,712 次动态启动的 Teacher 首帧标签。11,224 个批次均使用完整配额，累计持久化 Replay 抽样 2,873,344 条、Anchor 抽样 1,436,672 条。

短测结束与正式开始的案例及抽样器、RSI、Anchor、在线 Replay、Teacher 分支、Student、优化器和物理现场逐项比对通过。 [原始审计](results/m1_cvae_student_persistent_recovery_training/audit.json.gz)

![固定案例恢复与监督暴露量、验证投放、Anchor 误差](results/m1_cvae_student_persistent_recovery_training/progress.png)

## 固定困难案例闭环

角速度统计只汇报覆盖完整参考窗的案例，括号内为完整窗样本数。提前终止、首摆失败和未达判据均计入固定八例失败数。

| Checkpoint | 成功／8 | 诊断组／4 | 新案例／4 | 首摆／8 | 平均交替 | 完整窗 Yaw RMSE（rad/s） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30499 历史 | 0 | 0 | 0 | 0 | 2.25 | 0.142（3） |
| 30856（正式起点） | 1 | 1 | 0 | 1 | 1.88 | 0.094（2） |
| 31799（+10 min） | 2 | 1 | 1 | 3 | 2.25 | 0.140（4） |
| 32728（+20 min） | 2 | 1 | 1 | 3 | 1.62 | 0.072（2） |
| 33662（+30 min） | 1 | 1 | 0 | 3 | 0.88 | 0.037（1） |

下表抽样量仅计入正式段实际完成优化的批次。独立复测成功以“通过”标记，三阶段顺序为 +10／+20／+30 分钟。Failure RSI 单独列当前正式期间启动次数。 [全部 14 个案例实际暴露量](results/m1_cvae_student_persistent_recovery_training/case_exposure.json)

| 来源 ID | 本轮 Failure RSI ID | 正式监督抽取 | Teacher／Student | 首摆抽取 | 唯一行 | 含该例的更新 | RSI 启动 | 固定回放 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 127751 | 0 | 344,224 | 172,112／172,112 | 215,106 | 203 | 11,224 | 6 | 失败／失败／失败 |
| 8599 | 1 | 359,168 | 179,584／179,584 | 139,045 | 341 | 11,224 | 1 | 通过／通过／通过 |
| 576684 | 2 | 344,224 | 172,112／172,112 | 209,505 | 222 | 11,224 | 4 | 失败／失败／失败 |
| 55082 | 3 | 344,224 | 172,112／172,112 | 172,864 | 336 | 11,224 | 1 | 失败／失败／失败 |
| 91397 | 4 | 344,224 | 172,112／172,112 | 161,373 | 238 | 11,224 | 1 | 失败／通过／失败 |
| 346233 | 5 | 344,224 | 172,112／172,112 | 129,341 | 520 | 11,224 | 7 | 失败／失败／失败 |
| 582753 | 6 | 344,224 | 172,112／172,112 | 203,597 | 177 | 11,224 | 2 | 失败／失败／失败 |
| 643327 | 7 | 344,224 | 172,112／172,112 | 199,702 | 302 | 11,224 | 3 | 通过／失败／失败 |

## 已有能力与完整任务

旋转对照两组各两例。表格依次列出完整旋转通过数、同时满足首摆的通过数。

| Checkpoint | 正常对照（完整／含首摆） | 未重点拟合（完整／含首摆） | Anchor 腿 RMSE | Anchor 轮速 RMSE | Anchor 臂 RMSE | Anchor Latent MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30499 历史 | 2／2 | 0／0 | 0.06178 | 0.68229 | 0.02318 | 0.07572 |
| 30856（正式起点） | 1／1 | 0／0 | 0.05971 | 0.66458 | 0.02070 | 0.07203 |
| 31799（+10 min） | 2／1 | 0／0 | 0.05663 | 0.63328 | 0.01970 | 0.06497 |
| 32728（+20 min） | 2／2 | 1／0 | 0.05639 | 0.62225 | 0.01952 | 0.06511 |
| 33662（+30 min） | 1／1 | 0／0 | 0.05514 | 0.60949 | 0.01909 | 0.06101 |

固定 20 场验证均从完整任务起点启动，无 RSI 或 Teacher 接管。表中为无扰动验证。Best 按历次实验的无扰动加中度扰动评分选择。

| Checkpoint | 首球抓取／20 | 首球投放／20 | 次球投放／15 | 第三球／10 | 第四球／5 | 总投放／50 | 完整任务／20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30499 历史 | 19 | 18 | 3 | 2 | 0 | 23 | 7 |
| 30856（正式起点） | 18 | 6 | 0 | 0 | 0 | 6 | 4 |
| 31799（+10 min） | 19 | 9 | 0 | 0 | 0 | 9 | 4 |
| 32728（+20 min） Best | 20 | 16 | 1 | 0 | 0 | 17 | 6 |
| 33662（+30 min） Final | 20 | 7 | 0 | 0 | 0 | 7 | 5 |

第三次旋转的历史验证快照同状态回放如下。表中使用旋转前的快照，数值为有效对角交替次数／已观测窗口的角速度 RMSE（rad/s）／四轮中最大离地高度（mm）。提前失跟的窗口更短，各策略完整时钟和首摆快照结果见原始记录。 [成对回放](results/m1_cvae_student_persistent_recovery_training/paired_rotation.json)

| 验证布局 | Teacher | 30499 | Best | Final |
| --- | ---: | ---: | ---: | ---: |
| 730481 | 10／0.021／57 | 0／0.249／0 | 0／0.247／0 | 0／0.238／2 |
| 730578 | 6／0.018／58 | 0／0.208／0 | 1／0.164／9 | 2／0.081／14 |
| 730744 | 7／0.030／57 | 7／0.064／23 | 6／0.051／37 | 0／0.227／4 |

730481 在 Best 和 Final 均未建立有效对角交替。730578 的 Final 从 0 增至 2 次，四轮同时接地从 95% 降至 74%，仍弱于 Teacher。730744 的 Best 接近历史交替次数，Final 回到 0 次且四轮接地占 85%。这些局部快照回放与完整任务的第二球投放分别衡量。

### 难例视频

- 643327，训练布局 730050。30499 在 2.08 秒失跟并终止，+10 分钟策略恢复首摆、完成原旋转窗并实现 8 次交替。本例在后两次评测中失去恢复能力。 [并排视频](results/m1_cvae_student_persistent_recovery_training/rotation_improved.mp4) · [视频指标](results/m1_cvae_student_persistent_recovery_training/rotation_improved.json)
- 127751，训练布局 730900。30499 与 Final 从相同快照出发均在建立对角交替前失跟。 [并排视频](results/m1_cvae_student_persistent_recovery_training/rotation_failure.mp4) · [视频指标](results/m1_cvae_student_persistent_recovery_training/rotation_failure.json)

## Checkpoint

| 产物 | 运行根目录内路径 |
| --- | --- |
| 技术短测停止点 | `smoke/checkpoint_00030856/state.pt` |
| 31799（+10 min） | `train/checkpoint_00031799/state.pt` |
| 32728（+20 min） | `train/checkpoint_00032728/state.pt` |
| 33662（+30 min） | `train/checkpoint_00033662/state.pt` |
| Best | `train/best.pt`，完整状态 `train/checkpoint_00032728/state.pt` |
| Final | `train/final.pt`，完整状态 `train/checkpoint_00033662/state.pt` |

运行根目录为 `/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_student_persistent_recovery_20261230_1030`。Best 和 Final 分别导出。


Best（32728）完整状态为 `/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_student_persistent_recovery_20261230_1030/train/checkpoint_00032728/state.pt`。

Final（33662）完整状态为 `/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_student_persistent_recovery_20261230_1030/train/checkpoint_00033662/state.pt`。

## 结果判断

- **集中监督恢复了一个能稳定复现的困难旋转。** 8599 在 +10、+20、+30 分钟均通过，成为 Mastered。新例 643327、91397 分别在 +10、+20 分钟通过，Final 再次失败。固定八例最多同时通过 2/8，Final 通过 1/8。两组各有暂时改善，稳定通过来自已诊断组。
- **剩余难例已经获得足够比较的抽样预算。** 初始案例在正式段各获得 344,224–359,168 次监督抽样，高于上次固定局部拟合的 256,000 次／例。训练数据分布同时包含另外五种来源，每个案例在单批中的占比与局部实验不同。当前结果支持优先检查多源梯度和固定难例拟合误差，现有实验没有隔离梯度冲突、轨迹覆盖和策略进入分布各自的贡献。
- **晋级、经验保留和新案例补位均在真实优化中执行。** +20 分钟后，8599 保留原快照和两种监督轨迹，进入共享的 32 行 Mastered 配额。当时只有一个 Mastered，因此其实际配额仍为每批 32 行。143495 补入 Active，之后每批获得 28 行，合计 104,608 次监督抽样。其 Final 回放形成两次有效交替，未达到完整掌握判据。
- **固定验证仍低于 30499。** 本轮 Best 17/50 投放、6/20 完整任务，Final 7/50、5/20。Best 的第二球投放 1/15，Final 为 0/15。两个正常对照在 Best 为 2/2，Final 为 1/2。同期 Anchor 腿 RMSE 从 0.06178 降至 0.05514，闭环对照显示历史能力只得到部分保持。第三球和第四球在正式段固定验证中都未成功投放。

本轮止于 30 分钟正式训练和复测。后续实验优先区分六源联合优化中的梯度干扰、固定病例的拟合程度，以及恢复能力向实际任务状态的迁移。

## 复现命令

在实验主机的仓库根目录执行。复现使用新的 `run` 路径。每个 `--max-minutes` 传入 checkpoint 已累计秒数加上本段预算。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
ref="$base/cvae_teacher_transfer_20261228_104101"
pool="$base/cvae_student_adaptive_20261228_162612"
origin="$base/cvae_student_gait_recovery_20261229_000000/train/checkpoint_00030499/state.pt"
failure="$base/cvae_student_dynamic_rsi_training_20261229_201603/restart_20261230_000000/train/checkpoint_00051162/state.pt"
anchor="$base/cvae_student_dynamic_rsi_anchor_20261229_194124/smoke/anchor_manifest.json"
diagnosis="$base/cvae_student_local_learning_20261230_092618"
run="$base/cvae_student_persistent_recovery_repro"
assets=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt" --clean "$ref/catalog"
        --teacher "$ref/rl/best/teacher.pt")
opts=("${assets[@]}" --envs 1024 --per-count 32 --dev-per-count 5 --batch 2048
  --pool "$pool/normal" --adaptive-normal "$pool/normal/alignment" --adaptive-disturbed "$pool/disturbed"
  --lr 1e-4 --collect-steps 8 --updates 4 --replay-capacity 131072 --recent-fraction 0.5
  --teacher-probability 0.2 --teacher-decay-steps 25000000 --no-online-pool
  --gait-recovery --gait-coverage --student-rsi --anchor-fraction 0.0625 --eval-env-batch 10
  --persistent-recovery --eval-every-minutes 10 --checkpoint-every-minutes 10 --interval-from-resume)
budget() {
  "$py" -c 'import sys, torch
s = torch.load(sys.argv[1], map_location="meta", mmap=True, weights_only=True)
print((s["elapsed_s"] + float(sys.argv[2])) / 60)' "$1" "$2"
}
"$py" -u scripts/prepare_m1_recovery_replay.py "${assets[@]}" --historical "$origin" \
  --failure "$failure" --anchor "$anchor" --diagnosis "$diagnosis" --output "$run/assets"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$origin" \
  --recovery-assets "$run/assets/assets.pt" --restart-interval-clock \
  --max-minutes "$(budget "$origin" 240)" --output "$run/smoke"
"$py" scripts/audit_m1_persistent_recovery.py --smoke "$run/smoke" --output "$run/smoke_audit.json"
start="$run/smoke/latest/state.pt"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$start" --restart-interval-clock \
  --max-minutes "$(budget "$start" 1800)" --output "$run/train"

# 若正式段已保存后需要续跑，使用原正式时钟和截止时间。
# "$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$run/train/latest/state.pt" \
#   --max-minutes "$(budget "$start" 1800)" --output "$run/continuation"

"$py" scripts/audit_m1_persistent_recovery.py --smoke "$run/smoke" --formal "$run/train" \
  --output "$run/audit.json"
"$py" scripts/plot_m1_persistent_recovery.py --audit "$run/audit.json" --output "$run/progress.png"
snapshots=docs/results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots
for name in baseline best final; do
  case "$name" in
    baseline) policy="$(dirname "$origin")/student.pt" ;;
    best) policy="$run/train/best.pt" ;;
    final) policy="$run/train/final.pt" ;;
  esac
  "$py" scripts/compare_m1_post_release_recovery.py "${assets[@]}" --student "$policy" \
     --snapshots-from "$snapshots" --output "$run/paired_$name"
done
"$py" scripts/m1_student_dagger.py assess "${assets[@]}" --batch 10 \
  --student "historical=$(dirname "$origin")/student.pt" \
  --student "best=$run/train/best.pt" --student "final=$run/train/final.pt" --output "$run/assess"
```

导出本轮视频时，将 `run` 指向报告中的实际运行根目录，并为输出指定新路径。

```bash
run="$base/cvae_student_persistent_recovery_20261230_1030"
"$py" scripts/render_m1_persistent_recovery.py "${assets[@]}" --case-id 7 \
  --historical "$origin" --trained "$run/train/checkpoint_00031799/state.pt" \
  --output "$run/video_improved_repro"
"$py" scripts/render_m1_persistent_recovery.py "${assets[@]}" --case-id 0 \
  --historical "$origin" --trained "$run/train/checkpoint_00033662/state.pt" \
  --output "$run/video_failure_repro"
```
