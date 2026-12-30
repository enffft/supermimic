# CoMotive M1 动态 RSI 完善与正式续训

本次从第 31030 块的完整状态恢复，沿用第 30499 块冻结的 Anchor 和 CVAE Teacher。优化继续只更新 Conditional Prior，使用 790D Condition、10 帧 History、64D latent、冻结共享 Action Decoder、原动作损失和 0.1 latent 权重。物理执行保持 50 Hz、PD、参考夹爪及辅助抓持。四种启动的目标比例为 30%／35%／10%／25%，每个 2048 样本训练批的六源配额为 614／410／384／256／256／128。 [原动态 RSI 技术报告](m1_cvae_student_dynamic_rsi_anchor.md) · [30499 历史基线](m1_cvae_student_multiball_continued_training.md)

## 池维护与结算

| 项目 | 旧实现 | 本轮实现 |
| --- | --- | --- |
| 物理去重 | 同一参考帧直接复用 ID | 在球序、阶段、参考片段及参考帧匹配后比较附近的物理快照 |
| Failure 池满 | 淘汰首个无活跃练习的旧条目 | 基于已结算表现和年龄选择替换对象，保护进行中的练习 |
| 难度分母 | 初始化次数 `starts` | 有效结算次数 `results` |
| Teacher 候选 | 每轮取最多八条后丢弃其余候选 | 未选候选跨分支持久化，按球序和各阶段的最近服务顺序轮转 |

去重只比较当前参考窗已有的 2 或 3 个条目。Gate、抓持约束激活状态、已投放标记、History 就绪标记和有记录的轮接触组须一致。底盘位置阈值为 0.015 m，姿态阈值为 0.06 rad，使用对四元数正负号不敏感的旋转距离。线速和角速阈值分别为 0.10 m/s 和 0.16 rad/s。腿／臂关节位置逐关节阈值为 0.04／0.05 rad，速度阈值均为 0.25 rad/s。球位置和线速阈值为 0.025 m 和 0.15 m/s，十帧原始 History 的 RMS 阈值为 0.05。旧快照缺少轮接触组时继续比较其余物理字段。

Failure 池保留每球序每阶段 64 个、每参考窗 3 个的上限。活跃条目不参与淘汰。只有接到新的 Teacher 验证通过状态且对应配额已满时才考虑淘汰。已结算至少六次且经验失败率不超过 20% 的条目优先让位，其后为普通条目、处于前 512 步且练习不足的新条目。已结算至少四次且平滑失败率达到 0.55 的条目受保护。同类条目按平滑失败率及年龄排序。当所有可选条目都受保护时，每八次通过验证的同组候选最多允许一个新条目，替换至少存放 4,096 步的最旧条目。Visited 使用原 FIFO 容量规则和新的物理去重。掌握程度首先反映在难度和采样权重中。

状态难度为 `(failures + 4 × 0.25) / (results + 4)`，结合参考窗失败权重和 30% 均匀分量。无效物理转移与 Teacher takeover 分开记为中断。未结束或中断的练习保留初始化记录。有效的任务失败仍进入失败统计。队列每球序每阶段最多 3 条，保留最老待验证对象，竞争槽位按布局差异、错误信号及等待年龄排优先级。Teacher 保持 8 路、125 步、64 训练迭代一次，验证通过后收录接管前的 Student 快照，并保留分支中的 Teacher 标签。 [RSI 实现](../src/supermimic/sugarv2/student_rsi.py) · [Teacher 物理分支](../src/supermimic/sugarv2/student_gait_recovery.py)

迁移仅接受完整匹配的 v1 合同，保留原快照、状态 ID、物理现场、已结束和进行中的计数、待验证候选及随机状态。v1 的概率缓存使用旧分母，因此按新公式重新构建。旧候选年龄从迁移时刻起计，旧轮接触组保留未知标记。Anchor 原路径及校验值沿用，第 30499 块的 Teacher 标签逐张量验证。

## 技术验收

53 项回归测试通过，包括同帧异态存储、近邻去重、四元数正负号等价、未结算初始化对难度无影响、高失败条目保护、已掌握条目替换、待处理候选持久化和采样续跑一致性。固定物理状态面板已用第 31030 块完成一次独立回放。

从第 31030 块恢复至第 31482 块，训练 300.24 秒，1,808 个训练批均实际使用六源完整配额。共 3,702,784 次有效物理转移，0 次无效转移。有效吞吐中位数为 13,382 步/秒，进程峰值 RSS 约 8.57 GiB，CUDA 张量分配峰值 88.6 MiB。原 Anchor SHA-256 和标签未改动，全部 126,762 条冻结行逐项复核。四种实际启动数为 937／1,080／327／723。

动态困难池从 37 个增长到 72 个。56 个 Teacher 验证候选中 38 个通过，产生 2,344 条监督标签。七轮均用满 8 个分支，分支结束后每轮平均仍保留 80.6 个未验证候选。补测新增 723 次困难初始化，其中 681 次为重复练习。技术窗口结算 734 次，其中 464 次达到局部恢复判据。结算数包含从第 31030 块恢复的进行中练习。每次新增的动态初始化均通过首帧 Teacher 标签核对。训练快照与固定验证集无交集。

短测结束时固定验证完整完成 5/20、投放 9/50。这些数字只记录短测阶段结果。正式训练从第 31482 块继续。 [技术审计](results/m1_cvae_student_dynamic_rsi_training/smoke_audit.json)

## 正式训练结果

正式段从第 31482 块开始，在第 31716 块安全暂停。2026-12-30 00:00:00（上海时间）从该块恢复，03:05:28 完成并保存。两段合计 **10,800.20 秒**有效训练，评估和保存单独计时。恢复前后逐项核对了物理现场、Student、优化器、动态快照、候选队列、采样器、Anchor 引用和时间原点。 [训练与来源审计](results/m1_cvae_student_dynamic_rsi_training/training_audit.json.gz)

固定评测为每种球数五场，共 20 场，每批 10 个并行环境。无扰动表中的任务从出生状态由 Student 执行。历史 30499 仍是原评分规则下的总体 Best。本轮若只看无扰动，+90 分钟的第 41290 块得分最高。原评分优先比较无扰动与中度扰动合计的完整任务数，再比较投放与恢复，因此本轮正式 Best 为 +150 分钟的第 47869 块。

| 无扰动固定验证 | Checkpoint | 首球抓取 /20 | 首球投放 /20 | 第二球投放 /15 | 第三球投放 /10 | 第四球投放 /5 | 总投放 /50 | 完整任务 /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史基线 | 30499 | 19 | 18 | 3 | 2 | 0 | 23 | 7 |
| 正式起点 | 31482 | 20 | 9 | 0 | 0 | 0 | 9 | 5 |
| +30 分钟 | 34719 | 18 | 4 | 0 | 0 | 0 | 4 | 3 |
| +60 分钟 | 38003 | 17 | 10 | 1 | 0 | 0 | 11 | 5 |
| +90 分钟 | 41290 | 20 | 16 | 2 | 0 | 0 | 18 | 6 |
| +120 分钟 | 44582 | 19 | 7 | 0 | 0 | 0 | 7 | 5 |
| +150 分钟（本轮 Best） | 47869 | 20 | 6 | 1 | 0 | 0 | 7 | 6 |
| +180 分钟（Final） | 51162 | 19 | 10 | 0 | 0 | 0 | 10 | 4 |

+90 分钟完成两场双球任务（730665、730744），保留了历史基线成功的 7 场中的 5 场。+150 分钟在中度扰动下额外完成 5 场，合计 11 场。Final 在无扰动下保留历史基线成功的 4 场，全部为单球。历史基线能够完成的 730744 双球和 730877 三球均在 Final 失效。第三球和第四球在本轮正式 checkpoint 的固定验证中均未投放。 [逐场结果、阶段评分和恢复点](results/m1_cvae_student_dynamic_rsi_training/evaluation.json)

![固定验证逐球投放与完整任务曲线](results/m1_cvae_student_dynamic_rsi_training/multiball_progress.png)

## 困难状态练习

正式段共采集 **161,218,560** 次有效物理转移，0 次无效转移，吞吐中位数 15,308 步/秒。四类实际启动为 **39,834／46,944／13,356／33,549**，占 **29.80%／35.12%／9.99%／25.10%**。新增 46,905 次动态初始化全部通过 Teacher 首帧标签核对。动态库存覆盖全部 128 个训练布局，与 20 场固定验证布局无交集。原 Anchor 校验值与逐张量监督标签一致，全部 78,720 次优化更新均使用完整六源配额，Anchor 共抽样 10,076,160 条，每个球序 2,519,040 条。 [正式数据审计](results/m1_cvae_student_dynamic_rsi_training/training_audit.json.gz)

Teacher 308 轮均用满 8 个验证分支，2,464 个候选中通过 **1,641（66.6%）**，生成 100,079 条纠偏标签。分支结束后平均保留 85.7 个未验证候选，队列峰值 96。每个球序的八个阶段均得到验证机会。Failure 池从 72 增至 **1,217** 个，期间实际加入 1,428 个、淘汰 283 个，后者含 246 个已掌握、31 个普通、6 个达到轮替资格的受保护条目。共有 32,191 次重复抽样。正式段结算 33,562 次困难练习，其中恢复 17,454 次（52.0%）。窗口在后续区间结束时计入该区间，故结算和启动次数可以略有不同。

| 区间结束 | 困难池库存 | 局部恢复／结算 | 第一球 | 第二球 | 第三球 | 第四球 | 固定 12 状态恢复 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 72 |  |  |  |  |  | 7/12 |
| +30 分钟 | 297 | 3,068/5,827 | 57.1% | 52.1% | 51.7% | 49.7% | 7/12 |
| +60 分钟 | 481 | 3,102/5,786 | 58.6% | 54.0% | 52.8% | 49.2% | 8/12 |
| +90 分钟 | 684 | 3,001/5,683 | 60.4% | 57.6% | 47.4% | 45.6% | 8/12 |
| +120 分钟 | 854 | 2,799/5,437 | 60.2% | 58.4% | 44.4% | 43.4% | 7/12 |
| +150 分钟 | 1,037 | 2,730/5,361 | 58.7% | 58.3% | 44.2% | 42.7% | 9/12 |
| +180 分钟 | 1,217 | 2,754/5,468 | 55.1% | 58.8% | 47.2% | 40.0% | 8/12 |

在线恢复率受候选组成和抽样权重变化影响。独立的固定 12 状态面板从 31030 的困难池选定，30499 为 8/12，31030 为 6/12，正式 Best 为 9/12，Final 为 8/12。第三球抓后抬升的训练状态 43257 一直保留，正式起点累计恢复 1/43，末尾累计恢复 92/264。它在固定回放中仅 +150 分钟通过，Final 再次失败。第四球运输状态 127745 自 +30 分钟至结束一直保留，163 次结算均失败。个别状态获得了阶段性恢复，现有结果没有显示普遍、稳定的困难状态掌握。 [固定状态回放明细](results/m1_cvae_student_dynamic_rsi_training/fixed_practice.json)

![实际启动比例、池容量及逐球局部恢复](results/m1_cvae_student_dynamic_rsi_training/failure_rsi_progress.png)

## Anchor 与历史旋转对照

Anchor 误差在总体上随训练下降。固定探针使用同一随机种子、同样的 2,048 条带放回样本，覆盖 1,808 条唯一训练行。尽管 Final 的离线误差最低，完整任务表现和历史多球成功场景仍有退化。该实验同时运行动态 RSI 与 Anchor，无法独立确定各机制的贡献。 [30499 固定探针](results/m1_cvae_student_dynamic_rsi_training/baseline_anchor.json) · [各 checkpoint 固定探针](results/m1_cvae_student_dynamic_rsi_training/evaluation.json)

| Checkpoint | 腿 RMSE（rad） | 轮速 RMSE（rad/s） | 臂 RMSE（rad） | latent MSE |
| --- | ---: | ---: | ---: | ---: |
| 30499 | 0.06178 | 0.68229 | 0.02318 | 0.07572 |
| 31482（正式起点） | 0.05838 | 0.63640 | 0.01986 | 0.06829 |
| 41290（+90 分钟） | 0.05122 | 0.56841 | 0.01774 | 0.05305 |
| 47869（本轮 Best） | 0.05034 | 0.56951 | 0.01769 | 0.05274 |
| 51162（Final） | 0.04875 | 0.55374 | 0.01709 | 0.04917 |

第三次旋转使用历史验证快照中的同一物理状态、History 和参考时钟。每格为有效对角交替次数／角速度 RMSE（rad/s）。全部首帧轮接触读数与快照一致。MuJoCo solver warmstart 仍未序列化。 [同状态旋转、抬腿和有效窗口](results/m1_cvae_student_dynamic_rsi_training/paired_rotation.json)

| 布局及初态 | 30499 | +90 分钟 | 本轮 Best +150 | Final | Teacher |
| --- | ---: | ---: | ---: | ---: | ---: |
| 730481 转向前 | 0／0.249 | 0／0.245 | 0／0.250 | 0／0.257 | 10／0.021 |
| 730481 首摆 | 0／0.261 | 0／0.257 | 0／0.262 | 0／0.267 | 10／0.024 |
| 730578 转向前 | 0／0.208 | 4／0.080 | 5／0.087 | 0／0.184 | 6／0.018 |
| 730578 首摆 | 0／0.222 | 4／0.084 | 0／0.211 | 0／0.128 | 6／0.031 |
| 730744 转向前 | 7／0.064 | 6／0.087 | 0／0.235 | 0／0.221 | 7／0.030 |
| 730744 首摆 | 7／0.065 | 6／0.081 | 4／0.101 | 6／0.089 | 7／0.058 |

730578 曾由 0 次恢复至 4–5 次交替，Final 又降为 0。730744 的 Final 能从首摆快照保持交替，从更早的转向前状态开始时失去交替。730481 在所有 Student 对照中均维持 0 次有效交替，Final 四轮最大离地净空约 0.2 mm。视频对照统一用固定验证的原 10 环境批量复跑。 [730744 +90 分钟完成双球](results/m1_cvae_student_dynamic_rsi_training/success_730744.mp4) · [730744 Final 首投后严重失跟](results/m1_cvae_student_dynamic_rsi_training/failure_730744.mp4)

## Checkpoint 路径

实验目录为 `logs/m1_multiball/cvae_student_dynamic_rsi_training_20261229_201603`。以下路径相对于该目录。

| 项目 | 快照与策略 |
| --- | --- |
| 正式起点 | `smoke/checkpoint_00031482/{state,student}.pt` |
| 定时恢复源 | `train/checkpoint_00031716/{state,student}.pt` |
| +30／+60 分钟 | `restart_20261230_000000/train/checkpoint_00034719`、`checkpoint_00038003` |
| +90／+120 分钟 | `restart_20261230_000000/train/checkpoint_00041290`、`checkpoint_00044582` |
| 本轮 Best +150 分钟 | `restart_20261230_000000/train/checkpoint_00047869/{state,student}.pt`，另导出 `best_formal.pt` |
| Final +180 分钟 | `restart_20261230_000000/train/checkpoint_00051162/{state,student}.pt`，另导出 `final.pt` |
| 原评分保留 Best | `restart_20261230_000000/train/best.pt` 指向的策略迭代为 30499 |

## 复现命令

在实验主机仓库根目录运行。以下命令可完整复现一次不间断的正式段。技术验收额外约 300 秒。正式预算在技术短测末尾的 `elapsed_s` 上再加 10,800 秒，正式评估时钟以同一个 checkpoint 为零点。评估和 checkpoint 写入的耗时独立记录。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
ref="$base/cvae_teacher_transfer_20261228_104101"
pool="$base/cvae_student_adaptive_20261228_162612"
origin="$base/cvae_student_gait_recovery_20261229_000000/train/checkpoint_00030499/state.pt"
previous="$base/cvae_student_dynamic_rsi_anchor_20261229_194124/smoke_verify/checkpoint_00031030/state.pt"
run="$base/cvae_student_dynamic_rsi_training_repro"
assets=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt"
  --clean "$ref/catalog" --teacher "$ref/rl/best/teacher.pt")
opts=("${assets[@]}" --envs 1024 --per-count 32 --dev-per-count 5 --batch 2048
  --pool "$pool/normal" --adaptive-normal "$pool/normal/alignment" --adaptive-disturbed "$pool/disturbed"
  --lr 1e-4 --collect-steps 8 --updates 4 --replay-capacity 131072 --recent-fraction 0.5
  --teacher-probability 0.2 --teacher-decay-steps 25000000 --no-online-pool
  --gait-recovery --gait-coverage --student-rsi --anchor-fraction 0.0625 --eval-env-batch 10
  --eval-every-minutes 30 --checkpoint-every-minutes 30 --interval-from-resume)
budget() {
  "$py" -c 'import sys,torch
s=torch.load(sys.argv[1],map_location="meta",mmap=True,weights_only=True)
print((s["elapsed_s"]+float(sys.argv[2]))/60)' "$1" "$2"
}
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$previous" \
  --restart-interval-clock --max-minutes "$(budget "$previous" 300)" --output "$run/smoke"
audit=(--origin "$origin" --previous "$previous" --smoke "$run/smoke")
"$py" scripts/audit_m1_student_rsi_training.py "${audit[@]}" --output "$run/smoke_audit.json"
start="$run/smoke/latest/state.pt"
"$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$start" \
  --restart-interval-clock --max-minutes "$(budget "$start" 10800)" --output "$run/train"

# 安全停止时创建 "$run/train/stop_requested"，待 latest 更新后恢复到独立目录。
# "$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$run/train/latest" \
#   --max-minutes "$(budget "$start" 10800)" --output "$run/restart"

"$py" scripts/audit_m1_student_rsi_training.py "${audit[@]}" --formal "$run/train" \
  --output "$run/training_audit.json"
"$py" scripts/plot_m1_student_rsi_training.py --audit "$run/training_audit.json" --output "$run/figures"
best=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["formal"]["best_this_run_checkpoint"])' \
  "$run/training_audit.json")
snapshots=docs/results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots
for name in baseline best final; do
  case "$name" in
    baseline) policy="$(dirname "$origin")/student.pt" ;;
    best) policy="$best/student.pt" ;;
    final) policy="$run/train/final.pt" ;;
  esac
  "$py" scripts/compare_m1_post_release_recovery.py "${assets[@]}" --student "$policy" \
    --snapshots-from "$snapshots" --output "$run/paired_$name"
done

panel=(--student "historical=$(dirname "$origin")/student.pt" --student "pre_technical=$(dirname "$previous")/student.pt")
for path in "$run"/train/checkpoint_*; do
  panel+=(--student "cp_${path##*_}=$path/student.pt")
done
"$py" scripts/compare_m1_student_rsi_practice.py --controller "${assets[1]}" --clean "$ref/catalog" \
  --state-source "$previous" "${panel[@]}" --output "$run/practice"
~~~

定时任务从已保存的第 31716 块执行以下等效续训命令。运行前沿用上面的环境变量、`opts` 与 `budget` 定义。实际实验目录的输出已存在，重跑时指定新目录。

~~~bash
run="$base/cvae_student_dynamic_rsi_training_20261229_201603"
start="$run/smoke/checkpoint_00031482/state.pt"
paused="$run/train/checkpoint_00031716/state.pt"
restart="$run/restart_20261230_000000/train"
# 当时执行的续训命令
# "$py" -u scripts/m1_student_dagger.py train "${opts[@]}" --resume "$paused" \
#   --max-minutes "$(budget "$start" 10800)" --output "$restart"

result="$run/evaluation_repro"
mkdir -p "$result"
"$py" scripts/audit_m1_student_rsi_training.py --origin "$origin" --previous "$previous" \
  --smoke "$run/smoke" --formal "$run/train" --continuation "$restart" \
  --output "$result/training_audit.json"
"$py" scripts/plot_m1_student_rsi_training.py --audit "$result/training_audit.json" --output "$result"
names=(baseline best final strongest_normal)
policies=("$(dirname "$origin")/student.pt" "$restart/checkpoint_00047869/student.pt"
  "$restart/final.pt" "$restart/checkpoint_00041290/student.pt")
for i in "${!names[@]}"; do
  "$py" scripts/compare_m1_post_release_recovery.py "${assets[@]}" --student "${policies[i]}" \
    --snapshots-from docs/results/m1_cvae_student_dynamic_rsi_anchor/verification_snapshots \
    --output "$result/paired_${names[i]}"
done
"$py" scripts/render_m1_student_rsi_examples.py --controller "${assets[1]}" --clean "$ref/catalog" \
  --success "$restart/checkpoint_00041290/student.pt" "$restart/development_00041290/results.json" 730744 \
  --failure "$restart/final.pt" "$restart/development_00051162/results.json" 730744 \
  --output "$result/videos"

panel=(--student "historical=$(dirname "$origin")/student.pt"
  --student "pre_technical=$(dirname "$previous")/student.pt"
  --student "cp_00031482=$run/smoke/checkpoint_00031482/student.pt")
for path in "$restart"/checkpoint_*; do
  panel+=(--student "cp_${path##*_}=$path/student.pt")
done
"$py" scripts/compare_m1_student_rsi_practice.py --controller "${assets[1]}" --clean "$ref/catalog" \
  --state-source "$previous" "${panel[@]}" --output "$result/practice"
~~~
