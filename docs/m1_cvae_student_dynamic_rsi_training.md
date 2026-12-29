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

## 复现命令

在实验主机仓库根目录运行。技术验收额外约 300 秒。正式预算在技术短测末尾的 `elapsed_s` 上再加 10,800 秒，正式评估时钟以同一个 checkpoint 为零点。评估和 checkpoint 写入的耗时独立记录。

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
