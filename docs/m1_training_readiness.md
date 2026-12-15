# CoMotive M1 三小时联合训练准备

## 正式初始配置

| 参数 | 上一轮 Pilot | 正式初始值 |
| --- | ---: | ---: |
| 并行环境 × 每轮控制步 | 1024 × 64 | 1024 × 64 |
| PPO epochs × 每轮 minibatch | 1 × 8 | 3 × 8 |
| Actor / Critic AdamW 基础学习率 | 3e-6 / 3e-4 | 8e-6 / 3e-4 |
| Gamma / GAE λ / PPO Clip | 0.99 / 0.95 / 0.20 | 0.99 / 0.95 / 0.20 |
| 精确 KL target / hard limit / P99 limit | 0.01 / 0.02 / 0.10 | 0.01 / 0.02 / 0.10 |
| 梯度裁剪 | 1.0 | 1.0 |
| 在线辅助监督 | 默认 0 | 分组物理量 SmoothL1，固定权重 12 |
| Dynamics 基础学习率 | 2e-5，重试衰减跨块累计 | 2e-5，每块重置 |
| 历史 / 在线 Dynamics 目标比例 | 50% / 50% | 75% / 25% |
| 在线标注候选 / Dynamics 更新 | 1024 / 4 × 2048 | 1024 / 4 × 2048 |
| 训练布局 | 16 | 800，每类球数 200 |
| 完整出生 / 均匀 RSI / 困难 RSI | 30% / 30% / 40% | 30% / 30% / 40% |
| Recoverability 额外终止 | 可选启用 | 默认关闭，`--early-termination` 可启用 |

每块仍按真实采样、PPO、实际状态 QP 标注、Dynamics 监督和下一块真实采样执行。正式 Actor 每块最多接受 24 次更新。每次候选的精确联合 KL 都针对该批采样策略计算，保留超限回滚、有限半步长重试以及 old logp 一致性检查。每个 rollout 从基础学习率开始，日志逐条记录实际尝试和接纳的学习率。Dynamics 每块以 2e-5 更新，现有检查拒绝后恢复权重和完整 AdamW 状态，用该块相同数据在 1e-5 重试一次。下一块重新以 2e-5 开始。在线样本块内无放回，数量不足时用历史样本补齐。累计历史损失上限、单块验证、执行偏移与周期配对探针继续适用。[上一轮结果](m1_alternating_training.md) · [逐块记录](results/m1_alternating_training/blocks.csv)

## 辅助监督定标

旧策略仍以零前馈经过原执行映射，取 `exec41[:23]` 作为补偿前的 Motion23。两条分支在腿、轮、臂和夹爪上分别使用 0.1 rad、1.5 rad/s、0.1 rad、0.005 m 缩放物理误差。各组内取均值，组间等权平均，使用 β=1 的 SmoothL1。沿用现有样本筛选逻辑。在线监督可用 `--aux-weight 0` 关闭。

从已有训练布局的真实 RSI 状态采集三组 64 环境 × 32 步。以相同 Actor 在 12 个小批上求 PPO 与辅助梯度，监督损失为 0.921–1.026。固定权重 12 时，Encoder 加权梯度比为 15.2%–23.5%，中位 18.2%。Decoder 为 16.4%–26.6%，中位 19.5%。整网比率为 16.4%–26.6%，中位 19.5%。这些数值用于确定初始固定权重。实际训练沿用原有梯度诊断记录该比例及方向变化。[逐批定标数据](results/m1_training_readiness/verification.json)

## 资源与快照准备

训练目录中有 800 个训练布局，1–4 球各 200 个。全部参考共享一份 CPU MotionBank，约 403 万帧，常驻张量 1.21 GB。用 1024 个物理环境完成初始化和 4,096 步纯采集，800 个参考均在批次中出现。装载用时 14.86 s，采集 0.359 s，进程峰值 RSS 约 5.32 GiB。这是短采集测量，历史 mmap 的热驻留、全量 RSI 和在线缓存规模以正式运行数据为准。QP 引用同一 MotionBank 中的参考帧，只另外缓存所需的广义加速度与负载，全部 800 个布局填满时约 1.0 GiB。

原 16 布局 RSI 池包含 1,958 条快照，张量约 8.2 MB。全量准备在获准启动时执行，默认按 128 个布局分批生成，逐个批次写盘，再发布清单。源快照为旧 Controller 实际完成任务的轨迹，按参考段及物理阶段稀疏保存。训练 mmap 加载种子快照，在线快照按每段最多三条的现有容量管理，使用连续 CPU 张量保存动态条目。验证及保留测试布局不参与种子采样。[共享装载测量](results/m1_training_readiness/verification.json)

## 保存、恢复与评估

`--max-minutes 180` 按累计墙钟预算执行，从训练就绪开始计入采集、PPO、标注、Dynamics、评估和保存。冷启动或续跑的数据准备耗时另计入 `preparation_s`。触达时间限制时，当前完整块可结束并保存。`--max-steps` 为累计真实步上限，以完整块检查。`--pilot` 保留显式小规模模式及 200 万步上限。

每 25 块写入完整轮次目录，先落盘状态及配对权重，再原子更新 `latest`。只滚动保留最近三个完整块。`final` 指向退出时的完整目录，`latest` 和 `final` 可以共用同一份数据。`best` 保存开发集分数最高的 Teacher/Dynamics 配对。在首次跨越 1000 万、2500 万、5000 万步时保存额外配对权重。评估入口通过 Teacher 记录的 Dynamics SHA-256 检查配对。

恢复状态包括三个模型及 AdamW、探索 std、训练配置及累计进度、Dynamics 版本、Python/NumPy/PyTorch/CUDA 与采样随机数、在线 Dynamics replay、困难片段统计及分布、在线 RSI、1024 个环境的 qpos/qvel 与控制状态、历史观测、任务 gate、CONNECT 及奖励事件。种子 RSI 和历史 B 标签共用只读文件，在 checkpoint 记录输入合同、路径及文件身份。续跑以新输出目录写入，沿用原模型和训练数据，在恢复点累计进度上检查预算。建议以完整的 checkpoint 目录续跑，目录中另存的 `clock.json` 计入已完成的序列化用时。MuJoCo 内部求解器 warm start、内部接触缓存及进程本地缓冲未完整序列化。物理续跑可能出现细微轨迹差异。

正式每约 300 万步在训练外四个固定开发布局从完整出生评估，依次比较完整成功、稳定落框、首球抬升、首球接触、跌倒、掉球和 TCP 误差。开发集选择与最后独立评估分开，20 场固定、40 场随机和 100 场保留场景用于最终对比。

## 验证与正式启动后的观察

36 项定向测试通过，覆盖临时学习率回退、辅助损失物理尺度、25% 在线混合与重试、三个完整 checkpoint 的滚动、配对哈希、时间预算、RSI 数据恢复和旧物理控制路径。真实 MuJoCo/CUDA 检查用 8 个环境、8 步保存第 1 块，再从 `latest` 恢复到第 2 块。控制步从 64 延续到 128，Dynamics 版本从 1 延续到 2，导出的最终配对权重通过 5 场短评估装载。关键历史权重和档案在磁盘清理后可读取。[测试数据](results/m1_training_readiness/verification.json) · [清理清单](m1_checkpoint_cleanup.md)

三小时运行仍需验证 24 次候选更新中的实际接纳数、长期辅助梯度量级、历史上限下 Dynamics 的接纳率、全量标签和快照的峰值 RSS，以及训练外从完整出生的接近、抓取和放置能力。本轮的运行限于小批梯度测量、短物理检查和数据装载。

## 正式启动、恢复与监控

获准启动后执行以下命令。数据准备与实际训练分别计时。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
dynamics="$logs/learned_dynamics.c0ZwdiEw/fit/frame/best.pt"
labels="$logs/learned_dynamics.c0ZwdiEw/labels"
clean="$logs/student_bc.VE5O70DU/demos"
run=$(mktemp -d "$logs/alternating_formal.XXXXXXXX")
base=(--controller "$controller" --dynamics "$dynamics" --clean "$clean")
python -u scripts/m1_alternating_training.py seed "${base[@]}" --output "$run/seed"
train=("${base[@]}" --labels "$labels" --snapshots "$run/seed" --envs 1024 --rollout-steps 64
       --epochs 3 --minibatches 8 --actor-lr 8e-6 --dynamics-lr 2e-5 --aux-weight 12
       --online-fraction .25 --max-minutes 180 --checkpoint-every 25 --eval-every-steps 3000000)
python -u scripts/m1_alternating_training.py train "${train[@]}" --output "$run/train"
```

断点恢复使用原参数并指定新的输出子目录。

```bash
python -u scripts/m1_alternating_training.py train "${train[@]}" \
  --resume "$run/train/latest" --output "$run/continued"
```

在另一个终端读取 JSONL 行和工作区资源。

```bash
tail -F "$run/train/training.jsonl" | jq -c '{
  block, steps, elapsed_s, sampling_steps_s, development,
  actor: (.ppo | {kl, clip_fraction, accepted, rejected, base_lr, accepted_lrs, auxiliary, explained_variance}),
  dynamics: .dynamics_update, labels: .labels.valid, tracking: .rollout.tracking_rmse, tasks: .rollout.tasks
}'
df -h "$run"
nvidia-smi
```

从受训目录选择 `best` 或 `final`，用同一个目录中的两份权重。完成后再运行独立保留评估。

```bash
checkpoint="$run/train/best"
if [[ ! -d "$checkpoint" ]]; then checkpoint="$run/train/final"; fi
paired=$(realpath "$checkpoint")
eval_args=(--controller "$controller" --weights "$paired/teacher.pt" --dynamics "$paired/dynamics.pt")
fixed=()
random=()
random_root="$logs/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl"
for count in 1 2 3 4; do
  fixed+=(--bank "$logs/eval_$count")
  random+=(--bank "$random_root/random_$count")
done
python scripts/m1_command_latent.py evaluate "${eval_args[@]}" "${fixed[@]}" --output "$run/eval_fixed"
python scripts/m1_command_latent.py evaluate "${eval_args[@]}" "${random[@]}" --output "$run/eval_random"
python scripts/m1_command_latent.py evaluate "${eval_args[@]}" --demo-test "$clean" --output "$run/eval_holdout"
```
