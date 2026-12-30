# Go2W 原生 HAD + SHAC 平地侧移

[全向专家跟踪扩展与验收](omnidirectional.md) · [5 小时训练诊断](diagnostics/README.md) · [运动奖励窗口和长期价值实验](motion_reward_window.md)

## 当前训练状态

按用户指令于第 390.29 秒停止 512/H8 的早期运行，同步停止其后续评测进程。日志保留了 575 次 Actor 更新、9,200 次 Critic 更新和 2,355,200 个物理控制步。停止发生在第一个 30 分钟 checkpoint 之前。待启动配置为 2048 环境、H16，正式训练处于停止状态。[停止记录](data/interrupted.json)


训练入口为 `python -m tools.go2w_had.train`。Actor 使用 5 帧、本体观测和三轴指令共 265 维，输出 16 维归一化动作。训练通过已验证的 Go2W 执行器映射和 HAD 的 PyTorch 伴随，直接推进批量物理状态。单一特权 Critic 读取本体历史、真实状态、因果运动窗口、有效历史长度和停止计时。失败边界的 bootstrap 为零。时限边界使用 reset 前的末状态。Actor 与 Critic 读取同一组逐步回报。

50 Hz 控制的每步包含四个 5 ms 子步。沿用腿动作尺度 `(0.25, 0.60, 0.80)`、轮速动作尺度 `35 rad/s`、PD、真实限位及 MuJoCo 力矩限幅。训练的 Warp 工作区启用 `CONTACTS|CONSTRAINT`。现有驱动报告 CUDA 12.2，MJLab 禁用 CUDA Graph。本实验复用 Warp Data 缓冲区和固定模型的反向工作区。正向 Newton 及线搜索上限继续为 10 与 20。训练日志计数达到上限的环境控制步。

完整的 431 条数据库保持原样。训练从其中 80 条合格侧移轨迹采样，另用站立轨迹计算停止段奖励。侧移速度使用 0.01 m/s 网格，按 (0<|v_y|\le0.10)、(0.10<|v_y|\le0.20)、(0.20<|v_y|\le0.40) 以 60% / 25% / 15% 概率采样，方向各占一半。数据库在低于 0.05 m/s 的八条侧移参考使用已验收的 MPC-informed 生成轨迹，其余 72 条为 MPC-WBC 物理轨迹。40% 初始状态取自恒速段的安全四轮支撑内帧，其余使用普通站姿。每段最多 10 秒，末 0.8 秒指令归零。两个网络与优化器从零初始化。

运动匹配对同一指令的代表性稳态周期遍历连续专家窗口。八个评测档位的典型周期为 32 控制步，最慢条目为 109 步。运动历史跟随真实状态跨越 rollout 边界，初始窗口只评分已经观察到的帧。相位索引在无梯度区选择，选中窗口的跟踪代价保留梯度。奖励沿用历史二段 Huber、轮速有效掩码、关节相对尺度和低速平面速度归一化，偏航使用原角速度项。去掉原累计位姿项后的五项权重为 `[0.2941, 0.1765, 0.0588, 0.2941, 0.1765]`。每步跟踪回报取 `1 / (1 + 加权代价)`，再扣动作差平方和乘 0.001、软限位超量平方均值乘 0.01，及失败时的 20。动作变化和关节限位沿用原 Go2W 归约。

Actor、Critic 的 Adam 学习率分别为 `3e-4`、`1e-3`，每次 Actor 更新后对同一批 TD(λ) 目标进行 4 个 epoch、每 epoch 4 个小批。折扣为 0.99，λ 为 0.95，目标 Critic 衰减系数 0.995。初始工程档为 512/H8。评测使用原版 MJLab 的固定侧移指令，从普通站姿起步，依顺序运行 10 秒侧移和 2 秒停止。稳态统计使用第 2 至第 10 秒，每个方向和速度三个重复。专家统计使用其恒速记录。轴向侧滑在轮子实际接地样本中计算。关节抖动对物理关节角做二阶差分。

## 工程验收

同初态、同动作的四个场景分别为站立、低速状态和两类专家 RSI。H8 时机身位置最大分量差 (8.94\times10^{-8}) m，腿关节角最大差 (4.77\times10^{-7}) rad，16 路执行器目标最大差为 0。稳定排序的 H32 重放逐位相同。单个物理子步中，腿位置、广义速度和控制量的 VJP 与中心差分余弦均大于 0.999998。[原始对拍数据](data/validation.json)

| 时域 | Actor 梯度范数 | 方向余弦，扰动 0.001 | 方向余弦，扰动 0.004 |
| --- | ---: | ---: | ---: |
| H8 | 0.0727 | 0.99995 | 0.01687 |
| H16 | 0.2111 | 0.99989 | 0.84084 |
| H32 | 0.3754 | 0.99823 | 0.99925 |

短测用 16 个环境和 4 个 Actor 输出层偏置方向。H8 的小扰动相对 L2 误差为 1.96%，较大扰动下的局部结果对接触分支敏感。H32 的大扰动符合度在这批起点更高。结合历史接触审计、短时域的工程吞吐和 Critic 的长期估计职责，最初选 H8。[历史长时域梯度审计](../go2w_had_gradient_value/gradient_audit.md)

| H8 环境数 | 预热后每更新中位秒数 | 每秒物理控制步 | PyTorch 峰值分配 MiB |
| --- | ---: | ---: | ---: |
| 64 | 0.503 | 1,018 | 188 |
| 128 | 0.548 | 1,868 | 263 |
| 512 | 0.707 | 5,795 | 703 |

正负 0.05 与 0.40 m/s 的两个等价专家相位，其运动代价均为零。同一参考姿态的静态窗口在四档得到 0.075–0.147 的加权运动代价。模拟跌倒与时限分别触发 16 个环境重置。解析回报对拍最大误差 \(4.77\times10^{-7}\)。6 次 Actor 和 96 次 Critic 优化器更新完成，计算图在边界截断，PyTorch 活跃分配保持在 120.46–120.47 MiB。[验收数据](data/validation.json)

## 2048 环境和 H16 补测

正式训练启动后，在同一张 GPU 上补测以下配置，每档 12 次 Actor 更新，首轮编译时间排除。补测期间两个进程共享 GPU，结果用于比较此次测得的更新频率和显存。

| 环境数 | 时域 | 每更新中位秒数 | 每秒物理控制步 | PyTorch 峰值分配 MiB |
| ---: | ---: | ---: | ---: | ---: |
| 512 | H8 | 0.691 | 5,931 | 704 |
| 512 | H16 | 1.396 | 5,866 | 1,284 |
| 2048 | H8 | 1.563 | 10,483 | 2,420 |
| 2048 | H16 | 3.119 | 10,507 | 4,699 |

2048 提升了样本吞吐。H16 在这组配置中延长直接反传时域，同时约减半每秒 Actor 更新次数。四组短测的无效物理状态计数均为零。这些短测只测量工程性能和数值运行情况。[补测数据](data/batch_horizon_benchmark.json)

用相同的 128 个普通站姿或 RSI 起点、6 个 Actor 输出偏置方向，以闭环物理、共享回报和冻结的非恒定 Critic 重做方向导数对拍。表中批量余弦对同一扰动方向先汇总环境梯度。路径一致的子集要求相位、接触标志、约束行数、求解迭代次数和 episode 边界保持一致。

| 扰动 | H8 批量余弦 | H16 批量余弦 | H16 路径一致样本数 | H16 路径一致相对 L2 误差 |
| ---: | ---: | ---: | ---: | ---: |
| 0.0003 | −0.55177 | 0.70767 | 124 / 768 | 0.53% |
| 0.001 | 0.88005 | 0.98922 | 10 / 768 | 0.10% |
| 0.004 | 0.98523 | 0.99381 | 0 / 768 | — |

两档最大的单环境偏差均伴随接触或求解路径变化。三种扰动的 episode 边界都保持一致。H16 的全样本批量方向余弦在本次对拍中更高，2048/H16 的 12 次短测也完成了两网更新且未触发无效物理状态，因此保留 H16。单环境梯度仍会随接触切换出现较大偏差。[H8 逐组数据](data/h08_cohort_gradient.json) · [H16 逐组数据](data/h16_cohort_gradient.json)

参考实现和版本为 HAD 的 [MuJoCo Warp PR #1535](https://github.com/google-deepmind/mujoco_warp/pull/1535)、[G1 闭环物理接口](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/envs/g1_warp_jax.py)、[方向导数对拍](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/bench_grad_g1.py)、[SHAC 回报](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/shac/losses.py)及 [SuperMimic 跟踪回报](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/utils/tracking_reward.py)。安装沿用既有 [固定版本及 CUDA 12 环境](../go2w_had_reference_tracking/implementation.md#隔离环境)。

## 复现命令

从 `supermimic-go2w-had` 仓库根目录执行。HAD 训练使用固定 Warp PR，评测使用默认 MJLab。

```bash
WORKSPACE="$(realpath ..)"
REF="$WORKSPACE/go2w-supermimic-reference"
HAD="$WORKSPACE/research/go2w_had"
BANK="$WORKSPACE/supermimic-target/data/go2w_motion_bank"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
V9="$WORKSPACE/runs/go2w_mpc_wbc_reference_20261229_formal/checkpoints/model_21673.pt"
RUN="$WORKSPACE/runs/go2w_had_native_reproduction"
PROBE="$WORKSPACE/runs/go2w_had_native_validation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl

PYTHONPATH="$REF" "$STOCK" -m tools.go2w_had.validate stock \
  --motion-bank "$BANK" --output "$PROBE"
PYTHONPATH="$HAD/pr1535:$REF" "$HAD/modern-venv/bin/python" -m tools.go2w_had.validate native \
  --motion-bank "$BANK" --output "$PROBE"
PYTHONPATH="$HAD/pr1535:$REF" "$HAD/modern-venv/bin/python" -m tools.go2w_had.validate actor-cohorts \
  --motion-bank "$BANK" --output "$PROBE" --num-envs 128 --horizons 8 16 --directions 6
```

## 待启动的正式训练和评测

以下命令沿用上节定义的路径变量。

```bash
PYTHONPATH="$HAD/pr1535:$REF" "$HAD/modern-venv/bin/python" -u -m tools.go2w_had.train \
  --config tools/go2w_had/config/lateral.json --motion-bank "$BANK" --output "$RUN"

EVAL="$RUN/evaluation"
export PYTHONPATH="$REF"
"$STOCK" -m tools.go2w_had.evaluate policy --suite lateral --motion-bank "$BANK" --checkpoint "$V9" \
  --legacy-source "$REF" --label v9 --output "$EVAL/v9"
for seconds in 01800 03600 05400 07200; do
  minute="$(printf '%03d' "$((10#$seconds / 60))")"
  "$STOCK" -m tools.go2w_had.evaluate policy --suite lateral --motion-bank "$BANK" \
    --checkpoint "$RUN/checkpoint_${seconds}s.pt" --label "had_$minute" --output "$EVAL/had_$minute"
done
"$STOCK" -m tools.go2w_had.evaluate compare "$EVAL/v9" "$EVAL/had_030" "$EVAL/had_060" \
  "$EVAL/had_090" "$EVAL/had_120" --motion-bank "$BANK" --output "$EVAL/comparison"
"$STOCK" -m tools.go2w_had.render --motion-bank "$BANK" \
  --visual-model "$REF/go2w_supermimic/robot/model/go2w.xml" --v9 "$EVAL/v9" --had "$EVAL/had_120" \
  --output "$EVAL/comparison.mp4"
```

每个里程碑 checkpoint 包含 Actor、Critic、目标 Critic、优化器、完整物理状态、rollout 输入历史和随机状态。续训时给训练命令加 `--resume "$RUN/checkpoint_01800s.pt"`，并沿用同一配置。训练日志 `metrics.jsonl` 记录控制步、物理子步、两网更新次数、耗时、失败与显存。

评测和视频入口已用短测权重跑通。短测三栏 H.264 的规格为 1152×272、25 fps，覆盖正负 0.05 m/s 的两段画面。正式评测计划使用 30、60、90、120 分钟四个权重。
