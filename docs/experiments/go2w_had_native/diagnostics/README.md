# Go2W 5 小时原生 HAD checkpoint 诊断

这次运行于 2026 年 12 月 30 日完成，使用训练提交 `009c298db5d70e0336ec3abaa4432cfe3b5c450b`、2048 环境和 H16。10 个正式 checkpoint 共包含 6,315 次 Actor 更新、101,040 次 Critic 更新和 206,929,920 个物理控制步。诊断复用已保存的 270、300 分钟 checkpoint 和原版 MJLab 评测。

按训练的五项跟踪代价重评 12 个稳态指令，12 档均为专家第一、V9 第二、300 分钟 HAD 第三。以 `vy=+0.05 m/s` 为例，三者的稳态跟踪回报分别为 0.965、0.913、0.706，加权轮腿运动代价分别为 0.003、0.086、0.346。[稳态重评分](data/posthoc_reference_scoring.json)

## 仿真迁移与专家初态

冻结 270 和 300 分钟 Actor。每个 checkpoint 在 10 个指令下各跑 2 个普通站姿、2 个专家 RSI 起点。HAD 和原版 MJLab 两条闭环逐环境共享初始 qpos、qvel、求解器 warmstart 和五帧 Actor 历史。每次最多 400 控制步，表中为第 2 秒后的目标轴平均速度。

| 策略 | 指令 | 初态 | HAD（m/s） | MJLab（m/s） |
| --- | --- | --- | ---: | ---: |
| 270 分钟 | vy −0.10 | 站姿 | −0.099 | −0.100 |
| 270 分钟 | vy −0.10 | RSI | −0.100 | −0.102 |
| 300 分钟 | vy −0.10 | 站姿 | +0.004 | +0.004 |
| 300 分钟 | vy −0.10 | RSI | +0.001 | +0.001 |
| 300 分钟 | vy +0.05 | 站姿 | +0.030 | +0.031 |
| 300 分钟 | vy +0.05 | RSI | +0.014 | +0.014 |

两种前向都复现了负侧移跟踪退化，300 分钟站姿起点的平均机身倾斜约为 16°。专家 RSI 后的轨迹也离开专家运动。此处的迁移和冷启动解释不足以解释 270 至 300 分钟的退化。目标轴表现、终止计数及前 16 步腿角差值见 [闭环汇总](data/closed_loop_summary.json) 和 [复现脚本](scripts/closed_loop.py)。

## H16 局部梯度和长期估值

每个 checkpoint 取 70 个保存的当前物理状态、观测和参考历史，按前后、左/右、正/负偏航和静止七组均衡抽取，排除即将指令切换的状态。求 Actor 输出偏置的局部梯度，用配对正负扰动验证 H16 目标方向。扰动只施加于头 16 步，其后还原冻结 Actor，实际继续滚动至 220 步。220 步折扣权重剩余约 0.110，分别报告纯已观测回报和带尾端估值的回报。探索变体在每对试验中共享标准差 0.10 的逐步噪声。

| 300 分钟条件 | 解析与实测 H16 目标余弦 | H16 方向同号 | H16 目标变化对 220 步加尾回报余弦 | 末端 Critic 增量对 220 步加尾回报余弦 |
| --- | ---: | ---: | ---: | ---: |
| 确定性闭环 | 0.935 | 65 / 70 | 0.117 | 0.062 |
| 共享训练探索噪声 | 0.803 | 68 / 70 | 0.207 | 0.377 |

加探索时，Critic 增量与纯 220 步实际回报变化余弦为 0.354，侧移组为 0.364。Critic 在两种条件都有部分有效信息，局部 SHAC 目标和长期物理收益的方向仍弱一致。确定性侧移组的价值与加尾实测回报的 Pearson 相关为 −0.443，探索组为 −0.644；每组 20 条，限于此抽样范围。全体价值均值有低估，确定性和探索条件 MAE 分别约 9.0、7.5 回报单位。标量偏差单独无法确定梯度方向。对拍中有接触或求解迭代变化，局部结果不外推到所有扰动。

[270 分钟逐组数据](data/critic_gradient_270.json) · [300 分钟逐组数据](data/critic_gradient_300.json) · [共享探索噪声](data/critic_gradient_300_with_exploration.json) · [复现脚本](scripts/critic_gradient.py)

## 专家运动梯度被历史归约削弱

保持完整窗口选出的参考相位、真实物理 rollout、五项权重及外层回报导数固定。仅用选定参考窗口的最近 16 或 8 帧重新计算运动部分的局部梯度。表中为同一环境的梯度范数比中位数。

| 300 分钟样本 | 参考窗口中位帧数 | 最近 16 帧 / 原窗口 | 最近 8 帧 / 原窗口 | 最近 8 帧与原窗口方向余弦 |
| --- | ---: | ---: | ---: | ---: |
| 侧移 | 32 | 2.01 | 3.44 | 0.992 |
| 偏航 | 77 | 4.82 | 7.81 | 0.995 |

原 H16 运动梯度范数中位数在侧移为 0.314，偏航为 0.150。其它物理回报梯度分别为 1.961、4.631。使用训练探索噪声，运动梯度仍较弱，侧移为 0.289 对 1.670，偏航为 0.134 对 1.853。全窗平均包含已经发生的历史状态，窗口较长时用更多帧归一化当前可控的误差。这组对照确认了梯度尺度效应。MLP Actor、动作结构、MuJoCo 模型与专家库保持一致。

[窗口归约对拍](data/motion_signal_300.json) · [复现脚本](scripts/motion_signal.py)

## 270 分钟恢复后的短续训对照

从同一完整 270 分钟 checkpoint 恢复 Actor、Critic、Adam、随机数和 2048 路物理状态。每个分支执行 12 次 H16 Actor 更新，标准分支首轮全局回报和 Critic MSE 与正式日志逐位相同。后两分支只干预 Actor 梯度。截断 bootstrap 分支保留其前向标量和 Critic TD(λ) 更新，移除末端价值对 Actor 的导数。运动放大分支保留前向成本和相位搜索，在反向将运动成本导数乘以有效历史帧数与 H16 的比值，范围为 1 至 8。评测使用同一套 81 次 MJLab 试验。这些短续训用于区分局部收益，原正式训练及其 checkpoint 独立保存。

| 分支 | 前后 RMSE（m/s） | 侧移 RMSE（m/s） | 偏航 RMSE（rad/s） | 侧移腿角 RMSE（rad） | 侧移对角换撑（Hz） | 提前终止 / 81 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 270 分钟起点 | 0.0578 | 0.0532 | 0.0997 | 0.1285 | 0.198 | 0 |
| 300 分钟正式结果 | 0.0267 | 0.0807 | 0.0930 | 0.1651 | 0.406 | 2 |
| 标准续训 | 0.0386 | 0.0560 | 0.1351 | 0.1292 | 0.297 | 3 |
| 冻结 bootstrap 对 Actor 的梯度 | 0.0367 | 0.0785 | 0.1698 | 0.1306 | 0.578 | 6 |
| 仅放大运动项梯度 | 0.0357 | 0.0546 | 0.1211 | 0.1223 | 0.109 | 3 |

移除 bootstrap 对 Actor 的作用使侧移与偏航速度误差都升高，提前终止增至 6 次。放大运动项改善了腿角跟踪、接触一致性和偏航速度误差，侧移换撑频率下降，提前终止与标准续训相同。12 次短续训覆盖同一个恢复点的一条训练随机种子。每个指令评测三次，短续训结果限于这一状态和预算。

[逐类结果](data/intervention_summary.json) · [对照脚本](scripts/actor_ablation.py) · [聚合脚本](scripts/summarize_interventions.py)

## 当前判定

最终侧移退化在两个物理后端和两类起点均复现。H16 的主要局部方向在成熟状态仍通过实测。候选相位固定的对照直接测到了长历史平均对轮腿运动梯度的削弱，尤其是偏航。220 步的实际回报支持保留 Critic 的信息，同时显示现有短回合目标对长期收益的预测有限。短续训已经区分出单纯删掉 bootstrap 和放大运动梯度的即时影响，稳定对角步态仍需要单独的验收指标。

## 复现命令

从仓库根目录执行。运行目录提供正式 checkpoint 和原版 MJLab 评测，复现实验写入一个独立目录。Python、MJLab 和固定 Warp 版本沿用 [全向实验环境](../omnidirectional.md#验收命令)。

```bash
REPO="$PWD"
WORKSPACE="$(realpath ..)"
REF="$WORKSPACE/go2w-supermimic-reference"
HAD="$WORKSPACE/research/go2w_had"
BANK="$WORKSPACE/supermimic-target/data/go2w_motion_bank"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
HAD_PY="$HAD/modern-venv/bin/python"
RUN="$WORKSPACE/runs/go2w_had_omni_20261230_0330"
SCRIPTS="$REPO/docs/experiments/go2w_had_native/diagnostics/scripts"
REPLAY="$(mktemp -d "$RUN/diagnostic_replay.XXXXXX")"
ln -s "$RUN/training" "$REPLAY/training"
ln -s "$RUN/evaluation" "$REPLAY/evaluation"
OUT="$REPLAY/diagnostics"
mkdir -p "$OUT/common_exploration" "$OUT/intervention"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
STOCK_PATH="$REPO:$REF"
HAD_PATH="$REPO:$HAD/pr1535:$REF"
COMMON=(--run "$REPLAY" --bank "$BANK")

for minutes in 270 300; do
  PYTHONPATH="$HAD_PATH" "$HAD_PY" "$SCRIPTS/closed_loop.py" had \
    "${COMMON[@]}" --output "$OUT" --minutes "$minutes"
  PYTHONPATH="$STOCK_PATH" "$STOCK" "$SCRIPTS/closed_loop.py" stock \
    "${COMMON[@]}" --output "$OUT" --minutes "$minutes"
done
PYTHONPATH="$HAD_PATH" "$HAD_PY" "$SCRIPTS/critic_gradient.py" \
  "${COMMON[@]}" --output "$OUT" --minutes 270 300
PYTHONPATH="$HAD_PATH" "$HAD_PY" "$SCRIPTS/critic_gradient.py" \
  "${COMMON[@]}" --output "$OUT/common_exploration" --minutes 300 --noise 0.10
PYTHONPATH="$HAD_PATH" "$HAD_PY" "$SCRIPTS/motion_signal.py" \
  "${COMMON[@]}" --output "$OUT" --minutes 300

for mode in standard detach_bootstrap amplify_motion_grad; do
  PYTHONPATH="$HAD_PATH" "$HAD_PY" "$SCRIPTS/actor_ablation.py" \
    --checkpoint "$REPLAY/training/checkpoint_16200s.pt" --bank "$BANK" \
    --mode "$mode" --updates 12 --output "$OUT/intervention/$mode"
  PYTHONPATH="$STOCK_PATH" "$STOCK" -m tools.go2w_had.evaluate policy \
    --motion-bank "$BANK" --label "$mode" \
    --checkpoint "$OUT/intervention/$mode/last.pt" --output "$OUT/intervention/$mode/stock"
done
"$STOCK" "$SCRIPTS/summarize_interventions.py" "$REPLAY"
```
