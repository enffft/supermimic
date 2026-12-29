# Go2W HAD 侧移后训练

两轮后训练均加载原始 V9 `model_21673.pt`，使用同一份 431 条参考运动库、现有奖励系数、50 Hz 控制和 H32。两轮实际采集均使用 2048 个平地环境，按 `|vy| ∈ (0, 0.10]、(0.10, 0.20]、(0.20, 0.40]` 的 60% / 25% / 15% 权重采样，正负方向各占一半的采样概率。

## 128 窗口试验

按指令提前结束。最后一次完整快照为 `model_22361.pt`，在有效训练 1201.73 秒时保存，包含 538 次 Actor 更新。停止前最后一条轻量日志累计 577 次有效 Actor 更新，评测使用完整权重。三个保存节点的全部 144 次原版 MJLab 试验均完成，其中 72 次为固定命令。下表用固定命令、第 2–10 秒、每方向三个重复。峰值抬轮和稳定对角切换数均先按单个试验计算，再在两个方向间平均。[逐试验数据](data/interrupted_128_lateral_trials.csv)

| 侧移目标幅值 | 原始均速幅值 (m/s) | 20 分钟均速幅值 (m/s) | 原始 / 20 分钟峰值抬轮 (mm) | 原始 / 20 分钟有效换撑次数 |
|---:|---:|---:|---:|---:|
| 0.05 | 0.0480 | 0.0156 | 3.0 / 15.4 | 0 / 0.33 |
| 0.10 | 0.1011 | 0.0333 | 4.0 / 31.3 | 0 / 2.17 |
| 0.20 | 0.2094 | 0.1910 | 7.0 / 37.4 | 0 / 17.50 |
| 0.40 | 0.4165 | 0.3324 | 15.9 / 57.2 | 67 / 18.50 |

在 ±0.20 m/s，实际轮轴滑移 MAE 从 0.0568 降到 0.0312 m/s，抬轮高度接近该档专家的 37.6 mm。±0.05 和 ±0.10 m/s 的平均速度分别只达到目标的约 31% 和 33%。±0.05 m/s 的相位无关跟踪分从 0.918 降至 0.646。当前小批试验展示了更明显的摆腿与部分换撑，也出现了速度能力退化。

## 对齐 rollout 批量

冻结权重预检沿用正式 WM 的一整个 Actor 批次。相同的 H32、`γ=0.99`、`λ=0.95`、300 轮 Replay 预热、Critic 5 epochs / 4 minibatches、12D + 4D 动作及 2048 物理环境。4096 条窗口按 4 个 1024 窗口微批累积梯度。实际完整前后向耗时 27.83 s，四个微批前向合计 7.76 s，整卡采样峰值 6459 MiB，Actor 梯度范数 0.373。该验证执行 0 次优化器更新。HAD 项目保留 eager Warp 反向路径，旧 WM 的逐步计算使用编译路径。[预检输出](data/rollout_preflight.json)

## 对齐批量后的正式训练

从原始权重独立开始，保留 Actor 优化器状态和原末期学习率 `5.94448e-5`。0、10、20 和 30 分钟完整权重分别在实际的 0、608.48、1200.41 和 1807.99 秒保存。最终全局迭代为 22,079，完成 **106 次 Actor 更新、2120 次 Critic 更新**。稳定阶段每次迭代约 16.89 秒，整卡采样峰值 6420 MiB。四份存档均通过 manifest 的 SHA-256 校验。0 分钟与原始 V9 的 Actor、Estimator、Critic 和 Target Critic 张量完全一致，基线评测直接加载原始 V9 文件。[权重清单](data/aligned_checkpoint_manifest.json) · [运行统计](data/aligned_run_summary.json)

对齐后每次 Actor 更新使用 4096 条窗口。全程处理的 rollout 起点数为 **434,176**，而 128 窗口试验在最后可评测的 20 分钟权重前处理了 **68,864** 个起点并完成 538 次更新。两次试验的有效更新次数和训练时间都有差异。起点来自 Replay 采样，计数允许同一真实历史片段被重采样。

![训练曲线](figures/training_curves.png)

## 原版 MJLab 闭环结果

用普通站姿、相同物理参数、种子 2026、八个有符号侧移命令，每方向三个重复。每份权重包含 24 次固定命令和 24 次参考包络试验。固定命令的指标在 2–10 秒测量，提前终止的试验截断到终止之前。速度偏差先在每次试验内求实测均速与命令的差，再取绝对值并跨试验平均。RMSE 按每次试验的逐帧误差计算后平均。稳定对角组合需要连续至少 40 ms，两个稳定组合之间的切换才记为换撑。表中的提前终止计数覆盖启动、恒速、停止和重启整个试验。[逐试验数据](data/aligned_lateral_trials.csv)

| 权重 | 有效 Actor 更新 | 均速绝对偏差 (m/s) | 逐帧 RMSE (m/s) | H32 均速 RMSE (m/s) | 相位无关跟踪分 | 提前终止 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 V9 | 0 | 0.0073 | 0.0151 | 0.0077 | 0.887 | 0 / 48 |
| HAD 10 分钟 | 35 | 0.0230 | 0.0346 | 0.0251 | 0.788 | 0 / 48 |
| HAD 20 分钟 | 70 | 0.0573 | 0.1560 | 0.1050 | 0.662 | 9 / 48 |
| HAD 30 分钟 | 106 | 0.0425 | 0.0730 | 0.0511 | 0.725 | 0 / 48 |

20 分钟权重在 24 次固定命令中提前终止 6 次，包括 `vy=-0.05 m/s` 的全部三次。30 分钟权重通过了全部完整试验，速度精度仍低于原始 V9 和 10 分钟权重。

| 命令 vy (m/s) | 原始 V9 均速 | 128 窗口 20 分钟均速 | 对齐批量 30 分钟均速 | 最终峰值抬轮 (mm) | 最终换撑次数/试验 |
|---:|---:|---:|---:|---:|---:|
| −0.40 | −0.4179 | −0.3709 | −0.4293 | 73.6 | 23.0 |
| −0.20 | −0.2039 | −0.1906 | −0.2525 | 54.4 | 24.0 |
| −0.10 | −0.1018 | −0.0398 | −0.0931 | 50.4 | 4.7 |
| −0.05 | −0.0471 | −0.0063 | −0.0257 | 63.4 | 0 |
| +0.05 | +0.0490 | +0.0249 | +0.0073 | <0.1 | 0 |
| +0.10 | +0.1005 | +0.0268 | +0.0069 | 16.2 | 0 |
| +0.20 | +0.2147 | +0.1914 | +0.1993 | 37.1 | 23.3 |
| +0.40 | +0.4155 | +0.2938 | +0.3108 | 79.0 | 23.0 |

最终的 `vy=-0.05 m/s` 出现了明显抬轮，有效对角换撑仍为零。`vy=+0.05 m/s` 的三个试验几乎没有抬轮。正负合计的峰值抬轮平均约 31.7 mm，接近专家约 31.2 mm，这个汇总掩盖了单边停滞。两方向都低于专家的速度和换撑质量。±0.20 m/s 则建立了反复对角换撑，支撑轮轴向滑移 MAE 从原始 V9 的 0.0567 降至 0.0262 m/s。负向均速超调约 0.0525 m/s，拉高了双向整体速度误差。

这轮结果确认了相同 rollout 批量下的 HAD 链路可运行，也确认了它能改变部分工况的轮腿运动。低速自主换撑、双向速度精度和参考分同时改善的目标尚未达到。若要识别动力学梯度来源本身的影响，后续对照需要从同一原始权重出发，固定侧移采样、rollout 配置、学习率和有效 Actor 更新数，并分别报告耗时。

奖励目标的独立对照见 [HAD 与 SuperMimic 奖励分析](reward_objective_analysis.md)。

![各权重侧移指标对比](figures/checkpoint_comparison.png)

[+0.05 m/s 接触、抬轮和速度时序](figures/lateral_05.png) · [+0.20 m/s 接触、抬轮和速度时序](figures/lateral_20.png) · [正侧面视频](media/had_vy_side.mp4) · [斜上方视频](media/had_vy_oblique.mp4)

## 复现

训练使用本地独立 checkout `supermimic-go2w-had`、上游 Go2W 参考 checkout `go2w-supermimic-reference`、已验收运动库 `supermimic-target/data/go2w_motion_bank`，以及实验根目录下的原始 V9 权重。环境版本见[实现说明](implementation.md)。下列命令从训练 checkout 根目录运行。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
export TORCHINDUCTOR_COMPILE_THREADS=2
WORKSPACE="$(realpath ..)"
REF="$WORKSPACE/go2w-supermimic-reference"
BANK="$WORKSPACE/supermimic-target/data/go2w_motion_bank"
BASE="$WORKSPACE/runs/go2w_mpc_wbc_reference_20261229_formal/checkpoints/model_21673.pt"
CONFIG="$PWD/tools/go2w_reference/reference_tracking_expert_config.json"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
HAD="$WORKSPACE/research/go2w_had"
RUN="$(mktemp -d "$WORKSPACE/runs/go2w_had_aligned_repeat.XXXXXX")"

PYTHONPATH="$HAD/pr1535" "$HAD/modern-venv/bin/python" -u tools/go2w_reference/train.py \
  --reference "$REF" --aligned --config tools/go2w_reference/v9_reference_expert_training_config.json \
  --optimization-config tools/go2w_reference/precision_post_training_config.json \
  --motion-estimation-config tools/go2w_reference/motion_estimation_config.json \
  --dynamics-backend had --execution queued --precision fp32 --compile-learning imagination \
  --profile "$RUN/profile.json" --profile-every 0 --seconds 1800 --checkpoint-seconds 600 -- \
  --reference-stage C --motion-bank "$BANK" --reference-tracking-config "$CONFIG" \
  --resume "$BASE" --output "$RUN/checkpoints" --num-envs 2048 --horizon 32 \
  --imag-batch 4096 --imag-micro-batch 1024 --warmup 300 --iterations 100000 --log-interval 5 \
  >"$RUN/training.log" 2>&1

"$STOCK" -u tools/go2w_reference/evaluate_had_checkpoints.py --reference "$REF" \
  --motion-bank "$BANK" --tracking-config "$CONFIG" --checkpoints "$RUN/checkpoints" \
  --baseline "$BASE" --output "$RUN/evaluation" --seed 2026 --seconds 10 --repeats 3
"$STOCK" -u tools/go2w_reference/plot_had_results.py --run "$RUN" \
  --motion-bank "$BANK" --output "$RUN/evaluation/figures"
for VIEW in side oblique; do
  PYTHONPATH="$PWD" "$STOCK" -u tools/go2w_reference/render_reference_tracking.py \
    --motion-bank "$BANK" --visual-model "$REF/go2w_supermimic/robot/model/go2w.xml" \
    --baseline-evaluation "$RUN/evaluation/before" --evaluation "$RUN/evaluation/minute_30" \
    --output "$RUN/evaluation/media" --axes vy --targets .05 .20 --view "$VIEW"
done
```

实际运行目录为 `/home/yifeiy/ws_go2_unilab/runs/go2w_had_lateral_aligned_20261229_formal`。其中 `checkpoints/` 存放完整 PyTorch checkpoint，`training.log` 和 `profile.json` 存放运行日志及 GPU 统计，`evaluation/` 存放评测结果和原始轨迹。
