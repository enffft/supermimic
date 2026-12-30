# Go2W 平地全向专家轨迹跟踪

全向工程验收配置为 2048 环境、H16、从零训练 18,000 秒，每 1,800 秒保存一次完整 checkpoint。2026 年 12 月 30 日已完成这次 5 小时正式训练，后续使用 270、300 分钟 checkpoint 进行闭环和梯度诊断。[正式训练诊断](diagnostics/README.md)

## 专家库和训练指令

| 类别 | 合格条数 | MPC-WBC 物理 / MPC-informed | 非零指令范围 | 正 / 负 / 零 | 主指令采样 |
| --- | ---: | ---: | --- | ---: | ---: |
| 前进与后退 | 150 | 0 / 150 | vx −0.50 至 +1.00 m/s | 100 / 50 / 0 | 30% |
| 左右侧移 | 80 | 72 / 8 | vy ±0.40 m/s | 40 / 40 / 0 | 36% |
| 正反向偏航 | 200 | 102 / 98 | wz ±1.00 rad/s | 100 / 100 / 0 | 24% |
| 多轴复合 | 0 | 0 / 0 | — | 0 / 0 / 0 | 0% |
| 静止 | 1 | 0 / 1 | (0, 0, 0) | 0 / 0 / 1 | 10% |

三条单轴网格步长均为 0.01，每轴各有正负两方向 0.01–0.10 的合格参考。原计划的 15% 复合指令份额按 25:30:20 分配给三类移动指令。每类先均衡选方向，再按 60%/25%/15% 选幅值档，阈值为 0.10 和 0.20。后退上限来自库的实测覆盖。严格用三轴百分位整数键索引。无对应条目的复合指令直接拒绝。跨类别切换使用两个各自受支持的指令。

使用既有物理验收脚本对 431 条轨迹重新核对文件摘要、字段、标记、命令包络和 50 Hz 时间轴，431 条通过。四腿与四轮顺序为 FL、FR、RL、RR，四元数为 wxyz。MPC 记录的根部线速度和角速度为世界坐标。RSI 写入 MuJoCo 时保留世界系线速度，把角速度旋转到机身坐标。跟踪使用去掉横滚和俯仰后的航向平面线速度，以及和 MJLab 约定一致的机身角速度 z 分量。[验收数据](data/omni/incremental.json)

## 参考窗口和调度

每个合格指令只在自己的连续稳态窗口内选相。74 条侧移片段为 32 步周期，其余为 43、59 或 109 步。198 条偏航片段识别出周期，范围为 32–248 步，另两条 ±0.01 rad/s 仅观测到一组有效对角换撑，使用包含该摆动段的连续窗口。150 条轮式直行和站立各使用一个 16 步窗口。非周期片段最多八个候选。周期片段保留逐帧相位搜索。

搜索分别存储连续 clip 和候选端点，按候选数与窗口长度分组并限制每块大小。2048/H16 的首次全向短测仍在物理反向分配工作区时遇到 OOM。修复后只在 PyTorch 反向中重算已选相的 Huber 代价，保留完整历史梯度与物理 VJP。更新公式、Actor、PD、动作尺度、物理子步和固定 Warp 源码延续侧移实现。机身偏航启用既有配置中的相对误差 floor 与双尺度 Huber，零分量保留绝对误差梯度。

每个 episode 最长 500 步，最后 40 步归零。约 20% 的 episode 在第 200–250 步额外切换一次，覆盖启动、提前停车、变速、反向及跨轴运动。零速有独立的整段 episode。40% RSI 从当前指令的合法四轮支撑内帧开始，剩余从普通站姿开始。

在状态 s_t 读取指令 c_t 并产生动作，物理推进至 s_(t+1)，该次奖励仍按 c_t 计算。下一观测写入 c_(t+1)。切换保留物理状态、上一动作和本体历史，边界状态作为新参考有效窗口的第一帧。特权 Critic 延续历史、状态和时间输入，并读取已调度的下一条指令及剩余时间。Actor 仍使用原有的 265 维输入。

## 工程验收

- 431 条参考在各自窗口的自匹配代价为 0。六个动态侧移和偏航组的静态姿态加权代价为 0.067–0.108，反向参考为 0.066–0.150。直行的常关节姿态属于该类专家运动。
- 28 个 RSI 起点覆盖所有现有类别和方向，首个控制步没有跌倒或严重碰撞。强制的 28 次指令切换与独立固定控制重放逐位一致。两步的命令、奖励、历史边界及 Critic 调度观测对拍通过。
- H16 的三种扰动下，128 个环境、6 个方向的批量 HAD 与有限差分余弦为 0.9972、0.9928、0.9994。0.001 扰动下，前后、侧移、偏航和静止的余弦约为 0.993、0.968、1.000、1.000。接触或求解迭代变化会放大个别环境的偏差。[逐组方向导数](data/omni/h16_cohort_gradient.json)
- 2048/H16 工程短测完成 20 次 Actor、320 次 Critic 更新及 655,360 个物理控制步。预热后更新中位数约 3.10 秒，约 10,574 控制步/秒。PyTorch 峰值分配约 3.77 GiB，无非有限数或严重容量溢出。完整状态与 RNG 的 checkpoint 恢复逐位一致，并续到了第 24 次 Actor 更新。缩短周期的验收中保存了定时 checkpoint，再次加载后物理、观测、调度和随机数状态逐位一致。[短测与续训记录](data/omni/engineering.json)

- 原版 MJLab 对 V9 与工程短测权重各跑通了 27 个场景及 59 个逐段结果，生成比较表、曲线和 7 秒 H.264 对比视频。这组输入用于验证评测与渲染链路。[评测验证记录](data/omni/engineering.json)

## 验收命令

从 `supermimic-go2w-had` 仓库根目录执行，沿用 [既有 Warp 固定版本安装](../go2w_had_reference_tracking/implementation.md#隔离环境)。

```bash
WORKSPACE="$(realpath ..)"
REF="$WORKSPACE/go2w-supermimic-reference"
HAD="$WORKSPACE/research/go2w_had"
BANK="$WORKSPACE/supermimic-target/data/go2w_motion_bank"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
V9="$WORKSPACE/runs/go2w_mpc_wbc_reference_20261229_formal/checkpoints/model_21673.pt"
RUN="$WORKSPACE/runs/go2w_had_omni_formal"
PROBE="$WORKSPACE/runs/go2w_had_omni_acceptance"
CFG=tools/go2w_had/config/omni.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$HAD/pr1535:$REF"

mkdir -p "$PROBE"
"$STOCK" tools/go2w_reference/expert_bank_admission.py --bank "$BANK" \
  --output "$PROBE/source_admission.json"
"$HAD/modern-venv/bin/python" -m tools.go2w_had.validate_omni --motion-bank "$BANK" \
  --output "$PROBE/incremental.json"
"$HAD/modern-venv/bin/python" -m tools.go2w_had.validate actor-cohorts --task omni \
  --motion-bank "$BANK" --output "$PROBE/gradient" --num-envs 128 --horizons 16 --directions 6
"$HAD/modern-venv/bin/python" -m tools.go2w_had.train --config "$CFG" \
  --motion-bank "$BANK" --output "$PROBE/batch" --updates 20
"$HAD/modern-venv/bin/python" -m tools.go2w_had.validate_omni --motion-bank "$BANK" \
  --checkpoint "$PROBE/batch/last.pt" --output "$PROBE/checkpoint.json"
"$HAD/modern-venv/bin/python" -m tools.go2w_had.train --config "$CFG" \
  --motion-bank "$BANK" --output "$PROBE/resume" --resume "$PROBE/batch/last.pt" --updates 22
```

## 待启动的正式训练和评测

收到启动指令后，先检查 GPU。续训从选定的最新完整节点恢复，时间预算含保存前的累计训练时间。

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
"$HAD/modern-venv/bin/python" -u -m tools.go2w_had.train --config "$CFG" \
  --motion-bank "$BANK" --output "$RUN"

# 以 120 分钟节点为例
"$HAD/modern-venv/bin/python" -u -m tools.go2w_had.train --config "$CFG" \
  --motion-bank "$BANK" --output "$RUN" --resume "$RUN/checkpoint_07200s.pt"
```

标准 MJLab 评测使用三次普通站姿起步，独立固定档为 10 秒，转换各段为 4 秒，末段停 2 秒。指标包括逐轴 RMSE、稳态偏差、抬轮、相位匹配的接触一致性、轮轴侧滑、关节角误差及抖动、零速漂移和持续 0.30 秒满足阈值的停止响应时间。专家栏使用真实恒速记录。切换视频中的 V9 和 HAD 使用同一个命令脚本。

```bash
export PYTHONPATH="$REF"
EVAL="$RUN/evaluation"
"$STOCK" -m tools.go2w_had.evaluate policy --motion-bank "$BANK" --legacy-source "$REF" \
  --checkpoint "$V9" --label v9 --output "$EVAL/v9"
EVALS=("$EVAL/v9")
for elapsed in $(seq 1800 1800 18000); do
  stamp="$(printf '%05d' "$elapsed")"
  minute="$(printf '%03d' "$((elapsed / 60))")"
  "$STOCK" -m tools.go2w_had.evaluate policy --motion-bank "$BANK" \
    --checkpoint "$RUN/checkpoint_${stamp}s.pt" --label "had_$minute" --output "$EVAL/had_$minute"
  EVALS+=("$EVAL/had_$minute")
done
"$STOCK" -m tools.go2w_had.evaluate compare "${EVALS[@]}" --motion-bank "$BANK" \
  --output "$EVAL/comparison"
MPLBACKEND=Agg "$STOCK" -m tools.go2w_had.plot --metrics "$RUN/metrics.jsonl" \
  --output "$EVAL/training_curves.png"
"$STOCK" -m tools.go2w_had.render --motion-bank "$BANK" \
  --visual-model "$REF/go2w_supermimic/robot/model/go2w.xml" \
  --v9 "$EVAL/v9" --had "$EVAL/had_300" --had-title "HAD 300 min | MJLab" \
  --output "$EVAL/comparison.mp4"
"$STOCK" -m tools.go2w_had.render --motion-bank "$BANK" \
  --visual-model "$REF/go2w_supermimic/robot/model/go2w.xml" \
  --v9 "$EVAL/v9" --had "$EVAL/had_300" --had-title "HAD 300 min | MJLab" \
  --case start_change_direction --case speed_changes --case change_motion_type \
  --output "$EVAL/transitions.mp4"
```

训练日志逐类记录三轴 RMSE、各跟踪代价、碰撞和跌倒事件及按控制步计的发生率、主指令 episode 数和实际控制步占比。整体日志记录 Actor 梯度范数与裁剪、Critic MSE 及价值范围、物理控制步与子步、两网更新、墙钟时间和显存。评测报告、训练曲线和视频的 5 小时正式数据待训练完成后生成。
