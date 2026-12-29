# Go2W HAD 分段优化与阶段验收

正式后训练停在 Phase A 验收。固定动作的局部优化有效，分段 HAD 的闭环 Actor 更新没有在 `±0.05 m/s` 上同时改善轮腿轨迹和换撑。同一 H32 在真实 Replay 起点的前向重复也出现超过验收容差的差异。Phase B 共享回报方案保留为实验选项，Phase C 的 106 次有效 Actor 更新对照和 30 分钟后训练未启动。[梯度审计](gradient_audit.md) · [共享回报设计](critic_objective_design.md)

## 同一起点的小规模 Actor 优化

分别录制正负两个方向的四类训练箱体状态，包括站立、`0.05 m/s` 浅卸载、`0.40 m/s` 对角运动和 `0.05 m/s` 专家 RSI。各方法从 `model_21673.pt` 的同一 Actor、归一化状态和 Adam 动量开始，在固定四条 H32 轨迹上各执行 3 次梯度更新，学习率沿用 `5.94448e−5`。每步按原训练进行梯度限幅。Actor、WM、HAD 均使用相同速度目标和参考库。在独立的原版 MJLab 进程加载各次 Actor 参数并闭环运行 32 步。这里使用短局部轨迹，和普通站姿启动的长时正式评测分开统计。[正向数据](data/actor_positive_stock.json) · [负向数据](data/actor_negative_stock.json)

| 方法 | +0.05 实测均速 m/s | −0.05 实测均速 m/s | +0.05 轮腿代价 | −0.05 轮腿代价 | +0.05 / −0.05 横滚 RMS ° |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 V9 | 0.0493 | −0.0492 | 0.03835 | 0.03964 | 1.37 / 1.55 |
| WM H32 | 0.0504 | −0.0457 | 0.03796 | 0.04036 | 1.19 / 1.16 |
| HAD H32 | 0.0534 | −0.0483 | 0.04022 | 0.04021 | 1.59 / 1.47 |
| HAD H4 | 0.0498 | −0.0484 | 0.04104 | 0.04223 | 1.60 / 1.88 |
| HAD H8 | 0.0485 | −0.0477 | 0.03972 | 0.04235 | 1.53 / 1.89 |
| HAD H16 | 0.0467 | −0.0515 | 0.04125 | 0.04286 | 1.68 / 2.03 |

表中是普通的低速浅卸载起点。各方法在两个该类工况均观察到零次有效连续对角换撑。H8 在正向四类工况汇总的 stock 目标下降约 `0.0020`，负向上升约 `0.0008`。汇总目标含末端 Critic，因此验收同时使用单档物理指标。高速也存在双向差异，例如 H8 后 `+0.40` 的实测均速为 `+0.3890 m/s`，`−0.40` 为 `−0.3829 m/s`。各方向、优化步和全部四类状态保存在原始数据中。[正向逐步数据](data/actor_positive_stock.json) · [负向逐步数据](data/actor_negative_stock.json)

固定动作序列单独优化 3 次后，HAD H32 的含 bootstrap 目标在正、负方向分别下降 `0.00318` 和 `0.00336`。三个分段长度也降低了该动作目标，所有低速浅卸载样例仍无连续对角换撑。固定动作优化的收益没有稳定迁移到闭环 Actor 参数更新。[动作序列正向重放](data/actions_positive_stock.json) · [动作序列负向重放](data/actions_negative_stock.json)

对产生可重复前向的 `CONTACTS|CONSTRAINT`，另做相同三步 Actor 优化和原版 MJLab 重放。H8 的正、负向浅卸载轮腿代价分别由 `0.03835 / 0.03958` 增至 `0.03998 / 0.04229`，换撑数仍为零。H4 和 H16 在两侧同样增加了轮腿代价。固定约束顺序改善了前向重复性，未达到本轮低速步态验收条件。[稳定排序正向对照](data/stable_actor_positive_stock.json) · [稳定排序负向对照](data/stable_actor_negative_stock.json)

另做一次更新的 Adam 探针，起点和梯度定义与上述对照一致。继承原动量时，5 种方法、两个方向的第一次更新和当前负梯度的余弦约为 `0.30–0.39`。重建 Adam 的检查仅用于判断该影响，局部闭环结果依旧因方向和时域而异，未形成一个能在双向改善浅卸载的 Adam 设置。[继承动量正向](data/actor_positive_adam.json) · [继承动量负向](data/actor_negative_adam.json) · [新 Adam 正向](data/fresh_adam_positive_stock.json) · [新 Adam 负向](data/fresh_adam_negative_stock.json)

## 实际运行范围

- 求解器扫描使用 10、20、50 次 Newton。训练物理配置保留 10 次 Newton、20 次线搜索。
- Actor 和动作序列探针执行了限定次数的优化器更新，以及原版 MJLab 重放。探针权重保存在独立实验目录。
- 工程验证中，WM 侧移对照入口在 32 环境执行了 1 次 Actor 更新及 20 次 Critic 更新，WM 更新次数保持不变。已按有效 Actor 更新数选取权重，并在原版 MJLab 跑通八档评测。[WM 权重清单](data/wm_smoke_manifest.json) · [评测入口校验](data/wm_smoke_evaluation.csv)
- 因果共享回报仅做了 32 环境、64 条窗口的冻结 GPU 短测。在原奖励下，H8 分段通过 2048 环境、4096 条窗口、1024 微批的冻结前后向验证。完整批量前后向共耗时 `30.61 s`，PyTorch 峰值分配 `4408 MiB`。工程短测均产生有限梯度和 TD 目标，更新计数为零。[共享回报短测](data/causal_shared_preflight.json) · [完整批量短测](data/full_batch_h8_preflight.json)
- 主实验未选定分段长度。现有正式 H32 HAD 结果作为历史基线保留。未执行共享 Critic 的优化器预热、106 次更新对照或 30 分钟正式后训练。因此没有新的正式策略评测曲线和视频。

## 复现

使用[现有隔离环境](../go2w_had_reference_tracking/implementation.md#隔离环境)。以下命令从 `supermimic-go2w-had` 根目录执行。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
export TORCHINDUCTOR_COMPILE_THREADS=2
WORKSPACE="$(realpath ..)"
STOCK=/home/yifeiy/miniconda3/envs/supermimic/bin/python
HAD="$WORKSPACE/research/go2w_had"
REF="$WORKSPACE/go2w-supermimic-reference"
BANK="$WORKSPACE/supermimic-target/data/go2w_motion_bank"
BASE="$WORKSPACE/runs/go2w_mpc_wbc_reference_20261229_formal/checkpoints/model_21673.pt"
TRACKING="$PWD/tools/go2w_reference/reference_tracking_expert_config.json"
RUN="$(mktemp -d "$WORKSPACE/runs/go2w_had_gradient_value.XXXXXX")"
COMMON=(--reference "$REF" --checkpoint "$BASE" --motion-bank "$BANK")
TRAIN=(--reference "$REF" --aligned --config tools/go2w_reference/v9_reference_expert_training_config.json
       --optimization-config tools/go2w_reference/precision_post_training_config.json
       --motion-estimation-config tools/go2w_reference/motion_estimation_config.json
       --execution queued --precision fp32 --compile-learning imagination --profile-every 0)
RESUME=(--reference-stage C --motion-bank "$BANK" --reference-tracking-config "$TRACKING" --resume "$BASE")

had_python() {
  PYTHONPATH="$HAD/pr1535" "$HAD/modern-venv/bin/python" -u "$@"
}

had_train() {
  local label="$1"
  shift
  mkdir -p "$RUN/$label"
  had_python tools/go2w_reference/train.py "${TRAIN[@]}" --dynamics-backend had \
    --profile "$RUN/$label/profile.json" -- "${RESUME[@]}" --output "$RUN/$label/checkpoints" "$@" \
    >"$RUN/$label/training.log" 2>&1
}
```

先按[求解器审计](gradient_audit.md#复现)录制 `stock_plus` 与 `stock_minus`。下列动作及 Actor 探针把优化与评测放在两个环境中。已运行的 Adam 检查把 Actor 步数改为 `1`，并添加 `--fresh-actor-adam`。

```bash
for SIGN in plus minus; do
  PROBE=("${COMMON[@]}" --snapshot "$RUN/stock_$SIGN/trajectory.npz" --segments 32 4 8 16)
  had_python tools/go2w_reference/probe_had_actor.py "${PROBE[@]}" \
    --optimization-steps 3 --output "$RUN/actions_$SIGN.json"
  "$STOCK" tools/go2w_reference/probe_had_actor.py "${PROBE[@]}" \
    --replay-actions "$RUN/actions_$SIGN.npz" --output "$RUN/actions_${SIGN}_stock.json"
  had_python tools/go2w_reference/probe_had_actor.py "${PROBE[@]}" \
    --actor-optimization-steps 3 --output "$RUN/actor_$SIGN.json"
  "$STOCK" tools/go2w_reference/probe_had_actor.py "${PROBE[@]}" \
    --replay-actors "$RUN/actor_$SIGN.pt" --output "$RUN/actor_${SIGN}_stock.json"
  had_python tools/go2w_reference/probe_had_actor.py "${PROBE[@]}" \
    --actor-optimization-steps 3 --stable-constraints --output "$RUN/stable_actor_$SIGN.json"
  "$STOCK" tools/go2w_reference/probe_had_actor.py "${PROBE[@]}" \
    --replay-actors "$RUN/stable_actor_$SIGN.pt" --output "$RUN/stable_actor_${SIGN}_stock.json"
done
```

### 后续训练入口

以下命令给出阶段通过后的计划。`SEGMENT` 需由通过验收的分段配置提供。迭代上限由原始 checkpoint 的 21673、300 轮 Replay 预热、可选的 Critic 预热和 106 次有效 Actor 更新相加得到。固定迭代预算的评测按 manifest 中的实际 Actor 更新计数选择 checkpoint。

```bash
# 基线和分段组均使用平地侧移分布，固定已训练的 WM 权重。
mkdir -p "$RUN/wm_control"
"$STOCK" -u tools/go2w_reference/train.py "${TRAIN[@]}" --lateral-wm-control --imagination eager \
  --profile "$RUN/wm_control/profile.json" -- "${RESUME[@]}" \
  --output "$RUN/wm_control/checkpoints" --iterations 22079 \
  >"$RUN/wm_control/training.log" 2>&1
had_train had_h32 --iterations 22079 --had-bptt-segment 32
had_train had_segmented --iterations 22079 --had-bptt-segment "${SEGMENT:?set a validated segment length}"

# 只拟合 Critic，独立检查同样的 20 轮预热预算。
for VALUE in causal_body causal_shared; do
  had_train "${VALUE}_critic" --iterations 21993 --critic-warm-start-only \
    --motion-value "$VALUE" --had-bptt-segment "$SEGMENT"
done

# 校准通过后，从同一原始权重重跑，预热与 Actor 更新连续进行。
for VALUE in causal_body causal_shared; do
  had_train "$VALUE" --iterations 22099 --motion-critic-warmup 20 \
    --motion-value "$VALUE" --had-bptt-segment "$SEGMENT"
done

# 验收后才为选中的配置使用连续 30 分钟预算。
mkdir -p "$RUN/timed"
had_python tools/go2w_reference/train.py "${TRAIN[@]}" --dynamics-backend had \
  --profile "$RUN/timed/profile.json" --seconds 1800 --checkpoint-seconds 600 -- \
  "${RESUME[@]}" --output "$RUN/timed/checkpoints" --iterations 100000 \
  --motion-value "${VALUE:?set the validated motion-value mode}" --motion-critic-warmup 20 \
  --had-bptt-segment "$SEGMENT" >"$RUN/timed/training.log" 2>&1
```

### 评测与视频

评测使用原版 MJLab、普通站姿和相同的八个正负侧移命令。固定迭代组使用 `--actor-updates 106`。定时组移除此选择参数，由评测入口检查 0、10、20 和 30 分钟的权重清单。

```bash
"$STOCK" -u tools/go2w_reference/evaluate_had_checkpoints.py --reference "$REF" \
  --motion-bank "$BANK" --tracking-config "$TRACKING" --checkpoints "$RUN/had_segmented/checkpoints" \
  --baseline "$BASE" --output "$RUN/evaluation" --seed 2026 --seconds 10 --repeats 3 --actor-updates 106
for VIEW in side oblique; do
  PYTHONPATH="$PWD" "$STOCK" -u tools/go2w_reference/render_reference_tracking.py \
    --motion-bank "$BANK" --visual-model "$REF/go2w_supermimic/robot/model/go2w.xml" \
    --baseline-evaluation "$RUN/evaluation/before" --evaluation "$RUN/evaluation/updates_106" \
    --output "$RUN/evaluation/media" --axes vy --targets .05 .20 --view "$VIEW"
done
```
