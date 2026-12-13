# Go2W Blind 训练加速

2026-12-13，Blind 参考实现性能适配。项目基点 `0a750fd314006c68e5d848063ab497c2450ea369`，参考 SHA `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。CPU 试验在包含待提交改动的工作树执行，各运行的 `resolved_config.json` 保存项目基点、依赖版本、源码输入哈希和实际配置。完整输出位于本机 `artifacts/go2w_reference_reproduction/acceleration-lj9UiL53`。

GPU 检查时另一训练进程 PID 1246013 持有约 4,426 MiB。该任务持续运行期间，本次执行使用 CPU；最新正式配置的 CUDA 基线与候选吞吐、GPU 显存、TF32/BF16 误差、CUDA Graph 探针和正式规模从零短训均待独占 GPU。7.25 小时和 14.51 小时是历史 3,136.66 真实 transitions/s 的预算参照，另计评测、编译与 checkpoint。当前正式配置的 40,000 / 80,000 轮分别包含 81,920,000 / 163,840,000 条真实转移，实测预算以对应转移数除以新稳态吞吐量。 [历史规模数据](data/scale_benchmarks.json)

## 源码迁移与选择

| 已核对分支 | 读取内容及本次用途 |
| --- | --- |
| `experiment/go2-velocity-unilab` · `bc4d172` | Go2 迁移报告的张量布局、控制及 reset 契约，核对当前 UniLab/UniSim 同流与完成信号。 |
| `experiment/go2w-unified-curriculum` · `a9fe674` | 大批量课程、训练资源和更新计数。报告中的 4 h 配置每轮有不同采集与 WM 更新量。 |
| `experiment/go2w-motion-prior` · `90c6db8` | 2,048/4,096 环境的资源使用和历史吞吐，配置与本次 H32 正式训练不同。 |
| `experiment/go2w-tgi-blind` · `ceb5be4` | `learner.py` 的编译粒度和同步点、`networks.py` 的 AMP 分界与 RunningNorm、`replay.py` 的批处理，以及 `env.py`、`manager_terms.py`、`tgi_atlas.py` 的状态读取、控制排布和地形边界。仍采用本次参考资产、Manager 和 Replay 概率。 |

- `--execution queued` 采用同流 Warp 与 Torch 执行。Replay 每个候选 archive 只压缩一次索引，沿用原 RNG、顺序和采样概率。归一化输入复用已压缩的有效索引。重复的末态位姿和 Critic 特征构造被合并，Actor seed 只读取实际使用的 Replay 字段。碰撞、恢复计数和 loss 标量在日志间隔集中读取。有限性检查保留原版短路和 Adam 跳步。 [物理协议和依赖](backend_alignment.md)
- `--compile-learning wm` 编译固定形状的 WM 单步，包括地形扫描、残差预测和损失。H8 完整自回归运行，保留有效前缀、首个碰撞终止、接触可用性以及各自的全局分母。先用有限值替换无效的操作数再计算损失，全无效窗口走原分支，保留其部分参数梯度缺席行为。`all` 额外编译 Critic minibatch loss 和 TD(lambda)。H32 单步编译沿用原入口，可用 `--imagination eager` 或 `compiled` 显式控制。
- `--precision tf32` 为 FP32 矩阵乘启用 PyTorch high 精度模式，允许 TF32。PyTorch 2.11 的 Inductor cache key 使用旧精度 getter，因此与该版本的配置接口一致。`bf16` 仅对 Actor、Critic、Target 与 WM 的 MLP/预测头作用域使用 autocast，输出转回 FP32。物理、积分、坐标、归一化、奖励、生存概率、回报、裁剪和 Adam 状态保持 FP32。
- `--profile-every 0` 对应吞吐测量。`--profile-stages` 测量串行阶段，`--trace --trace-iteration` 保存单轮 Torch profiler trace。JSON 记录实际更新与 rollout 数、稳态采样窗口、内存/利用率样本、Dynamo 图计数和编译时间。一次诊断 trace 覆盖所选轮次的物理开始至下一轮物理开始，包含该区间的学习和采集提交开销。诊断结果单独用来定位阶段成本。
- `train.py`、`reference_source.py`、`training_accumulation.py` 与新补丁、加速函数实现训练选项。`capture_alignment.py`、`evaluate.py`、`validate_accumulation.py` 和 `subset_checkpoint.py` 配套验证。正式算法参数仍由 `blind_training_config.json` 提供，保守路径仅应用原对齐补丁。

历史物理全步骤约 232 ms。若当前仍是该量级，6,000/s 的整轮时间预算为 341.3 ms，物理之外约 109 ms。9,000/s 需要整轮不超过 227.6 ms。当前先通过学习编译与减同步消除额外开销，物理求解本身的 CUDA 提升空间待新诊断验证。

## 本次实测

| CPU 试验 | 参考真实 transitions/s | 候选真实 transitions/s | 观察 |
| --- | ---: | ---: | --- |
| 4 环境，52 轮，eager 串行对照 | 8.68 | 8.56 | queued 约 −1.4%，两侧各 180 次 WM、40 次 Actor、800 次 Critic |
| 6 环境，1,000 轮，从零，已有 imagination 编译对合并候选 | 16.92 | 17.66 | 候选约 +4.4%，两段短训在同机并行执行 |

诊断小样本中 CPU 物理完整 step 中位数 114.55 ms、子步 20.87 ms、额外 forward 18.32 ms、reward 3.40 ms、termination 0.39 ms、Replay 写入 0.04 ms、优先窗口采样 0.82 ms、单次 WM 21.76 ms、Actor 前后向 244.66 ms、单个 Critic minibatch 0.95 ms。阶段嵌套，数值来自同步诊断并混合了 CPU profiler 开销。完整 trace 保存在本机，摘要、单轮 wall time 和性能计数已落盘。 [CPU 摘要及 profiler](data/acceleration_cpu_summary.json) · [逐轮 CSV](data/acceleration_cpu_iterations.csv)

候选公开权重 CPU 评测为 **27/27**，与上一份对齐报告逐例记录相同。正负侧移全程目标轴 RMSE 均值为 0.02795 / 0.02422 m/s，20 cm 连续上楼 6.36–6.56 s、下楼 6.08–6.36 s。候选评测使用 2,048 环境续训派生文件，Actor 权重已与公开文件逐张量核对一致。 [逐例结果](data/acceleration_public_eval_cpu.json) · [CSV](data/acceleration_public_eval_cpu.csv)

固定动作带含 Replay 的最大差异为 0。压力掩码的合并 FP32 梯度通过原阈值。全零 WM 掩码时，沿用的 imagination 编译与 eager 的 Actor 梯度相对 L2 为 2.83×10⁻⁴，超出 2×10⁻⁴ 阈值；两侧均使用原 imagination 编译时该用例的梯度误差为 0。保留这一独立复现，作为 CUDA 数值验收的检查项。 [物理对拍](backend_alignment.md) · [梯度明细](gradient_accumulation_validation.md)

## 独占 GPU 复验

从当前仓库根目录运行。conda 提供 UniLab/UniSim 源码审计环境，训练入口使用已对齐、含 MJLab 的参考 venv。先用现有 256 窗口的真实 Replay fixture 对照数值，再在同一初始化 checkpoint 上测完整训练吞吐。以下 low/mixed/high 只调整初始地形等级，后续课程由原训练器控制。

```bash
base=/home/yifeiy/ws_go2_unilab
ref="$base/go2w-supermimic-reference"
artifact="$base/artifacts/go2w_reference_reproduction"
py="$artifact/venv/bin/python"
pt="$ref/logs/go2w_terrain_v7_40000/model_40000.pt"
fixture="$artifact/alignment-20261213-152159-przW/aligned_fixture.pt"
cfg=tools/go2w_reference/blind_training_config.json
out=$(mktemp -d "$artifact/acceleration-XXXXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$out/inductor" TORCHINDUCTOR_COMPILE_THREADS=1
export WARP_CACHE_PATH="$artifact/cache/warp"
unset CUDA_VISIBLE_DEVICES
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

compare() {
  local name=$1
  shift
  "$py" -B tools/go2w_reference/validate_accumulation.py --device cuda:0 \
    --reference "$ref" --fixture "$fixture" --checkpoint "$pt" --output "$out/gradient_$name.json" "$@"
}
compare micro --batch 4096 --wm-batch 2048 --wm-micro-batch 2048 --compile --micros 2048 1024 512
compare execution --batch 256 --micros 128 --match-micro --compile --candidate-execution queued
compare compilation --batch 256 --micros 128 --match-micro --stress-masks \
  --candidate-execution queued --candidate-compile-learning all --candidate-compile-imagination
for precision in tf32 bf16; do
  compare "$precision" --batch 256 --micros 128 --match-micro --compile \
    --candidate-precision "$precision"
done
compare fixed_baseline --compile --batch 4096 --micros 1024 --wm-batch 2048 \
  --wm-micro-batch 2048 --replay-iterations 40
compare fixed_candidate --compile --batch 4096 --micros 1024 --wm-batch 2048 \
  --wm-micro-batch 2048 --replay-iterations 40 --candidate-execution queued --candidate-compile-learning all
for terrain in low mixed high; do
  "$py" -B tools/go2w_reference/subset_checkpoint.py "$pt" "$out/terrain_$terrain.pt" \
    --envs 2048 --terrain-profile "$terrain"
done
bench() {
  local name=$1 terrain=$2
  shift 2
  "$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
    --profile "$out/${name}_$terrain.json" "$@" -- --resume "$out/terrain_$terrain.pt" \
    --iterations 40650 --save-interval 40650 --output "$out/${name}_$terrain"
}
for terrain in low mixed high; do
  bench baseline "$terrain" --profile-every 0
  bench execution "$terrain" --profile-every 0 --execution queued
  bench compilation "$terrain" --profile-every 0 --compile-learning all
  bench tf32 "$terrain" --profile-every 0 --precision tf32
  bench bf16 "$terrain" --profile-every 0 --precision bf16
  bench combined "$terrain" --profile-every 0 --execution queued --compile-learning all
done
TORCH_LOGS=recompiles,graph_breaks bench diagnostic high --profile-every 30 --profile-stages \
  --trace "$out/diagnostic_trace.json" --trace-iteration 320 --execution queued --compile-learning all
```

训练端重新构建 Replay，保留 300 轮 warmup；650 轮续训约有 350 轮完整 Actor/WM/Critic 更新。试验以相同初始 checkpoint 和地形条件对照，每个高地形初始 profile 的环境类别相同。整批 CUDA 梯度测验如果在整批参考运行即遇到 OOM，记录该结果，并重新以已验证可容纳的相同微批对比候选。依次对相同高地形 checkpoint 另跑 `--imag-micro-batch 4096/2048/1024/512`，每个值使用独立输出目录。8,192 有效 Batch 的研究量级可用 `--imag-batch 8192 --imag-micro-batch 1024` 单独压测。

```bash
"$py" -B tools/go2w_reference/capture_alignment.py --aligned --device cuda:0 --reference "$ref" \
  --checkpoint "$pt" --action-tape "$fixture" --output "$out/reference_physics.pt"
"$py" -B tools/go2w_reference/capture_alignment.py --aligned --device cuda:0 --execution queued \
  --reference "$ref" --checkpoint "$pt" --action-tape "$fixture" --output "$out/queued_physics.pt"
"$py" -B tools/go2w_reference/capture_alignment.py \
  --compare "$out/reference_physics.pt" "$out/queued_physics.pt" --output "$out/physics.json"
"$py" -B tools/go2w_reference/evaluate.py --aligned --device cuda:0 --execution queued \
  --reference "$ref" --checkpoint "$pt" --output "$out/public_eval" \
  --select stop forward_+0.30 backward_-0.30 lateral_+0.20 lateral_-0.20 yaw_+0.40 yaw_-0.40 up_L5 down_L5
```

同样使用新输出目录跑从零训练。当前保守正式命令为第一条。第二条用于 GPU 验收从零候选，设为正式配置前按 1,000 至 2,000 轮和相同种子比较训练趋势及固定指令能力。数值、能力和稳态性能通过后再用候选运行正式 40,000 轮，使用测得最快的正式微批配置。

```bash
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
  --profile "$out/reference_train.json" --profile-every 0 -- --output "$out/reference_train"
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
  --profile "$out/candidate_short.json" --profile-every 0 --execution queued --compile-learning all \
  -- --iterations 1000 --save-interval 100 --output "$out/candidate_short"
```

在独占时段用最小 Torch 图直接测试该驱动的学习侧捕获。训练阶段的物理图能力仍由 MJLab 检查，Inductor 图需要另外验证实际模型。

```bash
"$py" -B - <<'PY'
import torch

x = torch.ones(1024, device="cuda")
y = torch.zeros_like(x)
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    y.copy_(x).add_(x)
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    y.copy_(x).add_(x)
graph.replay()
torch.cuda.synchronize()
assert torch.equal(y, x + x)
print("Torch CUDA Graph capture and replay passed")
PY
```
