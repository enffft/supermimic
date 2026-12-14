# Go2W Blind 从零训练验证

2026-12-14 正式尺寸从零训练在 60,000 轮按预算正常结束。全程 4,201.5 真实 transitions/s，终点权重通过固定评测 27/27。 [长训、课程与评测](long_run_evaluation.md)

2026-12-13，运行源码提交 `88e75ea`，参考项目固定在 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。GPU 是 RTX 4070 SUPER 12 GB。检查时该卡有其他训练任务，CUDA 编译等价、2048 环境高地形显存压力测试和正式规模从零短训均待实测。此次另行执行了 CPU 训练链路验证，完整训练仍以原作者 MJLab/Warp GPU 后端为目标。 [对齐结果](implementation_alignment.md) · [梯度验证](gradient_accumulation_validation.md)

## CPU 从零短训与早期趋势

随机种子 0，16 个环境，Actor 128/64 × H32，WM 128/64 × H8，参考 OU、课程和 300 轮预热。FP32、Inductor 编译开启。400 轮用时 408 秒，共 6,400 条真实转移。实测 WM 更新 1,572 次，Actor 100 次，Critic 2,000 次，想象转移 409,600 条。没有跳过非有限更新或发生无效环境恢复。停在预先指定的第 400 轮。

| 训练指标 | 25 轮 | 300 轮 | 400 轮 |
| --- | ---: | ---: | ---: |
| WM loss（当前 Replay batch） | 4.858 | 1.232 | 0.878 |
| 训练 vx MAE，m/s | 0.306 | 0.469 | 0.327 |
| 训练 vy MAE，m/s | 0.092 | 0.089 | 0.098 |
| 训练 wz MAE，rad/s | 0.376 | 0.538 | 0.398 |
| Actor 累计更新 | 0 | 0 | 100 |

固定评测用种子 2026。300 和 400 轮在作者后端的停止、前进和侧移均为 0/3，触发非轮碰撞的次数由 3/3 降至 0/3。原生 MuJoCo 两个节点均为 0/12。400 轮禁用探索后，非轮碰撞使回合终止的次数由 11/12 降为 0/12。+0.30 m/s 指令的稳态实际速度只有 −0.0035 m/s，主要改善是避免碰撞，移动跟踪能力尚未出现。WM loss 使用每轮抽取的训练数据，变化也受 Replay 内容影响。试验规模较小，真实采集与想象转移的比例和正式配置不同。 [早期逐例](data/scratch_cpu_evaluations.json) · [训练指标](data/scratch_cpu_training.json) · [CSV](data/scratch_cpu_training.csv) · [曲线](figures/scratch_cpu_training.png)

稳态每轮约 1.39 秒，11.5 真实转移/s、2,957 想象转移/s。单次 WM 79 ms，Actor 前后向和裁剪更新合计 445 ms，Critic 含数据准备约 154 ms，首次策略轮相对稳态多 30.6 秒。完整第 300 和 400 轮权重在本机 `artifacts/go2w_reference_reproduction/alignment-20261213-152159-przW/scratch_cpu_seed0/model_{300,400}.pt`。通过 `weights_only=True` 重载四组保存文件，恢复 Python、NumPy 和 Torch CPU 后抽样一致，下一轮 LR 同原调度。 [Checkpoint 核验](data/scratch_cpu_checkpoint_validation.json)

从工作区根目录复跑 CPU 短训。变量同基线对齐报告，使用新目录。 [变量和环境](implementation_alignment.md)

```bash
export TORCHINDUCTOR_CACHE_DIR="$artifact/cache/inductor_cpu" TORCHINDUCTOR_COMPILE_THREADS=1
run="$out/scratch_cpu_seed0"
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" \
  --config tools/go2w_reference/blind_training_config.json --profile "$run.json" --profile-every 20 -- \
  --device cpu --num-envs 16 --iterations 400 --wm-batch 128 --wm-micro-batch 64 \
  --imag-batch 128 --imag-micro-batch 64 --log-interval 25 --save-interval 100 --output "$run"
```

## 正式配置与预算

基线使用 2,048 环境、Replay 512、WM 2,048 × H8 且每轮 4 次更新、Actor 4,096 × H32、Critic 5 epoch × 4 minibatch、预热 300。Actor 微批初选 1,024，WM 微批 2,048。保留原始 1,000 轮 Actor LR ramp、20,000 轮保持后 20,000 轮余弦衰减，以及原始课程和探索。稳态每轮想象与实际交互比 64，40,000 轮共 81,920,000 次实际交互。参考 4,096 环境的交互预算为 163,840,000 次，两个配置的 Replay 容量和 WM 训练量与真实数据的比值也不同。 [正式配置](../../../tools/go2w_reference/blind_training_config.json)

历史同卡、2,048 环境、整批 Actor 4,096 的短程基准约 3,137 真实转移/s。按该速率折合约 7.25 小时完成 40,000 轮，另计评测、编译及地形课程开销。这是旧整批运行的预算参照。新微批速度以高等级地形压力测试实测为准，估算采用 `81,920,000 / 稳态真实转移每秒`。对齐入口记录完整迭代、WM 更新、Actor 前后向和 Critic 阶段时间、整卡采样峰值、PyTorch allocated/reserved 峰值与 Warp CUDA 内存池高水位。NVML 进程用量减去 PyTorch reserved 用于估计 Warp 等非 PyTorch 分配。首次策略更新超出稳态的时间用于估计编译开销。 [历史规模数据](data/scale_benchmarks.json)

正式训练保存 Actor、WM、在线与 Target Critic、全部 RunningNorm、三组 Adam 状态、下一轮调度位置和当前 LR、轮次/更新计数、两种课程状态、Python/NumPy/Torch 的 RNG 状态及完整 resolved config。每次运行同时记录固定参考 SHA、项目 SHA 和参与运行的文件哈希。恢复会重置仿真状态，并按原版流程在 warmup 期间重新采集 Replay。全量 Replay、OU 历史和物理积分状态未包含在 checkpoint。

## 待执行的 CUDA 验收命令

先设置基线对齐报告中的 shell 变量，待 GPU 空闲运行下列短测。压力组只用已保存课程状态的 40,000 轮派生 PT，原训练配置的 Replay 会重新填充。该 PT 来自历史独立实验，含 854 个最高级环境，入场地形等级均值约 4.0。之后跑 2,048 环境、300 轮预热的从零阶段，观察 300、1000、2000、4000、8000 轮固定评测。 [派生记录](data/v7_40000_env2048.json) · [基线对齐报告](implementation_alignment.md)

```bash
unset CUDA_VISIBLE_DEVICES
cfg=tools/go2w_reference/blind_training_config.json
export WARP_CACHE_PATH="$artifact/cache/warp"
export TORCHINDUCTOR_CACHE_DIR="$artifact/cache/inductor" TORCHINDUCTOR_COMPILE_THREADS=1
nvidia-smi
"$py" -B tools/go2w_reference/validate_accumulation.py \
  --reference "$ref" --fixture "$out/original_fixture.pt" --checkpoint "$pt" \
  --output "$out/gradient_cuda.json" --device cuda:0 --compile
stress_pt="$artifact/training/v7_40000_env2048.pt"
for shape in '4096 4096' '4096 2048' '4096 1024' '8192 2048' '8192 1024'; do
  read -r effective micro <<< "$shape"
  run="$out/stress_${effective}_${micro}"
  "$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
    --profile "$run.json" --profile-every 1 -- --output "$run" --resume "$stress_pt" \
    --warmup 12 --iterations 40028 --save-interval 40028 --log-interval 4 \
    --imag-batch "$effective" --imag-micro-batch "$micro"
done
```

完成 CUDA 验收后，从随机初始化启动的正式命令如下。该命令的调度目标为 40,000 轮，本次未执行。若只做第一次早期验证，添加 `--iterations 1000 --save-interval 100`，原始 LR 与课程仍按真实轮次计算。

```bash
run="$out/blind_locomotion_$(date +%Y%m%d-%H%M%S)_seed0"
"$py" -B tools/go2w_reference/train.py --aligned --reference "$ref" --config "$cfg" \
  --profile "$run.json" --profile-every 25 -- --output "$run"
```

## 性能适配后的 CPU 从零短训

两组均从 seed 0 开始，6 个 CPU 环境、Actor 有效批 16/微批 8、WM 16/16、H32/H8、300 轮 warmup，沿用正式模型宽度、课程、奖励、每轮 4 次 WM 和 5×4 Critic。参考组使用原 imagination 编译；候选组启用 queued、WM、TD(lambda) 及 Critic 编译。各完成 1,000 轮、6,000 真实转移、3,972 次 WM、700 次 Actor/Target Critic 和 14,000 次 Critic 更新。两组非有限更新与无效环境恢复均为 0。 [训练数据](data/acceleration_short_training.csv) · [训练曲线](figures/acceleration_short_training.png)

| 第 1,000 轮与最后日志区间 | 参考 | 候选 |
| --- | ---: | ---: |
| WM loss | 1.3281 | 1.1042 |
| Actor objective | −5.8013 | −5.5752 |
| Critic loss | 0.00554 | 0.01376 |
| vx/vy/wz MAE | .279/.158/.383 | .167/.094/.318 |
| 50 轮内终止 | 2 | 0 |
| 累计非轮碰撞终止 | 60 | 59 |
| 整段循环耗时 | 349.66 s | 342.15 s |

两条训练轨迹在预热阶段一致到 FP32 容差，进入学习后逐渐分离。候选 Critic loss 在 600 轮约 0.396，随后回落。1,000 轮固定指令抽检使用种子 2026，参考与候选的停止、前进和正向侧移均为 0/3。训练 MAE 来自采集命令分布，固定命令结果反映独立闭环能力。两组用较小并发和批量，且在同一台 CPU 上并行运行，耗时只记录本次短训。 [小规模能力结果](data/acceleration_short_evaluation_cpu.json)

GPU 空闲后补跑 2,048 环境的 CUDA 基线和快速续训对照。参考 FP32 稳态为 3,443.5 真实 transitions/s，40,000 / 80,000 轮预算为约 6.61 / 13.22 小时，另计评测、编译和 checkpoint。合并候选快速对照提速 23.6%，但在线 WM loss 差异和一次设备侧断言尚待定位，正式仍采用参考执行。正式规模 GPU 从零短训和长程训练留待后续。 [GPU 快速验收和瓶颈](training_acceleration.md)

## CUDA Stream 修复后的正式尺寸短训

使用修复后的 FP32 queued 与全学习编译，2,048 个环境、seed 0、完整 300 轮预热，从随机权重完成 1,000 轮。实测 2,048,000 次真实交互，WM/Actor/Critic 分别更新 3,972/700/14,000 次，无 CUDA 710、非有限更新跳步或无效环境恢复。训练窗口稳态 4,246.5 真实 transitions/s，循环耗时约 423.4 s，整卡采样峰值 7,037 MiB。第 300/1,000 轮的 WM loss 为 2.054/1.336，终点 Actor objective −6.707、Critic loss 0.0229。此短训用于验证训练链路，长程能力继续由公开权重回归和未来正式训练评价。

同一混合地形 checkpoint 的 650 轮对照以修复组 4,292.0、参考组 3,377.4 transitions/s 收尾。按同一稳态估算，40,000 轮分别约 5.30 和 6.74 小时，另计编译、评测和 checkpoint。 [专项报告](acceleration_debugging.md) · [训练逐点 CSV](data/acceleration_debug_training.csv)
