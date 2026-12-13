# 大批量梯度累积验证

2026-12-13，基线实现 `88e75ea`，参考源码 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。验证加载公开 40,000 轮完整 PT 的模型、归一化和 Adam 状态，从固定物理动作带采集 Replay。 [实现](../../../tools/go2w_reference/training_accumulation.py) · [验证工具](../../../tools/go2w_reference/validate_accumulation.py)

Actor 原目标为每条轨迹的折扣、生存加权回报及末端 bootstrap，然后沿轨迹维求均值。一次采样完整有效批次，在训练入口预生成整批每个时间步的观测噪声，按轨迹切分并保留 H32 的时间梯度。每个微批的均值乘以轨迹数占比，反传后释放图，最后执行原版全局范数与元素裁剪和一次 Adam。使用显式噪声的编译路径与 eager 路径保持相同噪声分布。PyTorch 编译器内部随机流与显式 eager 抽样存在实现差异。Critic 接收按时间优先顺序组装的全部 detached 输入和 TD(λ) 目标，保持随机排列、5 epoch × 4 minibatch 和末尾一次 Target Critic 更新。

WM 保持 H8 自回归、接触及力损失和非轮碰撞 BCE。动力学与接触用全批次有效前缀数归一化，碰撞使用到首个终止为止的有效碰撞标签总数。先计算两个全局分母，再对各微批的损失分子反传。每次抽样一次，原版每轮 4 次独立更新。Runner 保持参考 FP32，未加 AMP 或 GradScaler。

| FP32，有效批量 256 | 微批 128 | 微批 64 | 微批 32 |
| --- | ---: | ---: | ---: |
| CPU eager Actor 梯度相对 L2 | 2.16e−5 | 1.29e−5 | 2.08e−5 |
| CPU compiled Actor 梯度相对 L2 | 2.63e−5 | 2.05e−5 | 2.51e−5 |
| WM 梯度相对 L2（两组相同） | 2.91e−7 | 2.78e−7 | 3.02e−6 |
| CPU compiled Critic TD(λ) 相对 L2 | 8.66e−8 | 1.01e−7 | 1.81e−7 |

所有常规 Actor/WM 梯度余弦均高于 0.999999999，裁剪前后通过门禁。Actor objective 最大绝对误差 9.54e−7。每个方案实际观测到 Actor/WM 各 1 次 Adam，Critic 20 次，Target 1 次，使用相同 CPU 随机流且归一化缓存逐元素相同。数据还保存裁剪结果、参数变化和 Adam 两阶矩。常规编译组的 Critic 参数相对 L2 最大 8.64e−7。人工改变窗口前缀与标签，255/63 仍通过 Actor、WM 梯度验证，该压力例的 Critic 参数相对 L2 为 1.49e−4，第一矩相对差异 0.735，20 次更新对微小的想象输入差异更敏感。65/32 零掩码例的 WM loss 和梯度均为零，参考与累积覆盖相同的参数级 Adam 计数。 [Eager](data/accumulation_eager.json) · [Inductor CPU](data/accumulation_compiled_cpu.json) · [不等批量](data/accumulation_uneven.json) · [零掩码](data/accumulation_zero_masks.json)

```bash
TORCHINDUCTOR_COMPILE_THREADS=1 "$py" -B tools/go2w_reference/validate_accumulation.py \
  --reference "$ref" --fixture "$out/original_fixture.pt" --checkpoint "$pt" \
  --output "$out/gradient_cpu.json" --compile
```

## 大批量计算图压力测试

CPU eager 取固定真实 Replay 窗口和 imagination 起点做有放回抽样。每组独立进程，执行一轮 WM 2,048/512 × H8 的有效更新，及表中 Actor × H32 的有效更新。六组均观测到 WM 1 次、Actor 1 次、Critic 20 次更新。主机共享负载和进程首次调用开销计入数据。RSS 是进程峰值，所列时间只包含神经网络阶段。

| Actor 有效批量 | Actor 微批 | CPU 进程峰值 MiB | Actor + Critic 秒 |
| ---: | ---: | ---: | ---: |
| 4,096 | 2,048 | 4,506 | 27.3 |
| 4,096 | 1,024 | 2,714 | 22.4 |
| 4,096 | 512 | 1,930 | 23.1 |
| 8,192 | 2,048 | 4,736 | 44.6 |
| 8,192 | 1,024 | 3,008 | 44.8 |
| 8,192 | 512 | 2,379 | 46.6 |

[原始数据](data/accumulation_scale_cpu.json) · [CSV](data/accumulation_scale_cpu.csv)

```bash
"$py" -B tools/go2w_reference/validate_accumulation.py \
  --reference "$ref" --fixture "$out/original_fixture.pt" --checkpoint "$pt" \
  --output "$out/scale_cpu_8192_1024.json" --scale-smoke --batch 8192 --micros 1024
```

主机在实验窗口有另一项持续 GPU 训练。CPU Inductor 验证了编译路径，CUDA 数值与 2,048 环境的整卡显存验收仍须在该 GPU 空闲后执行。历史整批数据见原报告。 [历史显存及吞吐](data/scale_benchmarks.json)
