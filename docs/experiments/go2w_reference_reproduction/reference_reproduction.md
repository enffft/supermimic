# Go2W Blind V7 参考复现

## 三项验收结果

1. **作者的公开 Blind 权重已运行。** V7 的第 20,000 和 40,000 轮 PT 包含 Actor、WM、在线 Critic、Target Critic、优化器和课程状态。对应 ONNX 只用于推理。作者的原生 MuJoCo ONNX 和 MJLab PT 播放入口均运行了 500 个控制步。ONNX 直行命令为 0.30 m/s，10 秒前进 2.55 m。 [参考仓库固定版本](https://github.com/uwvwko-zzz/go2w-supermimic/tree/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2)
2. **V7 是有效的正向对照。** 40,000 轮在作者环境中验证了目标侧移和高台阶。原生 MuJoCo 保留了前后直行、偏航和越障能力，严格侧移成绩明显低于作者 MJLab/Warp 环境。两种后端分别记录。
3. **本机从零验证了训练链路。** 在用户缩短复现范围后，训练在第 600 轮完整 checkpoint 落盘后收尾。累计 1,228,800 条真实转移、300 次 Actor 更新。第 300 轮的 12 项短评测为 0/12，第 600 轮为 2/12，分别通过 2 cm 上楼和下楼。本机从零训练尚未达到公开权重的能力。

## 权重和环境

- 参考 clone 位于 `/home/yifeiy/ws_go2_unilab/go2w-supermimic-reference`，HEAD 为 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`，Git 工作区干净。Blind 权重是普通 Git blob，Release 与标签接口为空，LFS 无登记。文件哈希和 PT 内实际配置保存在数据文件。 [配置和哈希](data/contracts.json)
- 作者 README 的平地默认 checkpoint 路径无对应的公开文件。视觉目录中的 `platform-treacher/model_3500.pt` 的内部格式是 `go2w-vision-policy-v2`，以深度输入运行。源码还包括独立高程图 Teacher 入口。本报告的所有通过数均来自两个 `go2w-terrain-policy-v1` Blind PT。
- 独立运行环境是 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/venv`。Python 3.12.15、MJLab 1.6.1、RSL-RL 5.4.2，继承本机 Torch 2.11.0+cu126、MuJoCo 3.11.0、MuJoCo Warp 3.11.0、Warp 1.16.0、ONNX Runtime 1.31.1。RTX 4070 SUPER 有 12,282 MiB，驱动 535.230.02。MJLab 因驱动 CUDA 12.2 禁用了仿真 CUDA Graph，Torch 编译想象单步仍可用。

## 固定能力

平地每试验 10 秒，固定种子 2026、2027、2028。每个命令段要求三轴 RMSE 小于等于 `max([0.05, 0.05, 0.10], 0.35 × |目标|)`，各非零轴有向均值达到目标幅值的 40%，整段完成。记录后半段稳态误差和连续 0.20 秒入带的响应时间。地形允许 16 秒，连续楼梯使用作者的落地门禁，要求越过最后一级、机身和着地轮达到要求。单级平台测试通过后沿同一路径下平台。坡下使用作者坡场，从坡顶面向下坡开跑，单独记录。

| 作者地形与控制协议，原生 MuJoCo 执行 | 20,000 轮 | 40,000 轮 |
| --- | ---: | ---: |
| 平地整体 | 49/81 | 50/81 |
| 前进、后退、转向 | 见逐例 | 9/9、9/9、18/18 |
| 纯侧移 | 见逐例 | 0/24 |
| 耦合、切换 | 见逐例 | 5/9、6/9 |
| 粗糙地 | 13/18 | 15/18 |
| 上坡、下坡、单级平台、连续上楼、连续下楼 | 各 18/18 | 各 18/18 |
| 20 cm 连续上楼、连续下楼 | 各 3/3 | 各 3/3 |

40,000 轮代表性种子平均绝对腿速为直行 0.02、纯侧移 ±0.20 m/s 各 0.87、原地转向 ±0.40 rad/s 约 0.31–0.32 rad/s。直行平均绝对轮速 3.24 rad/s。相应 20 cm 上楼用时 6.50–7.12 秒，下楼 6.00–6.32 秒。 [20,000 轮逐例](data/v7_public_20000_native.json) · [40,000 轮逐例](data/v7_public_40000_native.json) · [轨迹曲线](figures/v7_tracking_trajectories.png)

作者 MJLab/Warp CPU 路径的重点复测通过 18/18。侧移 ±0.20 m/s、转向 ±0.40 rad/s、20 cm 连续上楼和下楼六组各通过 3/3。两个侧移指令的目标轴 RMSE 分别约为 0.028 和 0.024 m/s。原生后端由原始 MJLab 场景编译而来，沿用作者的观测和混合控制协议。接触求解器和传感器聚合有实现差异，两套结果保留各自的终止与接触口径。 [逐例](data/v7_public_40000_author_cases.json) · [速度曲线](figures/v7_author_tracking.png)

## 显存与训练

Blind PT 内记录确认参考训练 4,096 个环境、40,000 轮、buffer 512、WM window 8、batch 2,048、每轮 4 次 WM 更新、Actor 8,192 × H32、Critic 5 epoch × 4 minibatch，300 轮预热，打开编译、优先回放和命令课程。训练和续训使用了独立输出目录。

| 环境 / Actor batch / WM batch | H | 后半段真实转移/s | 结束时整卡 GPU 占用 MiB |
| --- | ---: | ---: | ---: |
| 512 / 512 / 512 | 32 | 1,005 | 2,678 |
| 1,024 / 1,024 / 1,024 | 32 | 2,237 | 3,692 |
| 2,048 / 2,048 / 2,048 | 32 | 3,417 | 5,823 |
| 2,048 / 4,096 / 2,048 | 32 | 3,137 | 7,724 |
| 4,096 / 2,048 / 2,048 | 32 | 5,327 | 8,134 |
| 2,048 / 8,192 / 2,048 | 32 | 显存不足 | 11,828 |

短测为 24 轮，暂用 12 轮预热检查完整优化链路。正式从零验证恢复 300 轮预热，使用 2,048 / 4,096 / 2,048，保留 H32。各分项计时是同步测得的阶段中位数，首轮编译计入单独字段。4,096 环境的短测通过，携带原高等级 terrain state 的续训随后在 Warp 碰撞分配中耗尽显存。 [规模和分项计时](data/scale_benchmarks.json) · [本机训练记录](data/local_training.json) · [300 轮短评测](data/scratch_300.json) · [600 轮短评测](data/scratch_600.json)

## 复现和本地存档

命令从我们的工作区根目录运行，参考 clone 保持原样。

```bash
base=/home/yifeiy/ws_go2_unilab
ref="$base/go2w-supermimic-reference"
out="$base/artifacts/go2w_reference_reproduction"
py="$out/venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl WARP_CACHE_PATH="$out/cache/warp_cpu"
"$py" tools/go2w_reference/evaluate.py --reference "$ref" \
  --checkpoint "$ref/logs/go2w_terrain_v7_40000/model_40000.pt" \
  --output "$out/eval/repeat_v7_native" --native
"$py" tools/go2w_reference/evaluate.py --reference "$ref" \
  --checkpoint "$ref/logs/go2w_terrain_v7_40000/model_40000.pt" \
  --output "$out/eval/repeat_v7_author" \
  --select lateral_+0.20 lateral_-0.20 yaw_+0.40 yaw_-0.40 up_L5 down_L5
```

完整 checkpoint 位于 `training/scratch_e2048_a4096_w2048_h32/model_600.pt`。原始逐步 JSONL 位于 `eval/*/telemetry.jsonl`，视频位于 `video/v7_40000_author_flat_demo.mp4` 和 `video/v7_40000_up20/up_L5.mp4`，上述路径均相对于本机的 `artifacts/go2w_reference_reproduction/`。
