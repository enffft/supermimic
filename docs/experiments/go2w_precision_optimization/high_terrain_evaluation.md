# Go2W Blind V8 高难度地形快速评测

## 评测范围

使用后训练检查点 `model_105000.pt`，在 MJLab 1.6.1 / MuJoCo Warp 3.11.0 / Warp 1.16.0 的 queued FP32 环境中评测。模型 SHA-256 为 `9628fdfc80c7a60e221ed6345f6f23b1acaf8e8eb1b89847e483cba281e0d517`；随机种子为 `2026`，每个工况一个种子。参考源码固定为 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。评测器基于仓库起始提交 `54634dcbd6af6df96e035c194c11b1eb6cc432a8`，文件校验值见 `data/high_terrain_manifest.json`。

选择 105000 轮检查点是为了检查 V8 后训练末期的扩展地形能力；之前的单种子筛选中，90000 轮的平地三轴综合分略低，因此这里的选择不表示 105000 是所有任务上的全局最优模型。

地形按 Revision 8 的课程几何生成：连续楼梯为 5 级、踏面 0.30 m；平台保留两个 0.90 m 宽平台。楼梯通过判据复用 V8 课程中的高度、水平越线、姿态稳定和至少两个轮接触条件；越线后继续记录 3 秒。楼梯判据是课程的越障判据，不要求再走到环境的 5.4 m 总出口。平台则采用完整离台判据：四轮均登上平台、机身高于平台面至少 0.25 m，随后越过 x=5.4 m 终点并保有轮接触。超时为 `max(15, 2D/|vx| + 5)` 秒，楼梯 `D=2.8 m`，平台 `D=5.4 m`。因此低速工况有充足预算；本次失败均由非轮碰撞提前终止，不是超时。

## 结果

| 地形 | 速度 vx (m/s) | 结果 | 越障时刻 / 终止时间 (s) | 前向推进 (m) | 非轮碰撞峰值 (N) |
|---|---:|---|---:|---:|---:|
| 25 cm 连续上楼 | 0.10 | 非轮碰撞，失败 | 18.78 | 1.60 | 451.6 |
| 25 cm 连续上楼 | 0.30 | 通过 | 10.34 / 结束 13.34 | 3.68 | 0 |
| 25 cm 连续上楼 | 0.50 | 通过 | 6.96 / 结束 9.96 | 4.28 | 0 |
| 25 cm 连续下楼 | 0.10 | 通过 | 23.54 / 结束 26.54 | 3.09 | 0 |
| 25 cm 连续下楼 | 0.50 | 通过 | 6.10 / 结束 9.10 | 4.32 | 0 |
| 30 cm 双平台 | 0.30 | 非轮碰撞，失败 | 2.94 | 0.83 | 433.0 |
| 35 cm 双平台 | 0.30 | 非轮碰撞，失败 | 2.94 | 0.82 | 469.5 |
| 40 cm 双平台 | 0.30 | 非轮碰撞，失败 | 2.94 | 0.82 | 472.1 |

所有工况均未跌倒；上表失败均由非轮碰撞终止。完整逐项结果见 [`high_terrain_results.csv`](data/high_terrain_results.csv)，逐控制步原始轨迹保存在本机 artifacts，路径与 SHA-256 见 [`high_terrain_summary.json`](data/high_terrain_summary.json)。

![单种子高难度地形结果](figures/high_terrain_evaluation.png)

### 观察

- 25 cm 楼梯可以在该种子下以 `vx=0.30/0.50 m/s` 上楼、以 `vx=0.10/0.50 m/s` 下楼。`vx=0.10 m/s` 上楼在 18.78 秒时发生非轮碰撞，推进 1.60 m；给到 61 秒的超时预算仍未用尽。这表明低速上 25 cm 仍有明确失败工况，不能把中速通过外推到低速。
- 训练日志记录楼梯课程到达 25 cm；评测结果显示课程难度可生成且中高速上楼通过，但低速上楼并不稳定。
- 30 cm 平台虽对应训练日志曾到达的平台课程高度，本次 `vx=0.30 m/s` 在前向推进约 0.82 m 时发生非轮碰撞。35/40 cm 也在约 0.82 m 推进处碰撞；三个失败点非常接近，说明当前结果不能证明 35/40 cm 平台能力，且 30 cm 平台在该条件下也未通过。训练日志中的课程等级只说明这些地形被课程调度/生成，不能代替成功穿越证据。
- 该评测只覆盖每个工况一个初始随机种子和给定速度。它给出的是本次工况结果，不是成功率估计；没有评估平台其他速度、偏航、接近姿态或摩擦变化。

## 复现

从仓库根目录运行，输出写入指定的本机 artifacts，不覆盖模型：

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
py="$artifact/venv/bin/python"
ref="$base/go2w-supermimic-reference"
checkpoint="$artifact/training/precision_optimization_scheduled_20261215-050000_seed0/model_105000.pt"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
export WARP_CACHE_PATH="$artifact/cache/warp"
export TORCHINDUCTOR_CACHE_DIR="$artifact/cache/inductor"
export TORCHINDUCTOR_COMPILE_THREADS=1

"$py" tools/go2w_reference/evaluate_extended_terrain.py \
  --reference "$ref" --checkpoint "$checkpoint" \
  --output "$artifact/high_terrain/extended_terrain.jsonl" \
  --seed 2026 --device cuda:0
```

默认运行本报告中的 8 个工况。`--cases` 可选取其中若干项；具体名称由 `--help` 列出。原始 checkpoint、完整遥测和评测日志均未提交到仓库，只提交了可复核的聚合结果、评测器和本报告。
