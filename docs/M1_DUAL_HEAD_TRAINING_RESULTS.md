# M1 双 Head Teacher 训练结果

运行于 2026-12-13，分支 `feat/sugarv2-m1-student`，训练代码提交 `8f3ea8e`。环境为 go2_unilab、MuJoCo、CUDA 和 RTX 4070。任务为原有随机 1–4 球，固定 1,000 条 Motion Bank，2,048 个并行环境，每块 24 步。训练关闭辅助、在线生成和动态替换。

## 站立前馈和动作范围

默认力矩在审核过的出生位姿上用 A 标注器单独计算。轮胎有四点名义支撑，机身和关节速度为零，球不施加负载。10 秒仿真末端底盘平移 0.031 mm，高度由 430.000 mm 变为 429.378 mm，倾角约 0.0039°。

旧 Torque Head 的关节前馈范围为 ±0.264 Kp，腿为 ±66 N·m，臂为 ±8.448 N·m。新映射在站立力矩上叠加逐关节 tanh 残差，再裁到原安全范围。下面的区间是裁剪后的可达范围。物理执行还会按等效位置限制投影。

| 关节 | Kp | 默认 N·m | 默认偏置 rad | 残差尺度 N·m | 最终前馈范围 N·m | 标签残差均值 / 标准差 N·m | P95 / P99 / 最大绝对值 N·m |
|---|---|---|---|---|---|---|---|
| FAR_ABAD_JOINT | 250 | 12.9796 | 0.05192 | 34.165 | [-21.185, 47.144] | 0.066 / 8.689 | 22.944 / 27.815 / 37.253 |
| FAR_HIP_JOINT | 250 | 2.0735 | 0.00829 | 14.977 | [-12.903, 17.050] | 0.552 / 3.233 | 8.151 / 12.481 / 15.143 |
| FAR_KNEE_JOINT | 250 | 21.1917 | 0.08477 | 50.900 | [-29.708, 66.000] | 1.056 / 12.191 | 28.254 / 42.417 / 47.215 |
| FBL_ABAD_JOINT | 250 | -13.9225 | -0.05569 | 35.085 | [-49.008, 21.163] | 0.095 / 8.880 | 23.194 / 28.468 / 38.162 |
| FBL_HIP_JOINT | 250 | 1.9992 | 0.00800 | 15.021 | [-13.022, 17.020] | 0.592 / 3.266 | 8.128 / 12.518 / 15.351 |
| FBL_KNEE_JOINT | 250 | 22.4881 | 0.08995 | 52.383 | [-29.895, 66.000] | 0.960 / 12.381 | 28.004 / 43.652 / 48.785 |
| RAR_ABAD_JOINT | 250 | 10.9899 | 0.04396 | 28.863 | [-17.873, 39.853] | -0.176 / 7.858 | 19.885 / 24.053 / 31.348 |
| RAR_HIP_JOINT | 250 | -2.2394 | -0.00896 | 13.796 | [-16.035, 11.557] | -0.119 / 2.778 | 7.828 / 11.268 / 14.660 |
| RAR_KNEE_JOINT | 250 | -18.4591 | -0.07384 | 46.200 | [-64.659, 27.741] | -0.125 / 11.096 | 25.711 / 38.500 / 43.991 |
| RBL_ABAD_JOINT | 250 | -11.9328 | -0.04773 | 29.136 | [-41.069, 17.203] | 0.295 / 7.911 | 19.815 / 24.280 / 32.228 |
| RBL_HIP_JOINT | 250 | -2.1613 | -0.00865 | 13.934 | [-16.095, 11.772] | -0.130 / 2.790 | 7.778 / 11.442 / 15.077 |
| RBL_KNEE_JOINT | 250 | -19.7545 | -0.07902 | 47.850 | [-66.000, 28.096] | 0.019 / 11.316 | 25.251 / 39.875 / 45.728 |
| piper_x_joint1 | 32 | 0.0000 | 0.00000 | 0.160 | [-0.160, 0.160] | 0.000 / 0.001 | 0.003 / 0.005 / 0.006 |
| piper_x_joint2 | 32 | -1.1250 | -0.03516 | 7.098 | [-8.223, 5.973] | -1.707 / 2.505 | 5.915 / 5.915 / 5.915 |
| piper_x_joint3 | 32 | -5.9951 | -0.18735 | 5.257 | [-8.448, -0.738] | 0.586 / 1.080 | 3.203 / 4.381 / 5.021 |
| piper_x_joint4 | 32 | -1.2355 | -0.03861 | 1.783 | [-3.018, 0.547] | 0.234 / 0.457 | 1.267 / 1.486 / 1.726 |
| piper_x_joint5 | 32 | 0.0002 | 0.00001 | 0.160 | [-0.160, 0.160] | 0.000 / 0.003 | 0.008 / 0.012 / 0.013 |
| piper_x_joint6 | 32 | -0.0003 | -0.00001 | 0.160 | [-0.160, 0.160] | 0.000 / 0.011 | 0.027 / 0.041 / 0.045 |

按 1.2×P99 初始化逐关节尺度，设 0.005×Kp 下限，并按相位的 P99.5 补足尾部。全库 5,043,337 帧标签全部有效。逐关节合计覆盖 99.996%，同一帧 18 个关节全部覆盖的比例为 99.933%。

| 参考运动阶段 | 帧数 | 18 路均覆盖 |
|---|---:|---:|
| 站立 | 27,000 | 100.000% |
| 转向 | 1,554,824 | 99.783% |
| 计划抬轮 | 1,389,740 | 99.755% |
| 下蹲 | 192,500 | 100.000% |
| 抓取 | 45,000 | 100.000% |
| 抬升和运输 | 630,577 | 100.000% |

相位统计允许重叠。独立的损失归一化尺度沿用 v2 监督定义。旧零中心权重按原语义回放，A 表指令直接使用缓存标签。44 项回归测试通过。

## 监督数据与拟合

每条参考从完整出生和随机首抓前帧各回放一次。接近每 4 步取样，闭爪、抬升和携带每 2 步取样。每次回放在终止、换球或 1,200 步时结束。2,000 次物理回放共记录 301,608 条条件和标签，抬升事件合计 1,736 次，跌倒 0 次。按布局切分为训练 900 场、271,082 条和验证 100 场、30,526 条。

训练 20 个 epoch。力矩的归一化加权 MSE 从第 1 个 epoch 的训练 0.079247、验证 0.042081 降至第 20 个 epoch 的 0.000415 和 0.000622。监督阶段运动残差目标为零，运动损失保持为零，联合 RL 从该头学习额外纠偏。

## 有辅助配对评估

训练采样保持无辅助。任务评估和最佳权重选择使用有辅助物理回放。辅助在满足实际抓取资格后才接合，因此双指与首球抬升仍反映接近和闭爪能力。持球、运输和放置列包含辅助的贡献。

| 策略 | 场景 | 首球双指 / 抬升 | 持球 2 秒 / 5 秒 | 到框 / 留框 / 完整成功 | 跌倒 | XY / TCP RMSE cm |
|---|---|---:|---:|---:|---:|---:|
| #513 | 固定 20 | 13 / 6 | 6 / 6 | 0 / 0 / 0 | 0 | 70.04 / 89.79 |
| #513 | 旧随机 40 | 22 / 9 | 9 / 9 | 0 / 0 / 0 | 0 | 69.58 / 89.08 |
| C1 查表 | 固定 20 | 16 / 16 | 16 / 16 | 2 / 2 / 2 | 0 | 10.63 / 13.06 |
| C1 查表 | 旧随机 40 | 33 / 31 | 31 / 31 | 4 / 4 / 4 | 0 | 9.52 / 12.23 |
| 监督策略 | 固定 20 | 16 / 15 | 15 / 15 | 2 / 2 / 2 | 0 | 11.20 / 14.48 |
| 监督策略 | 旧随机 40 | 31 / 30 | 30 / 30 | 2 / 2 / 2 | 0 | 9.35 / 13.47 |

监督策略接近查表控制器的首球抬升表现，但随机集的留框和完整成功从 4 场降至 2 场。随机集底盘 XY 误差略低，TCP 误差上升。

## World Model 独立预热

独立预热用时 30.18 分钟，WM 更新 4,890 步。Actor 更新 0 步。进入联合 RL 前用真实回放和冻结 Actor 的想象回放共完成 40 次 Critic 更新。

下表使用同一批物理记录配对。双指预测的判定阈值为 0.5。箭头左侧为新初始化 WM，右侧为预热结束。

| 预测步数 | 底盘位置 mm | 底盘姿态 ° | 腿位置 ° | 臂位置 ° | TCP mm | 球位置 mm | 双指精确率 / 召回率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.029 → 0.023 | 0.006 → 0.007 | 0.169 → 0.049 | 0.413 → 0.078 | 3.608 → 0.284 | 3.117 → 0.353 | 99.3% / 99.3% → 99.3% / 99.7% |
| 4 | 0.362 → 0.191 | 0.063 → 0.056 | 0.664 → 0.119 | 1.614 → 0.222 | 14.211 → 1.170 | 12.358 → 1.458 | 97.8% / 97.1% → 99.3% / 99.7% |
| 8 | 1.314 → 0.439 | 0.194 → 0.117 | 1.298 → 0.183 | 3.115 → 0.407 | 27.249 → 2.319 | 24.103 → 3.096 | 97.7% / 94.1% → 99.0% / 99.1% |

1 步验证有 2181 个双指正例、1290 个负例。首触命中 10/16，脱离命中 0/16。这部分是 WM 的训练分布诊断。

| 物理扰动相位 | 1 步方向一致率 / 增益 | 4 步方向一致率 / 增益 |
|---|---:|---:|
| 接近 | 100.0% / 0.09 | 75.0% / 0.23 |
| 闭爪 | 100.0% / 0.12 | 100.0% / 0.48 |
| 抬升 | 100.0% / 0.10 | 100.0% / 0.20 |
| 携带 | 100.0% / 0.07 | 92.2% / 0.24 |

联合 RL 首个记录块执行 5 次 Actor 更新。Action 和 Torque Head 的梯度范数分别为 0.845867、0.430595，权重变化范数分别为 0.000936359、0.000823996。

## 运行命令与产物

工作目录为仓库根目录。下列命令使用 go2_unilab 的 Python。原始资产、生成的缓存、完整日志和权重保存在本机 `logs/`。

```bash
export M1_TEACHER_PYTHON="$HOME/miniconda3/envs/go2_unilab/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m1_source=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/teacher.pt
m1_root=logs/m1_multiball/teacher_dual_head_supervised_wm30_rl90
m1_cfg=configs/m1_supermimic_dual_head_wm30_rl90.yaml
mkdir -p "$m1_root"/{indexes,annotation,supervision,eval}
"$M1_TEACHER_PYTHON" - "$m1_source" "$m1_root" <<'PYTHON'
from pathlib import Path
import json
import sys
import torch

src, out = map(Path, sys.argv[1:])
refs = torch.load(src, map_location="meta", weights_only=True, mmap=True)["metadata"]["references"]
for i in range(20):
    path = out / "indexes" / f"shard_{i:02}"
    path.mkdir(exist_ok=True)
    (path / "index.json").write_text(json.dumps(refs[i::20]))
PYTHON

for shard in "$m1_root"/indexes/shard_*; do
  tag=${shard##*_}
  "$M1_TEACHER_PYTHON" -B scripts/annotate_m1_dynamics.py \
    --scene logs/m1_unilab_physics_benchmark/scene/scene.xml --action-definition "$m1_source" \
    --index "$shard" --output logs/m1_dual_head_prior_cache
  "$M1_TEACHER_PYTHON" -B scripts/collect_m1_dual_supervision.py \
    --checkpoint "$m1_source" --learning-config "$m1_cfg" --bank "$shard" \
    --cache logs/m1_dual_head_prior_cache --output "$m1_root/supervision/$tag.npz"
done

m1_random="${m1_source%/*}/eval_final.4Mudn8Jl"
for count in 1 2 3 4; do
  "$M1_TEACHER_PYTHON" -B scripts/annotate_m1_dynamics.py \
    --scene logs/m1_unilab_physics_benchmark/scene/scene.xml --action-definition "$m1_source" \
    --index "logs/m1_multiball/eval_$count" --index "$m1_random/random_$count" \
    --output logs/m1_dual_head_prior_cache
done

scripts/run_m1_dual_wm30_rl90.sh "$m1_root" > "$m1_root/train.log" 2>&1
scripts/eval_m1_dual_wm30_rl90.sh "$m1_root" rl_015 rl_045 rl_075
scripts/eval_m1_dual_wm30_rl90.sh "$m1_root"
"$M1_TEACHER_PYTHON" -B scripts/report_m1_dual_wm30_rl90.py "$m1_root" \
  --output "$m1_root/final_report.md"
```

运行脚本先生成站立尺度、监督权重和监督闭环评估，再执行单进程 `--wm-only-minutes 30 --minutes 90 --envs 2048 --steps 24`。阶段转换保留 Replay、模型、优化器和运行中的物理环境。用同一份真实轨迹评估 1/4/8 步 WM 预测。接触预测质量、响应方向、饱和和接触覆盖作为诊断，非有限数值和执行命令不一致会报错。

| 产物 | 运行目录下相对路径 |
|---|---|
| 静态力矩和各相位残差统计 | `standing_torque.json` |
| 监督权重与逐轮误差 | `supervised.pt`、`pretrain.log` |
| WM 初始和 30 分钟模型 | `train/initial.pt`、`train/wm_030min.pt` |
| 30 / 60 / 90 分钟联合 RL | `train/rl_030min.pt`、`train/rl_060min.pt`、`train/rl_090min.pt` |
| 最佳 RL 权重 | `train/best_task.pt` |
| WM 和 RL 过程指标 | `train/wm_initial.json`、`train/wm_stage.json`、`train/wm_validation.jsonl`、`train/progress.jsonl` |
| 配对物理评估 | `paired/*.json` |

回放示例

```bash
scripts/play_m1_dynamic_teacher.sh 2 "$m1_root/train/rl_090min.pt" --headless --assist-hold
```
