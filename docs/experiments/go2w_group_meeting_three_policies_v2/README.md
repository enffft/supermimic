# Go2W Blind Locomotion — 三策略组会材料 V2

完整交付目录为 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/group_meeting_three_policies_v2/`。`manifest.json` 记录文件绝对路径、SHA256、完整评测协议和视频信息。上一版材料保留在 `group_meeting_20261218/`。本轮只执行推理、真实物理仿真以及回放。

## 策略与选择

| 方法 | 来源 | 权重 | SHA256 (ONNX 或 PT) |
|---|---|---|---|
| uw_rl_mjlab | [公开 Go2W PPO](https://github.com/uwvwko-zzz/uw_rl_mjlab/tree/94636af2718b60d6d4202e2655b4fd1533a6df8c) | `logs/go2w/go2w_good/policy.onnx` | `01d5d2220a2533c1f4acce0c80d5998e7d76ef56b75113ac6c6a17d41a15232d` |
| go2w_supermimic | [公开 V7 盲踏](https://github.com/uwvwko-zzz/go2w-supermimic/tree/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2) | `logs/go2w_terrain_v7_20000/model_20000.onnx` | `142b701063038290890cabd8280d5900f9108d6c0b81c214062b7684056744e8` |
| Ours | `a41891e381f1751592999657b5d78fb323caea18` 基线 | `training/omni_precision_joint_20261216_seed0/model_46900.pt` (145k) | `5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5` |

原作者 README 提供 20k 回放示例，未指定全局最优。先固定 [选择规则](data/policy_selection_rule.json)，执行两份公开权重的原生 MuJoCo ONNX 回放。比较站立、前进、后退、侧移、旋转、20 cm 楼梯、坡面、碎石的稳定完成情况，再对平地三轴 RMSE 按 `[0.35,0.18,0.45]` 归一化并等权平均。两份均为 8/8 完成，20k 误差 0.080137、40k 误差 0.091409，故全部主实验固定 20k。原生楼梯完成判据为四轮越过 x=2.5 m，坡面与碎石要求 base 进度达到 3 m，基础稳定性检查为机身高度及重力方向阈值。原生结果用于验证与选择，完整逐项结果及 PT/ONNX/JSON 哈希见 [policy_selection.json](data/policy_selection.json)。两份权重均与固定 Git blob 一致，原生轨迹全部观测上的 PT/ONNX 最大动作差分别为 5.36×10⁻⁷ 和 5.67×10⁻⁷。

## V7 盲踏推理契约

- 49D 单帧，5 帧 term-major 历史，旧到新依次排列。顺序为 base-frame angular velocity 3D、projected gravity 3D、相对默认腿位 12D、腿关节速度乘 0.05 的 12D、上一原始 Actor 动作 16D、当前机身速度命令 3D。Reset 首帧复制到 5 帧，上一动作清零。无实际轮速、视觉或地形特权输入。
- ONNX `proprioception[batch,245] → action[batch,16]`，RunningNorm 使用 `(x-mean)/sqrt(max(var,1e-6))` 并裁剪至 ±10。MLP 245→256→128→64→16，ELU 隐层，Tanh 输出。
- FL、FR、RL、RR 顺序，每腿 hip/thigh/calf，轮子同顺序。默认 hip 左 −0.1、右 +0.1 rad，thigh 0.9 rad、calf −1.8 rad。腿动作按 0.25/0.6/0.8 rad 缩放并加默认值，轮速目标为动作乘 35 rad/s 并限幅 ±35 rad/s。适配器按名称解码物理目标，再反解共同环境 action term 的 scale/offset。原版与共同环境均 50 Hz 控制、200 Hz 物理。PPO 保留之前验证的独立 275D adapter。
- 原生 ONNX 程序位于 [sim2sim.py](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/scripts/onnx/sim2sim.py)，原生地形、碰撞和地面摩擦与 V8 共同环境有差异。主实验使用固定 V8 机器人资产、执行器、摩擦、地形、初始 qpos/qvel 和终止判据。

## 共同评测与轨迹

全部主实验使用 CUDA MJLab/MuJoCo Warp、seed=2026、terrain seed=0，控制 0.02 s、物理 0.005 s。重新配对运行 23 个原平地精度工况、11 个复杂地形条件、15 个低速工况、8 个常规/中高速与混合条件、3 个固定时序启停条件，共 180 条 rollout，另外采集 4 个三策略完整状态回放工况。复杂地形启停采用预先固定的历史 phase 时序，避免基于各策略支撑状态改变命令时刻。所有测试使用确定性 Actor，无探索噪声。

原版两份 checkpoint 的 `curriculum_state.stage` 均为 1，范围 vx [−0.5,1.0]、vy [−0.4,0.4]、wz [−1,1]，Ours 同为该范围。PPO 公开最终配置为 vx [−0.8,1.5]、vy [−0.6,0.6]、wz [−1,1]，其初始配置更窄。所有主命令在共同最终配置范围内，CSV 另标记超出 PPO 初始范围的条件。公开策略实际训练命令频次不可核实。

不规则闭合曲线依据给定 27 个控制点，以周期三次样条拟合，包围盒 3.47 × 2.71 m，检查无自交。8 字形采用 x=1.8 sin(u)、y=0.6 sin(2u)。两条轨迹采用弧长参数化和平滑速度 profile，沿曲线方向进行平滑速度约束，生成命令后用精确 SE(2) 指数积分重建参考。Irregular Loop 参考 yaw 随弧长缓慢周期变化并恢复初始值，Figure Eight 固定参考 yaw。所有策略使用完全相同的预定 body-frame 命令，无位置反馈或事后拟合。平面目标峰值约 0.55 m/s。参考闭合误差小于 2 µm。

## 主要定量结果

| 指标 | uw_rl_mjlab | go2w_supermimic | Ours |
|---|---:|---:|---:|
| 平地 vx RMSE (m/s) | 0.0729 | 0.0096 | 0.0033 |
| 平地 vy RMSE (m/s) | 0.0569 | 0.0342 | 0.0121 |
| 平地 wz RMSE (rad/s) | 0.0591 | 0.0405 | 0.0336 |
| 不规则闭环 XY RMSE (m) | 2.032 | 0.871 | 0.155 |
| 不规则闭环 最终位置误差 (m) | 3.445 | 1.232 | 0.254 |
| 不规则闭环 Yaw RMSE (rad) | 0.287 | 0.137 | 0.064 |
| 不规则闭环 最终绝对 yaw 误差 (rad) | 0.404 | 0.193 | 0.061 |
| 8 字形 XY RMSE (m) | 1.611 | 0.784 | 0.143 |
| 8 字形 最终位置误差 (m) | 2.444 | 1.075 | 0.004 |
| 8 字形 Yaw RMSE (rad) | 0.220 | 0.218 | 0.111 |
| 8 字形 最终绝对 yaw 误差 (rad) | 0.429 | 0.408 | 0.201 |
| 0.05 m/s 侧移净位移 (m) | 0.191 | 0.023 | 1.350 |
| 侧移纵向串扰 (m) | 2.570 | 0.173 | 0.015 |
| 侧移偏航漂移 (rad) | 0.113 | -0.012 | 0.115 |
| 侧移末 5 s vy (m/s) | 0.00021 | -0.00005 | 0.04506 |
| 侧移最终位置误差 (m) | 2.884 | 1.487 | 0.150 |
| 20 cm 楼梯，vx=0.10 m/s | 停滞 0.741 m | 停滞 0.784 m | 29.36 s 通过 |

平地三轴统计全部来自新三策略配对实测。本次批规模与 V1 不同，微小差异来源尚未独立分解，PPO 侧向 RMSE 从 0.0583 变为 0.0569，偏航从 0.0582 变为 0.0591。Ours 变化小于表格最末有效位。复杂地形表中的 9 个工况均完整执行，Ours 的目标轴误差均最低。常规与中高速纵向专项中，vx=0.50/0.60 m/s 时三策略纵向 RMSE 分别为 0.0379/0.0475、0.0428/0.0345、0.0146/0.0182 m/s。

两条连续轨迹的完整执行结果见表三。8 字形的 4 mm 最终位置误差对应单次闭环轨迹，途中 XY RMSE 为 0.143 m，最终偏航误差为 0.201 rad。低速组的平面速度 RMSE 为 `sqrt(mean((vx-vx_cmd)^2+(vy-vy_cmd)^2))`，分组由目标平面速度决定。三轴误差、有效分组时长保留在逐工况数据。

| 命令速度区间 | Irregular Loop (s) | Figure Eight (s) |
|---|---:|---:|
| 0.079–0.100 m/s | 6.86 | 5.38 |
| 0.100–0.160 m/s | 7.00 | 5.72 |
| 0.200–0.400 m/s | 6.88 | 6.26 |
| 0.500–0.610 m/s | 8.04 | 7.52 |
| 总时长 (s) | 39.36 | 32.16 |
| 参考长度 (m) | 11.382 | 9.290 |

两段轨迹的其余过渡时间及命令极值见对应 `*_evaluation.json` 和 `*_commands.csv`。两份公开策略在 0.05 m/s 侧移末段接近零，Ours 达到理想 1.5 m 侧向位移的约 90%。楼梯测试中两个公开策略完整执行 61 s 后停滞，Ours 在 29.36 s 严格通过，额外 3 s 恢复后于 32.36 s 结束，视频后续保留最后状态。与 V1 的 29.44 s 结果相差 0.08 s，固定 seed、地形和通过判据一致，批规模发生变化。更低的 0.02 m/s 侧移和 0.05 rad/s 旋转仍是三个策略的困难工况。

## 材料索引

- 三线表分别为 [平地](tables/flat_velocity_tracking.pdf)、[复杂地形](tables/terrain_velocity_tracking.pdf)、[连续轨迹](tables/trajectory_tracking.pdf)，另有 [平面速度分组](tables/velocity_range_tracking.pdf)。均提供 booktabs LaTeX、矢量 PDF、600 dpi PNG。平地统计窗口沿用 5.00–9.98 s、250 个控制样本、每轴对应非零单轴条件的 RMSE 等权平均。复杂地形统计进入阶段后目标轴误差，其他轴误差保留在 CSV。失败或截断试验不参与完整指标的最优值标记。
- Irregular Loop [轨迹](figures/irregular_loop_trajectory.pdf) · [三轴速度](figures/irregular_loop_velocity.pdf) · [目标速度](figures/irregular_loop_speed_profile.pdf) · [视频](videos/01_irregular_loop_comparison.mp4)
- Figure Eight [轨迹](figures/figure8_trajectory.pdf) · [三轴速度](figures/figure8_velocity.pdf) · [目标速度](figures/figure8_speed_profile.pdf) · [视频](videos/02_figure8_comparison.mp4)
- [低速能力图](figures/low_speed_comparison.pdf) · [低速侧移原速](videos/03_low_speed_lateral.mp4) · [2倍速](videos/03_low_speed_lateral_2x.mp4) · [20 cm 楼梯原速](videos/04_low_speed_stairs.mp4) · [2倍速](videos/04_low_speed_stairs_2x.mp4)
- 全部图形提供 PDF、SVG、600 dpi PNG。MP4 采用 2880×1080、H.264、yuv420p、25 fps，三个 960×960 等比例画面统一固定相机，原生 MuJoCo EGL 离屏回放独立记录的真实状态。结束后的画面冻结最后真实状态，所有时间使用共同物理时钟。全部六段视频通过 FFmpeg 完整解码检查。
- 数据 [common_trials.csv](data/common_trials.csv)、[table_statistics.json](data/table_statistics.json)、[trajectory_metrics.csv](data/trajectory_metrics.csv)、[velocity_range_metrics.csv](data/velocity_range_metrics.csv)、[low_speed_summary.csv](data/low_speed_summary.csv)、[phase_response.csv](data/phase_response.csv)。原始 NPZ、MJB 和 MP4 位于 artifact 目录。Git 内保留轻量材料和脚本。

本轮为单一种子共同环境对比，结果受原始观测、训练过程以及原生和共同物理环境差异影响。表二所列目标轴 RMSE 无法单独说明串扰情况，尤其是楼梯侧移的偏航误差。对于提前终止的实验，CSV 保留截至真实终止时刻的指标与状态，完整轨迹表以失败或缺失标识呈现。无法由本实验推断算法或观测变量的独立因果贡献。

## 复现

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
PY="$A/venv/bin/python"
R=../go2w-supermimic-reference
P145="$A/training/omni_precision_joint_20261216_seed0/model_46900.pt"
PPO="$A/external_policy_benchmark/weights/from_git.onnx"
BENCH=docs/experiments/go2w_external_policy_benchmark/data/evaluation_manifest.json
TEX="$A/group_meeting_20261218/data/texdeps/booktabs"
NEW="$A/group_meeting_three_policies_repeat_$(date +%Y%m%dT%H%M%S)"
mkdir -p "$NEW"/{tables,figures,videos,data/raw_rollouts,previews,logs}
PYTHONDONTWRITEBYTECODE=1 "$PY" tools/go2w_reference/group_meeting_original.py --reference "$R" --output "$NEW"
"$PY" tools/go2w_reference/group_meeting_three_policies.py benchmark --reference "$R" --ours "$P145" --external "$PPO" --benchmark-manifest "$BENCH" --output "$NEW"
"$PY" tools/go2w_reference/group_meeting_three_materials.py tables --output "$NEW" --texdeps "$TEX"
"$PY" tools/go2w_reference/group_meeting_three_policies.py capture --reference "$R" --ours "$P145" --external "$PPO" --benchmark-manifest "$BENCH" --output "$NEW"
"$PY" tools/go2w_reference/group_meeting_three_materials.py materials --output "$NEW" --texdeps "$TEX"
for case in irregular_loop figure8 low_speed_lateral low_speed_stairs; do
  MUJOCO_GL=egl "$PY" tools/go2w_reference/group_meeting_video.py --output "$NEW" --case "$case" --three-policies --preview
done
# 检查 previews 后渲染完整视频。
for case in irregular_loop figure8 low_speed_lateral low_speed_stairs; do
  MUJOCO_GL=egl "$PY" tools/go2w_reference/group_meeting_video.py --output "$NEW" --case "$case" --three-policies --fps 25
done
for stem in 03_low_speed_lateral 04_low_speed_stairs; do
  ffmpeg -n -i "$NEW/videos/$stem.mp4" -vf "select='not(mod(n,2))',setpts=N/(25*TB)" -vsync 0 -an -c:v libx264 -preset veryfast -crf 19 -threads 4 -pix_fmt yuv420p -movflags +faststart "$NEW/videos/${stem}_2x.mp4"
done
"$PY" tools/go2w_reference/group_meeting_three_materials.py verify --output "$NEW" --ours "$P145" --external "$PPO"
```
