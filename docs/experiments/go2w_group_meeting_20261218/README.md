# Go2W Blind Locomotion — 2026-12-18 组会材料

全部成品位于 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/group_meeting_20261218/`。下列相对链接以该目录为基准，`manifest.json` 记录完整绝对路径、SHA256、仿真协议、定量结果及视频验收信息。Git 中保留轻量表格、图形、汇总数据和复现脚本。

## Result 1 — Velocity Tracking

共同物理环境下，145k 策略的纵向、侧向和偏航角速度稳态 RMSE 分别为 0.0033 m/s、0.0121 m/s、0.0336 rad/s。相对公开 Go2W PPO 权重，误差分别降低 **95.5%、79.3%、42.3%**。侧向降幅使用未舍入的 CSV 数据计算，因此与直接代入四位小数得到的 79.2% 略有差别。坡面、碎石和所列楼梯工况的目标轴误差也均较低。

- [平地速度精度（PDF）](tables/flat_velocity_tracking.pdf) · [600 dpi PNG](tables/flat_velocity_tracking.png) · [LaTeX](tables/flat_velocity_tracking.tex)
- [复杂地形全向精度（PDF）](tables/terrain_velocity_tracking.pdf) · [600 dpi PNG](tables/terrain_velocity_tracking.png) · [LaTeX](tables/terrain_velocity_tracking.tex)

表一沿用历史 `precision_flat` 的 23 个 10 s 工况。每轴分别取目标非零的单轴试验，在 5.00–9.98 s 的 250 个稳态样本内计算 RMSE，再对各工况 RMSE 等权取算术平均。vx 为 ±0.01、±0.05、±0.30 m/s，vy 为 ±0.02、±0.05、±0.10、±0.20 m/s，wz 为 ±0.02、±0.10、±0.20、±0.40 rad/s。零指令参与历史工况集合，未计入单轴均值。所有入表试验完整结束，未发生因提前退出平地边界而排除的情况。表二直接读取 `post_entry_command_rmse` 的目标轴分量，单位随命令列而定。详细选取规则及未舍入数据见 [table_statistics.json](data/table_statistics.json)。

## Result 2 — Continuous Omnidirectional Motion

相同的预设机身速度序列下，145k 在两条轨迹中均表现出更小的长期位置和朝向误差。8 字形实验结束时位置误差为 0.127 m，公开 PPO 为 2.403 m。混合平移旋转实验对应误差为 0.303 m 和 1.011 m。

| 工况 | 指标 | External PPO | Ours (145k) |
|---|---|---:|---:|
| 8 字形 | XY RMSE (m) | 1.592 | **0.127** |
| | 最终位置误差 (m) | 2.403 | **0.127** |
| | 最大位置误差 (m) | 2.420 | **0.206** |
| | Yaw RMSE (rad) | 0.454 | **0.089** |
| | 最终绝对 yaw 误差 (rad) | 0.773 | **0.144** |
| 混合平移旋转 | XY RMSE (m) | 0.508 | **0.200** |
| | 最终位置误差 (m) | 1.011 | **0.303** |
| | 最大位置误差 (m) | 1.011 | **0.303** |
| | Yaw RMSE (rad) | 0.386 | **0.056** |
| | 最终绝对 yaw 误差 (rad) | 0.792 | **0.144** |

- 8 字形（40 s）：[轨迹 PDF](figures/figure8_trajectory.pdf) · [SVG](figures/figure8_trajectory.svg) · [PNG](figures/figure8_trajectory.png) · [速度曲线 PDF](figures/figure8_velocity.pdf) · [同步视频](videos/01_figure8_comparison.mp4)
- 混合运动（32 s）：[轨迹 PDF](figures/mixed_trajectory.pdf) · [SVG](figures/mixed_trajectory.svg) · [PNG](figures/mixed_trajectory.png) · [速度曲线 PDF](figures/mixed_velocity.pdf) · [同步视频](videos/02_mixed_motion_comparison.mp4)

8 字形采用 1.5 m、0.6 m 幅值和恒定参考朝向，混合运动采用 vx、vy、wz 幅值 0.30 m/s、0.20 m/s、0.35 rad/s。两者均采用首尾 3 s raised-cosine 相位速率。参考轨迹从共同初始世界位姿对实际输入的固定命令进行 SE(2) 指数积分。两种策略的命令逐步完全一致，无位置反馈、轨迹纠偏或事后拟合。速度 RMSE 使用完整 rollout 中每个控制步执行后的实测速度和该步命令，位姿指标包含共同初始状态。详见 [trajectory_metrics.csv](data/trajectory_metrics.csv) 及 `data/*_commands.csv`、`data/*_{ours,external}.npz`。

## Result 3 — Low-Speed Locomotion

30 s、vy=0.05 m/s 的侧移中，145k 沿初始侧向净移动 1.350 m，达到理想位移 1.5 m 的约 90.0%，末 5 s 的平均侧向速度为 0.04507 m/s。公开 PPO 的末段侧向速度仅约 0.00021 m/s，且产生 2.570 m 的纵向串扰。在 vx=0.10 m/s、20 cm 楼梯上，145k 于 29.44 s 严格通过，公开 PPO 在约 0.742 m 进度处停滞。

| 30 s 低速侧移 | External PPO | Ours (145k) |
|---|---:|---:|
| 期望侧向位移 (m) | 1.500 | 1.500 |
| 初始侧向净位移 (m) | 0.191 | 1.350 |
| 初始纵向净位移 (m) | 2.570 | 0.013 |
| 偏航漂移 (rad) | +0.113 | +0.116 |
| 末 5 s 平均 vy (m/s) | 0.00021 | 0.04507 |

- 低速侧移：[原速 30 s](videos/03_low_speed_lateral.mp4) · [2 倍速 15 s](videos/03_low_speed_lateral_2x.mp4)
- 20 cm 楼梯：[原速 61 s](videos/04_low_speed_stairs.mp4) · [2 倍速 30.52 s](videos/04_low_speed_stairs_2x.mp4)

低速工况复用历史 `low_1_+1_0.05` 和 `final_stair_up_20cm_vx010` 的命令、地形及判据。历史原始轨迹缺少完整关节状态，因此各重新采集一对 rollout。此次楼梯通过时间比历史 29.46 s 短 0.02 s，外部策略历史进度 0.74198 m、此次 0.74181 m。此次批规模为 2，历史使用不同批规模。微小差异与接触求解的数值敏感性相符，具体差异来源未做独立消融。未更换种子或筛选成功轨迹。楼梯视频中 Ours 在通过后继续记录 3 s 恢复，32.44 s 后停留最终真实状态，另一侧播放完整 61 s。详见 [low_speed_summary.csv](data/low_speed_summary.csv)。

## 来源与实验边界

- 仓库基线 `52eb337e22ab1fb0472e064e852a278c226566c7`，当前开发分支 `experiment/go2w-reference-reproduction`。
- Ours 145k，`training/omni_precision_joint_20261216_seed0/model_46900.pt`，SHA256 `5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5`。
- External PPO，[uw_rl_mjlab](https://github.com/uwvwko-zzz/uw_rl_mjlab/tree/94636af2718b60d6d4202e2655b4fd1533a6df8c) 公开 Go2W 权重 `external_policy_benchmark/weights/from_git.onnx`，SHA256 `01d5d2220a2533c1f4acce0c80d5998e7d76ef56b75113ac6c6a17d41a15232d`。以上权重路径均相对于 artifact 根目录，完整路径见 manifest。
- 复用既有 113 个工况、452 条 rollout 的表格数据，新增 8 条真实物理 rollout。为保证历史评测协议一致，采集采用原 CUDA MJLab/MuJoCo Warp，控制 50 Hz、物理 200 Hz，seed=2026、terrain seed=0。MuJoCo EGL 离屏回放使用记录的 qpos/qvel 和原始场景。视频采用固定同步相机、1920×1080、H.264/yuv420p、25 fps，已通过全部帧解码检查。
- 所有主视频使用原 245D 145k Actor。130k 和 150k 仅用于表一。本轮没有训练，未使用尚未训练的 265D 权重。
- 当前为单一配对种子结果。速度表二只统计目标轴，145k 在 16 cm 楼梯侧移时仍有偏航串扰（上下楼 yaw RMSE 约 0.128、0.111 rad/s）。145k 在 30 cm 双平台存在能力退化。当前共同环境结果体现这两份策略的表现差异，严格归因于 PPO 或训练算法需要额外控制变量的实验。

## 复现

以下命令使用当前本机已验证的工具链和参数。新建独立输出目录以保护现有成果。LaTeX `booktabs` 已在原输出目录下单独准备，使用现有 `pdflatex` 和 `pdftoppm`。

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
O="$A/group_meeting_20261218"
NEW="$A/group_meeting_repeat_$(date +%Y%m%dT%H%M%S)"
PY="$A/venv/bin/python"
P145="$A/training/omni_precision_joint_20261216_seed0/model_46900.pt"
EXT="$A/external_policy_benchmark/weights/from_git.onnx"
BENCH=docs/experiments/go2w_external_policy_benchmark/data
mkdir -p "$NEW"/{tables,figures,videos,data,previews,logs}

"$PY" tools/go2w_reference/group_meeting_materials.py tables \
  --output "$NEW" --csv "$BENCH/common_trials.csv" \
  --texdeps "$O/data/texdeps/booktabs"

"$PY" tools/go2w_reference/group_meeting_rollouts.py \
  --reference ../go2w-supermimic-reference --ours "$P145" --external "$EXT" \
  --benchmark-manifest "$BENCH/evaluation_manifest.json" --output "$NEW" \
  --cases low_speed_lateral low_speed_stairs figure8 mixed

for case in low_speed_lateral low_speed_stairs figure8 mixed; do
  MUJOCO_GL=egl "$PY" tools/go2w_reference/group_meeting_video.py \
    --output "$NEW" --case "$case" --preview
done
# 检查 previews 中的画面后渲染完整视频。
for case in low_speed_lateral low_speed_stairs figure8 mixed; do
  MUJOCO_GL=egl "$PY" tools/go2w_reference/group_meeting_video.py \
    --output "$NEW" --case "$case" --fps 25
done
for stem in 03_low_speed_lateral 04_low_speed_stairs; do
  ffmpeg -n -i "$NEW/videos/$stem.mp4" \
    -vf "select='not(mod(n,2))',setpts=N/(25*TB)" -vsync 0 -an \
    -c:v libx264 -preset veryfast -crf 19 -threads 4 -pix_fmt yuv420p \
    -movflags +faststart "$NEW/videos/${stem}_2x.mp4"
done

"$PY" tools/go2w_reference/group_meeting_materials.py figures --output "$NEW"
"$PY" tools/go2w_reference/group_meeting_materials.py summaries \
  --output "$NEW" --csv "$BENCH/common_trials.csv" \
  --benchmark-manifest "$BENCH/evaluation_manifest.json" --ours "$P145" --external "$EXT"
```
