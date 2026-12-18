# V2 补充平地精度及楼梯侧移视频

## 平地扩展表

[三线表 PDF](flat_velocity/flat_velocity_tracking_expanded.pdf) · [600 dpi PNG](flat_velocity/flat_velocity_tracking_expanded.png) · [LaTeX](flat_velocity/flat_velocity_tracking_expanded.tex) · [逐工况数据](flat_velocity/expanded_trials.csv)

保留 V2 原 23 个工况并补采 16 个指定工况，最终 39 个条件（117 条配对 rollout）。vx 为 ±0.01、±0.05、±0.1、±0.2、±0.3、±0.4、±0.5、+0.6、+0.7 m/s，vy 为 ±0.02、±0.05、±0.1、±0.2、±0.3、±0.4 m/s，wz 为 ±0.02、±0.1、±0.2、±0.3、±0.4 rad/s，另有静止。−0.6 和 −0.7 m/s 已按用户要求排除，所有纳入命令均位于三个策略已知最终配置的共同范围。

50 Hz、10 s，5.00–9.98 s 的 250 样本每轴独立 RMSE 后等权均值。全部 117 条完整。+0.7 m/s 三策略采用相同向后 1.5 m 的初始位置偏移，以避免 6.5 m 有效边界提前截断。均保持原机器人、平地、摩擦、seed 和控制周期。第一次尝试的边界退出结果单独保留在本地，未计入最终表格。具体路径和统计见 `flat_velocity/table_statistics.json`。

## 12 cm / 16 cm 楼梯侧移

两个历史 `stair12_up_vy015`、`stair16_up_vy015` 工况重新采集完整机器人状态。前 4 s 命令为 vx=0.40 m/s，之后在楼梯上执行 vy=0.15 m/s 共 5 s。每个高度三个策略共享初始物理状态、固定命令、相同场景和相机。进入后非共面轮接触支撑比例分别为 99.2%、98.8%、100%（12 cm）及 95.6%、98.8%、100%（16 cm）。侧移阶段平均 vy 分别为 0.0073、0.0139、0.1504 m/s（12 cm），0.0258、0.0175、0.1456 m/s（16 cm）。全部为重新仿真实测，方法顺序为 uw_rl_mjlab、go2w_supermimic、Ours。原来复杂地形表继续保持 V2 原始数据。

完整视频为 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/group_meeting_three_policies_v2/stair_maneuvers/videos/stair12_16_lateral_comparison.mp4`，18 s。两个独立 9 s 版本亦在同一目录。所有视频 H.264/yuv420p、2880×1080、25 fps，已通过完整解码检查。视频、原始 qpos/qvel、MJB 保存在本地。数据及哈希见 [manifest.json](stair_maneuvers/manifest.json)。

## 复现命令

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
B="$A/group_meeting_three_policies_v2"
PY="$A/venv/bin/python"
R=../go2w-supermimic-reference
P145="$A/training/omni_precision_joint_20261216_seed0/model_46900.pt"
PPO="$A/external_policy_benchmark/weights/from_git.onnx"
F="$B/flat_velocity_repeat_$(date +%s)"
S="$B/stair_maneuver_repeat_$(date +%s)"
mkdir -p "$F"/{tables,data,logs} "$S"/{data,videos,previews,logs}
"$PY" tools/go2w_reference/group_meeting_flat_expanded.py --reference "$R" --ours "$P145" --external "$PPO" --base-output "$B" --output "$F" --texdeps "$A/group_meeting_20261218/data/texdeps/booktabs"
cp "$B/data/policy_selection.json" "$S/data/"
"$PY" tools/go2w_reference/group_meeting_three_policies.py capture --reference "$R" --ours "$P145" --external "$PPO" --benchmark-manifest docs/experiments/go2w_external_policy_benchmark/data/evaluation_manifest.json --output "$S" --cases stair12_up_vy015 stair16_up_vy015
for case in stair12_up_vy015 stair16_up_vy015; do
  MUJOCO_GL=egl "$PY" tools/go2w_reference/group_meeting_video.py --output "$S" --case "$case" --three-policies --preview
  MUJOCO_GL=egl "$PY" tools/go2w_reference/group_meeting_video.py --output "$S" --case "$case" --three-policies --fps 25
done
printf "file '%s'\nfile '%s'\n" "$S/videos/05_stair12_lateral.mp4" "$S/videos/06_stair16_lateral.mp4" > "$S/logs/concat.txt"
ffmpeg -n -f concat -safe 0 -i "$S/logs/concat.txt" -c copy -movflags +faststart "$S/videos/stair12_16_lateral_comparison.mp4"
```
