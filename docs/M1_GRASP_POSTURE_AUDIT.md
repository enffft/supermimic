# CoMotive M1 首次抓取阶段的四腿姿态复盘

**270 分钟权重在闭爪时更容易失去单轮支撑，闭爪后的站姿也更偏离参考。** 开启持球辅助的同一批 20 场中，闭爪期间四轮同时接地的帧占比由 100% 降到 36%。闭爪后一秒四轮接地已恢复到 97%，机身横滚 RMS 仍从 1.47° 增至 6.94°，轮心跟踪 RMSE 从 8.70 cm 增至 15.21 cm。两份权重均为 0/20 失稳终止和 0/20 真实抓取。 [姿态统计](../results/m1_grasp_posture/posture_metrics.json) · [原配对评估](M1_INTERACTION_ADAPTIVE_TRACKING.md)

## 实际回放截图

左列为当时新策略对应的参考姿态，中列为第 382 块（约 210 分钟），右列为第 483 块（约 270 分钟）。每个场景的相机位置、镜头角度和缩放固定。两份策略都从出生状态运行，`t=0` 为首次到达 `grasp_end`，后续行按物理时间对齐。标题给出实际参考帧和 MuJoCo 轮地接触数。

**3 球场景 91301。** 新版在 frame 528 闭爪后一直等待，旧版到 +0.8 秒已经推进到 frame 540。新版在 +0.8 秒和 +2.5 秒都四轮接地，右侧前后腿更伸展，右前轮外展。旧版在 +2.5 秒前已结束回合。

![Seed 91301 reference, previous checkpoint and final checkpoint screenshots](../results/m1_grasp_posture/grasp_posture_91301.jpg)

**4 球场景 91403。** 闭爪结束时两份策略都对应 frame 450，旧版四轮接地，新版只有三轮接地。新版通过稳定双指接触后恢复时钟。到 +0.8 秒两者又处在同一 frame 462、均为四轮接地，腿姿的差异仍可见。

![Seed 91403 reference, previous checkpoint and final checkpoint screenshots](../results/m1_grasp_posture/grasp_posture_91403.jpg)

## 20 场配对结果

闭爪窗口为 `grasp_end` 前 0.36 秒至该帧，20 场各 19 个样本。闭爪后一秒取其后的 50 个真实控制步，旧、新各有 1,000 个样本。轮心误差在完整机身坐标系与各策略当时对应的参考帧比较。机身 XY 位移以该策略到达 `grasp_end` 时的实际位置为起点。横滚和俯仰采用相对世界竖直坐标系的实际角度。轮地接触来自物理传感器。 [统计定义与复现脚本](../scripts/audit_m1_grasp_posture.py)

| 指标 | 闭爪期 210 min | 闭爪期 270 min | 闭爪后 1 s 210 min | 闭爪后 1 s 270 min |
| --- | ---: | ---: | ---: | ---: |
| 四轮同时接地 | 100.0% | 36.1% | 100.0% | 96.7% |
| 两轮及以下接地 | 0.0% | 11.8% | 0.0% | 0.1% |
| 机身横滚 RMS | 2.20° | 5.56° | 1.47° | 6.94° |
| 机身俯仰 RMS | 11.29° | 12.55° | 10.81° | 8.98° |
| 机身高度均值 | 34.97 cm | 37.28 cm | 35.19 cm | 37.39 cm |
| 四轮轮心位置 RMSE | 8.51 cm | 11.10 cm | 8.70 cm | 15.21 cm |

闭爪阶段最常失去接触的是右后轮 RAR，接地率为 51.1%。闭爪后一秒，机身相对闭爪结束位置的水平位移均值由 0.87 增至 2.55 cm。新版晚期等待窗口（+2.50 至 +3.00 秒，19 场）已全部四轮接地，横滚 RMS 仍为 6.84°，轮心 RMSE 为 15.02 cm。新版闭爪后的机身平均比旧版高 2.20 cm，两者都高于 27.50 cm 的参考蹲姿。 [逐轮和分阶段统计](../results/m1_grasp_posture/posture_metrics.json)

![Mean wheel positions in base coordinates and reference deviations during the first second](../results/m1_grasp_posture/stance_geometry.png)

闭爪后一秒的主要几何变化集中在右侧。右前轮 FAR 相对机身外移约 6.9 cm，右后轮 RAR 相对机身后移约 9.5 cm。两轮的三维轮心跟踪误差分别由 8.45、8.68 cm 增至 17.27、19.13 cm。右前膝关节角绝对值均值从 136.9° 降到 108.8°，右后从 108.9° 降到 83.7°，对应截图里的伸腿姿态。 [机身系轮心与关节数据](../results/m1_grasp_posture/posture_metrics.json)

## 判断与边界

截图和接触数据支持「抓取姿态比上轮不稳」的判断，具体表现为闭爪期间支撑轮减少，以及随后带横滚的偏置站姿。后段四轮接地比例高，姿态偏移依然持续。差异在时钟等待开始前的闭爪段已经出现。旧版随后继续推进至 safe_lift，新版大部分回合仍停在 grasp_end，因此闭爪后一秒对比反映整体策略行为。该训练同时改变了速度奖励、交互奖励、夹爪映射和时钟，并追加了训练时间，单项影响需要另做对照。所以这里的稳定性结论限于观测到的接地、姿态和漂移。 [本轮训练改动](M1_INTERACTION_ADAPTIVE_TRACKING.md)

## 截图复现

用 MuJoCo 从实际回放的 `qpos` 渲染闭爪后的物理状态。单场回放和原批量评估的参考帧及逐轮接触完全一致，所选场景的机身 XYZ 最大差小于 0.027 mm，腿关节最大差小于 0.000042 rad。左列用相同场景渲染对应参考帧。图中 +2.50 秒的旧策略栏保留真实终止状态的说明。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

root=logs/m1_multiball
run="$root/teacher_aligned_interaction_residual_60min"
old="$root/teacher_aligned_wheelpos_ar1_60min/teacher.pt"
replays=$(mktemp -d "$root/grasp_posture.XXXXXXXX")

for label in before after; do
  checkpoint="$old"
  if [[ "$label" == after ]]; then checkpoint="$run/teacher.pt"; fi
  for case in 91301,3,e7eaee7d9066-31e0539b3332-3-00000000000164a5 \
              91403,4,e7eaee7d9066-6e7213b7f572-4-000000000001650b; do
    IFS=, read -r seed balls ref <<< "$case"
    python -m supermimic.sugarv2.dynamic_train replay \
      --checkpoint "$checkpoint" --bank "$root/eval_$balls" --reference "$ref" \
      --assist-hold --steps 14000 --output "$replays/${label}_$seed.npz"
  done
done

MUJOCO_GL=egl MPLBACKEND=Agg python scripts/audit_m1_grasp_posture.py \
  --evaluation-dir "$run/eval_assist" --replay-dir "$replays" \
  --bank-root "$root" --output "$replays/report"
```

若需要重建 `eval_assist` 中的两份批量轨迹，可执行上一份报告中启用 `--assist-hold` 的 20 场评估命令。 [配对评估命令](M1_INTERACTION_ADAPTIVE_TRACKING.md#复现)
