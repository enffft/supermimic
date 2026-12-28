# Go2W V9 相位无关参考跟踪 Phase A 评测

2026 年 12 月 28 日，基于 `36647f2` 从零训练 6300 轮。**6000 次有效 Actor 更新后，六档侧移均能从普通站姿向目标方向运动，平均速度完成率达 90.2%。两个检查点都未形成持续的对角支撑交替。低速旋转在后半程退步。**

## 训练与评测口径

训练沿用平地 Phase A、431 条运动库及 V9 盲踏网络，使用相位无关 H32 关节窗口和原有速度包络。2048 个环境，300 轮预热，4096 个想象起点，每组 1024 个。训练耗时 85 分 11 秒，完成 WM 25172 次、Estimator 6151 次、Actor 6000 次、Critic 120000 次及 Target Critic 6000 次更新。跳过更新和数值异常重置均为 0。每 1000 次有效 Actor 更新保存一次。[奖励设计](phase_invariant_tracking_design.md) · [训练曲线](media/phase_invariant_training_curve.png) · [训练记录](data/phase_invariant_training_curve.csv) · [末轮指标](data/phase_invariant_training_summary.json)

每个检查点在 MJLab 平地独立评测 15 个命令，包含站立、纵向 ±0.30 m/s、六档侧移及六档旋转。固定命令和参考启停包络各重复 3 次，种子 2026。均从普通站姿启动，执行 10 秒后再记录 2 秒，未使用 RSI。共 180 次试验，全部完成，无跌倒、严重碰撞或髋关节动作饱和（绝对值 ≥ 0.99）。[逐工况结果](data/phase_invariant_evaluation_comparison.csv) · [固定命令汇总](data/phase_invariant_evaluation_summary.json)

固定命令速度统计使用第 2–10 秒。启停包络的非零命令使用参考恒速段。速度完成率先按工况计算实际平均速度与目标速度之比，再对六档取等权平均。RMSE 为逐次时间序列误差的均方根，再按试验和档位平均。关节位置误差使用共同恒速时段内的 H32 窗口，每 8 帧取一个起点，按同一相位匹配关节和有效轮速。接触交替统计要求两组对角轮各连续接地至少两帧（40 ms）。

## 前进、后退与站立

纵向命令为 ±0.30 m/s。固定命令取第 2–10 秒，启停包络取 4.42 秒恒速段。两种模式下，两个检查点的前进和后退均保持四轮接地。

| Actor 更新 | 命令模式 | 前进实测 vx (m/s) | 前进 RMSE (m/s) | 后退实测 vx (m/s) | 后退 RMSE (m/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3000 | 固定 | +0.2944 | 0.0058 | −0.3134 | 0.0135 |
| 3000 | 启停包络 | +0.2934 | 0.0074 | −0.3148 | 0.0150 |
| 6000 | 固定 | +0.2958 | 0.0043 | −0.3063 | 0.0067 |
| 6000 | 启停包络 | +0.2944 | 0.0057 | −0.3042 | 0.0044 |

零速命令下，两组试验都保持站立。下表列出每组 3 次试验的平均速度。

| Actor 更新 | 命令模式 | vx (m/s) | vy (m/s) | wz (rad/s) |
| ---: | --- | ---: | ---: | ---: |
| 3000 | 固定 | −0.0032 | −0.0008 | −0.0034 |
| 3000 | 启停包络 | −0.0029 | −0.0008 | −0.0033 |
| 6000 | 固定 | +0.0006 | −0.0009 | +0.0005 |
| 6000 | 启停包络 | +0.0005 | −0.0009 | +0.0009 |

## 侧移与旋转固定命令表现

| 指标 | 3000 次更新 | 6000 次更新 |
| --- | ---: | ---: |
| 侧移速度完成率 | 49.2% | 90.2% |
| 侧移速度 RMSE (m/s) | 0.0493 | 0.0148 |
| 侧移关节位置 RMSE (rad) | 0.169 | 0.174 |
| 侧移峰值抬轮 (mm) | 11.84 | 9.89 |
| 旋转速度完成率 | 91.7% | 74.7% |
| 旋转速度 RMSE (rad/s) | 0.0518 | 0.0471 |
| 旋转关节位置 RMSE (rad) | 0.194 | 0.120 |
| 旋转峰值抬轮 (mm) | 6.51 | 2.93 |
| 侧移及旋转对角交替总次数 | 0 | 0 |

| 目标（负向 / 正向） | 3000 次实测 | 6000 次实测 |
| --- | ---: | ---: |
| vy ±0.05 m/s | −0.005 / +0.004 | −0.031 / +0.046 |
| vy ±0.10 m/s | −0.062 / +0.076 | −0.101 / +0.096 |
| vy ±0.20 m/s | −0.141 / +0.139 | −0.181 / +0.198 |
| wz ±0.10 rad/s | −0.088 / +0.065 | −0.041 / +0.054 |
| wz ±0.20 rad/s | −0.187 / +0.208 | −0.173 / +0.163 |
| wz ±0.40 rad/s | −0.396 / +0.405 | −0.370 / +0.371 |

旋转平均 RMSE 略降，但低速档的平均角速度更偏离目标。按完成率衡量，3000 次检查点的旋转表现更好。

启停包络下，侧移完成率从 52.4% 提升至 90.5%，旋转从 86.5% 降至 77.1%。两种评测下均未观察到符合上述持续时间条件的对角交替。[3000 次逐次记录](data/phase_invariant_3000_results.json) · [6000 次逐次记录](data/phase_invariant_6000_results.json) · [3000 次关节跟踪](data/phase_invariant_3000_reference_tracking.csv) · [6000 次关节跟踪](data/phase_invariant_6000_reference_tracking.csv)

## 侧移如何实现

6000 次更新、固定 vy=+0.20 m/s 时，三次试验在 10 秒内平均横移 1.96 m。第 2–10 秒共 1200 帧，其中仅前轮对接地 474 帧（39.5%），仅后轮对接地 349 帧（29.1%），对角双轮接地 0 帧。六档侧移总计 7200 帧中只有 20 帧出现对角双轮接地，最长连续 1 帧。旋转有 462 帧，最长也只有 1 帧。接触统计来自 MJLab 轮地接触传感器，按 FL、FR、RL、RR 顺序编码。位移使用起始机身坐标系的横向分量。[逐次接触与位移](data/phase_invariant_fixed_contact.csv)

训练末段的探索数据中，实际对角双轮支撑占 1.78%，对应参考占 41.56%。闭环评测表明，当前策略能完成侧向位移，但关节轨迹和支撑方式仍有明显差异。现有数据不足以确定轮轴滑移对侧移的贡献。

## 对比视频

从左到右为运动学参考、固定命令闭环、启停包络闭环。纵向视频依次展示站立、前进和后退。侧移与旋转视频各包含六档命令。所有视频按两倍速播放，显示三轴速度、轮地接触及抬轮高度。

| 有效 Actor 更新 | 站立、前进与后退 | 侧移 | 旋转 |
| --- | --- | --- | --- |
| 3000 | [视频](media/phase_invariant_3000_vx.mp4) | [视频](media/phase_invariant_3000_vy.mp4) | [视频](media/phase_invariant_3000_wz.mp4) |
| 6000 | [视频](media/phase_invariant_6000_vx.mp4) | [视频](media/phase_invariant_6000_vy.mp4) | [视频](media/phase_invariant_6000_wz.mp4) |

## 复核

使用 [Phase A 训练配置](../../../tools/go2w_reference/v9_reference_huber_training_config.json)，覆盖迭代数为 6300，并指定 [相位无关奖励配置](../../../tools/go2w_reference/reference_tracking_phase_invariant_config.json)。运行目录为 `artifacts/go2w_reference_reproduction/flat_reference_phase_invariant_A_scratch.djadR1/`，保留权重、原始遥测及日志。检查点 SHA-256 如下。

- `checkpoints/model_3300.pt` · `f67fe4a66833c699c6678c432f0b4b22675eff9819faefc4ce8d6afbe871b76b`
- `checkpoints/model_6300.pt` · `624776efff0aa9b328263992f6bf6c850f718b48737e5631708af31945529d85`

在仓库根目录使用 MJLab GPU 环境运行，`RUN_ROOT` 指向上述运行目录，`OUT` 为新的评测目录。

```bash
for step in 3300 6300; do
  python tools/go2w_reference/evaluate_reference_tracking.py     --reference ../go2w-supermimic-reference --motion-bank data/go2w_motion_bank     --checkpoint "$RUN_ROOT/checkpoints/model_${step}.pt"     --repeats 3 --seconds 10 --seed 2026 --output "$OUT/eval_${step}"
  PYTHONPATH="$PWD" MUJOCO_GL=egl python tools/go2w_reference/render_reference_tracking.py \
    --visual-model ../go2w-supermimic-reference/go2w_supermimic/robot/model/go2w.xml \
    --evaluation "$OUT/eval_${step}" --output "$OUT/media_${step}" --axes vx vy wz
done
```
