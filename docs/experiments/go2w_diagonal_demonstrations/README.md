# Go2W 平地对角步态参考与抬轮高度验证

2026-12-24 · 平地单轴 Pilot · MuJoCo 3.16.0 · 20 ms 控制周期

现有 Go2W 运动学生成器可以提供平地侧移和旋转的参考姿态与接触时序。新版 Pilot 包含 25 条 6 秒轨迹，侧移和旋转的 16 条轨迹都完成了两组对角摆动，逐帧几何碰撞计数为零。新版回放选择 50 mm 的摆动高度配置，轮胎最低点的峰值离地中位数为 49.16 mm。全向轨迹保留 `dynamic_diagonal_support` 候选标记，动力学闭环执行仍待验证。

![使用 Go2W 外观网格显示的对角摆动](media/go2w_yaw_swing.png)

[侧移回放 · vy = +0.02 m/s](media/lateral_vy_002_50mm.mp4) · [旋转回放 · wz = +0.02 rad/s](media/yaw_wz_002_50mm.mp4)

## 运动生成与对角时序

生成器从机身 heading 系命令积分得到 SE(2) 参考运动。每次摆动由 `FL+RR` 或 `FR+RL` 同步完成，前后两组交替，摆动之间保留四轮支撑。摆动轮的水平轨迹使用五次 Hermite 插值。竖向曲线在抬起与落地时均具有零速度和零加速度。轮心高度使用轮胎网格包络计算，再经腿部逆运动学得到关节参考。原有命令包络保留起步和停车段。 [生成器与数据契约](../../go2w_motion_generation.md)

| 类别 | 条数 | 速度档位 | 每个方向的对角摆动阶段数 |
|---|---:|---|---|
| 站立 | 1 | 0 | 0 |
| 纵向滚动 | 8 | −0.20、−0.05、±0.02、±0.01、+0.05、+0.30 m/s | 0 |
| 侧移 | 8 | ±0.01、±0.02、±0.05、±0.20 m/s | 4、8、16、18 |
| 旋转 | 8 | ±0.02、±0.05、±0.10、±0.40 rad/s | 2、5、10、17 |

旧配置在预测轮心横向偏移达 35 mm 时触发摆动。在 ±0.02 rad/s 下，6 秒内未触发摆动。20 mm 阈值下两个方向各完成两次摆动，16 条全向轨迹全部含两组交替时序。12 mm 与 8 mm 阈值也能覆盖这些命令，其中该档转向分别有 3 次、5 次摆动。此次使用 20 mm，保留极低速下稀疏的小步。 [阈值对照](data/step_threshold_audit.csv)

## 轮胎离地高度

每个摆动轮的离地量取轮胎网格最低点相对地面的高度。峰值按单轮单次摆动计算，每档共有 320 个峰值。各档保持相同的 20 mm 触发阈值、命令网格和摆动时间候选。表中的最大关节速度覆盖 16 条全向参考。

| 名义摆动高度 | 实际峰值最小／中位／最大（mm） | 最大腿部关节速度（rad/s） | 碰撞计数 | IK 失败 |
|---:|---:|---:|---:|---:|
| 40 mm | 39.29 / 39.34 / 39.44 | 4.33 | 0 | 0 |
| 50 mm | 49.12 / 49.16 / 49.26 | 4.98 | 0 | 0 |
| 60 mm | 58.94 / 58.99 / 59.09 | 5.61 | 0 | 0 |
| 80 mm | 78.58 / 78.65 / 78.74 | 6.81 | 0 | 0 |

40 mm 档的最小峰值高于生成器的 25 mm 平地几何门槛。50 mm 档使峰值离地中位数增加 9.82 mm，最大关节速度增加约 15%，两组对角时序和镜像审查均通过。它是本次平地参考的默认选择。60 mm 和 80 mm 提供更多离地空间，同时在相同摆动时间内需要更快的关节运动。以上门槛和结论对应采样帧运动学。

![摆动高度、轮胎离地和腿部速度的对照](media/lift_sweep.png)

[逐轮峰值](data/lift_sweep_peaks.csv) · [扫描汇总](data/lift_sweep_summary.csv) · [50 mm 审计](data/pilot_quality_summary.json) · [逐轨迹结果](data/pilot_quality.csv) · [生成清单](data/pilot_manifest.json)

## MJLab 执行诊断与训练数据

此前的平地 16 维动作测试采用两种站姿映射。直接执行旧关节参考时，0.05 m/s 前进实际前进约 0.211 m，参考距离为 0.252 m。0.30 m/s 前进和 −0.20 m/s 后退各有 16/16 通过，实际净位移分别约 +1.439 m 和 −1.008 m。新生成的 ±0.01 和 ±0.02 m/s 纵向参考配合轮速反馈，每档采集到 8 条通过的轨迹。

旧版对角轨迹直接执行时，±0.05 m/s 侧移仅完成约 3.4 mm 的净侧移，目标为 252 mm。±0.10 rad/s 转向实际转过约 0.052 rad，方向与目标相反。与三轮支撑参考的同类诊断均显示物理执行需要独立的支撑转换与姿态控制。上述诊断使用此前的参考，50 mm 扫描验证了运动学可达性与接触时序。

站立和纵向通过的 MJLab 执行片段可提供 16 维动作和物理状态监督。侧移、旋转先用作机身、关节及接触时序的跟踪参考。行为克隆动作应从能完成对角支撑转换的闭环跟踪器采集。 [对角执行记录](data/physical_diagonal.json) · [三轮支撑执行记录](data/physical_crawl.json) · [低速纵向执行记录](data/physical_low_speed_physics.json)

## 外观回放与复现

回放把 Go2W MJCF 的外观网格绑定到轨迹模型的 17 个机体。轮胎使用 `wheel.stl`，小腿使用 `calf.stl` 和 `calf_mirror.stl`，机身、髋和大腿使用模型原配的 OBJ。29 个外观网格参与显示，23 个机器人碰撞几何从渲染层隐藏。浅色棋盘地面提供离地参照。检查了机体质量、惯量、关节轴、限位、默认姿态和执行器映射，加载外观前后逐项相等。已通过 15 项现有运动生成测试和 EGL 视频导出。 [外观资产来源](https://github.com/uwvwko-zzz/go2w-supermimic/tree/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/robot/model)

从仓库根目录执行。导出 MP4 还需 Pillow、imageio 和 imageio-ffmpeg。

```bash
report=docs/experiments/go2w_diagonal_demonstrations
bank=/tmp/go2w-diagonal-50mm
visual=../go2w-supermimic-reference/go2w_supermimic/robot/model/go2w.xml

OPENBLAS_NUM_THREADS=1 python -m tools.go2w_motion.generate \
  --gait diagonal --config "$report/pilot_config.yaml" --output-dir "$bank"

python -m tools.go2w_motion.viewer --dataset "$bank" \
  --motion yaw_left_wz_002 --visual-model "$visual"

MUJOCO_GL=egl python -m tools.go2w_motion.viewer --dataset "$bank" \
  --motion yaw_left_wz_002 --visual-model "$visual" --video /tmp/go2w-yaw.mp4
```

高度扫描使用同一份配置，将 `planner.diagonal_swing_candidates` 每行的第 2 项分别设为 0.04、0.05、0.06、0.08 m，再生成到各自的新目录。用 NPZ 中 `contact_mask` 识别摆动窗口，读取 `contact_point[..., 2]` 计算逐轮峰值。

本地含完整轨迹和各档扫描产物，位于 `artifacts/go2w_reference_reproduction/kinematic_demonstration_pilot_aawGAk/`。GitHub 报告随附生成配置、度量、视频和参考清单。
