# 补充楼梯旋转与侧移接触诊断

## 楼梯旋转视频

12 cm 和 16 cm 楼梯各 9 s。前 4 s 以 vx=0.40 m/s 真实进入楼梯，后 5 s 执行 wz=0.30 rad/s，保持相同命令、初始状态和原生地形。18 s 合辑位于 `/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/group_meeting_three_policies_v2/stair_maneuvers/videos/stair12_16_rotation_comparison.mp4`，两个单独版本为 `07_stair12_rotation.mp4`、`08_stair16_rotation.mp4`。所有视频 2880×1080、25 FPS、H.264，完整解码通过。

| 旋转阶段 | uw_rl_mjlab | go2w_supermimic | Ours |
|---|---:|---:|---:|
| 12 cm 实际平均 wz (rad/s) | 0.1675 | 0.2583 | 0.2409 |
| 12 cm wz RMSE (rad/s) | 0.1954 | 0.1099 | 0.1201 |
| 16 cm 实际平均 wz (rad/s) | 0.0706 | 0.0727 | 0.2141 |
| 16 cm wz RMSE (rad/s) | 0.2897 | 0.2499 | 0.1472 |

所有策略均实际进入台阶，旋转阶段的支撑信息见 `manifest.json`。12 cm 时原版 SuperMimic 的偏航 RMSE 更小，16 cm 时 Ours 更小。

## Ours 侧移接触诊断

对既有真实物理状态回放进行分析。平地 0.05 m/s 侧移取 5–30 s，12/16 cm 楼梯侧移取 4–9 s。以原始 Warp 接触标记统计楼梯支撑，平地通过保存的 qpos/qvel 在 CPU MuJoCo 中几何重建，重建接触和原楼梯标记的吻合率均为 99.7%。调用 `mj_geomDistance` 计算轮碰撞体与地形的最短几何距离，`mj_jac` 将实测 qvel 映射至接触点和平移速度，再投影到轮轴在接触切平面上的方向。接触点滑移和离地间隙为 50 Hz 重建估计，轮心侧向位移贡献按对应时刻接触标记积分，不能直接解释为机身位移或受力的因果贡献。

| 工况 | 平均接地轮数 | 四轮同时接地 | 离地几何间隙最大值 | 轮侧向接触点滑移平均绝对速度 | 轮心侧向位移的离地采样贡献 |
|---|---:|---:|---:|---:|---:|
| 平地 0.05 m/s | 3.22 | 55.6% | 1.38 mm | 0.0203 m/s | 54.6% |
| 12 cm 楼梯 | 2.56 | 14.4% | 22.1 mm | 0.0271 m/s | 75.2% |
| 16 cm 楼梯 | 2.71 | 22.8% | 25.2 mm | 0.0270 m/s | 72.6% |

平地为毫米级、20–40 ms 的高频微步，且存在轮面滑移。楼梯有小幅实际抬轮和换支撑，绝大多数轮心侧向位移由离地采样阶段贡献，仍有切向滑移。逐轮数据见 `lateral_contact_diagnostic.json`（本地位于 `data/`）。

旋转实验复现沿用上级补充 README 的命令，将 `capture --cases` 指定为 `stair12_up_wz030 stair16_up_wz030`，渲染分别指定相同 case 和 `--three-policies --fps 25`，最后同格式拼接两个 9 s 文件。
