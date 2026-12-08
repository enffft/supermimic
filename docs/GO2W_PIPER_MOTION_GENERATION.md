# CoMotive · Go2w + Piper 瓶子搬运动作示范

## 本体与安装

Go2w 使用 Unitree ROS 的官方 URDF 和网格。读取了 experiment/go2w-motion-prior 和 experiment/go2w-unified-curriculum 中的参考模型，核对了腿部轴序、髋部偏移、连杆长度和轮径。普通 Piper 使用 AgileX 的官方 Piper URDF、夹爪 xacro 和 CAD 网格，保留本体关节坐标与限位。上游提交及 BSD-3-Clause、MIT 许可证随资产记录。 [模型来源与处理说明](../resources/robots/go2w_piper/README.md)

以 Go2w 基座 X 前、Y 左、Z 上为准。官方外壳 CAD 的最前 X 坐标为 0.331958 m。减去用户给定的 0.245 m 后，Piper 安装 XYZ 为 [0.086958, 0, 0.101] m，RPY 为 [0, 0, 0] rad。安装高度采用 89 mm 轨道顶和 12 mm 转接板。Y 中心假设、轨道高度、转接板和紧固结构仍待实物复核，模型把轨道与转接板视为底盘的刚性几何，未辨识它们的单独质量。 [配置](../configs/robots/go2w_piper.yaml) · [侧视标注](../experiments/go2w_piper_motion_generation/review/mount_side.png) · [俯视标注](../experiments/go2w_piper_motion_generation/review/mount_top.png)

站立高度 0.387112 m。四轮圆柱胎面接地，全部轮轴正方向对应正向滚动。解析腿 IK 使用 Go2w 自身 213.0、226.4 mm 连杆长、86 mm 轮半径及 CAD 轮胎横向偏移。站立腿部与手臂均通过 FK→IK 往返核验。站立审核未发现非配合件穿插，模型说明列出了配合件的接触例外。 [本体验证](../experiments/go2w_piper_motion_generation/review/model_check.json)

## 默认与携带姿态

Go2w 默认机身 Pitch 为 0°。Piper 的默认和 Carry 六轴角是 `[0, 0.02, -0.25, 0, 0.6372664, 0]` rad。Link2 沿机身正后方，仰角为 8.93°。空载导航沿用该构型，进入接近时直接展开，抓取后回到同一个 Carry。 [侧视图](../experiments/go2w_piper_motion_generation/review/rear_horizontal_home.png)

桌面回放使用 MuJoCo 原生窗口。场景里的蓝环和绿环分别标示源瓶位置和支撑面目标，绿环带中心点。它们从场景元数据的 XY 和支撑高度生成，属于非碰撞渲染几何。使用 `--screenshots` 可导出关键帧。

## 任务和轨迹

四条固定场景均为 seed 42，50 Hz。瓶体直径 65 mm、高 200 mm、名义质量 150 g，组合圆柱覆盖瓶身、肩、颈和盖，视觉模型另绘肩部轮廓及标签。桌高 0.45 m，桌板和桌腿参与审核。双桌场景使用两张独立实体。 [动作参数](../experiments/go2w_piper_motion_generation/configs/bottle_transfer.yaml) · [固定场景](../experiments/go2w_piper_motion_generation/scenes/)

普通 Piper 的夹指沿工具 Y 对称开合。测得的平面夹持区从各指局部 Y ≈ −0.071 m 延伸至 −0.034 m。选取该区域偏远端的 −0.0349 m，给 65 mm 瓶肩及夹爪壳体留出净空。夹持中心在 gripper_base 下为 [0, 0, 0.1031] m，控制 TCP 为 [0, 0, 0.138] m，两点间有固定 Z 偏移。实际有效开口 4–104 mm，65 mm 瓶身对应每指约 30.5 mm 外滑。夹持点高于瓶底 124 mm，侧向闭合轴保持水平，工具进给轴向下倾约 18.3°。

生成共用现有 Timeline、五次终点约束、SO(3) 姿态插值、连续 IK、轮足接触和全帧几何审核。接近轨迹在支撑规划后用实际底盘位姿、速度和加速度反算机体系终点及导数。地面交互底盘降到 0.275 m 并俯仰 0.21 rad，进入闭爪或触底时仍保留约 0.0297 m/s 前速。桌面交互底盘按桌高调整并在夹持或瓶底落位时完成平滑制动。

抓取后底盘已完成减速，安全抬升与机身恢复后，朝放置目标转向一次，再沿统一航向正向进入放置。冻结场景各有足够转向净空，四条均无需带载后退。瓶子从抓取完成至触底按实际 FK 的固定相对位姿合成。瓶底触及目标支撑面后在该位姿打开夹爪，夹指随后沿接近方向反向撤离。

## 接近与收臂时序

Link2 改为朝后后，地面操作的 J2 转角增加。抓取和放置的协同接近各从 4.60 s 延长至 6.20 s，按时长反比同步降低入口和地面交互末速，使名义接近距离保持原值。恢复与收臂段从 3.20 s 延长至 4.80 s。协同接近继续使用 `boundary_constrained`。

固定地面到地面样本中，从接近开始到闭爪开始的 J2 净转角由旧默认姿态的 85.4° 增至朝后姿态的 168.9°。J2 展开峰值从朝后姿态的 1.836 降到 1.385 rad/s（−24.6%），全程 P95 从 1.635 降到 1.125 rad/s，峰值角加速度从 2.613 降到 1.471 rad/s²。新版峰值出现在闭爪前约 4.20 s 的展开段，闭爪开始时 J2 为 0.034 rad/s。旧的近竖直默认姿态在同一场景的全程峰值为 1.007 rad/s，出现在放置后的收臂段。Piper URDF 中 J2 的速度限值为 5 rad/s。 [固定地面抓取 J2 曲线](../experiments/go2w_piper_motion_generation/review/motion_bank/j2_floor_approach.png)

| 固定示范 | 时长 s | J2 峰值 rad/s | J2 峰值 rad/s² | 全帧 / 半帧 | 几何审核 |
|---|---:|---:|---:|---:|---|
| bottle_floor_to_floor | 38.54 | 1.385 | 1.471 | 1928 / 1822 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_floor/quality.json) |
| bottle_floor_to_table | 38.92 | 1.385 | 1.471 | 1947 / 1841 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_table/quality.json) |
| bottle_table_to_floor | 39.06 | 1.384 | 1.470 | 1954 / 1824 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_table_to_floor/quality.json) |
| bottle_table_to_table | 39.44 | 0.896 | 0.783 | 1973 / 1843 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_table_to_table/quality.json) |
| bottle_lying_to_table | 57.34 | 1.076 | 1.200 | 2868 / 2168 | PASS |

四条固定场景及横卧至高桌示范均通过全帧和半帧几何审核，接近段没有连续超过 0.10 s 的内部低速段。 [地面抓取](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_floor/grasp.png) · [桌面落位](../experiments/go2w_piper_motion_generation/review/bottle_table_to_table/touchdown.png)

## 导出接口

每条轨迹目录含 episode.npz、scene.json、task_events.json、config_snapshot.yaml、quality.json、manifest.json 和停止事件。NPZ 沿用 base_pos、base_quat、base_lin_vel、base_ang_vel、leg_q/qd、wheel_q/qd、arm_q/qd、gripper_q、gripper_command、contact_mask、task_phase 以及 object_reference_poses 和物体速度字段。维持米、秒、弧度及世界速度，四元数为 wxyz。控制 TCP 位姿为 ee_pose_actual_world 和 ee_pose_actual_body，另导出世界系夹持中心。NPZ 带有关节名、机器人配置版本、URDF SHA-256、采样频率、初始与目标瓶体位姿及两个支撑面高度。

Go2w 的腿、轮按 FL、FR、RL、RR 排列，逐腿关节为 hip、thigh、calf。手臂为普通 Piper 的 joint1–joint6，两指滑移均以正值向外。旧 79D 训练导出绑定 M1 的足端排序和 Link7 TCP，Go2w 数据用 NPZ 记录本体标识和两套 TCP。

## 生成和回放

四条固定场景与横卧至高桌示范分别放在 `outputs/demonstrations/` 下。为保留当前归档，重现时指定新的输出目录。

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
py=/home/yifeiy/.venvs/m1-motion-generation/bin/python
root=experiments/go2w_piper_motion_generation
out="$root/outputs/demonstrations"
for task in bottle_floor_to_floor bottle_floor_to_table bottle_table_to_floor bottle_table_to_table; do
  "$py" -m tools.interaction_generation.generate --robot go2w_piper --task "$task" --seed 42 --output "$out/$task"
done
"$py" -m tools.interaction_generation.generate --robot go2w_piper --task bottle_floor_to_table \
  --seed 46 --preset randomized --source-orientation lying --height-stratum high --output "$out/bottle_lying_to_table"
~~~

在工作区依次播放 5 条示范和 120 条 Motion Bank，最后自动退出。空格暂停，Home 回起点，Page Up 或 Page Down 切换场景，F1、U 和 R 跳转抓取、扶正和释放。

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
/home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --playlist experiments/go2w_piper_motion_generation/go2w_playlist.jsonl --speed 1.0
~~~

压缩包将全部 Go2w 示范和 M1 四球样本分别放在 `examples` 与 `motion_bank`。根目录的 `go2w_playlist.jsonl` 依次列出 Go2w 的全部 125 条。 [压缩包回放说明](COMOTIVE_PACKAGE_README.md)

## Motion Bank

### 随机布局与横卧扶正

固定种子分层抽样。机器人起点 XY 在各轴 ±0.4 m，起始航向可跨整圆。瓶子与目标的采样距离为 1.0–2.5 m，依据瓶身姿态、桌沿和支撑面重算接近轴。空载离开固定接近轴时先到入口前的对准点，再沿轴向进入接近段。桌面相对高度通过连续的底盘高度映射进入 IK。抽样桌面为 0.34–0.55 m。低到高与高到低的目标高度差至少 0.10 m，近似等高的差值至多 0.03 m。固定瓶体、机器人质量和安装位置沿用前一轮。 [采样配置](../experiments/go2w_piper_motion_generation/configs/bottle_randomization.yaml)

高桌拾取先垂直抬升，再以保持瓶身高度的必要后退让出桌沿，随后进入 Carry。高桌放置在原终点约束接近中叠加一个两端位置、速度和加速度均连续的抬升量，先越沿再触底。路径过短无法连续接入、发生额外带载倒车、几何或支撑审核失败时重采样。

横卧瓶用全部碰撞 primitive 的支撑函数定位瓶底。抓取位姿从瓶体局部坐标变换到世界系，闭合轴横跨圆柱。横卧夹持点比长轴高 7 mm，外滑开度在对称解上增加每侧 0.5 mm，以兼顾夹指净空和 CAD 接触。先抬升后执行连续 SO(3) 扶正，直立后进入同一 Carry。物体轨迹由闭爪实际 FK 的固定刚体变换贯穿附着段。放置规划使用同一对象局部抓取几何从直立目标反推 TCP，再审核实际附着下的落位误差。 [闭爪](../experiments/go2w_piper_motion_generation/review/motion_bank/lying_grasp.png) · [离地](../experiments/go2w_piper_motion_generation/review/motion_bank/lying_lift.png) · [扶正](../experiments/go2w_piper_motion_generation/review/motion_bank/lying_upright.png) · [桌面落位](../experiments/go2w_piper_motion_generation/review/motion_bank/lying_to_table.png)

### 生产和审核入口

每个分层有独立确定性种子序列和不超过配额 5 倍的尝试。CPU 单进程顺序调用 episode worker，调低优先级并限制数值计算线程。已有索引从持久化记录重建，已经通过的文件保持原样。失败的场景与日志进入 rejected。每条 NPZ 新增 source_orientation、height_transfer_type、robot_initial_pose、seed 和 quality_status，继续记录支撑高、物体位姿、控制及夹持 TCP、50 Hz 和 wxyz。M1 的 79D 通道契约保持原样。源桌及目标桌的轮膝和臂部净空在实际 FK 及几何半帧上测量。统计中的最小净空取被检查的轮膝或机械臂至桌体、腕部至机身及夹指至地面的最低值。

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
py=/home/yifeiy/.venvs/m1-motion-generation/bin/python
bank=experiments/go2w_piper_motion_generation/motion_bank
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= "$py" -m tools.interaction_generation.batch_generate \
  --robot go2w_piper --config experiments/go2w_piper_motion_generation/configs/bottle_randomization.yaml \
  --seed 42 --output "$bank"
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 "$py" -m tools.interaction_generation.motion_bank_report \
  --motion-bank "$bank" --output experiments/go2w_piper_motion_generation/review/motion_bank
~~~

逐条重现时使用索引中的 seed、source_orientation 和 height_transfer_type，传入 generate 的 --preset randomized、--source-orientation 和 --height-stratum。每条目录保留生成时实际解析的场景和配置。数据为运动学示范，解析动力学、物理夹持、轨道实物尺寸及整机跟踪仍待验证。

### 本批结果

种子 42 共尝试 148 条，入库 120 条，通过率 81.1%。全部分层达到配额，归档 SHA-256、场景唯一性、50 Hz 和初始及 Carry 关节角逐条核验。

| 任务 | 有效 | 尝试 | 通过率 | 平均时长 s | 最小净空 mm | J2 峰值 rad/s | J2 峰值 rad/s² |
|---|---|---:|---:|---:|---:|---:|---:|
| F2F | 30（20 直立 / 10 横卧） | 43 | 69.8% | 51.17 | 1.80 | 1.385 | 1.471 |
| F2T | 30（20 直立 / 10 横卧） | 33 | 90.9% | 51.33 | 1.80 | 1.385 | 1.471 |
| T2F | 30（30 直立） | 40 | 75.0% | 53.33 | 24.63 | 1.384 | 1.470 |
| T2T | 30（30 直立） | 32 | 93.8% | 56.70 | 2.94 | 0.935 | 0.946 |

桌高覆盖 0.340–0.550 m，F2T 与 T2F 各含低、中、高桌面 10 条，T2T 的低到高、高到低和近似等高各 10 条。20 条横卧轨迹的扶正整瓶最小离地净空为 199.6 mm。28 条拒收的原因统计为 17 次 `unstructured loaded transport`；9 次 `collision FR_calf_collision_0/FR_thigh_collision_0`；2 次 `Path too short to reach its prescribed boundary speeds`。 [分层统计](../experiments/go2w_piper_motion_generation/review/motion_bank/summary.json) · [代表与最差样本](../experiments/go2w_piper_motion_generation/review/motion_bank/representative_episodes.json) · [逐条 J2](../experiments/go2w_piper_motion_generation/review/motion_bank/j2_speed.csv)

[桌高分布](../experiments/go2w_piper_motion_generation/review/motion_bank/table_heights.png) · [布局分布](../experiments/go2w_piper_motion_generation/review/motion_bank/layout_distribution.png) · [关节峰值](../experiments/go2w_piper_motion_generation/review/motion_bank/arm_joint_peaks.png) · [关节余量与净空](../experiments/go2w_piper_motion_generation/review/motion_bank/joint_margin_and_clearance.png) · [横卧扶正](../experiments/go2w_piper_motion_generation/review/motion_bank/bottle_reorientation.png) · [桌沿净空](../experiments/go2w_piper_motion_generation/review/motion_bank/tabletop_crossings.csv) · [拒收统计](../experiments/go2w_piper_motion_generation/review/motion_bank/rejection_reasons.png)

数据为运动学示范。动力学筛查、物理夹持和实机跟踪仍待验证。ZIP 收录当前 125 条已通过审核的 Go2w 轨迹、生成与回放代码以及单独的 M1 样本。
