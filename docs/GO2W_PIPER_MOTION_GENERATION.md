# CoMotive · Go2w + Piper 瓶子搬运动作示范

## 本体与安装

Go2w 使用 Unitree ROS 的官方 URDF 和网格。读取了 experiment/go2w-motion-prior 和 experiment/go2w-unified-curriculum 中的参考模型，核对了腿部轴序、髋部偏移、连杆长度和轮径。普通 Piper 使用 AgileX 的官方 Piper URDF、夹爪 xacro 和 CAD 网格，保留本体关节坐标与限位。上游提交及 BSD-3-Clause、MIT 许可证随资产记录。 [模型来源与处理说明](../resources/robots/go2w_piper/README.md)

以 Go2w 基座 X 前、Y 左、Z 上为准。官方外壳 CAD 的最前 X 坐标为 0.331958 m。减去用户给定的 0.245 m 后，Piper 安装 XYZ 为 [0.086958, 0, 0.101] m，RPY 为 [0, 0, 0] rad。安装高度采用 89 mm 轨道顶和 12 mm 转接板。Y 中心假设、轨道高度、转接板和紧固结构仍待实物复核，模型把轨道与转接板视为底盘的刚性几何，未辨识它们的单独质量。 [配置](../configs/robots/go2w_piper.yaml) · [侧视标注](../experiments/go2w_piper_motion_generation/review/mount_side.png) · [俯视标注](../experiments/go2w_piper_motion_generation/review/mount_top.png)

站立高度 0.387112 m。四轮圆柱胎面接地，全部轮轴正方向对应正向滚动。解析腿 IK 使用 Go2w 自身 213.0、226.4 mm 连杆长、86 mm 轮半径及 CAD 轮胎横向偏移。站立腿部与手臂均通过 FK→IK 往返核验。站立审核未发现非配合件穿插，模型说明列出了配合件的接触例外。 [本体验证](../experiments/go2w_piper_motion_generation/review/model_check.json)

## 任务和轨迹

四条固定场景均为 seed 42，50 Hz。瓶体直径 65 mm、高 200 mm、名义质量 150 g，组合圆柱覆盖瓶身、肩、颈和盖，视觉模型另绘肩部轮廓及标签。桌高 0.45 m，桌板和桌腿参与审核。双桌场景使用两张独立实体。 [动作参数](../experiments/go2w_piper_motion_generation/configs/bottle_transfer.yaml) · [固定场景](../experiments/go2w_piper_motion_generation/scenes/)

普通 Piper 的夹指沿工具 Y 对称开合。测得的平面夹持区从各指局部 Y ≈ −0.071 m 延伸至 −0.034 m。选取该区域偏远端的 −0.0349 m，给 65 mm 瓶肩及夹爪壳体留出净空。夹持中心在 gripper_base 下为 [0, 0, 0.1031] m，控制 TCP 为 [0, 0, 0.138] m，两点间有固定 Z 偏移。实际有效开口 4–104 mm，65 mm 瓶身对应每指约 30.5 mm 外滑。夹持点高于瓶底 124 mm，侧向闭合轴保持水平，工具进给轴向下倾约 18.3°。

生成共用现有 Timeline、五次终点约束、SO(3) 姿态插值、连续 IK、轮足接触和全帧几何审核。接近轨迹在支撑规划后用实际底盘位姿、速度和加速度反算机体系终点及导数。地面交互底盘降到 0.275 m 并俯仰 0.21 rad，进入闭爪或触底时仍保留 0.04 m/s 前速。桌面交互底盘保持站立高度，直到开始夹持或瓶底落位时才完成平滑制动。实测桌面段取消了原先由末端速度补偿引起的 0.42 s 内部低速区。

抓取后底盘已完成减速，安全抬升与机身恢复后，朝放置目标转向一次，再沿统一航向正向进入放置。冻结场景各有足够转向净空，四条均无需带载后退。瓶子从抓取完成至触底按实际 FK 的固定相对位姿合成。瓶底触及目标支撑面后在该位姿打开夹爪，夹指随后沿接近方向反向撤离。

## 审核与关键画面

| 任务 | 时长 s | 全帧 / 半帧 | J2 峰值 rad/s / rad/s² | 最小夹指离地 mm | 瓶底落位垂直误差 mm | 审核 |
|---|---:|---:|---:|---:|---:|---|
| bottle_floor_to_floor | 31.96 | 1599 / 1497 | 1.007 / 1.582 | 103.5 | 0.0015 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_floor/quality.json) |
| bottle_floor_to_table | 32.32 | 1617 / 1515 | 0.881 / 1.215 | 103.5 | 0.0004 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_table/quality.json) |
| bottle_table_to_floor | 32.42 | 1622 / 1498 | 1.007 / 1.582 | 103.5 | 0.0011 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_table_to_floor/quality.json) |
| bottle_table_to_table | 32.78 | 1640 / 1516 | 0.427 / 0.783 | 553.5 | 0.0000 | [PASS](../experiments/go2w_piper_motion_generation/review/bottle_table_to_table/quality.json) |

- bottle_floor_to_floor [抓取](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_floor/grasp.png) · [瓶底落位](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_floor/touchdown.png)
- bottle_floor_to_table [抓取](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_table/grasp.png) · [瓶底落位](../experiments/go2w_piper_motion_generation/review/bottle_floor_to_table/touchdown.png)
- bottle_table_to_floor [抓取](../experiments/go2w_piper_motion_generation/review/bottle_table_to_floor/grasp.png) · [瓶底落位](../experiments/go2w_piper_motion_generation/review/bottle_table_to_floor/touchdown.png)
- bottle_table_to_table [抓取](../experiments/go2w_piper_motion_generation/review/bottle_table_to_table/grasp.png) · [瓶底落位](../experiments/go2w_piper_motion_generation/review/bottle_table_to_table/touchdown.png)

四条均无未许可碰撞，各完成一次名义拾取及放置。左右夹指 CAD 接触点至瓶面的差约 0.008 mm，夹持中心偏差低于 0.002 mm。四条的最终瓶底位置误差均低于 0.003 mm，最终倾角低于 0.001°。瓶底穿过目标桌沿的首个采样帧还有约 26.2 mm 垂直净空。直线运输中瓶身保持直立。朝地面放置时，协同俯仰段的瓶身倾角短时达到约 3.01°，触底恢复直立。

带载均为一次原地转向，名义和实际参考都没有主动倒车、侧移或运输与放置间停车。接近窗口内部没有连续超过 0.1 s 且六轴速度范数低于 0.05 rad/s 的区段。夹持中心最后 1 s 的正向峰值速度为 0.017–0.022 m/s，机体系最大额外前伸为 9.9 mm。逐关节峰值、P95、加速度、支撑状态、接触指标和净空见逐任务报告。速度对照各自 URDF 限值，普通 Piper 臂关节描述限速为 5 rad/s。加速度仅量测，未给出硬件验收值。地面任务最小关节余量约 0.029 rad。

验证限于运动学和几何参考。Go2w + Piper 解析动力学筛查及物理夹持跟踪尚未验证。轮胎接触用 CAD 尺寸的圆柱包络，轨道和转接板尺寸待实测。新布局可分别修改 --bottle-scene 和 --bottle-config 的输入，并重新执行完整审核。当前路线针对固定场景的直接可行通道。

## 导出接口

每条轨迹目录含 episode.npz、scene.json、task_events.json、config_snapshot.yaml、quality.json、manifest.json 和停止事件。NPZ 沿用 base_pos、base_quat、base_lin_vel、base_ang_vel、leg_q/qd、wheel_q/qd、arm_q/qd、gripper_q、gripper_command、contact_mask、task_phase 以及 object_reference_poses 和物体速度字段。维持米、秒、弧度及世界速度，四元数为 wxyz。控制 TCP 位姿为 ee_pose_actual_world 和 ee_pose_actual_body，另导出世界系夹持中心。NPZ 带有关节名、机器人配置版本、URDF SHA-256、采样频率、初始与目标瓶体位姿及两个支撑面高度。

Go2w 的腿、轮按 FL、FR、RL、RR 排列，逐腿关节为 hip、thigh、calf。手臂为普通 Piper 的 joint1–joint6，两指滑移均以正值向外。旧 79D 训练导出绑定 M1 的足端排序和 Link7 TCP，Go2w 数据用 NPZ 记录本体标识和两套 TCP。

## 生成和回放

在工作区运行以下四条固定场景生成命令。已有目录换用新的输出根即可，命令会拒绝覆盖。当前四条可播放轨迹位于 experiments/go2w_piper_motion_generation/outputs/<任务>/episode.npz。

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
py=/home/yifeiy/.venvs/m1-motion-generation/bin/python
out=experiments/go2w_piper_motion_generation/outputs
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= "$py" -m tools.interaction_generation.generate --robot go2w_piper --task bottle_floor_to_floor --seed 42 --output "$out/bottle_floor_to_floor"
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= "$py" -m tools.interaction_generation.generate --robot go2w_piper --task bottle_floor_to_table --seed 42 --output "$out/bottle_floor_to_table"
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= "$py" -m tools.interaction_generation.generate --robot go2w_piper --task bottle_table_to_floor --seed 42 --output "$out/bottle_table_to_floor"
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= "$py" -m tools.interaction_generation.generate --robot go2w_piper --task bottle_table_to_table --seed 42 --output "$out/bottle_table_to_table"
~~~

现有 MuJoCo Viewer 从场景元数据选用 Go2w + Piper，核对归档机器人标识和 URDF 版本。使用 llvmpipe CPU 渲染，默认 1.0×、第三人称、纯色暖灰地面和阴影。空格暂停或在末帧重播，Home 回起点，F1 跳转开始抓取，R 跳转释放，数字 6 显示碰撞几何。软件渲染较慢时可传入 --lightweight。

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
py=/home/yifeiy/.venvs/m1-motion-generation/bin/python
out=experiments/go2w_piper_motion_generation/outputs
export CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$out/bottle_floor_to_floor" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$out/bottle_floor_to_table" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$out/bottle_table_to_floor" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$out/bottle_table_to_table" --speed 1.0 --once
~~~

M1 使用上一轮 seed 42 冻结四球场景及 unified_placement_heading.yaml，用原生成命令复现 8,355 帧、167.08 s、4 次名义抓取与投放及几何 PASS。比对已验收归档，底盘位姿和速度、轮腿关节、机械臂、夹爪、接触、TCP、球体轨迹及事件逐帧一致。

## 首批 Motion Bank

### 携带构型与画面

使用同一机身高度和视角对照 b639deca7731ab99ef7c922d92fd8ba5626ccb81 保存的默认帧。新默认姿态与 Carry 共用同一组关节角，保留原夹爪方向。Link2 倾角降低 23.94°。机械臂顶部降低 29.5 mm，夹持中心下降 61 mm、前移 60 mm。几何测量使用 Link2 至 Link3 的 FK 方向、机械臂 CAD 顶点和非配合碰撞对。 [并排侧视图](../experiments/go2w_piper_motion_generation/review/motion_bank/carry_pose_comparison.png) · [六轴角度与净空](../experiments/go2w_piper_motion_generation/review/motion_bank/carry_pose_metrics.json)

| 指标 | 旧 | 新 |
|---|---:|---:|
| J1–J6（rad） | 0, 1.477, −0.383, 0, −0.687, 0 | 0, 1.895, −0.549, 0, −0.938, 0 |
| Link2 相对水平 | 87.59° | 63.64° |
| 机械臂最高点 | 927.4 mm | 897.9 mm |
| 机体系夹持中心 X/Y/Z | 440 / 0 / 246 mm | 500 / 0 / 185 mm |
| 非配合机械臂自碰撞净空 | 1.00 mm | 1.00 mm |
| 机械臂最小关节余量 | 0.383 rad | 0.283 rad |

GLFW 的 llvmpipe 默认窗口实际为 0× MSAA。高质量模式使用 MuJoCo 启用 4× MSAA 的离屏缓冲，默认 1280×720，桌面回放再复制到窗口。高质量阴影图从 2048 增至 4096，并提高补光。Go2w 与普通 Piper 的原始 visual 三角几何按 CAD 色组转换为 PLY，渲染器重算法向。显示网格仅在 lightweight 路径进行聚类。暖灰地面上的蓝环和绿环分别来自源与目标支撑面坐标，绿环带中心点。渲染标记无质量、非碰撞，机器人起点标记默认关闭。旧归档的 URDF 哈希继续验证，旧姿态随各自 NPZ 原样播放。 [地面标记](../experiments/go2w_piper_motion_generation/review/motion_bank/floor_markers.png) · [桌面标记](../experiments/go2w_piper_motion_generation/review/motion_bank/table_markers.png)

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

### 首批代表性回放

以下路径对应首批实际已入库样本。开启 --render-quality high 使用离屏抗锯齿，--lightweight 可加快批量浏览。键盘 Page Up 和 Page Down 切换样本，空格暂停或在结尾重播，F1 跳转抓取，U 跳转开始扶正，R 跳转释放。切换时从新 episode 重新加载本体、桌面、标记与事件。 [样本索引](../experiments/go2w_piper_motion_generation/review/motion_bank/index.jsonl)

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
py=/home/yifeiy/.venvs/m1-motion-generation/bin/python
bank=experiments/go2w_piper_motion_generation/motion_bank
export CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_floor_to_floor/upright-floor-002" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_floor_to_table/upright-middle-001" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_table_to_floor/upright-middle-002" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_table_to_table/upright-approximately_equal-002" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_floor_to_table/lying-high-001" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_table_to_table/upright-low_to_high-001" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --episode "$bank/bottle_table_to_table/upright-high_to_low-001" --speed 1.0 --once
env -u PYTHONPATH "$py" -m tools.interaction_generation.viewer --motion-bank "$bank" --task bottle_floor_to_table --sample lying-high-001 --render-quality high --speed 1.0
~~~

复现横卧高桌样本时使用 seed 2161680784、--source-orientation lying、--height-stratum high 与 --preset randomized，91 个 NPZ 字段及场景和事件逐项一致。四条旧 Go2w 固定轨迹均保留，采用新姿态重生的四种固定场景也通过审核。M1 冻结四球再次复现 8,355 帧、167.08 s，11 项底盘、关节、接触、TCP 与球体字段及事件逐帧完全一致。

### 批量结果

seed 42 共尝试 151 条，验收 120 条，整体通过率 79.5%。验收后复核了归档哈希、场景去重、关节顺序、逐条 50 Hz 采样和全部分层配额。断点重启保留相同索引哈希。完整本地 Motion Bank 为 327 MiB，含拒收样本与日志。有效轨迹目录合计约 272 MiB。

| 任务 | 有效 | 尝试 | 通过率 | 平均时长 s | 最小净空 mm | J2 峰值 rad/s | J2 峰值 rad/s² |
|---|---:|---:|---:|---:|---:|---:|---:|
| F2F | 30（20 直立 / 10 横卧） | 44 | 68.2% | 45.33 | 1.80 | 0.723 | 1.198 |
| F2T | 30（20 直立 / 10 横卧） | 33 | 90.9% | 44.70 | 1.80 | 0.631 | 1.198 |
| T2F | 30（均直立） | 42 | 71.4% | 48.00 | 55.55 | 0.723 | 1.078 |
| T2T | 30（均直立） | 32 | 93.8% | 50.74 | 2.94 | 0.357 | 0.946 |

F2T 与 T2F 各有低、中、高桌面 10 条。T2T 低到高、高到低、近似等高各 10 条。验收数据的桌面高度实测覆盖 0.340–0.550 m。31 次拒收包括 17 次不能连续正向进入放置、8 次通道过短导致速度边界不可达，以及 6 次右前腿小腿与大腿碰撞。F2F 和 T2F 的地面放置通道需要更长的正向接近距离，接受率低于相应桌面放置组。所有分层保持最初生产采样区间。 [总计和分层拒收](../experiments/go2w_piper_motion_generation/review/motion_bank/summary.json) · [拒收图](../experiments/go2w_piper_motion_generation/review/motion_bank/rejection_reasons.png)

20 条横卧样本在扶正前已离地，扶正全程整瓶最小离地净空为 199.6 mm。横卧闭爪附近的夹指最小离地净空为 1.80 mm。全部样本的最小关节余量为 0.0626 rad，瓶底最终垂直误差最大为 0.00242 mm。源桌离沿和目标桌入沿的瓶底最小垂直净空分别为 37.6 和 17.7 mm。较小夹指净空与暂定的组合本体尺寸对实机复核有直接影响。 [桌沿测量](../experiments/go2w_piper_motion_generation/review/motion_bank/tabletop_crossings.csv) · [扶正统计](../experiments/go2w_piper_motion_generation/review/motion_bank/bottle_reorientation.png)

| 任务 | 典型时长样本 | 最小净空样本 | 最小关节余量样本 |
|---|---|---|---|
| F2F | upright-floor-006 | lying-floor-013 | lying-floor-008 |
| F2T | upright-low-007 | lying-middle-004 | lying-middle-003 |
| T2F | upright-middle-014 | upright-low-004 | upright-middle-007 |
| T2T | upright-high_to_low-003 | upright-approximately_equal-010 | upright-approximately_equal-008 |

[逐任务统计](../experiments/go2w_piper_motion_generation/review/motion_bank/task_quality.csv) · [桌高分布](../experiments/go2w_piper_motion_generation/review/motion_bank/table_heights.png) · [位置分布](../experiments/go2w_piper_motion_generation/review/motion_bank/layout_distribution.png) · [各关节峰值](../experiments/go2w_piper_motion_generation/review/motion_bank/arm_joint_peaks.png) · [关节余量与净空分布](../experiments/go2w_piper_motion_generation/review/motion_bank/joint_margin_and_clearance.png)

## 默认姿态方向及原生回放修正

Go2w 默认机身 Pitch 为 0°。保持正常站立和原关节限位时，Link2 沿机身正后方的最低仰角为 7.78°。新默认 J2 设为 0.02 rad，保留位置余量，实测 Link2 朝后仰角为 8.93°。新默认和带载 Carry 共用这组朝后关节角。空载导航保持该姿态，底盘进入接近段后机械臂直接展开，中间无切换到原 Carry 的动作。四种固定场景和一条横卧瓶至高桌场景均通过几何审核。历史轨迹继续按各自 NPZ 播放。 [新默认侧视](../experiments/go2w_piper_motion_generation/review/rear_horizontal_home.png)

桌面入口改用 MuJoCo 原生 Viewer，--screenshots 和 --video 继续用于文件导出。可用 --home 在已有场景中单独查看当前默认姿态。 [压缩包简明 README](COMOTIVE_PACKAGE_README.md)

~~~bash
cd /home/yifeiy/ws_supermimic_sugarv2
/home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer --episode experiments/go2w_piper_motion_generation/outputs/horizontal_rear/bottle_floor_to_floor --home
~~~
