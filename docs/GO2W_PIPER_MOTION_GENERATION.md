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
