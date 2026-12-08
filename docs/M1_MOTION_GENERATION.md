# M1 全身参考生成

`python -m tools.interaction_generation.generate` 从任务场景和运动原语生成 50 Hz 参考。`tools/interaction_generation` 提供任务模板、SE(2) 移动与操作原语、场景和统一入口。`tools/ball_collection` 提供捡球规划、滚动底盘及轮腿接触、全身合成、Piper-X 连续 IK、参考导出和几何审核。`tools/motion_generation` 提供 URDF FK、装配碰撞对、视觉装配修正和兼容原格式的 79 维导出。资源目录包含原始 URDF 及其引用的 39 个网格。

这些模块从 `enffft/AMP_LOCO_M1` 本地分支 `feat/compositional-interaction-generation` 的 `a9a32d8e4f193b8d0d40eb3e4cdf7f3581d23297` 迁入。源分支领先远端两次提交，相关代码和资产没有未提交修改。目标分支 `feat/sugarv2-m1-student` 当时位于 `1d2a3efe748e45395daf74429a0fc8e2837150ef`，工作区已有未跟踪的 `.vscode/`。生成和运动学回放可以在 SuperMimic 根目录独立运行，所需 URDF、网格、配置、模板及 Python 依赖均有本地入口。 [上游许可](../tools/motion_generation/LICENSE)

任务还包括 `object_collection`、`floor_to_table`、`table_to_floor`、`table_transfer`、`bottle_reorientation`、`button_press`、`object_push`、`drawer_open` 和 `door_open`。捡球保存 `episode.npz`，其余任务保存 `reference.npz`。两种归档共用 MuJoCo 查看器。正式配置 `tools/ball_collection/continuous_navigation.yaml` 保留源仓库的默认时序。本轮机械臂时序通过配置中的 `motion.arm_timing` 启用，适用于连续捡球规划。验证限于下述一个冻结场景。

## 四球场景基线

本轮使用 `natural_20261130/ball_collection` 原配置及冻结场景，seed 为 42，球 ID 抓取顺序为 2、3、0、1。迁移后先用同一套源运行环境重跑基线。历史归档、源代码重跑和迁移重跑的 `episode.npz`、`motion.txt`、`events.json`、`scene.json` 逐字节一致。随后在独立 Python 3.12 环境中生成最终比较两组。Python 3.12 基线的底盘、关节角及角速度、TCP 位姿逐帧与历史版本一致，夹爪开度及衍生量存在浮点舍入差异。 [冻结场景和两组配置](../experiments/m1_motion_generation/20261208_arm_timing/)

基线中，J2 全局峰值出现在第一次投放后的 `RELEASE` 撤离，30.34 s 时为 −2.281 rad/s，最大绝对加速度在 30.26 s。抓取后的 `LIFT` 在 9.98 s 达到 −2.189 rad/s。原轨迹分别用 0.30 s 拉离篮框、0.42 s 从安全离地高度抬到运输高度并切换到机身系。两步都在短窗口内跨过较大的 J2 角度。临近球时，原 1.24 s 的 `PRE_GRASP` 也达到 1.819 rad/s，原 0.30 s 的 `DESCEND` 达到 1.547 rad/s。

## 机械臂时序

| 操作 | 基线时长 | 本轮时长 | 调整 |
|---|---:|---:|---|
| `PREPARE` | 1.36 s | 2.04 s | 四次均提前 1.44 s 开始，使用底盘接近窗口 |
| `PRE_GRASP` | 1.24 s | 1.86 s | 第一次从 7.58 s 改到 6.82 s 开始，在接近末段平滑切换到世界系球上方目标 |
| `VELOCITY_MATCH` | 0.10 s | 0.10 s | 提前 0.14 s，给下探留出时间 |
| `DESCEND` | 0.30 s | 0.44 s | 提前 0.14 s，闭爪开始和结束帧相同 |
| `LIFT` 安全离地及后续抬升 | 0.24 s + 0.42 s | 0.24 s + 0.72 s | 保留原安全离地窗口，后续抬升使用 `RECOVER` 的前 0.30 s |
| `RECOVER` 和运输收臂 | 1.40 s + 1.48 s | 1.40 s + 1.18 s | 机械臂 `RECOVER` 后移 0.30 s，并在原运输就位帧回到携带位 |
| `PLACE` 预展开及接近 | 1.30 s + 1.36 s | 1.96 s + 2.04 s | 提前 1.34 s 进入原运输末段，投放目标和释放帧相同 |
| `RELEASE` 脱离后的撤离 | 0.30 s | 0.60 s | 使用原底盘反向过渡的前 0.30 s；夹爪开闭曲线逐帧相同 |

机械臂沿用原五次平滑插值及旋转插值，时间窗口落在原 50 Hz 底盘样本上。接近时先以机身系表达可达的末端目标，再用该段最后 30% 的时间平滑锁定到世界系。延长抬升后，`pick_support_end` 记录原轮腿支撑切换帧，`lift_end` 记录机械臂实际完成抬升的帧。`task_phase` 保留底盘时间线，`arm_phase` 记录重新排程的机械臂阶段。全身合成从上一帧解连续求解每帧 IK，再重算 FK、关节和 TCP 速度、物体轨迹、质心和导出字段。

## 对比结果

角速度使用归档 `arm_qd`，加速度按相同的 50 Hz 中心差分计算，轨迹边界使用二阶单边差分。展开开始时间取五次插值窗口起点。两条轨迹均为 7,984 帧。

| 指标 | 修改前 | 修改后 |
|---|---:|---:|
| J2 最大绝对角速度（rad/s） | 2.281 | 1.468（−35.6%） |
| J2 绝对角速度 P95（rad/s） | 1.239 | 1.087（−12.3%） |
| J2 最大绝对角加速度（rad/s²） | 22.170 | 11.146（−49.7%） |
| 底盘最大线速度（m/s） | 0.439305 | 0.439305 |
| 整条参考时长（s） | 159.66 | 159.66 |
| 原有全帧几何检查 | 通过，0 碰撞对，4 次名义抓取和投放 | 通过，0 碰撞对，4 次名义抓取和投放 |

| Piper-X 关节 | 峰值角速度前 → 后（rad/s） | 峰值角加速度前 → 后（rad/s²） |
|---|---:|---:|
| J1 | 0.00613 → 0.00613 | 0.03790 → 0.01893 |
| J2 | 2.28062 → 1.46796 | 22.16964 → 11.14577 |
| J3 | 3.38129 → 1.82074 | 32.99465 → 16.61757 |
| J4 | 1.22295 → 1.22295 | 10.82497 → 8.53318 |
| J5 | 0.01246 → 0.01068 | 0.06754 → 0.05091 |
| J6 | 0.07994 → 0.07137 | 0.19853 → 0.15575 |

| 抓取序号（球 ID） | 展开起点前（s） | 展开起点后（s） |
|---|---:|---:|
| 1（2） | 6.22 | 4.78 |
| 2（3） | 43.66 | 42.22 |
| 3（0） | 85.06 | 83.62 |
| 4（1） | 127.94 | 126.50 |

同一 Python 3.12 环境下，底盘位姿、速度和加速度、轮腿角度和速度、支撑锁定、接触时序、夹爪角度和指令逐帧一致。闭爪开始、闭爪完成和投放处的 TCP 目标位姿相同，实际 FK 的最大位置差小于 1 nm。名义抓取的附着区间和落框状态逐帧一致。优化后的 J2 全局速度峰值落在投放后 `TRANSITION` 收臂，绝对加速度峰值落在安全离地 `LIFT`。两组均未通过源生成器的解析动力学筛查。本次通过的是原全帧运动学与几何审核，物理跟踪和实物抓取尚无验证结果。 [J2 角度、角速度和角加速度对比图](../experiments/m1_motion_generation/20261208_arm_timing/j2_comparison.png)

## 生成与回放

在仓库根目录使用独立 Python 3.12 环境。下列生成命令使用同一个冻结场景，通过 `mktemp` 写入新目录，已有归档可继续直接回放。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
# 本机已安装。新环境只需运行以下两行。
python3.12 -m venv "$HOME/.venvs/m1-motion-generation"
"$HOME/.venvs/m1-motion-generation/bin/python" -m pip install -r tools/motion_generation/requirements.txt
```

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
inputs=experiments/m1_motion_generation/20261208_arm_timing
mkdir -p experiments/m1_motion_generation/outputs
output=$(mktemp -d experiments/m1_motion_generation/outputs/arm_timing.XXXXXX)
for config in baseline optimized; do
  env -u PYTHONPATH nice -n 10 ionice -c3 "$HOME/.venvs/m1-motion-generation/bin/python" \
    -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
    --frozen-ball-scene "$inputs/scene.json" --ball-config "$inputs/$config.yaml" \
    --output "$output/$config" || break
done
```

本次保存的优化归档为 `experiments/m1_motion_generation/outputs/20261208_arm_timing/optimized/episode.npz`。场景、事件、79 维 `motion.txt` 和质量报告在同一目录。回放按归档时间运行，以 1.0 倍速播放到末帧后暂停。`--lightweight` 降低显示网格密度，完整机器人、四个球和收集框都来自本地场景。空格暂停，左右键单步，Home 回到起点，N/P 跳转事件，Esc 退出。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_arm_timing/optimized \
  --speed 1.0 --lightweight --no-shadows --once
```

本机已用 llvmpipe 打开桌面查看器，并用同一入口渲染起点、四次抓取和投放、末帧及篮内画面。回放只读取归档和场景，无需 checkpoint。

## 单点优化 02 · 垂直抓取与接触中心

本轮沿用上一轮 `optimized.yaml`、seed 42 的冻结四球场景及抓取顺序 2、3、0、1。J7/J8 原始网格的主平面在各指坐标中距根部约 30.66–67.03 mm，沿长度的中点为 48.84 mm。投影到 `piper_x_gripper_base` 后，主夹持面中点在工具 +Z 方向距原点 86.19 mm，旧控制 TCP 则为 `[0, −16.00, 108.00]` mm。使用主夹持面中点做 90° 抓取时，真实 FK 可将它对准球心，左夹指穿地 26.31 mm。对 85°–90° 范围的网格投影上界显示，任意腕部滚转下左指仍至少穿地 23.72 mm。调整底盘姿态或距离无法改变这项刚体几何约束。 [主夹持面中点诊断](../experiments/m1_motion_generation/20261208_grasp_geometry/vertical_pose_diagnostic.json)

本轮配置将抓取 TCP 沿工具 +Z 从主夹持面中点移出 47.814 mm，至 `[0, 0, 134.0003]` mm。球心对准近根部两侧可达接触面的中点，两个网格最近接触点均位于球面上。按实际接触面重算得闭合间隙 55.00 mm，每侧滑移约 27.50 mm。旧控制 TCP 到新抓取 TCP 的固定平移为约 `[0, 16.00, 26.00]` mm。旧控制字段 `ee_pose_*`、`ee_velocity_world` 和 79 维 Link7 导出仍使用既有定义。本轮配置另外导出 `grasp_center_pose_*`、`grasp_center_velocity_world` 和固定变换。连续 IK、球体名义附着和投放审核使用校准后的接触中心。场景中的球位置来自原冻结文件。 [本轮配置](../experiments/m1_motion_generation/20261208_grasp_geometry/top_down.yaml)

垂直位姿要求把滚动抓取距离从 0.72 m 缩至 0.62 m。底盘沿同一种移动抓取与支撑规划，以 0.10 m/s 经过闭爪窗口。机械臂在底盘进入 `PREPARE` 前 1.74 s 展开，相对上一轮多使用 0.30 s 的接近时间。预抓取时长由 1.86 s 增至 2.16 s，前段机身系目标留 40 mm 前向余量，末段使用原五次插值锁定世界系目标。投放后只调整撤离关键点，向机身回撤量从 70 mm 减到 20 mm、上抬量从 80 mm 增到 100 mm，消除了撤离时的 Link3/Link4 机身碰撞。

| 指标 | 上一轮优化 | 本轮垂直抓取 |
|---|---:|---:|
| 闭爪时工具 +Z 对地角度（实际 FK） | 41.25° | 90.00° |
| 球心至两侧实际接触点中点的最大偏差 | 2.31 mm | < 0.001 mm |
| 球心至主夹持面中点的最大偏差 | 27.05 mm | 47.81 mm |
| Link4 / Link5 / Link6 至机身最小净空 | 38.45 / 116.18 / 155.30 mm | 93.04 / 82.64 / 102.16 mm |
| 全程夹指最低离地净空 | 8.88 mm | 4.51 mm |
| J2 峰值角速度（rad/s） | 1.468 | 1.688 |
| J2 角速度绝对值 P95（rad/s） | 1.087 | 1.084 |
| J2 峰值角加速度（rad/s²） | 11.146 | 11.479 |
| 闭爪期间相对球体峰值 TCP 速度 | 1.75 mm/s | 1.75 mm/s |
| 名义抓取和投放 | 4 / 4 | 4 / 4 |
| 原有几何审核 | 7,984 帧及 1,160 半帧通过，0 碰撞对 | 8,168 帧及 1,216 半帧通过，0 碰撞对 |

净空使用 Link4～Link6 的碰撞几何对 `BASE_LINK` 碰撞几何测量。表中跨四次抓取，对预抓取、下探、闭爪和安全抬升窗口取各连杆最小值。本轮 Link4 最小净空增加 54.59 mm，Link5 和 Link6 的最小净空下降。底盘最大速度从 0.4393 变为 0.4410 m/s，连续路径长度从 23.01 增至 23.84 m，整条参考从 159.66 增至 163.34 s。静止累计时间从 1.48 变为 1.50 s。J2 峰值角速度较上一轮回升 15.0%，P95 略降，峰值角加速度回升 3.0%。两组均未通过原解析动力学筛查，结果限于运动学参考及名义任务。 [逐阶段指标](../experiments/m1_motion_generation/20261208_grasp_geometry/comparison.json) · [闭爪侧视近景](../experiments/m1_motion_generation/20261208_grasp_geometry/top_down_grasp_side.png)

生成使用上一轮冻结场景和本轮显式配置。以下命令将结果写入新目录。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
output=$(mktemp -d experiments/m1_motion_generation/outputs/top_down.XXXXXX)
env -u PYTHONPATH nice -n 10 ionice -c3 /home/yifeiy/.venvs/m1-motion-generation/bin/python \
  -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
  --frozen-ball-scene experiments/m1_motion_generation/20261208_arm_timing/scene.json \
  --ball-config experiments/m1_motion_generation/20261208_grasp_geometry/top_down.yaml \
  --output "$output/episode"
```

本轮完整轨迹保存在 `experiments/m1_motion_generation/outputs/20261208_grasp_geometry/top_down/episode.npz`。已用桌面查看器打开，以 1.0 倍速回放并可通过 F1–F4 跳转四次抓取。可在已有 `--screenshots` 上加 `--side-screenshots` 导出侧视画面。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_grasp_geometry/top_down \
  --speed 1.0 --lightweight --no-shadows --once
```

## 单点优化 03 · 垂直投放与目标导向预展开

本轮以上一轮 `top_down` 的 seed 42 四球轨迹为对照。冻结场景逐字节一致，球 ID 顺序为 2、3、0、1。沿用 90° 抓取、夹持中心与旧控制 TCP 的固定变换、50 Hz 采样及原有滚动步态和审核。目标导向预展开由本轮配置启用。 [本轮配置](../experiments/m1_motion_generation/20261208_vertical_placement/vertical_placement.yaml)

抓取按闭爪中点的预计底盘位姿，将球心及目标腕姿转换到机身系。投放按释放帧的底盘位姿做同样的转换。两个预展开点分别抬高抓取的预抓取高度和投放的撤离高度，前向余量设置为 0。`PREPARE` 内从携带位平滑抵达机身系目标，`PRE_GRASP` 后段沿用原五次插值切换到世界系球上方。平滑切换前，机身系锚点相对终点回收的前向距离由 40 增至 70 mm，世界系过渡从该段的 68% 开始。在闭爪窗口，末端目标仍固定对球。抓取后回到携带位的安全过渡点仍用于 `RECOVER`。

投放设为 90°，腕部滚转沿用抓取的 −0.05 rad。原 0.76 m 投放距离在该姿态下无法求解 IK，本轮用 0.67 m。原后排两个落点在较短投放距离下导致前轮碰框，因此沿框内纵向朝接近侧移动 45 mm，前排落点原样保留。四个落点均通过原弹道、框口及球间距审核。底盘以 0.06 m/s 完成投放。脱离后先维持球体释放帧的末端位置，再以垂直姿态上抬 80 mm，随后在原底盘退行动作中直接平滑收回携带位。 [释放与落点数据](../experiments/m1_motion_generation/20261208_vertical_placement/comparison.json)

| 指标 | 上一轮 | 本轮 |
|---|---:|---:|
| 投放时工具 +Z 对地角度（实际 FK） | 29.79° | 90.00° |
| 抓取预展开时夹持 TCP 最大前伸（机身系） | 741.1 mm | 728.1 mm |
| 抓取预展开超出终点的最大前伸量 | 28.8 mm | 15.8 mm |
| 抓取预展开期间累计向后行程 | 55.3 mm | 26.6 mm |
| 投放预展开至释放的夹持 TCP 最大前伸 | 782.1 mm | 693.0 mm |
| 每次预展开开始到闭爪结束的 J2 / J3 / J4 累计运动量 | 2.462 / 2.708 / 2.636 rad | 2.439 / 2.583 / 1.577 rad |
| J2 峰值角速度 | 1.688 rad/s | 1.569 rad/s |
| J2 绝对角速度 P95 | 1.084 rad/s | 1.309 rad/s |
| J2 峰值角加速度 | 11.479 rad/s² | 10.213 rad/s² |
| Link4 / Link5 / Link6 至机身最小净空 | 93.04 / 82.64 / 102.16 mm | 93.04 / 82.64 / 102.16 mm |
| 底盘最大线速度 | 0.441 m/s | 0.437 m/s |
| 轨迹时长 / 底盘静止累计 | 163.34 / 1.50 s | 164.96 / 1.50 s |
| 名义抓取 / 投放 | 4 / 4 | 4 / 4 |
| 全帧几何审核 | PASS，8,168 帧及 1,216 半帧，0 碰撞对 | PASS，8,249 帧及 1,172 半帧，0 碰撞对 |

预展开范围从 `arm_deploy_start` 到 `pregrasp`，开始帧平均领先底盘 `PREPARE` 1.74 s。最大额外前伸取机身系 TCP 前向峰值减去两端较大值，回缩行程累加该轴的负增量。关节累计运动对各关节逐帧累加绝对角增量，并在四次抓取间取平均。Link4～Link6 净空跨预抓取、下探、闭爪和安全抬升取最小值。投放垂直化使 J2 峰值从 `PRE_GRASP` 转到 `PLACE`，全程速度 P95 上升。解析动力学筛查仍未通过，当前验证限于运动学参考。 [预抓取侧视](../experiments/m1_motion_generation/20261208_vertical_placement/pregrasp_side.png) · [垂直投放侧视](../experiments/m1_motion_generation/20261208_vertical_placement/release_side.png)

生成写入新目录，沿用已安装的独立运动生成环境。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
mkdir -p experiments/m1_motion_generation/outputs
output=$(mktemp -d experiments/m1_motion_generation/outputs/vertical_placement.XXXXXX)
env -u PYTHONPATH nice -n 10 ionice -c3 /home/yifeiy/.venvs/m1-motion-generation/bin/python \
  -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
  --frozen-ball-scene experiments/m1_motion_generation/20261208_arm_timing/scene.json \
  --ball-config experiments/m1_motion_generation/20261208_vertical_placement/vertical_placement.yaml \
  --output "$output/episode"
```

实际保存的归档为 `experiments/m1_motion_generation/outputs/20261208_vertical_placement/vertical_placement/episode.npz`。查看器以 1.0 倍速播放，F1–F4 跳转抓取，R 跳转投放。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_vertical_placement/vertical_placement \
  --speed 1.0 --lightweight --no-shadows --once
```

## 单点优化 04 · 底盘与机械臂连续接近

基线是 `6e98253375d318f7fa74652cc1a286b8ede04ac5` 的 `vertical_placement`，沿用 seed 42 的冻结四球场景和抓取顺序 2、3、0、1。旧轨迹的低速段发生在两段五次插值之间。第一段以零速度到达机身系预展开点，第二段开始后继续追随几乎相同的机身系锚点。以球 ID 2 为例，抓取前 6.76–7.36 s、投放前 28.84–29.18 s 的六关节速度范数低于 0.05 rad/s，世界系 TCP 在这些区间仍随底盘移动。抓取后的固定 Bridge 同样造成约 0.12 s 的内部低速，并使 TCP 在安全抬升后再次前伸。 [逐球低速区间及轨迹指标](../experiments/m1_motion_generation/20261208_continuous_approach/comparison.json)

本轮用一个五次插值窗口从携带位展开到抓取前或投放前的世界系目标。前段向上一轮由终点构型反推的机身系预展开点移动，底盘同时完成前进及姿态调整。继续复用 `arm_samples()`、连续 IK 和五次机身系到世界系过渡，在抓取接近窗口的后 11%、投放接近窗口的后 18% 平滑锁定世界系。原 `PREPARE` 等底盘阶段、`pregrasp` 等事件以及闭爪前 0.10 s 的速度匹配均保留。安全抬升结束后，机械臂从原抬升终点直接以一个五次插值窗口收回携带位。投放后仍垂直向上撤离。上述运动通过 `arm_timing.continuous_approach` 在本轮配置启用。 [本轮配置](../experiments/m1_motion_generation/20261208_continuous_approach/continuous_approach.yaml)

反推的机身系锚点和接近末段的平滑切换共同限制了实际前伸。表中抓取前区间从 `arm_deploy_start` 到 `pregrasp`，投放前区间从 `place_arm_deploy_start` 到 `place_ready`。低速只统计窗口内部连续低于 0.05 rad/s 且持续超过 0.10 s 的区间。最大前伸和累计回缩从实际 FK 的夹持 TCP 计算，累计回缩为机身系前轴负增量之和。额外前伸以 `descend_start` 至 `grasp_end` 窗口的实际最大前伸为比较基准，该值在两组均为 701.4 mm。

| 指标 | 上一轮 | 本轮 |
|---|---:|---:|
| 抓取前内部低速（每次 / 四次累计） | 0.60 / 2.40 s | 0 / 0 s |
| 投放前内部低速（每次 / 四次累计） | 0.34 / 1.36 s | 0 / 0 s |
| 抓取前最大机身系 TCP 前伸 | 728.1 mm | 721.0 mm |
| 相对实际抓取窗口所需距离的额外前伸 | 26.7 mm | 19.6 mm |
| 抓取前累计回缩 | 26.6 mm | 8.7 mm |
| 投放前最大机身系 TCP 前伸 | 693.0 mm | 692.2 mm |
| 抓取安全抬升结束到携带位的累计前伸 | 142.2 mm | 0.0 mm |
| J2 峰值角速度 | 1.569 rad/s | 1.506 rad/s |
| J2 峰值角加速度 | 10.213 rad/s² | 11.596 rad/s² |
| J2 绝对角速度 P95 | 1.309 rad/s | 0.925 rad/s |
| 名义抓取 / 投放 | 4 / 4 | 4 / 4 |
| 全帧几何审核 | PASS，8,249 帧及 1,172 半帧 | PASS，8,249 帧及 1,172 半帧，0 碰撞对 |

底盘位姿和速度、轮腿参考、接触锁定、夹爪、物体附着和收集状态逐帧一致，底盘峰值速度为 0.437 m/s、轨迹总长为 164.96 s。闭爪和释放时的实际 FK 均为 90°，释放位置与落框位置在微米级比较中一致。较晚的世界系切换把额外前伸限制在 20 mm 以内，同时将 J2 峰值角加速度转移到抓取前切换段，较上一轮高 13.5%。原解析动力学筛查仍未通过。 [抓取时序对比图](../experiments/m1_motion_generation/20261208_continuous_approach/pickup_coordination.png) · [投放时序对比图](../experiments/m1_motion_generation/20261208_continuous_approach/placement_coordination.png)

复现使用同一个冻结场景，并将归档写入新目录。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
mkdir -p experiments/m1_motion_generation/outputs
output=$(mktemp -d experiments/m1_motion_generation/outputs/continuous_approach.XXXXXX)
env -u PYTHONPATH nice -n 10 ionice -c3 /home/yifeiy/.venvs/m1-motion-generation/bin/python \
  -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
  --frozen-ball-scene experiments/m1_motion_generation/20261208_arm_timing/scene.json \
  --ball-config experiments/m1_motion_generation/20261208_continuous_approach/continuous_approach.yaml \
  --output "$output/episode"
```

实际生成的轨迹为 `experiments/m1_motion_generation/outputs/20261208_continuous_approach/continuous_approach/episode.npz`。查看器支持 F1–F4 跳转抓取和 R 跳转投放。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_continuous_approach/continuous_approach \
  --speed 1.0 --lightweight --no-shadows --once
```

## 单点优化 05 · 终点约束的机体系接近轨迹

对照为 `172bf01ccda51a352a6715032d7c0092e39cb888` 的 `continuous_approach`。沿用 seed 42 冻结场景及球序 2、3、0、1。新配置用 `arm_approach: boundary_constrained` 选择直接接近，移除了旧的 `continuous_approach`、`goal_conditioned_deployment`、`pregrasp_world_handoff`、`place_world_handoff` 和 `deployment_forward_margin_m` 配置。该路径也不读取 `pregrasp_standoff_m`，不构造固定 Bridge 或机身系预展开锚点。历史配置仍可使用原逻辑复现。 [本轮配置](../experiments/m1_motion_generation/20261208_boundary_approach/boundary_approach.yaml)

抓取从携带位实际 FK 开始，持续 4.74 s 至闭爪。投放用同一个函数，持续 4.00 s 至 `place_ready`。合成器在每轮支撑修正后，用该轮底盘的位置、旋转和时间差分反推机体系夹持中心的目标位置、速度和加速度。终点机体系速度为 `-R.T @ v_base - cross(omega_body, p_goal_body)`。终点加速度同时补偿底盘平移加速度、角加速度、向心项和科里奥利项。连续 IK 使用上一帧解，控制 TCP 与夹持中心仍通过原固定变换导出。姿态在整个窗口内按 SO(3) 平滑转向世界系垂直目标。闭爪与释放期间逐帧反解同一个世界系固定目标，原 `VELOCITY_MATCH` 和 `DESCEND` 标签只用于底盘与事件。

整段位置五次 Hermite 的初次试算使抓取在闭爪构型前过冲 64.27 mm。最终方案的侧向和高度仍使用整段五次 Hermite。前向只增加一个由终点速度与加速度反推的转折点，给最后 0.50 s 的反向补偿留出连续的速度和加速度。转折点处仍在下降和旋转。四次抓取最后的反向补偿行程为 24.55 mm，峰值前伸 697.81 mm，低于对照闭爪相关窗口最大所需的 701.39 mm。投放的反向补偿行程为 15.25 mm。原有 3 mm/s 水平稳定性阈值在新路径上从闭爪事件起检查，底盘支撑和碰撞仍覆盖原有区间，抓取和投放接近区间额外检查了半帧。

| 指标 | 上一轮 | 本轮 |
|---|---:|---:|
| 抓取 / 投放内部低速累计 | 0 / 0 s | 0 / 0 s |
| 抓取 / 投放最大机体系前伸 | 721.0 / 692.2 mm | 697.8 / 696.1 mm |
| 抓取额外前伸（相对各自 `descend_start` 至 `grasp_end` 所需的最大距离） | 19.60 mm | 0.08 mm |
| 抓取累计回缩（截至旧 `pregrasp` 标记） | 8.68 mm | 0.00 mm |
| 抓取累计回缩（截至闭爪开始） | 47.73 mm | 24.55 mm |
| 抓取 / 投放机体系前向峰值速度 | 0.322 / 0.109 m/s | 0.108 / 0.130 m/s |
| 抓取 / 投放机体系前轴峰值绝对加速度 | 2.567 / 0.602 m/s² | 0.294 / 0.183 m/s² |
| 抓取 / 投放最后 1 s 的前向峰值速度 | 0.322 / 0.109 m/s | 0.019 / 0.031 m/s |
| 抓取 / 投放最后 1 s 的前轴峰值绝对加速度 | 2.567 / 0.602 m/s² | 0.294 / 0.183 m/s² |
| 抓取末段 J2 / J3 / J4 峰值绝对速度 | 1.190 / 2.530 / 1.405 rad/s | 0.258 / 0.666 / 0.424 rad/s |
| 投放末段 J2 / J3 / J4 峰值绝对速度 | 1.002 / 1.283 / 0.493 rad/s | 0.588 / 0.898 / 0.565 rad/s |
| 全轨迹 J2 峰值绝对速度 / P95 | 1.506 / 0.925 rad/s | 1.506 / 0.887 rad/s |
| 全轨迹 J2 峰值绝对加速度 | 11.596 rad/s²，抓取前 | 10.213 rad/s²，抬升 |
| 抓取 / 投放终点位置误差 | < 0.001 / < 0.001 mm | < 0.001 / < 0.001 mm |
| 抓取 / 投放终点世界速度 | 1.753 / 0.427 mm/s | 0.077 / 0.024 mm/s |
| 抓取 / 投放终点两侧速度估计差 | 6.042 / 1.577 mm/s | 0.296 / 0.479 mm/s |
| 实际 FK 抓取 / 投放角度 | 90.00° / 90.00° | 90.00° / 90.00° |
| 名义抓取 / 投放 | 4 / 4 | 4 / 4 |
| 全帧几何审核 | PASS，8,249 帧及 1,172 半帧 | PASS，8,249 帧及 2,797 半帧，0 碰撞对 |

前伸以实际 FK 的夹持 TCP 转回机身系计算。速度与加速度用 50 Hz 样本的中心差分，终点速度差用左右二阶单边差分。末段定义为闭爪或 `place_ready` 前 1 s。低速仅累计接近窗口内连续超过 0.10 s、且六关节速度范数低于 0.05 rad/s 的区间。四次抓取的 J2、J3、J4 接近累计行程由 2.164、2.049、1.309 rad 降至 2.022、1.721、0.805 rad。投放接近的前向峰值移至窗口中段，最大距离增加 3.8 mm，J2、J3、J4 累计行程分别增加 0.085、0.118、0.179 rad。 [逐球指标与底盘参考比较](../experiments/m1_motion_generation/20261208_boundary_approach/comparison.json)

场景与事件逐字节一致，底盘位姿及速度、轮腿参考、接触状态、夹爪指令、附着与落框状态逐帧一致，轨迹时长为 164.96 s。夹指最低离地净空仍为 4.51 mm。解析动力学筛查仍未通过，物理跟踪未验证。侧视序列每 0.30 s 取一帧，并补齐闭爪、释放等关键事件。 [抓取时序](../experiments/m1_motion_generation/20261208_boundary_approach/pickup_approach.png) · [投放时序](../experiments/m1_motion_generation/20261208_boundary_approach/placement_approach.png) · [抓取侧视序列](../experiments/m1_motion_generation/20261208_boundary_approach/pickup_side_sequence.jpg) · [投放侧视序列](../experiments/m1_motion_generation/20261208_boundary_approach/placement_side_sequence.jpg)

复现使用原冻结场景，并将输出写入新目录。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
output=$(mktemp -d experiments/m1_motion_generation/outputs/boundary_approach.XXXXXX)
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c3 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python \
  -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
  --frozen-ball-scene experiments/m1_motion_generation/20261208_arm_timing/scene.json \
  --ball-config experiments/m1_motion_generation/20261208_boundary_approach/boundary_approach.yaml \
  --output "$output/episode"
```

实际轨迹为 `experiments/m1_motion_generation/outputs/20261208_boundary_approach/boundary_approach/episode.npz`。本机桌面查看器使用 llvmpipe，以 1.0 倍速回放。F1–F4 跳转抓取，R 跳转投放。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_boundary_approach/boundary_approach \
  --speed 1.0 --lightweight --no-shadows --once
```

## 单点优化 06 · 结构化带载运输

对照为 `12ddf60cd913c4191046ef3fedfc407a609b0dfd` 的 `boundary_approach`。使用同一 seed 42 冻结场景、球序 2、3、0、1 和投放槽位，按 50 Hz 生成完整轨迹。对齐各次抓取的局部时间后，四段空载接近直到闭爪完成的名义底盘位姿逐帧一致。 [本轮配置](../experiments/m1_motion_generation/20261208_loaded_transport/loaded_transport.yaml)

旧 `RECOVER` 固定向前 0.27 m，随后携带段按 0.24→0.13 m/s 的速度再向前 0.2738 m。返回篮框时，`connect()` 仍可选择倒车或同时平移与转向。本轮由 `navigation.loaded_transport: turn_then_forward` 启用带载策略。安全抬升继续使用原 0.66 s 底盘时序，随后用原 2.88 s 恢复及收臂时间，将机身恢复至站立高度和零 Pitch，同时将底盘从 0.10 m/s 平滑降至零。制动位移按首末速度的平均值与时长计算，每次 0.144 m。原安全抬升完成、支撑切换、机械臂抬升结束和携带就位事件仍各自记录。

携带就位后，先绕最短角原地转向，再按现有速度曲线正向驶向篮框入口。直线路径被挡时复用原有单绕行点候选，每段独立对准后正向行驶。四次实际运输均走直线，无需绕行。在投放通道前停车并对准投放航向，接下来用 1.34 s 和 0.067 m 从静止加速至 0.10 m/s，再衔接原 2.66 s 移动投放段。机械臂从最后一次转向完成时起展开，保留 4.00 s 的 `boundary_constrained` 接近时序。释放槽位、闭爪逻辑和投放后撤离沿用上一轮。

首次验证在球 2 的原地转向中遇到轮腿 IK 不可达。已有接触规划仍把已附着的球的原位置作为足轮摆动障碍，使一条前腿无法及时换步。带载配置下，接触规划根据附着事件停用对应的原地面障碍，剩余球体与篮框仍参与检查，携带中的实际球体继续参与完整碰撞审核。原步态算法和审核标准沿用。

带载指标从 `grasp_end` 统计到 `place_ready`，排除投放后的倒车撤离。两组支撑位置修正均为零，表中名义与合成底盘的结果相同。

| 底盘指标 | 上一轮 | 本轮 |
|---|---:|---:|
| 闭爪结束后沿抓取方向前进至携带位（每次） | 0.610 m | 0.210 m |
| 安全抬升后的恢复段行程（每次） | 0.544 m，段末 0.13 m/s | 0.144 m，段末 0 m/s |
| 累计带载倒车（四次） | 8.573 m | 0 m |
| 累计带载侧移（四次） | 1.499 m | 0 m |
| 累计带载 XY 路径（四次） | 14.802 m | 11.013 m |
| 累计带载 Yaw 绝对变化（四次） | 598.1° | 923.9° |
| 移动中反复改向次数（四次） | 7 | 0 |
| 完整任务时长 | 164.96 s | 204.78 s |
| 全程底盘峰值平面线速度 | 0.437 m/s | 0.549 m/s |

回收段从 `pick_support_end` 到 `carry_ready`。倒车和侧移对 50 Hz 机体系速度积分。改向统计要求每个连续符号区间的角速度至少 0.01 rad/s、角位移至少 0.5°，且平移速度至少 0.03 m/s，原地转向单独记录。球 2 的两次原地转向方向相反，分别对应运输航向与投放航向。以原 `turn_rate: 0.4` 执行每次约 169°～176° 的首个原地转向，其时长为 13.8–14.4 s。任务总时长增加 39.82 s。 [逐球阶段、名义与实际指标](../experiments/m1_motion_generation/20261208_loaded_transport/comparison.json) · [全场 XY 路线](../experiments/m1_motion_generation/20261208_loaded_transport/loaded_transport_xy.png) · [首次带载底盘与机械臂时序](../experiments/m1_motion_generation/20261208_loaded_transport/loaded_transport_timing.png)

| 机械臂与任务指标 | 上一轮 | 本轮 |
|---|---:|---:|
| J2 峰值角速度 | 1.506 rad/s | 1.506 rad/s |
| J2 峰值角加速度 | 10.213 rad/s² | 10.213 rad/s² |
| J2 绝对角速度 P95（全轨迹） | 0.887 rad/s | 0.871 rad/s |
| 抓取 / 投放最后 1 s 的机体系 TCP 前向峰值 | 0.019 / 0.031 m/s | 0.019 / 0.031 m/s |
| 抓取额外前伸量 | 0.08 mm | 0.08 mm |
| 实际 FK 抓取 / 投放姿态 | 90° / 90° | 90° / 90° |
| 夹指最低离地净空 | 4.51 mm | 4.51 mm |
| 名义抓取 / 投放 | 4 / 4 | 4 / 4 |
| 几何审核 | PASS，8,249 帧及 2,797 半帧 | PASS，10,240 帧及 3,004 半帧，零碰撞对 |

J2 全轨迹 P95 包含原地转向期间的携带保持。抓取和投放末段的 FK 峰值在两组中一致，释放和落框位置在 2 µm 公差内一致。解析动力学筛查仍未通过，物理跟踪未验证。

复现时写入新目录。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
output=$(mktemp -d experiments/m1_motion_generation/outputs/loaded_transport.XXXXXX)
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c3 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python \
  -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
  --frozen-ball-scene experiments/m1_motion_generation/20261208_arm_timing/scene.json \
  --ball-config experiments/m1_motion_generation/20261208_loaded_transport/loaded_transport.yaml \
  --output "$output/episode"
```

实际生成的归档为 `experiments/m1_motion_generation/outputs/20261208_loaded_transport/loaded_transport/episode.npz`。已用 llvmpipe 打开桌面查看器，验证全部 10,240 帧可加载、F1–F4 跳转抓取、R 跳转投放和 1.0 倍速末帧暂停。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_loaded_transport/loaded_transport \
  --speed 1.0 --lightweight --no-shadows --once
```

## 单点优化 07 · 统一带载运输与投放航向

对照为 `3903344af9eca52b51315b0ecb257eea752e7740` 的 `loaded_transport`。沿用 seed 42 冻结场景、球序 2、3、0、1 和 50 Hz 采样。在各次抓取的局部机体系对齐后，安全抬升与恢复段的 XY、机身高度及 Pitch 逐帧一致。

携带就位时，用底盘到投放槽的世界系位移求航向，再借助 `unwrap_near()` 选择最短原地转向。由同一航向和 0.67 m 投放距离反推释放时的底盘位置，沿航向反推 0.52 m 得到 PLACE 入口。原地转向后，直线 `speed_profile()` 以 0.10 m/s 的终速进入原 2.66 s 的 PLACE 段。机械臂从正向运输末段借用 1.34 s，保持原 4.00 s 的终点约束接近。释放、抬爪和底盘撤离的位移均沿该次航向表达。抓取前的 combined_motion 继续使用原入口策略。 [本轮配置](../experiments/m1_motion_generation/20261208_unified_placement_heading/unified_placement_heading.yaml)

原槽位的直接方案在球 3 的 `PLACE` 第 3,819 帧出现前轮与篮框前沿碰撞，球 1 的投放和撤离区也出现前轮或膝部与篮框碰撞。最终保留球 2 和球 0 的投放槽。球 3 的目标从 `(0.035, -1.280)` 移至 `(0.150, -1.280)` m，球 1 从 `(0.035, -1.375)` 移至 `(0.330, -1.295)` m。新槽位配置为相对篮框中心的 XY 米值，沿用球半径、边界余量和槽间距校验。最终四球的最小落框后球面间距为 11.71 mm。用实际碰撞几何在投放接近到撤离结束之间检查，前轮至篮框的最低净空为 34.90 mm，机械臂至篮框的最低净空为 137.01 mm。 [逐球碰撞净空、槽位及运动指标](../experiments/m1_motion_generation/20261208_unified_placement_heading/comparison.json)

| 球 ID | 携带就绪 Yaw | 运输及投放 Yaw | 原地转向次数 | 有符号转角 / 时间 | 额外避障 | 实际 PLACE 入口速度 |
|---|---:|---:|---:|---:|---|---:|
| 2 | 61.18° | −99.28° | 1 | −160.46° / 13.12 s | 无 | 0.100057 m/s |
| 3 | 54.66° | −118.04° | 1 | −172.70° / 14.12 s | 无 | 0.100057 m/s |
| 0 | 5.43° | −151.72° | 1 | −157.15° / 12.86 s | 无 | 0.100057 m/s |
| 1 | 39.83° | −144.46° | 1 | +175.71° / 14.38 s | 无 | 0.100057 m/s |

| 底盘指标 | 上一轮 | 本轮 |
|---|---:|---:|
| 带载原地转向次数（四次 / 每次） | 8 / 2 | 4 / 1 |
| 运输至投放的内部停车 | 4 次 | 0 次 |
| 带载累计 Yaw 变化 | 923.9° | 666.0° |
| 带载累计倒车 / 侧移 | 0 / 0 m | 0 / 0 m |
| 带载累计 XY 路径 | 11.013 m | 8.654 m |
| 闭爪结束沿抓取方向到 Carry 就绪（每次） | 0.210 m | 0.210 m |
| 完整任务时长 | 204.78 s | 167.08 s |
| 底盘峰值平面线速度 | 0.549 m/s | 0.546 m/s |

带载统计覆盖 `grasp_end` 至 `place_ready`，两组的名义与合成底盘位置相同。内部停车统计从第一次转向完成至 `place_ready` 期间，连续超过 0.10 s 的内部低速段，阈值为 0.01 m/s。四次 PLACE 入口的相邻帧速度均约为 0.1000、0.1001、0.1004 m/s。 [全场 XY 路径对比](../experiments/m1_motion_generation/20261208_unified_placement_heading/placement_heading_xy.png) · [首次带载底盘及机械臂时序](../experiments/m1_motion_generation/20261208_unified_placement_heading/placement_heading_timing.png)

| 机械臂及任务指标 | 上一轮 | 本轮 |
|---|---:|---:|
| J2 峰值角速度 / 加速度 | 1.506 rad/s / 10.213 rad/s² | 1.506 rad/s / 10.213 rad/s² |
| 抓取 / 投放最后 1 s 的夹持 TCP 前向峰值 | 0.019 / 0.031 m/s | 0.019 / 0.031 m/s |
| 抓取额外前伸量 | 0.08 mm | 0.08 mm |
| 实际 FK 抓取 / 投放角度 | 90° / 90° | 90° / 90° |
| 夹指最低离地净空 | 4.51 mm | 4.51 mm |
| 名义抓取 / 投放 | 4 / 4 | 4 / 4 |
| 全帧几何审核 | PASS，10,240 帧及 3,004 半帧 | PASS，8,355 帧及 2,806 半帧，零碰撞对 |

四次投放均在原地转向后开始展臂，连续接近窗口内未出现持续超过 0.10 s 的内部低速段。其他场景中，直接运输轴受阻会报告障碍和对应球 ID。原解析动力学筛查仍未通过，物理跟踪未验证。

复现使用原冻结场景，输出写入新目录。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
output=$(mktemp -d experiments/m1_motion_generation/outputs/unified_placement_heading.XXXXXX)
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c3 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python \
  -m tools.interaction_generation.generate --task ball_collection --seed 42 --timeout 120 \
  --frozen-ball-scene experiments/m1_motion_generation/20261208_arm_timing/scene.json \
  --ball-config experiments/m1_motion_generation/20261208_unified_placement_heading/unified_placement_heading.yaml \
  --output "$output/episode"
```

实际归档为 `experiments/m1_motion_generation/outputs/20261208_unified_placement_heading/unified_placement_heading/episode.npz`。已用 llvmpipe 打开桌面查看器，验证全部 8,355 帧可加载、F1–F4 跳转抓取、R 跳转投放和 1.0 倍速末帧暂停。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2 && \
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= LIBGL_ALWAYS_SOFTWARE=1 \
  __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/yifeiy/.venvs/m1-motion-generation/bin/python -m tools.interaction_generation.viewer \
  --episode experiments/m1_motion_generation/outputs/20261208_unified_placement_heading/unified_placement_heading \
  --speed 1.0 --lightweight --no-shadows --once
```
