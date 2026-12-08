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
