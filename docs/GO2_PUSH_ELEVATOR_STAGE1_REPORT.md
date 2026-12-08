# Go2 Push Elevator 第一阶段报告

第一阶段代码、相对链接所指文件和回放命令均可在 Git 检查点 push-elevator-stage1 查看。 [归档报告与结果](https://github.com/enffft/supermimic/tree/push-elevator-stage1/results/push_elevator_stage1)

`go2_elevator_demo_000` 是一条 16.60 s、50 Hz 的完整运动学参考。Realistic 场景使用 0.85 m 高、直径 35 mm 的机械按钮。独立 MuJoCo 局部回放触发上行按钮一次，触发时实际接触点的切向误差为 **2.49 mm**，下行按钮零误触，收脚后按钮复位。完整闭环在 **7.132 s** 的抬升段失去姿态跟踪。 [完整第三人称](../results/push_elevator_stage1/go2_elevator_third_person.mp4) · [侧面](../results/push_elevator_stage1/go2_elevator_side.mp4) · [真实按压特写](../results/push_elevator_stage1/go2_elevator_button_physics.mp4)

## Git 和现有代码审计

- 从 `origin/main` 的 `5d59b4e0a7b2cacb3810bdc2782e806ee121e934` 建立 `feat/push-elevator`。开发目录为 `/home/yifeiy/ws_supermimic_push_elevator`。原 `ws_supermimic_sugarv2` 在 `feat/sugarv2-m1-student` 的 `06897cf0fb4e2ba219989e7f0f9294d439ae8675` 上有未提交修改。本任务的文件修改均在独立 worktree 中进行。
- 主线的 `RobotSpec` 提供 Go2 的关节名称、默认站姿和执行器力矩限制。主线的 `mjlab_assets.py` 能加载本地 Go2 URDF 并添加 Mesh。此任务使用本机已有的 Go2 velocity 项目的 MJCF 和原始 OBJ 视觉资产，复用主线的关节及力矩约定。该 MJCF 的父级树使用自由基座和 12 个转动关节，机器人子树质量为 15.206 kg。足端碰撞为半径 22 mm 的球，球心相对小腿末端沿局部 X 偏移 −2 mm。资产固定在 `23a364b1aafc454b5c281b9f115de434e6db2280`，`go2.xml` 的 SHA-256 为 `b96ab2cae80bc42f9d8184348654a445030bdcba90501883b89d72b7076315c8`。 [Go2 资产](https://github.com/giangdao1402/go2_velocity/tree/23a364b1aafc454b5c281b9f115de434e6db2280/src/go2_velocity/go2/xmls)
- 审计了 M1 工作分支的动力学、viewer、录制及轨迹生成接口。其接触分配针对 M1 地面支撑方案，Go2 电梯任务因此使用同一套 MuJoCo FK、Jacobian、质量矩阵及 CPU 渲染接口，补上同时处理地面、墙面和按钮的力分配。主线没有可直接调用的原生 Go2 对角步态生成器，本次实现了任务所需的短距离对角关键帧。
- `MotionLibrary` 的常规模式按名字映射关节与 link。参考数据使用 `FL, FR, RL, RR`，各腿按 `hip, thigh, calf` 排列。四元数为 `wxyz`，世界系角速度供 loader 使用，MuJoCo `qvel` 中基座角速度为本体系。实测 `MotionLibrary(device="cpu")` 可直接读取 37 维 Go2 状态。紧凑模式在主线默认构建 G1 FK。
- 开工时检查了训练进程和 GPU compute 进程。实验使用现有 `supermimic` Conda 环境，MuJoCo 3.16.0、NumPy 2.5.4、SciPy 1.18.1、PyYAML 6.0.3、Matplotlib 3.11.2、GLFW 2.11.0 和 FFmpeg。仿真及数值求解在 CPU 上运行，交付视频使用 Mesa llvmpipe 软件渲染。图形检查发现 X11 默认选用 NVIDIA，因此录制命令显式选择 Mesa GLX。本阶段执行范围为运动参考、仿真、检查与可视化。

### 核心文件

| 路径 | 内容 |
| --- | --- |
| `src/supermimic/push_elevator/scene.py` | 原生机器人、关闭双开门、电梯厅、独立按钮刚体和相机 |
| `src/supermimic/push_elevator/kinematics.py`、`workspace.py` | 连续分支 IK、构型扫描和可达区 |
| `src/supermimic/push_elevator/motion.py`、`quality.py` | 任务空间关键帧、差分 IK、参考导出及逐帧判定 |
| `src/supermimic/push_elevator/dynamics.py`、`physics.py` | 接触力 QP、浮动基座逆动力学及独立闭环仿真 |
| `src/supermimic/push_elevator/viewer.py`、`cli.py` | 交互回放、录制、工作空间分析与批量命令 |
| `configs/push_elevator/` | 场景、插值路径、时间、控制器与质量阈值 |
| `tests/test_push_elevator.py` | 原生 FK/IK、按压事件独立性及 loader 回归 |

## 场景参数

机器人朝世界 +X 接近墙面，墙面位于 X = 0，世界 +Z 向上。电梯门关闭，门扇、门框、面板、踢脚线、地砖、顶面及照明使用 primitives，机器人使用原始 Go2 Mesh。可视门层和内部碰撞墙分离，面板和两枚按钮分别有独立碰撞体。按钮上、下箭头由实体图形区分，触发时按钮亮绿。

| 参数 | Realistic | Easy |
| --- | ---: | ---: |
| 双开门高 × 宽 | 2.10 × 1.00 m | 2.10 × 1.00 m |
| 墙面高度 / 地面坡度 | 2.50 m / 0° | 2.50 m / 0° |
| 上行按钮中心高度 | 0.850 m | 0.690 m |
| 下行按钮中心高度 | 0.780 m | 0.604 m |
| 按钮直径 / 中心间距 | 35 / 70 mm | 60 / 86 mm |
| 面板厚 / 按钮凸出 | 11 / 4 mm | 11 / 4 mm |
| 行程上限 / 触发位移 / 参考行程 | 3.5 / 2.5 / 3.1 mm | 3.5 / 2.5 / 3.1 mm |
| 弹簧 / 阻尼 | 1000 N/m / 3 N·s/m | 1000 N/m / 3 N·s/m |
| 地面 / 墙面 / 按钮滑动摩擦系数 | 0.75 / 0.65 / 0.45 | 0.75 / 0.65 / 0.45 |
| 名义基座起始墙距 | 1.00 m | 1.00 m |

每个按钮使用沿 +X 运动的 MuJoCo slide joint。触发位移处静态弹簧阻力为 2.5 N。参考中的 `expected_target_trigger` 来自计划行程。物理日志独立记录关节位移、速度、碰撞接触力、触发沿、误触及执行轨迹。

## Experiment A · 工作空间

每个场景扫描 6,480 个基座与支撑组合，3,579 个通过双搭墙 IK 和关节裕量的第一关。扫描基座高度 0.44–0.61 m、抬头角 45–74°、横滚 ±5°、基座墙距 0.27–0.39 m、后足相对基座的 X 偏移 −50 至 +50 mm、后足半跨距 0.15–0.18 m、前爪墙面高度 0.50–0.64 m 和半跨距 0.14–0.20 m。对双前腿搭墙、左前腿离墙后右前腿搭墙、以及左前腿到预备点与按压点分别检查。每个按钮位置连同整个面板、相邻按钮及碰撞体一起移动。

下表是 Realistic 名义横向位置 `Y = 0.15 m` 的构型数。双、单支撑计数也随面板位置变化。

| 按钮高度 m | 双前腿搭墙 | 右前腿搭墙 | 左前腿按压 |
| ---: | ---: | ---: | ---: |
| 0.60 | 0 | 0 | 0 |
| 0.65 | 767 | 767 | 640 |
| 0.70 | 1170 | 1170 | 926 |
| 0.75 | 1581 | 1581 | 1191 |
| 0.80 | 2403 | 2403 | 1590 |
| 0.85 | 2403 | 2403 | 1357 |
| 0.90 | 2403 | 2403 | 990 |
| 0.95 | 2403 | 2403 | 606 |
| 1.00 | 2403 | 2403 | 307 |
| 1.05 | 2403 | 2403 | 176 |
| 1.10 | 2403 | 2403 | 54 |

0.85 m 时，横向偏移 −10、−5、0、+5、+10 cm 分别有 766、890、1357、1324、943 个按压构型。0.60 m 名义位置的面板与采样的搭墙区域冲突。1.10 m 仍有解析候选，实验的完整参考和局部闭环验证使用 0.85 m。Easy 在 0.69 m 名义位置有 611 个按压构型。 [Realistic 图](../results/push_elevator_stage1/workspace_realistic.png) · [Easy 图](../results/push_elevator_stage1/workspace_easy.png)

Realistic 入选构型的基座位于 `(-0.39, 0, 0.49) m`，抬头 55°、横滚 0°。后爪位于墙前 0.39 m、横向 ±0.15 m。右前爪支撑点为 `(0, -0.14, 0.64) m`。筛查使用整条腿和球面几何，并计入相邻按钮与面板边缘。静态按压点的峰值关节额定限幅占比为 39.6%，摩擦利用率为 26.9%。该最小范数解主要由后腿平衡，允许墙面法向载荷为零。实际闭环测得单墙支撑右前脚平均法向力为 2.48 N。 [选中构型与静态力](../results/push_elevator_stage1/go2_elevator_demo_000.support.json)

## Experiments B 和 C · 局部动作与完整参考

对角摆动接近从墙前 1.0 m 开始。每个半步用五次插值平移，摆足采用首尾速度和加速度为零的抬脚曲线。第一次抬升前依次调整前爪和后爪，避免同侧足端互相穿越。双前爪同步搭墙，基座抬头和升高过程中保留世界系后爪约束。对比的单前腿先搭墙路径在抬升和离墙过程中共有 97 帧未通过运动学筛查，包含 IK 失败和最大约 1.31 mm 的非预期穿透。最终镜头和数据采用通过几何检查的同步方案。 [先后搭墙对比](../results/push_elevator_stage1/sequential_brace_comparison.json)

换撑时基座向右移动约 10 mm，并轻微调整横滚和俯仰。接触力求解中左爪允许载荷逐步衰减，释放前的一段时间把左爪载荷上限降为零。左爪先离墙，再移动到按钮外 33 mm 的预备点，最后沿法向低速接近。球面最前端对齐按钮中心，参考压入 3.1 mm。收脚、重新搭墙、脱离和步行恢复都连续求解，到最后一帧恢复水平四足站姿。姿态经 SLERP 插值，速度由插值解析导数和 MuJoCo Jacobian 求解，逆动力学加速度用 50 Hz 速度差分。

| 阶段 | 帧时间范围 s | 动力学可行帧 |
| --- | ---: | ---: |
| 初始站立 | 0.00–0.40 | 100% |
| 接近 | 0.42–5.18 | 5.0% |
| 准备与后腿调整 | 5.20–6.70 | 35.5% |
| 抬升 | 6.72–8.14 | 1.4% |
| 双前腿搭墙 | 8.16–8.78 | 100% |
| 换撑 | 8.80–9.50 | 100% |
| 左前腿到达 | 9.52–10.76 | 100% |
| 按压 | 10.78–11.82 | 100% |
| 操作腿收回 | 11.84–13.12 | 100% |
| 脱离 | 13.14–14.72 | 1.3% |
| 恢复站立 | 14.74–16.60 | 51.1% |

### 质量与局限

- 831 帧全部通过运动学筛查。最小关节限位裕量 0.390 rad，峰值关节速度 10.94 rad/s。支撑足速度、落地足速度、同一接触段滑移及非预期穿透均在数值精度内。质心高度范围 0.240–0.481 m。按压期间参考切向与法向误差均小于 0.001 mm。
- 点接触 QP 使用单边法向、内接线性摩擦锥及 23.70 / 23.70 / 35.55 N·m 的每腿力矩限制。按钮反作用的法向分量由弹簧阻尼估计。动态阶段以浮动基座的 `M(q) qacc + h - passive` 和各接触 Jacobian 求力，包含转动惯量及加速度项。合格残差阈值为 0.75 N 和 0.30 N·m。
- 全片 43.2% 的帧通过动力学筛查，搭墙至收脚各段均为 100%。全片峰值浮动基座残差 40.73 N 和 8.67 N·m，峰值摩擦利用率 100%。接近使用的低速对角关键帧在双脚支撑时存在明显力矩缺口。同步抬升和脱离主要由双后爪承载，残差集中在前后平移与俯仰。完整闭环首次失败附近，参考质心在后足线前约 22 mm，估计俯仰残差约 1.84 N·m。后续动作质量取决于解决接触切换与质心运动的耦合。
- 各腿估计峰值关节力矩按 `hip / thigh / calf` 排列。FL 为 9.04 / 10.01 / 15.49 N·m，FR 为 10.17 / 11.20 / 14.17 N·m，RL 为 9.05 / 14.59 / 16.88 N·m，RR 为 9.05 / 19.45 / 20.59 N·m。额定限幅占比最高的是 RR thigh 的 82.1%。 [逐帧与各阶段质量](../results/push_elevator_stage1/go2_elevator_demo_000.quality.json)

## Experiment D · 独立 MuJoCo 物理回放

步长 2 ms，执行受限关节 PD（65 N·m/rad、2.5 N·m·s/rad），可开启接触力分配后的逆动力学力矩前馈。每个实验独立初始化一次，随后以 `mj_step` 推进自由基座、关节和按钮。短段测试从对应参考姿态开始，完整回放从初始正常站姿开始。

| Realistic 试验 | 结果 | 上 / 下触发 | 备注 |
| --- | --- | ---: | --- |
| 双前腿搭墙保持 0.65 s | 通过 | 0 / 0 | 96.3% 步观测到全部预期支撑接触，双爪平均法向力各 1.41 N |
| 右前腿搭墙保持 0.65 s | 通过 | 0 / 0 | 99.4% 步观测到全部预期支撑接触，右前爪平均法向力 2.48 N |
| 局部按压并收回 | 通过 | 1 / 0 | 0.706 s 触发，最大位移 2.715 mm、接触力 2.714 N，随后复位 |
| 完整闭环 | 失败 | 0 / 0 | 7.132 s 抬升段越过跟踪阈值，基座误差 71 mm、姿态误差 22.1° |
| 局部按压，关闭前馈 | 失败 | 0 / 0 | 0.726 s 超过 120 mm 基座位置误差阈值 |

真实触发时，MuJoCo 接触点切向误差为 2.49 mm，球面最前端相对于移动按钮面的法向误差为 −0.35 mm，按压段峰值电机输出占限幅 47.3%。Easy 的局部按压同样触发一次、零误触并复位，实际接触点切向误差 2.61 mm，峰值位移 2.788 mm。Easy 完整闭环在 7.160 s 丢失姿态跟踪，双前腿保持段的全部支撑接触率为 86.8%，低于 90% 的保持通过阈值。 [Easy 质量与回放](../results/push_elevator_stage1/go2_elevator_easy_000.quality.json) · [关闭前馈的对照](../results/push_elevator_stage1/go2_elevator_pd_only_press.json)

全长参考的等级为 **Kinematic Valid**。名义短段的等级为 **Physics Segment Valid**。全长的 `dynamics_candidate` 与 `physics_full_valid` 均为 `false`。闭环结果限于上述仿真初态、材质和控制参数。

## Experiment E · 参数化小批量

从 Realistic 入选构型采样 20 条，保留 13 条独立通过几何与关节检查的运动学参考，7 条由恢复段关节速度超过 12 rad/s 淘汰。接受集中包含左右前腿操作，按钮高度 0.827–0.867 m，横向位置 0.130–0.171 m，起始距离 0.736–1.053 m，起始航向 −4.85° 至 +9.83°，速度倍率 0.871–1.064。另扰动基座姿态、高度和墙足位置。13 条均为 **Kinematic Valid**，均保留动力学逐帧诊断，物理等级为未验证。拒绝轨迹的判定、碰撞和速度结果保存在对应质量 JSON。 [批量清单](../results/push_elevator_stage1/batch/manifest.json)

## 文件与回放命令

交付目录为 `results/push_elevator_stage1/`。两个 `workspace_*.json` 提供逐格统计、最优构型及名义候选，另有 PNG。名义和 Easy 使用各自的 `*.npz`、`*.config.json`、`*.support.json` 和 `*.quality.json`。`*.physics_*.npz` 保存 2 ms 实际执行记录。参考 NPZ 的 `body_*` 和 `joint_*` 满足主线 loader 约定，同文件带有任务阶段、四足中心与速度、接触点、法向和力、基座、质心、逆动力学力矩、按钮几何与预期事件。接触枚举为 0 无接触、1 地面、2 墙面、3 按钮。物理日志中的接触点在没有操作足接触时为 NaN。

在此机器上直接运行以下命令。其他检出环境使用同一资产版本，执行 `git clone https://github.com/giangdao1402/go2_velocity.git ../go2_elevator_asset` 和 `git -C ../go2_elevator_asset checkout --detach 23a364b1aafc454b5c281b9f115de434e6db2280` 后，令 `GO2_ELEVATOR_ROBOT_XML` 指向该检出中的 `src/go2_velocity/go2/xmls/go2.xml`。

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
source /home/yifeiy/miniconda3/etc/profile.d/conda.sh
conda activate supermimic
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export GO2_ELEVATOR_ROBOT_XML=/home/yifeiy/ws_supermimic/external/go2_velocity/src/go2_velocity/go2/xmls/go2.xml
export __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
out=logs/push_elevator_reproduction
cli=supermimic.push_elevator.cli

python -m "$cli" scan --config realistic --output "$out/workspace_realistic.json"
python -m "$cli" scan --config easy --output "$out/workspace_easy.json"
python -m "$cli" generate --config realistic --workspace "$out/workspace_realistic.json" --output "$out"
python -m "$cli" generate --config easy --workspace "$out/workspace_easy.json" --output "$out" --name go2_elevator_easy_000
python -m "$cli" batch --output "$out" --count 20
python -m "$cli" simulate "$out/go2_elevator_demo_000.npz" --mode press_segment --output "$out/press_replay.npz"
python -m "$cli" simulate "$out/go2_elevator_demo_000.npz" --mode press_segment --pd-only --output "$out/pd_only_press.npz"

demo="$out/go2_elevator_demo_000"
python -m "$cli" record "$demo.npz" --camera third_person --output "$out/go2_elevator_third_person.mp4"
python -m "$cli" record "$demo.npz" --camera side --output "$out/go2_elevator_side.mp4"
python -m "$cli" record "$demo.physics_press_segment.npz" --camera button --phase pressing --output "$out/go2_elevator_button_physics.mp4"

python -m "$cli" play "$demo.npz" "$demo.physics_press_segment.npz"
python -m "$cli" play "$out"/batch/*.npz
python -m pytest -q -rs tests/test_push_elevator.py tests/test_motion_library_compact.py
```

直接查看分支已生成的文件时，将上面播放命令的 `out` 改为 `results/push_elevator_stage1`。Viewer 中空格暂停，左右键逐帧，1/2/3 对应 0.25×、0.5×、1×。B/T/P/R 跳转至搭墙、换撑、按压和恢复。F1–F4 选择第三人称、侧视、电梯正视和按钮特写，F5 切换自由相机。自由相机用鼠标左键旋转、右键平移、滚轮缩放。O 显示或隐藏质心、支撑点及目标位置。方括号键切换已加载的轨迹。

回归测试 3 项通过。既有 G1 紧凑库用例需要 CUDA 和 LAFAN1，因此在本次 CPU 执行时跳过。GLFW Viewer 已实机打开运行，三段 MP4 均验证为 800×448、25 fps 的 H.264 视频。两段完整视频为运动学参考，按压特写来自局部闭环试验。

## 提交

实现和实验产物提交为 `c9fbd549ceea9ee858c45a5f4169b02410587f91`。报告提交后的最终分支 SHA 可用 `git rev-parse feat/push-elevator` 或 `git ls-remote origin refs/heads/feat/push-elevator` 查询。 [远端分支提交](https://github.com/enffft/supermimic/commits/feat/push-elevator/)
