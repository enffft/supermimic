# Go2 Push Elevator 构型与双前足支撑报告

当前验收目标是两条前腿在支撑平面上主动承载、两条后腿留在水平地面。交互 Viewer 默认显示这一构型。名义网格的 **210/210** 个任务组合都找到静态可行的双前足支撑。代表性闭环试验中，**27/27** 个构型通过 1.4 s 的 PD 加逆动力学前馈保持，纯 PD 为 **3/27**。1.00 m 配置表示沿面长度，30° 时按钮安装中心离地 0.500 m，90° 时离地 1.000 m。 [七种坡度对比](../results/push_elevator_configuration/brace_slopes.jpg) · [垂直墙面构型](../results/push_elevator_configuration/brace_wall_distances.jpg)

## Git 与清理

开发前独立 worktree 为 `/home/yifeiy/ws_supermimic_push_elevator`，当前分支为 `feat/push-elevator`。本地与远端起点均为 `a552c7ce4e52c264d0f5d58ac1772c582f96c031`，工作区干净。开发前检查进程列表和 GPU compute 列表，未发现运行中的训练。本实验使用现有 Conda 环境、CPU MuJoCo 和 Mesa 软件渲染。Git 写入均在独立目录进行。

清理前的检查点为已推送的 Git tag `push-elevator-stage1`，指向同一 SHA。管理员可通过它取回 101 个实验文件、旧视频及其回放程序。代码和实验最终 Commit SHA 为 `17d2d26606a41ce3ceb66aa63f06d24eefc530de`，其父实现提交为 `748d14994c72d5da4a64be94f3b972809dbfa0ea`。报告单独提交，所在分支的交付 HEAD 可用 `git rev-parse HEAD` 查到。 [第一阶段归档](https://github.com/enffft/supermimic/tree/push-elevator-stage1/results/push_elevator_stage1)

| 模块 | 处理 |
| --- | --- |
| 原生 Go2 模型、`RobotSpec`、通用仿真和运控 | 保留，复用关节顺序、关节映射和执行器限幅 |
| `kinematics.py` | 保留解析腿 IK，MuJoCo FK 复核实际足端球心 |
| `scene.py`、`geometry.py` | 替换为水平地面、有限支撑面和真实滑动按钮，视觉 Mesh 独立开关 |
| `workspace.py`、`configuration_bank.py` | 用目标附近有界候选、批量 IK、碰撞与 QP 替代密集扫描，双足构型可独立生成 |
| `dynamics.py`、`physics.py` | 复用 MuJoCo Jacobian 和原接触力求解思路，加入主动法向支撑、执行器传动检查与独立保持 |
| `viewer.py`、`cli.py` | 原生 GLFW/MuJoCo Viewer 改为静态构型浏览及对比渲染 |
| `env.py`、`observations.py`、`rewards.py`、`ppo.py` | 统一双任务接口、单次目标观测和现有 RSL-RL PPO 接口 |
| `motion.py`、`quality.py`、旧轨迹回放和批量入口 | 从任务工作树移除，保存在 Git 检查点 |
| `easy.yaml`、`realistic.yaml`、旧轨迹测试和结果 | 归档，当前阶段统一使用 `default.yaml`、`training.yaml` 和新构型测试 |
| 其他机器人任务、公共训练入口、Go2 运控 | 审计依赖后保留，相关回归通过 |

## A · 简化场景与坐标

原生普通足 Go2 使用 `go2_velocity` 的 MJCF 和 OBJ，资产提交 `23a364b1aafc454b5c281b9f115de434e6db2280`，MJCF SHA-256 为 `b96ab2cae80bc42f9d8184348654a445030bdcba90501883b89d72b7076315c8`。自由基座加 12 个关节，顺序为 FL/FR/RL/RR，每腿 hip/thigh/calf，足碰撞球半径 22 mm。使用原模型的连杆和关节限位。训练侧保留原生碰撞 primitives，渲染侧加载 Mesh 和金属面板。 [固定版本资产](https://github.com/giangdao1402/go2_velocity/tree/23a364b1aafc454b5c281b9f115de434e6db2280/src/go2_velocity/go2/xmls)

坡脚为世界原点，角度相对水平面。上坡切向为 `(cos θ, 0, sin θ)`，横向为 `(0, 1, 0)`，朝机器人的法向为 `(-sin θ, 0, cos θ)`。`surface_to_world(u,v,offset)` 和逆变换以这三个轴表达点，另提供有符号距离、投影与有效支撑区判断。安装面上的按钮中心坐标为 `slope_distance × tangent_up + lateral × tangent_lateral`，因此离地高度为 `slope_distance × sin θ`。按钮外表面再沿法向凸出 4 mm，例如 30° 的 1.00 m 场景中，安装中心和按钮外表面中心分别为 0.5000 m 和 0.5035 m。测试检查 30°、60°、90° 的方向、变换及物理复位。

| 项目 | 实际参数 |
| --- | --- |
| 支撑平面 | 沿面长 2.5 m，宽 2.2 m，地面水平 |
| 坡度、沿面距离 | 30、40、50、60、70、80、90°，0.90、0.95、1.00、1.05、1.10 m |
| 目标与相邻按钮 | 直径 35 mm，中心沿坡距 70 mm，凸出 4 mm，可关闭相邻按钮 |
| 滑动按钮 | 向内沿负法向，行程 3.5 mm，阈值 2.5 mm，弹簧 1,000 N/m，阻尼 3 N·s/m |
| 摩擦系数 | 地面 0.75，支撑面 0.65，按钮 0.45 |
| 物理与控制周期 | 2 ms / 20 ms |

## B–C · 双前足支撑求解与构型库

1. 依据坡度、前后髋间距和按钮安装区，在按钮下方生成支撑区域。双前足入口按可支撑区域定位，按钮位置保持原值且参与碰撞检查。由前髋反推 Base，并随坡度改变抬头角和前后偏移。后足在坡脚前按腿长和横向间距落地。
2. 首轮用 64 个固定种子的 Sobol 局部候选。候选不足时可展开 128 个。用批量解析 IK 及关节、有限支撑区域、后足净空和按钮周围净空筛选，再做原生整机碰撞和 FK 检查。按压预备点和按钮可达性不参与双足支撑判定。
3. QP 检查浮动基座重力及广义力平衡。地面和支撑面使用各自接触基底，内接线性摩擦锥预留 8% 圆锥摩擦裕量，三维残差每次复核。每只前足名义法向力至少 5 N，后足至少 2 N。原关节额定力矩为每腿 23.70 / 23.70 / 35.55 N·m，静态筛选上限为额定的 90%。控制输入按 actuator gear 反算并限幅。
4. 双足支撑点分别施加沿坡 ±6 mm 扰动并重算 IK 和 QP，同时扰动 Base roll ±1°。评分结合力矩占比、摩擦利用率、关节裕量、腿的行程余量及扰动结果，最多保存三项。候选必须先满足全部硬约束。

代表性 9 组全通过。下面是沿面 1.00 m、横向偏移 0 m 的首选静态构型。坐标以世界系表示，脚位置为接触点。

| 坡度 | Base xyz / 抬头 | 前足 FL / FR | 后足 RL / RR | 求解 |
| --- | --- | --- | --- | --- |
| 30° | (0.251, −0.088, 0.295) m / 38.3° | (0.524, 0.066, 0.303) / (0.524, −0.242, 0.303) | (−0.060, 0.068, 0) / (−0.060, −0.243, 0) | 18.69 ms |
| 60° | (0.013, −0.031, 0.482) m / 52.9° | (0.342, 0.155, 0.592) / (0.342, −0.218, 0.592) | (−0.136, 0.090, 0) / (−0.106, −0.153, 0) | 13.53 ms |
| 90° | (−0.289, −0.081, 0.445) m / 78.5° | (0, 0.064, 0.710) / (0, −0.226, 0.710) | (−0.329, 0.074, 0) / (−0.329, −0.236, 0) | 71.56 ms |

210 个正式组合覆盖 7 个坡度、5 个沿面距离、3 个横向偏移和 FL/FR 两个姿态模板。每个坡度与距离组合均为 6/6；垂直墙面为 30/30。另有 8/8 个低坡辅助组合，均单独标记。正式库内有 630 个静态姿态，关节最小裕量范围 0.173–0.814 rad，峰值力矩占比 19.3–43.9%，弱侧前足法向力 5.0–37.4 N；最小观测摩擦裕量 8.0%。90°、1.00 m 用 2、5、10 N 三个下限均能得到三项构型。构型库精确匹配任务，拒绝库外目标。接触参数修改后对应新场景单独生成构型库。 [双足构型库](../results/push_elevator_configuration/brace_bank.json.gz) · [求解统计](../results/push_elevator_configuration/brace_bank_summary.json) · [法向力门槛对照](../results/push_elevator_configuration/brace_thresholds.json)

i5-14600KF 上单线程测得双足求解均值 **31.86 ms**，中位 **18.69 ms**，P95 **71.60 ms**，最大 **79.72 ms**。平均 64 个候选，IK 与快速几何联合通过率 86.38%，平均 22.56 次 QP。含场景创建的网格总耗时 7.29 s。复跑旧 6,480 候选扫描时，同组 15 个 90° 左腿目标耗时 17.39 s，旧三姿态可行 9/15。新双足入口在相同切片的求解共 1.06 s、15/15。可选三姿态入口在同一切片共 0.57 s、15/15。比例比较包含旧扫描的预计算，场景和主动支撑约束也已更换。 [旧密集搜索基线](../results/push_elevator_configuration/stage1_dense_baseline.json)

## D–E · 原生 Mesh 浏览与独立物理验证

Viewer 上下键切换沿面长度，左右键切换坡度，方括号切换横向偏移，`C` 切换候选，`L` 切换姿态模板，`O` 切换质心、接触点、法向、接触力及关节负载，`F1/F2/F3/F4` 切换第三人称、侧面、支撑面正视和自由相机。默认双足构型不播放时间序列。可选交互构型库支持 `1/2/3` 查看双足、预备和按压。原生窗口、软件离屏渲染和诊断图元均已验证。 [双足坡度图](../results/push_elevator_configuration/brace_slopes.jpg) · [双足墙面距离图](../results/push_elevator_configuration/brace_wall_distances.jpg) · [可选镜像图](../results/push_elevator_configuration/mirrored_legs.jpg) · [可选三构型图](../results/push_elevator_configuration/nominal_states.jpg)

物理保持从求解姿态初始化一次，随后用自由基座、真实接触、限幅关节 PD 和 `mj_step`。PD 为 Kp 65、Kd 2.5，前馈试验叠加静态逆动力学力矩。通过条件为 1.4 s 内基座漂移 ≤50 mm、角漂移 ≤12°、足端切向滑移 ≤25 mm、各计划触点占比 ≥90%、较弱前足的平均法向力达到静态门槛的一半，且全程无非预期碰撞、误触和摔倒。

| 沿面 1.00 m | 纯 PD | PD + 前馈 | 代表构型前足实测均值 FL / FR | 代表构型基座漂移 / 足滑移 |
| --- | ---: | ---: | ---: | ---: |
| 30° | 1/3 | 3/3 | 34.13 / 34.40 N | 11.29 / 13.31 mm |
| 40° | 1/3 | 3/3 | 23.19 N 为两前足中较弱侧的时间均值 | 10.08 / 14.02 mm |
| 60° | 0/3 | 3/3 | 13.21 / 13.44 N | 7.54 / 10.25 mm |
| 80° | 0/3 | 3/3 | 4.44 N 为较弱侧的时间均值 | 1.62 / 6.27 mm |
| 90° | 0/3 | 3/3 | 4.67 / 4.68 N | 1.96 / 5.49 mm |

另测 30° 的 0.75、0.90 m，90° 的 1.00 m 镜像及 1.10 m。全组 27 个构型各做两种控制，前馈 27/27、纯 PD 3/27，双足验证全组相邻按钮零误触。物理通过标记只赋给实测试次对应候选。90° 代表构型四个计划接触点占比均为 100%，峰值力矩占比为 40.3%。 [双足独立验证](../results/push_elevator_configuration/brace_validation.json)

此前完成的单足与按压试验保留为后续对照。三姿态网格静态通过 162/210，90° 为 30/30。独立短段得到 12/14 次符合质量门槛的真实按压，名义垂直墙的 FL/FR 均触发目标一次，实测切向误差约 4.62 mm，峰值按钮位移约 3.16 mm。两次误触出现在可选三姿态的纯 PD 预备保持试验。30°、1.00 m 按压试次虽触发目标，但操作足额外接触了支撑面。上述结果与双前足验收分别记录。 [三姿态静态统计](../results/push_elevator_configuration/configuration_bank_summary.json) · [交互物理结果](../results/push_elevator_configuration/physical_validation.json)

## F · 统一任务接口

复用主线 `tasks/velocity_reward.py`、`RobotSpec`、`Policy` 和 RSL-RL。原 Go2 训练的速度命令及 RewardManager 入口为 `envs/multirobot_env_cfg.py` 的 `make_env_cfg` 及 `supermimic.scripts.train`；真实 2.5 h PPO 比较入口与参数存于仓库的会议快照及原机器的 `logs/go2_comparison/ppo_2p5h_seed2026/comparison_config.json`。历史 PPO 采用五帧输入、SiLU/tanh、2048/1024/512/256 的 Actor、0.25 rad 动作比例及 Kp 40、Kd 1。本次保留速度跟踪、方向和 yaw 权重 3.0/0.5/1.2，跟踪方差 0.09、零速基线及已有动作正则。按历史步态核保留抬脚/对角支撑/滑脚率 0/−0.15/−0.20，输入足端位置和速度取当前 MuJoCo 球心、Jacobian 与广义速度。CPU 环境的回合命令使用配置规定的随机范围，历史训练的完整 A/B/C 晋级由既有入口负责。 [已执行的 Go2 PPO 来源与奖励表](GO2_COMPARISON_STAGE1_PPO_20261104.md)

| 接口 | 实际字段 |
| --- | --- |
| Teacher proprio 210 维 | 5 帧关节偏差、关节速度、基座角速度、投影重力和上一步动作 |
| Task 12 维 | 速度命令 3、任务旗标 1、按钮/法向/距离 7、侧别 1。未激活的任务命令置零 |
| Teacher privileged 19 维 | 体坐标基座线速度 3、四足地面和支撑面力 12、接触标志 4 |
| Student 222 维 | 210 维本体历史与 12 维任务字段，目标 7 维锁存在触发时的机体系 |
| Action | 同一 241→2048→1024→512→256→12 Actor 输出经映射成为 12 个关节位置目标。运控保留历史动作比例，支撑任务允许在原物理限位内调节 |
| Reward / Reset | 速度任务用历史速度核。双足任务奖励宽松 Base 区域、两前足的落点和真实法向承载、后足地面支撑及低滑移。共享动作率和力矩惩罚各计一次。双足 Reset 支持站立、坡前站立及 bank 搭墙姿态 |
| 课程 | 合法任务按构型库查询，优先物理通过候选。首次课程使用双足保持，支持坡度、按钮沿面位置、横移和按配置生成时改变接触参数 |

`get_teacher_observation()` 每步计算当前目标。Student 通过 `on_task_trigger()` 锁存一次目标；移动和转动机器人后 Teacher 数据会变，Student 目标保持固定。新任务重新锁存，Reset 清空记忆。Actor 观测排除了真值按钮位移和内部成功标记。支撑构型只用在 Reset 和奖励。

冒烟试验使用 CPU 16 环境、8 步 rollout 和 1 次上游 PPO update，共 128 条转移，运控 72、双足支撑 56；拒绝一个未入库目标后采样有效任务。两个模式观测维度一致，Actor 输出 `16×12`，观测、动作、奖励和损失均为有限值，Actor 参数实际更新。新构型及现有 Go2 速度策略相关回归共 **21 项通过**。正式 PPO 训练、视觉识别与蒸馏尚未开始。 [双足 PPO 冒烟日志](../results/push_elevator_configuration/brace_ppo_smoke.json)

## 当前边界

1. 纯 PD 在垂直墙面没有通过。可保持的时长和成功率依赖求解初始状态及前馈，适用于判断静态构型及课程 Reset。自主行走、抬升和从四足站立进入双前足支撑仍待学习与验证。
2. 210 个组合的覆盖率来自静态判定，物理试验覆盖选出的 9 个任务、27 个构型。相同的双足姿态可对应多个按钮安装位置，按钮高度覆盖只表示场景中的双足支撑成立。
3. 双足构型选点与按钮保留间隙。可选三姿态版本仍在浅坡的长距离目标遇到 IK 和碰撞瓶颈，且个别初始姿态有误触。bank 只复用完全一致的场景参数。并行接口目前采用独立 CPU MuJoCo 实例，尚未迁移到 GPU Warp 后端。

## 复现命令

在本机独立 worktree 使用现有 Conda Python。Viewer 默认打开已交付的双足构型库。

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
export GO2_ELEVATOR_ROBOT_XML=/home/yifeiy/ws_supermimic/external/go2_velocity/src/go2_velocity/go2/xmls/go2.xml
elevator_python=/home/yifeiy/miniconda3/envs/supermimic/bin/python

__GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1 \
  "$elevator_python" -m supermimic.push_elevator.cli view --slope 90 --distance 1.0

"$elevator_python" -m supermimic.push_elevator.cli generate --representative
"$elevator_python" -m supermimic.push_elevator.cli generate
"$elevator_python" -m supermimic.push_elevator.cli analyze
"$elevator_python" -m supermimic.push_elevator.cli validate
__GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1 \
  "$elevator_python" -m supermimic.push_elevator.cli compare
"$elevator_python" -m supermimic.push_elevator.cli smoke
"$elevator_python" -m pytest -q tests/test_push_elevator_configuration.py \
  tests/test_velocity_training.py tests/test_policy_goal_encoding.py
git rev-parse HEAD
```

场景、求解和训练配置位于 `configs/push_elevator/`。所有表格、图及数据位于 `results/push_elevator_configuration/`。可选交互构型的 Viewer 加 `--bank results/push_elevator_configuration/configuration_bank.json.gz`。双足的生成命令会重建解析库，`validate` 恢复短时物理实测标记。
