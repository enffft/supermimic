# Go2 Contact Planning V1 · 90° 垂直墙

在 UniLab 原生 Go2 CPU MuJoCo 场景中，15 组不同足端目标生成的自由基座构型通过了末段连续 5 秒的 Mani 稳定性判定。反向接触图和地面连接器生成了从正常站立 Reset 到双前足目标区的 24 段候选路径。正向闭环完成 22/24 段，包括地面接近和第一只前足承载。最长代表轨迹运行 52.66 秒，在第二只前足卸载时头部碰墙。净空反馈对照推进到第二只前足摆动，仍因头部碰撞终止。**从正常 Reset 连续运动至双前足稳定保持 5 秒的验收未通过。**

|验收项|实测|
|---|---|
|参数化构型自由保持|15 组，末段稳定 5.06–5.76 s|
|从搭墙构型反向连接真实 Reset|24 段完整候选路径，保留 FL-first 与 FR-first|
|正向接近和首次壁面承载|FL 和 FR 分别连续承载 ≥2.5 N 达 1.14 s|
|连续闭环双前足入区并稳定 5 s|未实现，代表轨迹没有双前足同时在墙面承载|
|Viewer 和 Tracker 数据|运动学预览和实时物理执行，世界系接触事件与 50 Hz 逐步数据|

## 1. 参考与环境

GeCCo 用逐足接触命令衔接高层规划和低层跟踪，项目页面将接触标记直接叠加到环境。V1 采用这种规划接口和显示方式。ACP 将未来接触预测与低层执行解耦，V1 相应独立保存计划和实测接触。Learning to Act Through Contact 用位置、时间和有效末端描述任务，V1 的事件接口采用这三个信息维度。[GeCCo 论文](https://arxiv.org/html/2509.17582) · [GeCCo 项目](https://vassil-atn.github.io/gecco.github.io/) · [ACP](https://arxiv.org/html/2610.31608v1) · [Learning to Act Through Contact](https://arxiv.org/html/2510.03599)

复用 Configuration Bank 的 90°、0.75 m、横偏 0、FL 场景键，足序为 FL、FR、RL、RR。正常站立初态由当前 Mani 环境以种子 2026 生成，根位置约为 `(-0.866, -0.096, 0.324)` m，速度为零。场景的墙面摩擦系数为 0.65，地面为 1.0，物理步长为 2 ms，控制步长为 20 ms，原关节 PD 增益 Kp=40、Kd=1。沿用原生质量、机械限位、扭矩限制、接触求解参数及场景障碍几何。规划与物理均在 CPU 运行，视频以 Mesa llvmpipe 软件渲染。[此前构型复盘](GO2_BRACE_REWARD_AND_TRANSITION_REVIEW.md) · [独立 Mani 训练复盘](GO2_INDEPENDENT_MANI_FROM_SCRATCH.md)

## 2. 参数化构型与自由释放

[构型接口](../src/supermimic/push_elevator/contact_planning/configuration.py)接收四个世界系表面点、四个表面法向和四足有效位。对半径 r 的球足，由 IK 跟踪足心 `p + (r−δ)n`，承载点的名义压缩 δ 为 1 mm。基座采样覆盖 XYZ 与 RPY，关节角由现有解析 LegIK 求解，再以 MuJoCo FK 检查 2 mm 足端误差和 0.045 rad 关节裕量。禁止碰撞从原生接触对检验，头部与小腿对地面、墙面的最小净空为 3 mm。

[ForceSolver](../src/supermimic/push_elevator/dynamics.py)计算广义力残差 `b − Σ Jᵢᵀ fᵢ`，b 为偏置减被动力。前六维平衡自由基座合力与力矩，后十二维给出关节前馈。法向力单向，地面与墙面静态支撑最小法向力分别为 2 N 和 2.5 N。切向力用原有摩擦棱锥约束，预留 8% 摩擦余量。关节静态扭矩按额定上限的 90% 筛选。候选排序计入最大摩擦使用率、相对关节扭矩和净空。首轮全局采样 24 组足端点，再围绕物理表现最好的全局点局部细化四脚目标与基座姿态。15 组通过构型主要来自同一可行邻域。[构型生成](../src/supermimic/push_elevator/contact_planning/equilibrium.py)

每个候选将自由基座释放一次，保持期间只更新关节指令。显式方式在原生仿射 PD 执行器内合成 `Kp(q_ref−q) + Kd(q̇_ref−q̇) + τ_ff`，合力按原扭矩上限裁剪。等效方式发送 `q_des = clip(q_ref + (τ_ff + Kd q̇_ref)/Kp)`。静态试验的参考关节速度为零。

6 秒释放窗口的末段需连续 5 秒满足双前足入区且各 ≥2.5 N、两后足对地各 >0.1 N、切向滑速 <0.08 m/s、基座线速 <0.10 m/s、角速度 <0.45 rad/s，以及无违规碰撞和跌倒。违规碰撞在每个 2 ms 物理子步监测。

|项目|实测|
|---|---:|
|保存释放指标的候选|151|
|两种控制均通过末段 5 秒|15|
|通过候选末段稳定时间|5.06–5.76 s|
|通过候选关节扭矩峰值|14.65–16.35 N·m|
|通过候选的命令裁剪与扭矩饱和|均为 0|
|通过候选两种控制的关节轨迹最大差|1.29×10⁻¹⁴ rad|
|初筛因碰撞提前结束|56|
|主终点构型独立释放|5.48 s 稳定，末帧前足力 14.68 / 11.45 N|

主构型释放后，FL/FR/RL/RR 的末帧目标偏差为 7.8/7.2/13.0/13.7 cm。15 组通过构型的前足末帧偏差约 3.5–12.4 cm，后足约 9.9–17.9 cm。因此实测结论是**区域内支撑**，触点精度仍有明显欠缺。两种施加方式的数值等价在指令未裁剪时成立。连续执行期间，理论等效目标偶尔越过命令限位，显式方式仍由原驱动器裁剪扭矩。[候选、失败及两种施加方式的数据](../results/go2_contact_planning_v1/configurations/wall_candidates.json) · [独立释放逐步数据](../results/go2_contact_planning_v1/trajectories/wall_release.json.gz)

![已验证构型自由释放的斜视图](../results/go2_contact_planning_v1/figures/validated_hold_oblique.jpg)

## 3. 自动接触序列

[反向搜索](../src/supermimic/push_elevator/contact_planning/reverse_search.py)从自由释放验证过的四足终点出发，以宽度 3 的 Beam Search 展开逐腿事件。其余三脚位置和法向固定。前足可改变墙上高度或落地，两后足可重落。每条边重求起止构型、卸载构型和落脚前构型的基座、关节和接触力。搜索优先减少墙面接触数，也考虑接触点距离、关节变化、净空、摩擦与扭矩裕量。四足落地后，地面连接器以最长 14 cm 的单脚步长向 Reset 足位反推，并优先近水平基座姿态。

三相轨迹沿每段采样 27 帧，以原生 FK 查足端可达性和碰撞。主路线另外在每段摆动的 5 个进度点复核剩余支撑下的静力 QP，120/120 点可配平。正向闭环试验继续检查实际足端受力和姿态误差。[完整候选路径](../results/go2_contact_planning_v1/contact_sequences/plan.json) · [静力余量复核](../results/go2_contact_planning_v1/metrics/planned_support_audit.json)

下表列出主路径完整的变更点。其余三脚保持上一个接触目标。坐标单位为 m，墙面为 x=0。

|段|腿|世界系目标 XYZ|
|---:|---|---|
|1|机身调整|保持 Reset 足位的地面投影|
|2|FR|−0.710, −0.300, 0|
|3|RR|−1.098, −0.201, 0|
|4|FL|−0.579, +0.038, 0|
|5|RL|−0.986, +0.132, 0|
|6|FR|−0.572, −0.274, 0|
|7|RR|−0.958, −0.200, 0|
|8|RL|−0.846, +0.132, 0|
|9|FL|−0.439, +0.048, 0|
|10|FR|−0.435, −0.247, 0|
|11|RR|−0.818, −0.199, 0|
|12|RL|−0.706, +0.132, 0|
|13|FL|−0.300, +0.058, 0|
|14|FR|−0.297, −0.221, 0|
|15|RR|−0.678, −0.198, 0|
|16|RL|−0.566, +0.132, 0|
|17|FL|−0.160, +0.068, 0|
|18|RR|−0.538, −0.197, 0|
|19|RL|−0.426, +0.132, 0|
|20|RR|−0.398, −0.196, 0|
|21|FR|−0.160, −0.195, 0|
|22|FL|0, +0.068, +0.330|
|23|FR|0, −0.155, +0.618|
|24|FL|0, +0.068, +0.584|

![接触序列运动学预览](../results/go2_contact_planning_v1/figures/contact_sequence_preview.jpg)

## 4. 正向连续物理执行

[执行器](../src/supermimic/push_elevator/contact_planning/execution.py)从真实站立 Reset 连续积分。每段依次卸载、摆动和加载。摆动采用五次平滑进度和向自由空间的抬腿项，支撑足保留世界系目标，逐步 IK 求关节参考，摆动足使用实时基座姿态补偿。基座追踪误差转成线、角加速度，经 `M q̈ + b` 得到期望广义力，再用软基座平衡、硬摩擦与力矩约束的 QP 重算前馈。动态 QP 修正力矩变化限制为每步 4 N·m，关节参考变化限制为每步 0.15 rad。转阶段需其余三足承载，摆动脚距目标 4.5 cm 内并通过连续三控制步的实际受力判定。终止时记录碰撞对和受力。

|路线|物理设置数|代表轨迹|已完成段|结束原因|
|---|---:|---:|---:|---|
|FL 先接触 0.15 m|17|28.72 s|21/24|首足触壁后加载超时|
|FL 先接触 0.33 m|17|52.66 s|22/24|第二足卸载时头部碰墙|
|FR 先接触 0.33 m|12|52.54 s|22/24|第二足卸载时头部碰墙|
|双墙足高度差限 0.215 m|9|29.00 s|21/24|首足计划高 0.44 m，加载超时|
|FL 0.33 m，净空反馈 0.045 m|1|28.12 s|22/24|第二足摆动时头部碰墙|

主轨迹的 FL 连续承载 1.14 s，峰值 23.77 N。FR 墙面负载峰值为 0 N。第 23 段失效时 FL 已卸离墙面，RR 仍有约 96 N 地面承载。净空反馈对照推进到第 23 段摆动，终止帧只有 RR 明显承载约 137 N，头部净空为 −0.51 mm。计划摆动姿态的离散静力复核通过，实际轨迹却在卸载和重分配期间丢掉墙面支撑。当前关键问题是带实际力裕量与净空的全身载荷转移。每条连续试验只在起点设置一次仿真状态，未使用锁定、附加外力或状态重置。[主路线全部指标](../results/go2_contact_planning_v1/metrics/execution.json) · [其他路线试验](../results/go2_contact_planning_v1/metrics/route_comparison) · [最长连续执行轨迹](../results/go2_contact_planning_v1/trajectories/physical_execution.json.gz) · [净空反馈失败轨迹](../results/go2_contact_planning_v1/trajectories/guarded_second_swing.json.gz)

![第一只前足真实承载，斜视](../results/go2_contact_planning_v1/figures/execution_wall_contact_oblique.jpg)

![第 23 段连续执行碰墙失败，侧视](../results/go2_contact_planning_v1/figures/execution_end_side.jpg)

视频覆盖[连续执行侧视](../results/go2_contact_planning_v1/videos/execution_side.mp4)、[连续执行斜视](../results/go2_contact_planning_v1/videos/execution_oblique.mp4)和[独立释放保持](../results/go2_contact_planning_v1/videos/validated_hold.mp4)。连续执行视频从站立开始，到实际碰撞终止。拼图最后一格展示规划终点。

## 5. Contact Tracker 数据

事件和逐步轨迹均使用世界坐标。事件包含足端标识、表面点、指向自由空间的单位法向、目标有效位及秒制的起止时间和持续时间。数据接口无需 Mani 任务编号或固定坡度才能解读。

- [计划事件](../results/go2_contact_planning_v1/contact_sequences/planned_events.json)使用名义控制时间表，固定世界系目标点，无效位代表该脚正在脱离或摆动。
- [实测事件](../results/go2_contact_planning_v1/contact_sequences/executed_events.json)用 20 ms 实测接触力分段。各段首个有效帧的足底表面投影用作世界锚点，短暂失撑被记录。0.1 N 用于事件检测，Mani 有效承载依旧用 2.5 N。
- [逐步轨迹](../results/go2_contact_planning_v1/trajectories/physical_execution.json.gz)的 pose 含 XYZ、WXYZ 和 12 个关节角，velocity 含世界系线速、机身系角速和关节速度。其余记录包括足心、实际接触、按表面分解的世界系作用力、关节目标、前馈、滑移、饱和与碰撞。time_until_planned_contact_s 是在线名义剩余时间，observed_time_to_next_contact_s 是实测回填标签。下游可用 `Rᵀ(p_world − base_xyz)` 转到机身系，法向只作旋转。

## 6. 复现和 Viewer

在仓库根目录运行。数值计算使用 CPU 单线程；结果目录可单独指定。

```bash
conda activate go2_unilab
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

# 构型生成、主路线搜索、正向物理对照
python -m supermimic.push_elevator.contact_planning.cli run \
  --first-front FL --preferred-wall-height 0.33 --output /tmp/go2_contact_fl_033

# 复用已验证构型，搜索 FR-first 路线
python -m supermimic.push_elevator.contact_planning.cli plan \
  --wall-bank results/go2_contact_planning_v1/configurations/wall_candidates.json \
  --first-front FR --preferred-wall-height 0.32 --output /tmp/go2_contact_fr_032

# 可用 --goals /path/to/contact_sets.json，列表各项含 contact_positions/contact_normals
python -m supermimic.push_elevator.contact_planning.cli preview
python -m supermimic.push_elevator.contact_planning.cli view

# 有显示服务时，软件渲染保存的物理轨迹
LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa GALLIUM_DRIVER=llvmpipe \
  LP_NUM_THREADS=1 MUJOCO_GL=glfw \
  python -m supermimic.push_elevator.contact_planning.cli render
```

Space 暂停或继续，R 返回初始状态重新开始，左右键切换规划节点，N 单步，C/F 切换当前和未来目标，V 切换侧视、斜视和自由视角。蓝、橙、绿、紫依次对应 FL、FR、RL、RR。当前目标较亮，未来目标较淡，实际足端与当前目标之间有连线。所有标记仅写入绘制场景。Viewer 的物理模式实时运行仿真，离线视频渲染真实积分保存的帧。

## 7. 验证与人工审查

CPU 回归检查共 25 项通过，7 项跳过，覆盖配置生成、既有搭墙和 Mani 管线，以及新接触接口、Reset 单次放置和前馈等价性。原生 Viewer 已跑通预览与实时执行的短测，验证了切换与关闭。三段 H.264 视频和各阶段截图随仓库交付。

优先检查第 22 段结束到第 23 段的载荷转移。接触图的静态配平允许机器人在计划姿态下释放一脚，实际动作却会丢失墙面受力并造成后脚载荷集中。进一步验证宜把头部动态净空、已建立的前足负载和后脚受力裕量一起纳入边筛选。若下游需要厘米级的物理触点跟踪，还应加上逐足漂移验收。当前结果覆盖固定场景与一个正常 Reset 种子，可以用于读取、可视化和失败定位。训练设计留待人工检查本轮数据之后。
