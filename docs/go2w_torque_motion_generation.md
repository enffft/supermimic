# Go2W 高速运动生成与离线前馈力矩

## 工作区与数据来源

目标分支为 `experiment/go2w-motion-prior`。独立开发 worktree 位于 `/home/yifeiy/ws_go2_unilab/Uni-SuperMimic-torque-motion`，起点为 `90c6db87450c4e1a6e5a01dbbdd3006c045118b5`。原分支 worktree 有未提交改动，因此在分离 HEAD 中开发。交付提交可在该 worktree 运行 `git rev-parse HEAD` 获取。

本地首批 Motion Bank 由 `8d823e4374701a820d60419988cb58b4371d01f0` 生成。清单包含 101 条运动、30,401 帧、23 条 Qualified 和 78 条 Candidate，生成时间 18.31 s。历史报告另记载约 10 s 独立审计。新批量入口复用原 `Robot`、`synthesize`、解析 IK、接触规划、SE(2) 积分、Hermite 摆动与轮胎网格接触点。纯纵向滚动且腿部姿态固定时，批量入口用平移等变性复用零轮角的首轮 FK，最终仍以实际轮角逐帧计算轮胎网格和质心。固定运动清单继续使用原有路径。

| 文件 | 用途 |
|---|---|
| `tools/go2w_motion/dynamics.py` | MuJoCo 与 Pinocchio 动力学、显式名称映射、接触点 Jacobian |
| `tools/go2w_motion/contact_force.py` | 正则最小二乘、复用的 OSQP 和诊断 |
| `tools/go2w_motion/torque_annotator.py`、`torque_config.yaml` | 广义加速度、被动力、标签与质量指标 |
| `tools/go2w_motion/annotate.py` | 读取原 Motion Bank 并写出带力矩标签的 NPZ |
| `tools/go2w_motion/bulk_generate.py`、`bulk_config.yaml` | 分层命令采样、短轨迹、分片保存 |
| `tools/go2w_motion/generate.py` | 批量入口所用的纯滚动几何快速路径 |
| `tools/go2w_motion/benchmark.py`、`plot_torque.py` | CPU 基准与静态图 |
| `tests/tools/test_go2w_torque.py` | 数学、模型、采样与本地数据回归 |
| `docs/validation/go2w_torque/benchmark.json` | 两个后端的原始小批基准摘要 |

## 动力学模型和坐标约定

`flat.xml` 是权威模型。与 `terrain_robot.xml` 的文本差异只有平面地板。模型总质量为 19.126408 kg，`nv=22`。从模型按名称读取 12 个腿关节、4 个轮关节、浮动基座及其单位齿比电机。输出顺序为 FL、FR、RL、RR，每条腿依次 hip、thigh、calf，最后保存同序轮子。腿电机力矩界限来自 MJCF 的 23.7/23.7/45.43 Nm，轮电机为 15 Nm。

MuJoCo 3.11.0 使用 `mj_kinematics`、`mj_comPos`、`mj_comVel`、`mj_rne` 和 `mj_jac`。测试用质量矩阵乘积确认原生 `mj_rne` 不含 armature，之后显式加入 `dof_armature * qacc`。MuJoCo 自由关节使用世界线速度及机身局部角速度。输出的广义基座需求将局部力矩转回世界系，力矩参考点为基座原点。

Pinocchio 4.1.0 直接加载同一 MJCF。名称映射验证自由关节、16 个单自由度关节、四个轮体、总质量和 armature。Pinocchio RNEA 已包含加载的 armature。MuJoCo 的 wxyz 写入 Pinocchio 时重排为 xyzw，连续关节根据各关节的 `nq` 选择单角度或 cos/sin。Pinocchio 的浮动基座采用局部线、角速度。局部线加速度分量为 `R.T @ a_world - cross(omega_local, v_local)`，局部角加速度为 `R.T @ alpha_world`。两种后端统一返回世界系的基座力与力矩及逻辑关节需求。

接触 Jacobian 使用 NPZ 中的实际轮胎接触点。Pinocchio 将轮体 Jacobian 平移至接触点，MuJoCo 直接调用对应轮体的点 Jacobian。四个接触点的 Jacobian 都包含轮轴自由度。材料点速度由 `J @ v` 求得，复合运动与原运动学滚动及侧向残差的各轴 RMS 差异约为 0.011、0.019 mm/s。

线、角和关节加速度对各自的速度做二阶差分。短轨迹先生成含两侧各 0.40 s 上下文的运动，在截取前计算这些导数。导出中包括当时摆动相位、起止命令及上下文长度。力矩计算保留原浮点导数和切换尖峰。

## 接触力和前馈力矩

被动力按 MJCF damping 和 frictionloss 求取。名义摩擦损耗使用 `-frictionloss * tanh(qd / 0.02)`，静止处取零。它近似动摩擦并平滑经过零速。模型的滚动和扭转接触力矩本次不加入点接触 QP。

设 `b = RNEA + armature`，其中 Pinocchio 路径的 armature 由后端提供。设 `d = b - passive`、`A = Jc_base.T`、`L = 0.4 m`。求解变量 `x = f / (mg)`。目标函数为

```text
scale = diag(1, 1, 1, 1/L, 1/L, 1/L)
min_x  ||scale (A x - d_base / mg)||²
       + 0.0001 ||x||² + 0.001 ||x - x_prev||²
```

对各轮施加 `fz >= 0` 以及四个 `±fx ±fy <= μ fz` 不等式。这个内接摩擦金字塔保证二维切向合力不超过 `μ fz`。默认 `μ=0.8`，取轮胎与地板 MJCF 滑动系数的较小者。摆动轮三分量固定为零。传到 16 个电机的力矩通过 `d_joint - Jc_joint.T f` 约束在各电机区间。

Fast Path 用 Cholesky 求活动接触子矩阵，逐项校验约束。未通过时在单一 OSQP 实例更新固定 CSC 结构和上下界，复用前帧接触力。接触切换清理对偶 warm start，关闭的轮清空原先接触力，每条轨迹重置。QP 失败后尝试放宽电机约束并保存原始超限值。若再次失败，保存投影到摩擦金字塔的直接解并标记失败。双接触支撑中剩余力矩由软残差报告。

```text
dynamics_residual = d_base - Jc_base.T @ f
tau_ff = d_joint - Jc_joint.T @ f
```

`torque_valid` 使用归一化基座残差 0.15、力矩越限 0.01 Nm、摩擦与接触高度等检查。侧滑超过 0.05 m/s 时，额外检查切向力是否沿明显滑移方向做正功。保留所有原始前馈力矩、超限量、残差、求解状态和有效掩码。

## 批量数据格式及后续接口

现有 Motion Bank 的标注入口保留原始每条 NPZ 的全部运动字段。批量入口按配置比例在速度范围内分层采样，覆盖静止、纵向滚动、左右侧移、正负转向、两轴和三轴耦合、加速、减速、运动切换。运动时长 0.8–2.0 秒。配置支持调整近零速度的采样密度、两种步态比例和分片大小。生成过程保留基本的 IK、关节连续性、速度、接触高度检查，并对固定间隔的代表样本执行逐帧 FK 和碰撞审计。

批量输出使用未压缩的 NPZ 分片。各分片的 `offsets` 和 `lengths` 定义轨迹边界。每个 motion 清单项记录分片位置。逐帧字段可按 `offsets[i]:offsets[i+1]` 取用，`command_nominal` 按轨迹索引取用。计算为 float64，批量落盘为 float32。清单保存模型、轮胎、配置哈希及代码版本、后端、关节和轮子顺序、命令与耗时记录。

| 字段 | 形状与含义 |
|---|---|
| `base_lin_acc`、`base_ang_acc` | 各 T×3，世界系 |
| `leg_qdd`、`wheel_qdd` | T×12、T×4 |
| `contact_force` | T×4×3，世界系 N |
| `joint_torque`、`torque_leg_ff`、`torque_wheel_ff` | T×16、T×12、T×4，单位 Nm |
| `dynamics_residual`、`dynamics_residual_normalized` | T×6、T。六维前三项为世界系 N，后三项为绕基座原点的世界系 Nm |
| `torque_limit_violation`、`friction_violation` | T×16、T×4 |
| `solver_status`、`solver_iterations`、`torque_valid` | 各 T。附带求解原始、对偶残差及材料点速度和侧滑冲突诊断 |

清单使用 `validation_level=offline_inverse_dynamics` 和 `physics_validated=false`。将来可在单一轨迹内部滑动 3 帧窗口，默认 stride 1，因果窗口取末帧的同帧力矩作为监督。按完整轨迹或命令族划分训练与验证集。原始轮角、逐帧指令和实际参考速度保留。后续 TVAE 可学习经过掩码筛选的 3 帧状态到 16-D latent，由 Torque Decoder 回归 16-D 前馈力矩。反馈项在腿侧使用位置 PD、轮侧使用速度反馈。

## CPU 结果

使用独立 CPU Python 环境、单 worker、单数值线程、`nice -n 19` 与 `ionice -c 3`。定量试验共处理 32 条轨迹样本，累计约 6,215 标注帧，总数值测试和绘图进程墙钟时间低于 15 s。pytest 最终 4 项通过。

- 静止总垂直力约 187.63 N，水平合力小于 0.02 N。各轮的静止前馈绝对值低于 0.15 Nm。
- 原 Motion Bank 的 0.30 m/s 前进和 −0.20 m/s 后退验证了轮速、加速和减速接触力符号。
- ±0.10 m/s 侧移与 ±0.30 rad/s 偏航的摆动轮力严格为零，镜像力矩 RMS 分别为 0.104 和 0.097 Nm。各选中原始轨迹的有效率均高于 80%。
- 三轴复合运动的归一化残差 P95 为 0.0669。MuJoCo 与 Pinocchio 在静止、纵向加速和带滚转及偏航的三组状态上测试通过。复合状态 RNEA 最大差约 1.14e−13，接触 Jacobian 最大差约 2.22e−16。轮心与 CoM 通过 1e−10 m 比较。固定轮胎材料点的数值微分通过 1e−7 m/s 比较。
- 同一静止帧的 Fast Path 和 QP 解相差小于 0.015 N。人为不可行的电机约束触发放宽状态并保留超限信息。
- 800 帧基准所有运动的最高残差 P95 为 0.0962，本批次 100% 有效。最高数值越限约 0.0002 Nm，低于标注容差。接触切换的最大单步力矩变化约 20.9 Nm，反映支撑集合切换和运动学加速度。更广泛命令覆盖下的有效率仍需生产前抽样确认。 [原始基准和分轨迹指标](validation/go2w_torque/benchmark.json)

### 吞吐与瓶颈

同一随机种子 42、8 条和 800 帧。按纯标注效率采用 MuJoCo 作为 `auto` 默认。两次运行的端到端计时还包括独立运行的运动学生成，主机在并行执行另一项训练。

| 指标 | MuJoCo | Pinocchio |
|---|---:|---:|
| 运动学生成 s | 0.428 | 0.324 |
| 加速度 s | 0.0031 | 0.0025 |
| 位姿准备与 RNEA s | 0.0263 | 0.0325 |
| Jacobian s | 0.0156 | 0.0592 |
| Fast Path 及约束拼装 s | 0.0826 | 0.0636 |
| OSQP s | 0.0104 | 0.0084 |
| 分片 I/O s | 0.0018 | 0.0018 |
| 端到端 s | 0.605 | 0.520 |
| 标注帧/s | 5,308 | 4,542 |
| 端到端帧/s | 1,323 | 1,540 |
| Fast Path / QP | 95.38% / 4.63% | 95.38% / 4.63% |
| QP 失败率 | 0% | 0% |
| 单帧标注中位数 / P95 ms | 0.132 / 0.291 | 0.186 / 0.336 |
| 峰值 RSS MiB | 106.3 | 155.6 |

复合运动 cProfile 的 100 个输出帧运行约 106 ms。合成用时约 69 ms，两遍 FK 与网格几何约 52 ms，其中轮胎网格接触点约 43 ms。接触规划约 10 ms，IK 与目标构建约 5 ms。独立碰撞审计在 800 帧的总计时中约 22 ms。批量存储写入未压缩 NPZ。独立旧入口的逐条压缩写入未在同一基准中计量。后续若需提高端到端吞吐，可优先将轮胎网格极值查询按帧向量化，并与现有 MuJoCo 网格检查对照。

### 生产规模估算

按平均每条 71 帧、885 B/帧，线性外推 MuJoCo 小批基准。大文件写盘波动、命令分布变化和清单最多会带来额外开销。

| 条数 | 运动学生成 | 标注 | 分片写盘 | 总计 | 分片体积 |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 38 s | 13 s | 0.2 s | 54 s | 0.06 GiB |
| 10,000 | 6.3 min | 2.2 min | 1.6 s | 8.9 min | 0.59 GiB |
| 50,000 | 31.7 min | 11.1 min | 7.8 s | 44.7 min | 2.93 GiB |
| 180,000 | 114 min | 40 min | 28 s | 161 min | 10.53 GiB |

## 运行命令

独立环境已建立于 `/home/yifeiy/ws_go2_unilab/.go2w-torque-cpu`。重建它需要在独立 venv 安装 `mujoco>=3.11,<3.12 pyyaml osqp>=1,<2 matplotlib pytest`，Pinocchio 可另装 `pin`。本机 Pinocchio wheel 需在调用的进程中增加 `LD_LIBRARY_PATH=/home/yifeiy/ws_go2_unilab/.go2w-torque-cpu/lib/python3.12/site-packages/cmeel.prefix/lib`，以优先加载 Python 3.12 版本的 Boost。MuJoCo 入口可直接运行。

```bash
cd ~/ws_go2_unilab/Uni-SuperMimic-torque-motion
source ../.go2w-torque-cpu/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

out="$(mktemp -d /tmp/go2w-torque.XXXXXX)"
nice -n 19 ionice -c 3 python -m tools.go2w_motion.annotate \
  --input-dir ../Uni-SuperMimic-motion-prior/data/go2w_motion_bank \
  --output-dir "$out/annotated" --backend auto --workers 1 --max-clips 12

nice -n 19 ionice -c 3 python -m tools.go2w_motion.benchmark \
  --backend auto --workers 1 --frames 800 --clips 8 --seed 42 \
  --output-dir "$out/pilot" --report "$out/benchmark.json"

nice -n 19 ionice -c 3 python -m tools.go2w_motion.plot_torque \
  --dataset "$out/pilot" --motion motion_0000002 --output "$out/lateral.png"

GO2W_TEST_MOTION_BANK="$PWD/../Uni-SuperMimic-motion-prior/data/go2w_motion_bank" \
  nice -n 19 ionice -c 3 python -m pytest -q tests/tools/test_go2w_torque.py
```

正式生成命令预留给用户后续独立启动。

```bash
nice -n 19 ionice -c 3 python -m tools.go2w_motion.bulk_generate \
  --output-dir data/go2w_torque_training --backend auto --workers 1 \
  --config tools/go2w_motion/bulk_config.yaml --clips 180000 --seed 42
```

本次 PNG 展示保存于 `/tmp/go2w-torque-pilot.ylEYbj`，含 `standing.png`、`rolling.png`、`lateral.png`、`yaw.png`。旧 viewer 可查看标注后按条保存的原 Motion Bank。分片力矩图使用 `plot_torque`。

## 训练进程对照与测试边界

| 检查 | 开始 | 完成前 |
|---|---|---|
| 训练 | PID 281794，进程存活 | 同一 PID，进程存活并继续写指标 |
| 训练 worktree | `/home/yifeiy/ws_supermimic_sugarv2`，`feat/sugarv2-m1-student`，`cc4d928a` | 同一 worktree |
| 训练 Python | `/home/yifeiy/miniconda3/envs/go2_unilab/bin/python3.12` | 同一解释器 |
| 训练进程 CPU / RSS | 约 522% / 5.27 GiB | 约 526% / 5.28 GiB |
| 主机可用内存 | 约 5.5 GiB | 约 5.4 GiB |
| GPU 总占用 | 1193 MiB | 1203 MiB |

训练原日志在开发开始附近的窗口和数值测试附近窗口，采样速度中位数约 19,536 和 18,953 steps/s，约有 3% 波动。两段窗口的任务状态不同，仅用于观察，不能据此归因。开发独立于训练环境，无 CUDA 初始化、无进程信号。未跑整库数值回归、并行 worker、大规模生产或闭环仿真验证。当前验证范围受本次轨迹、帧数与训练保护预算约束。
