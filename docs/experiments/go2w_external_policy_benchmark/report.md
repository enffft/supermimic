# Go2W 公开 PPO 对标与实际轮速观测

## 轮速接口

Unitree SDK2 的 Go2W C++ 与 Python 站立示例均订阅 `rt/lowstate`。两种 SDK 的 `LowState.motor_state` 含 20 个槽位，`MotorState` 暴露 `q`、`dq`、`q_raw`、`dq_raw`、`mode`、`lost` 和温度。Go2W 专用 Python 示例的 `LegID` 给出下表索引。 [C++ Go2W 示例](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/example/go2w/go2w_stand_example.cpp) · [C++ LowState](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/include/unitree/idl/go2/LowState_.hpp) · [C++ MotorState](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/include/unitree/idl/go2/MotorState_.hpp) · [Python Go2W 示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/example/go2w/low_level/go2w_stand_example.py) · [官方索引](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/example/go2w/low_level/unitree_legged_const.py)

| 物理轮 | SDK index | SDK 字段 | MuJoCo 关节名 | WM 索引（零基） | 静态方向模型 | 单位 |
|---|---:|---|---|---:|---|---|
| FL | 13 | `motor_state[13].dq` | `FL_wheel_joint` | 34 | +1，目标固件待实测 | rad/s |
| FR | 12 | `motor_state[12].dq` | `FR_wheel_joint` | 35 | +1，目标固件待实测 | rad/s |
| RL | 15 | `motor_state[15].dq` | `RL_wheel_joint` | 36 | +1，目标固件待实测 | rad/s |
| RR | 14 | `motor_state[14].dq` | `RR_wheel_joint` | 37 | +1，目标固件待实测 | rad/s |

官方 Go2W URDF 用 `*_foot_joint` 表示轮关节，四个轴均为局部 +Y，轮关节原点无旋转。当前 MuJoCo 的 `*_wheel_joint` 采用相同轴向。名义站姿下四轮正转对应向 +X 滚动。Unitree 官方 MuJoCo SDK bridge 直接将模型的 `jointvel` 写入 `dq`，采用关节侧 rad/s，比例为 1。RL SAR 的 Go2W 实机路径也按 SDK 顺序直接消费 `q/dq`，配置使用恒等映射。本地读取工具保留原始数值，目标固件上仍需以轮周角位移和时间验证四轮各自的符号及比例。 [官方 URDF](https://github.com/unitreerobotics/unitree_ros/blob/42af0795621533717003885bdcbe1c88266a1ce4/robots/go2w_description/urdf/go2w_description.urdf) · [官方仿真 SDK bridge](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/simulate/src/unitree_sdk2_bridge.h) · [RL SAR Go2W 配置](https://github.com/fan-ziqi/rl_sar/blob/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2w/base.yaml)

`tick` 在 IDL 中为 `uint32`。官方模拟器将其写成四舍五入的仿真毫秒。Go2W C++ 示例中的 2,000 μs 是示例的命令线程周期，无法据此确定目标固件的 LowState 发布率、轮控采样率或 tick 时钟。工具以本机 monotonic 到达时间估计接收频率与陈旧间隔，另存 tick 增量和四轮 `mode/lost` 原值。只有显式提供已核实的 tick 步长时，工具才估算缺帧。

**部署状态为 pending。** 本机 `enp4s0` 无链路。Python 官方 SDK 与 Cyclone DDS 0.10.2 在隔离目录构建，已验证 loopback 订阅初始化、空采样统计与退出行为。目标固件的四轮实际更新、符号、轴侧比例、状态位语义及时间对齐仍待实机只读采样。

## 外部策略审计

- `uw_rl_mjlab` 在核查时的远端 HEAD 为 `94636af2718b60d6d4202e2655b4fd1533a6df8c`。GitHub Releases 为空。固定提交的 `logs/go2w/go2w_good/policy.onnx` 是该树中唯一的 Go2W 模型。文件最早随 `b0245401bbab8e94148e61678f813935d56e3b63` 发布，提交说明标注 Go2W 全地形。训练迭代、命令课程走到哪一阶段、训练日志和独立平地权重未见于公开产物。 [仓库](https://github.com/uwvwko-zzz/uw_rl_mjlab/tree/94636af2718b60d6d4202e2655b4fd1533a6df8c) · [发布提交](https://github.com/uwvwko-zzz/uw_rl_mjlab/commit/b0245401bbab8e94148e61678f813935d56e3b63) · [ONNX 下载](https://raw.githubusercontent.com/uwvwko-zzz/uw_rl_mjlab/94636af2718b60d6d4202e2655b4fd1533a6df8c/logs/go2w/go2w_good/policy.onnx)
- ONNX 文件 1,234,809 字节，Git blob 为 `c991452a6a9188d376f62d93cf167efb1e13f6cf`，SHA256 为 `01d5d2220a2533c1f4acce0c80d5998e7d76ef56b75113ac6c6a17d41a15232d`。ONNX 提供 float32 静态 `obs[1,275] → actions[1,16]`，内置逐列减均值、除标准差。Actor 是 `275 → 512 → 256 → 128 → 16` 的 ELU MLP，输出线性，图中无观测裁剪或输出 Tanh。 [PPO 配置](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/config/go2w/rl_cfg.py)

| Actor 输入 term | 单帧维数 | 推理语义 |
|---|---:|---|
| 机身角速度 | 3 | 与 base 对齐的 IMU gyro，rad/s，乘 1 |
| 投影重力 | 3 | 世界 `[0,0,-1]` 经 base 四元数逆旋转 |
| 命令 | 3 | `vx, vy, wz`，含历史，乘 1 |
| 相位 | 2 | 周期 0.6 s 的 sin/cos，命令范数小于 0.1 时两项为零 |
| 腿位置 | 12 | SDK 腿序 FR、FL、RR、RL，每腿 hip、thigh、calf，减去名义站姿 |
| 腿速度 | 12 | 同腿序，rad/s，乘 1 |
| 轮速 | 4 | FR、FL、RR、RL 的实际关节 qvel，rad/s，乘 1 |
| 上一动作 | 16 | 原始 ONNX 输出，保留裁剪前轮动作 |

55D × 5，按 term 分组，每组旧帧到新帧。Reset 清空相位计数和上一动作，5 个历史槽从该回合第一帧回填。部署侧按模型内 normalizer 做一次标准化。作者原生程序对非有限输入和输出报错。训练环境可加本体观测噪声，原生实测和共同物理评测都采用无噪声推理。 [作者播放器](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/sim2sim/go2w/player.py) · [地形与命令配置](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/tasks/velocity/config/go2w/env_cfgs.py)

输出先为 FL、FR、RL、RR 各三腿关节，再为同一腿序的四轮。ONNX 的 `joint_names` 元数据描述的是机器人关节枚举，轮关节在表中交错，执行顺序由作者播放器和两个 Action term 的分段共同确定。腿目标为默认站姿加 `0.5 × action`，默认左髋 −0.1 rad、右髋 +0.1 rad，thigh/calf 为 +0.9/−1.8 rad。作者播放器对腿目标不加动作裁剪，轮目标为 `clip(35 × action, −35, 35)` rad/s。共同环境由适配器按目标关节名称解码物理目标，再逆变换共同 Action term 的缩放和零点。12 腿的共同缩放依 hip/thigh/calf 为 0.25/0.6/0.8，各策略始终通过同一个物理执行器。

两份原始机器人 XML 的 SHA256 均为 `1f716c56506b78da63e367a00d13c851bb735520e35856a7c2a1b2f10b8f4dd3`。质量、主惯量、关节限位和碰撞几何来自同一 XML。编译模型总重 19.1264 kg，base 质量 6.921 kg，base 主惯量为 0.107027、0.098077、0.024453 kg·m²。轮碰撞半径 0.086 m，作者的轮滚动奖励使用 0.09 m。原生和共同执行器的基础参数相符，腿部 hip/thigh/calf 的 Kp 为 20/20/40、Kd 为 1/1/2、力矩限 23.5/23.5/45 N·m。轮为 `kv=2` 的速度执行器，目标限 ±35 rad/s、力矩限 ±45 N·m。共同场景使用 elliptic cone、`impratio=10`、轮面摩擦参数 0.8/0.02/0.001，且禁用前雷达壳两个碰撞体。作者 standalone 采用 pyramidal cone、`impratio=1`、原生碰撞掩码及地形。两边均为 0.005 s 物理步、4 倍 decimation、50 Hz 控制。 [作者 MJCF](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/src/assets/robots/unitree_go2w/xmls/go2w.xml)

### 作者原生物理结果

启动后第 2–10 秒取均值，20 cm 楼梯跑 26 秒，速度采用由 free joint 计算的同一机器人 base 坐标。使用原装 `Player.step`，记录观测及未裁剪动作并逐步检查 term 历史滚动和首帧回填。

| 工况命令 | 实测 vx | 实测 vy | 实测 wz | 观察 |
|---|---:|---:|---:|---|
| 0, 0, 0 | +0.033 | +0.001 | +0.029 | 10 s XY 位移约 0.36 m |
| 0.30, 0, 0 | +0.325 | −0.000 | +0.030 | 前进稳定，仍有小幅偏航 |
| −0.20, 0, 0 | −0.147 | +0.001 | +0.028 | 后退速度偏低 |
| 0, 0.20, 0 | +0.064 | +0.149 | +0.041 | 有明确侧移及纵向串扰 |
| 0, 0, 0.50 | +0.057 | +0.008 | +0.491 | 能转动，伴有横纵位移 |
| 0.50, 0, 0，20 cm 楼梯 | +0.449 | +0.016 | −0.001 | 四轮越过 x=9 m 用时 23.32 s，检测到最高约 1.6 m 接触面 |

楼梯场景是作者 `all_terrain` 的 8 级上行、平台和 8 级下行区域，0.30 m 踏步，5 cm 高度场采样。这套通过时间采用作者场景的轮位离开判据，共同环境使用下文的严格通过判据。 [作者地图](https://github.com/uwvwko-zzz/uw_rl_mjlab/blob/94636af2718b60d6d4202e2655b4fd1533a6df8c/sim2sim/go2w/maps.py)

## 共同物理环境

冻结工作树 HEAD 为 `4fa963d53ed19b8b67cc6ba279095e81266464af`，分支 `experiment/go2w-reference-reproduction`，开工时与 `user` 远端同名分支一致。工作目录为 `ws_go2_unilab/supermimic-go2w-reference-reproduction`，参考原始仓库为同级 `go2w-supermimic-reference`，物化源码固定在 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。三个自有 checkpoint 权重、历史 manifest 和历史原始轨迹均登记 SHA256。GPU 为 RTX 4070 SUPER 12 GiB，CPU 为 i5-14600KF，主存约 15 GiB，开工时可用磁盘约 126 GiB。开工时已有 M1 训练进程运行，未对该进程执行操作。共同评测沿用已有 Python 3.12 环境和 Torch 2.11.0+cu126、MJLab 1.6.1、MuJoCo 与 MuJoCo Warp 3.11.0、Warp 1.16.0、ONNX Runtime 1.31.1。

| 策略 | 自有训练源码提交 | checkpoint 文件 | SHA256 |
|---|---|---|---|
| Ours-130k | `dbaa1793900bec1b28bb51238a4be22f13d7b1cb` | `structured_precision_joint_20261216T053000_seed0/model_31600.pt` | `85d7b21126798240739b88a854e013ee2bd9f450024380fb85a2da7c5a92dc9d` |
| Ours-145k | `6572f489085a6dfdfb1c65acc29efc4aaede7112` | `omni_precision_joint_20261216_seed0/model_46900.pt` | `5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5` |
| Ours-150k | `6572f489085a6dfdfb1c65acc29efc4aaede7112` | `omni_precision_joint_20261216_seed0/model_51900.pt` | `c798c7c8a4ee20c9851e16543ea65474ecce98e386b782e416d32a9097241f4d` |

自有权重是本地 PyTorch 训练 checkpoint，Actor 为 `245 → 256 → 128 → 64 → 16`，含输入 RunningNorm、ELU 和末端 Tanh，训练任务为结构化 WM + BPTT 的 V8 盲全向速度控制。对标复用 150k 历史工况、seed 2026、terrain seed 0 和固定控制周期。在每个 batch 检查四个策略共享完全同值的初始 qpos/qvel。固定命令批次共享时间表。历史空间启停批次共享支撑触发条件，实际触发时刻可因策略轨迹而异，另存 fallback 标记。所有能力指标均基于真实仿真 step。

作者公开配置初始范围为 vx [−0.3, 0.8]、vy [−0.2, 0.2]、wz [−0.8, 0.8]，课程末段为 [−0.8, 1.5]、[−0.6, 0.6]、[−1.0, 1.0]。逐工况标记是否超出这两个配置范围。公开权重训练时实际采样分布仍不可核实。主要平地汇总沿用 23 个历史条件，并分别计入各轴的单轴试验。

### 能力汇总

共保存 113 个套件工况的 452 条配对 rollout。表中平地 RMSE 只汇总历史 23 条精度矩阵里的对应单轴条件，坡面与碎石列出 0.30 m/s 前进工况的纵向 RMSE。低速栏为 30 s 测试的末段实测速度除以命令速度。通过时间依据共同环境的严格通过定义。

| 能力 | External-Go2W | Ours-130k | Ours-145k | Ours-150k |
|---|---:|---:|---:|---:|
| 平地纵向 RMSE（m/s） | 0.0729 | 0.0046 | 0.0033 | 0.0035 |
| 平地侧向 RMSE（m/s） | 0.0583 | 0.0154 | 0.0121 | 0.0123 |
| 平地旋转 RMSE（rad/s） | 0.0582 | 0.0383 | 0.0336 | 0.0373 |
| 极低速侧移 +0.02 / +0.05 m/s 的增益 | 0.01 / 0.00 | 0.00 / 0.73 | −0.01 / 0.90 | 0.00 / 0.83 |
| 极低速旋转 +0.05 / +0.10 rad/s 的增益 | 0.11 / 0.40 | 0.07 / 0.29 | 0.03 / 0.01 | 0.02 / 0.06 |
| 平地三轴稳定停车 | 0/3 | 3/3 | 3/3 | 3/3 |
| 8 cm 碎石，纵向 RMSE（m/s） | 0.077 | 0.075 | 0.055 | 0.053 |
| 7.8° 上坡，纵向 RMSE（m/s） | 0.065 | 0.033 | 0.031 | 0.030 |
| 20 cm 上楼，0.10 / 0.30 m/s | 停滞 / 7.64 s | 27.72 / 9.30 s | 29.46 / 9.98 s | 28.42 / 9.12 s |
| 25 cm 上楼，0.30 m/s | 超时 | 10.30 s | 10.94 s | 10.54 s |
| 30 cm 双平台，0.30 m/s | FR 小腿碰撞 | 17.74 s | FL 小腿碰撞 | FL 小腿碰撞 |

平地三个自有 checkpoint 和外部公开策略在 +1.0 m/s 均于 6.46–6.56 s 到达共同场景的退出边界，此前无跌倒或严重碰撞。统一截取 2.00–6.46 s，实测纵向均值按表中策略顺序为 1.017、1.031、1.017、1.021 m/s。这四条轨迹保留为提前截断，未进入 10 s 稳态评分。混合测试复用已有 `forward_lateral`、`forward_yaw`、`lateral_yaw`，并补了三轴同给的例子，按随目标 yaw 旋转的 SE(2) 轨迹积分。

逐条件与原生数据入口。 [共同试验 CSV](data/common_trials.csv) · [逐相响应 CSV](data/phase_response.csv) · [原生试验 CSV](data/native_trials.csv) · [评测 manifest 与轨迹 SHA256](data/evaluation_manifest.json)

代表工况图。 [三轴速度](figures/velocity.png) · [极低速累计位姿](figures/low_speed_pose.png) · [启停](figures/start_stop.png) · [越障通过时间](figures/terrain_passage.png) · [30 cm 平台关键轨迹](figures/platform_30cm.png) · [四轮高度](figures/platform_wheel_heights.png)

### 低速与停车

- 30 s 的正向 0.02 m/s 侧移，四个策略的末段增益均接近零。正向 0.05 m/s 侧移中，外部策略的末段增益接近零，130k、145k、150k 分别约为 0.73、0.90、0.83。负向同速自有策略的增益约为 1.03、1.11、1.08，存在方向不对称。
- 30 s 的正向 0.05 rad/s 旋转中，外部及三份自有权重的末段增益约为 0.11、0.07、0.03、0.02。外部负向同速约为 0.02，130k 约为 0.59，145k 和 150k 约为 0.01、0.13。死区既见于 PPO，也见于当前三份自有策略。
- 低速滞回诊断的低速段均为 22 s。先给 0.20 m/s 侧移或 0.30 rad/s 旋转再降速，外部和三份自有策略末 1 s 的侧向速度仍约为 −0.002 至 +0.001 m/s，旋转约为 +0.001 至 +0.006 rad/s。个别样本在切换瞬间满足响应阈值，持续阶段仍接近静止。纵向 0.02 m/s 是区别明显的对照，150k 两种进入方式的末段均约为 0.022 m/s，外部分别为 0.058、0.076 m/s。
- 平地三轴停车以平面速度低于 0.02 m/s、角速度低于 0.05 rad/s 且持续 0.30 s 为准。三份自有策略 9/9 达标，外部 0/3。停车后的 5 s 平面位移，外部约 0.20–0.37 m，自有约 0.007–0.041 m。启动和重启以命令方向达到 80% 且维持 0.30 s 为准。带方向的过冲、停车姿态、重启及响应分类见逐相数据。

### 越障与支撑

- 以 0.30 m/s 指令上 12/16/20 cm 楼梯，外部策略分别用 6.78、7.66、7.64 s 通过，比三份自有策略快。20 cm 工况的外部纵向 RMSE 为 0.169 m/s，三个自有策略为 0.053–0.054 m/s。下 20 cm 时外部在前进约 1.36 m 后严重碰撞，自有策略均通过。
- 20 cm 楼梯上行 0.05 m/s 时四个策略均停滞。0.10 m/s 时三份自有权重均通过 20 cm 和 25 cm 上行，外部停在约 0.74 m 进度。25 cm 下行 0.10 m/s 只有 150k 严格通过。提高至 0.30 m/s 后三份自有策略均通过 25 cm 上下行，外部上行进度不足、下行严重碰撞。
- 30 cm 双平台的严格通过要求每个平台分别记录四个轮子的顶面接触、后轮驶离后的落轮，以及到达末端。两次配对试验都只有 130k 完成，耗时 17.74–18.12 s。最终套件里，145k 和 150k 各在根部 X≈2.07 m 处出现 FL 小腿严重接触，分别约 565 N 和 716 N，终止俯仰角分别 −31.3° 和 −30.3°。外部约在 X=1.17 m 出现 FR 小腿碰撞（139 N），终止俯仰 +14.9°，第一平台只记录到前轮顶面接触。出发条件在每个批次内一致，独立物化该工况时接触轨迹与完成时间有小幅差异，最终判定一致。
- 上坡及 8 cm 碎石的停车表现仍有改进空间。恢复历史 8 cm 碎石中段起步后，四个策略均达到停车条件，外部用时 1.08 s，自有为 0.24–0.30 s。manifest 保留首次入口起步的轨迹及中段重跑的替换记录。7.8° 坡下行及坡上侧移停车工况中四个策略均未达到稳定停车条件。记录的轮接触、高度、实际轮速和机身轨迹可定位支撑变化。直接的轮地切向滑移率未测量。

外部原生的 20 cm 上下行结果与共同环境结果同时成立。作者原生楼梯的 5 cm 网格边缘、坡角和几何尺度、前端碰撞掩码，以及共同环境的严重接触终止和通过判据都会影响响应。本次可定位差异与策略行为，无法单独识别实际轮速、网络宽度、奖励或训练算法的贡献。下一阶段时序模型值得重点测量低速侧移／旋转的持续响应和越障下落阶段的腿轮支撑切换，并用同策略、同控制协议的消融分辨贡献。

## 实际轮速接入

V8 训练用 `--actor-observe-wheel-velocity` 启用。既有配置默认关闭，旧权重按第一层和历史长度识别。新 checkpoint 记录 term、维度、轮速顺序、缩放和待部署验证状态。元数据与权重形状冲突时会报错。共同评测可同时加载两种 Actor，旧 Actor 从共享观测中按显式 term 映射取列，保留原有输入顺序。Play 及两种物理 Evaluate 后端依据 checkpoint 选择结构。导出 ONNX 内置原 normalizer 和 Tanh，并记录观测 schema 与动作名称。

| Term | 单帧维数 | 旧 245D 历史列 | 新 265D 历史列 |
|---|---:|---|---|
| 机身角速度 | 3 | 0–14 | 0–14 |
| 投影重力 | 3 | 15–29 | 15–29 |
| 名义站姿相对腿位置 | 12 | 30–89 | 30–89 |
| 腿关节速度 ×0.05 | 12 | 90–149 | 90–149 |
| 实际轮关节速度 ×0.05 | 4 | — | 150–169 |
| 上次环境动作 | 16 | 150–229 | 170–249 |
| 命令 vx、vy、wz | 3 | 230–244 | 250–264 |

每个 term 内 5 帧从旧到新，回合第一帧回填。真实路径按命名关节读取 MuJoCo qvel，Actor 与 Replay 按 FL、FR、RL、RR 排列。想象中每步读取现有结构化 WM 预测的下一状态 `state[:,34:38]`，以同一系数更新历史。左右镜像对每一帧交换 FL↔FR、RL↔RR，保持轮速符号。新轮速 term 使用实测或预测的原生角速度。V8 原有 49D 缩放、World Model 结构和训练协议均沿用原配置。

历史真实 WM Replay 的四个采集批次提供 65,536 个有效状态样本。各轮平均值为 +1.20、−0.27、−0.11、−0.33 rad/s，标准差为 4.27、5.63、4.63、5.49 rad/s，绝对 P95 为 9.52–12.11 rad/s，绝对 P99 为 15.01–17.81 rad/s。乘 0.05 后各轮绝对 P99 为 0.75–0.89。历史批次保留地形标签，共同评测的 145k 轨迹提供纵向、侧向、旋转和零命令分组，统计中包含实际 qvel 的均值、标准差、极值、P95/P99。 [轮速统计](data/wheel_statistics.json)

迁移把原 245 列按 term、帧及特征顺序复制到新第一层，将 20 个轮速列置零，保留 bias、后续层、normalizer 的原列及样本计数。新轮速列以均值 0、方差 1 启动，应用固定的 0.05 前置缩放。输出是 **Actor-only warm start**，后续 `--init-actor` 新建 Actor optimizer。通过相同 schema 的完整 smoke checkpoint 可用 `--resume`，旧 Adam 状态不会从 245D 直接装入新 Actor。派生产物及 245D、265D ONNX 位于 `$A/wheel_observation/`，warm-start 文件名为 `ours_145k_wheel_warm_start.pt`，SHA256 为 `0f4281d5b854473c1358e5a546468346fc7e218a3f2ea939e5e282c6d59ea48c`。

| 工程验证 | 结果 |
|---|---|
| CPU 状态、历史、镜像 | 真实 Rollout 12 步，四轮异值及部分重置验证通过；镜像两次还原；非法元数据被拒绝 |
| 迁移动作差 | 最大 2.83×10⁻⁷，平均 5.77×10⁻⁸，腿部最大 2.83×10⁻⁷，轮部最大 1.19×10⁻⁷ |
| 真实配对回归 | 前进、侧移、偏航各 10 s 均完成。最大 XY 轨迹差分别约 0.014 mm、4.77 mm、1.73 mm。相同输入下的动作数值等价，进入接触动力学迭代后出现毫米级轨迹分离 |
| H32 想象 | 用真实 Replay 起点逐步检查 32 次历史更新，预测轮速到 Actor 参数和下一次 Actor 推理到 WM 轮速的梯度均非零 |
| Play、Evaluate、Export | 265D CPU 快照与原生 10 s 前进评测成功。ONNX Runtime 对 245D、265D 的最大动作差分别为 2.38×10⁻⁷、1.74×10⁻⁶ |
| 16 环境 GPU smoke | 9 个物理控制步，6 次固定形状 WM 更新，4 次 H32 Actor 和 4 次 Critic 更新，记录 1,024 个想象转移。无非有限损失、梯度或跳过更新 |
| 梯度与吞吐 | 最后一次 Actor loss 4.367、Critic loss 10.514、WM loss 69.462。裁剪后 Actor 梯度 L2 为 0.937，新增轮速列为 0.0195。首次编译后第 7–9 轮实测约 121.5 真实和 1,944 想象转移/s，该短窗只用于功能诊断 |
| 编译与显存 | 首次 WM 及首次想象各出现一次 `pose.requires_grad` 特化重编译，随后三个更新无新增重编译。Torch 峰值分配 124.25 MiB、保留 134 MiB，Warp pool 高水位 185.19 MiB |
| 保存和恢复 | 完整 265D smoke checkpoint 恢复后运行一个物理步并再保存，三组 optimizer 张量与 Actor 网络参数逐项核对一致 |

没有运行 2048 环境测试或正式长程训练。以上结果验证输入接入、权重等价和训练链路，新增轮速对运动精度的影响仍待之后通过训练消融测量。 [兼容性验证数值](data/validation.json)

## 复现评测

在 `/home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction` 运行下列命令。已归档的数据目录无需重建，重跑时将输出指向新的文件或目录。

```bash
A=../artifacts/go2w_reference_reproduction/external_policy_benchmark
PY="$A/../venv/bin/python"
REF=../go2w-supermimic-reference
TOOL=tools/go2w_reference
T="$A/../training"
EXT="$A/weights/from_git.onnx"
P130="$T/structured_precision_joint_20261216T053000_seed0/model_31600.pt"
P145="$T/omni_precision_joint_20261216_seed0/model_46900.pt"
P150="$T/omni_precision_joint_20261216_seed0/model_51900.pt"
```

固定提交中通过 Git 提取原始 ONNX，已验证 Git blob 和 SHA256。下列输出用 shell 的 noclobber 保护现存文件。

```bash
(set -o noclobber
 git -C "$A/references/uw_rl_mjlab" show \
   94636af2718b60d6d4202e2655b4fd1533a6df8c:logs/go2w/go2w_good/policy.onnx \
   > "$A/weights/reproduced.onnx")
sha256sum "$A/weights/reproduced.onnx"
```

作者原生 Player 和用于采集真实轨迹的原生评测。

```bash
PYTHONPATH="$A/references/mujoco-gui/src" "$PY" \
  "$A/references/uw_rl_mjlab/sim2sim/go2w/sim2sim.py" \
  --headless --map flat --vx 0.3 --duration 1 \
  --output-dir "$A/generated/native_play_repeat" --policy "$EXT"

PYTHONPATH="$A/references/mujoco-gui/src" "$PY" "$TOOL/evaluate_external_native.py" \
  --external-reference "$A/references/uw_rl_mjlab" --policy "$EXT" \
  --output-dir "$A/native_repeat"
```

共同环境 GUI、快照和配对评测。GUI 入口已在本机 X11 打开并执行 4 个控制步。

```bash
DISPLAY=:1 "$PY" "$TOOL/play.py" --reference "$REF" --external-onnx "$EXT" \
  --device cpu --terrain-kind flat --terrain-level 0 --vx 0.3 --steps 4

"$PY" "$TOOL/play.py" --reference "$REF" --external-onnx "$EXT" \
  --device cpu --terrain-kind flat --terrain-level 0 --vx 0.3 --steps 12 \
  --snapshot "$A/common/play_external_repeat.png"

mkdir -p "$A/common_repeat"
for suite in precision_flat low_speed selection obstacle_final complex_terrain start_stop external_supplement stair_diagnostic mixed; do
  "$PY" "$TOOL/evaluate_structured_joint.py" --reference "$REF" \
    --checkpoints "$P130" "$P145" "$P150" --external-onnx "$EXT" \
    --suite "$suite" --output "$A/common_repeat/$suite.json" || break
done

"$PY" "$TOOL/evaluate_structured_joint.py" --reference "$REF" \
  --checkpoints "$P130" "$P145" "$P150" --external-onnx "$EXT" \
  --suite precision_flat --cases vx=+0.30 \
  --output "$A/common_repeat/forward_030.json"

"$PY" "$TOOL/report_external_policy.py" --artifact-dir "$A" \
  --start-stop-correction "$A/common/start_stop_rubble_legacy_spawn.json" \
  --output-dir "$A/report_repeat"
```

SDK 订阅只读。已运行的 loopback 验证使用 `lo`、domain 42 和 1 s，零样本时返回 2。实际接入时使用机器人连接的网卡与 DDS domain，本机的常用有线接口是 `enp4s0`。

```bash
PYTHONPATH="$A/sdk_python:$A/references/unitree_sdk2_python" \
LD_LIBRARY_PATH="$A/sdk_dds/lib" "$PY" "$TOOL/read_wheel_feedback.py" \
  --interface lo --domain 42 --seconds 1 --output "$A/sdk_loopback_repeat.csv"
```

权重扩展、CPU 契约、ONNX 导出和有界编译 smoke。恢复命令只从已验证的完整 smoke checkpoint 读入，再执行一个物理控制步。

```bash
W="$A/wheel_observation"
OPT="$TOOL/precision_optimization_config.json"
SMOKE="$TOOL/wheel_observation_smoke_config.json"
"$PY" "$TOOL/actor_checkpoint.py" migrate --reference "$REF" \
  --checkpoint "$P145" --output "$W/ours_145k_wheel_repeat.pt"

"$PY" "$TOOL/validate_actor_wheel_velocity.py" --reference "$REF" \
  --checkpoint "$P145" --expanded "$W/ours_145k_wheel_warm_start.pt" \
  --output "$W/contract_cpu_repeat.json"

"$PY" "$TOOL/actor_checkpoint.py" export --reference "$REF" \
  --checkpoint "$W/ours_145k_wheel_warm_start.pt" --output "$W/ours_145k_wheel_repeat.onnx"

OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 TORCH_LOGS=recompiles \
"$PY" "$TOOL/train.py" --aligned --reference "$REF" --config "$SMOKE" \
  --optimization-config "$OPT" --execution queued --profile "$W/smoke_repeat/profile.json" -- \
  --init-actor "$W/ours_145k_wheel_warm_start.pt" --output "$W/smoke_repeat"

"$PY" "$TOOL/train.py" --aligned --reference "$REF" --config "$SMOKE" \
  --optimization-config "$OPT" --execution queued --profile "$W/resume_repeat/profile.json" -- \
  --resume "$W/smoke_v8/model_9.pt" --iterations 10 --save-interval 1 --output "$W/resume_repeat"
```
