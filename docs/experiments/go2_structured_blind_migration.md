# Go2 四足 Blind SuperMimic 结构化动力学迁移

本实验在 experiment/go2w-reference-reproduction 上进行。以该分支的 Go2W V8 生效源码为算法基础，使用固定参考 SHA 9d15569a8e7d688eda27b3ed2ae14315ea90bbd2 及仓库原有 aligned、accelerated、post-training、observation patches。Go2 专属 overlay 放在 tools/go2_reference/go2_adapter.patch。Go2 原生机器人模型来自 go2-supermimic-reference 的固定 SHA d9eee9b3f248e5300e636c433255db2c1c3e086a，采用其 DC motor 参数、位置目标 scale、摩擦及名义姿态。原 Go2W 任务接口继续使用原来的补丁链。

## 一、迁移清单

| 模块 | Go2W V8 | Go2 实验 |
| --- | --- | --- |
| 物理后端 | MJLab / MuJoCo Warp | 同后端，Go2原生机器人资产 |
| 控制 | 12腿位置 + 4轮速度 | 12腿位置，FL FR RL RR，hip/thigh/calf |
| 时间步 | 50 Hz / 200 Hz | 50 Hz / 200 Hz |
| Actor观测 | 245D，5帧 | 225D，5帧，3 IMU角速度 + 3 gravity + 12相对关节位置 + 12关节速度 + 12上一动作 + 3速度命令 |
| Actor网络 | 256/128/64 ELU，Tanh | 同隐藏层，输出12D |
| 实际物理状态 | 38D | 34D，地面相对base高度、gravity、body线速度/角速度、12相对关节位置、12关节速度 |
| 随机化上下文 | 4轮摩擦 + 3 COM | 4足摩擦 + 3 COM；编码器偏差进入actor观测 |
| 地形输入 | 273 scan + 8轮局部特征 | 273 scan + 四足clearance + 四足局部terrain relief |
| 结构化WM | 358输入/38残差输出 | 346输入/34残差输出，512/512/512 SiLU |
| WM积分 | 速度增量、SO(3) gravity、SE(2) pose、关节残差、world z与terrain height | 继承相同数学积分，移除轮速增量 |
| 接触预测 | 4轮接触+12力 | 4足接触+12力，对真实foot geom接触监督 |
| 碰撞预测 | light/severe非轮 | light/severe非足，单独匹配非足碰撞geom |
| Critic | Privileged state/scan + motion residual | 332D，含state、command、context、previous action、scan、3累积误差 |
| Replay | 512步环形，优先及成功/稀有窗口 | 迁移，按foot接触、冲击、地形进度和终止事件采样 |
| Actor imagination | H32全回报BPTT | H32完整梯度，预测接触与足端FK接入reward |
| Critic训练 | TD(lambda)，target EMA | 迁移，5 epochs、4 minibatches |
| 微批次 | WM2048，Actor1024 | 迁移，Actor总batch4096 |
| 命令与课程 | 低速、多轴、启停、障碍入场、难度与技能采样 | 迁移，采样非零vx/vy下限0.05 m/s，按Go2能力限制地形上限 |
| 镜像增强 | 左右反射，纯侧移/旋转 | 左右腿反射及hip符号翻转，平地全运动模式 |
| 编译 | fixed-shape WM、compiled imagination/Critic/returns | 完整尺寸验证通过，采用queued FP32 |
| checkpoint | Actor/WM/Critic/target/optimizer/RNG/课程/计数 | 225D独立schema，保存/恢复及推理验证 |
| 轮足专属项 | wheel action/observation/velocity loss、rolling gate、wheel lift/leg rolling cost | Go2实际训练输入、输出、WM及奖励均移除轮速、轮驱动和滚动专属项 |

Go2 使用原生腿足 DC actuator，包括其速度-力矩限制和配置中的0–2物理步延迟。想象力矩仍为可微PD代理，真实奖励使用实际 actuator force；动力学从真实采集学习。Go2 Actor不含地形或真实机身线速度的特权输入。

## 二、Go2奖励

所有奖励率乘以0.02 s。前两项继承V8双尺度Huber速度跟踪及复杂地形、低速、零目标轴的处理。真实奖励在物理endpoint刷新后计算，想象奖励使用同一函数和预测状态、预测接触。

| 奖励 | 权重 | 定义 |
| --- | ---: | --- |
| track_linear_velocity | 1.0 | vx/vy精确跟踪 |
| track_angular_velocity | 1.0 | wz精确跟踪 |
| upright | 1.0 | 机身水平，复杂地形放宽 |
| leg_posture | -0.08 | Go2名义姿态偏差，较轮足的-0.4弱，允许自然步态 |
| standstill | -2.0 | 零命令机身速度及关节速度 |
| action_rate_l2 | -0.03 | 动作变化 |
| joint_torques_l2 | -0.00002 | 实际力矩或可微PD代理 |
| dof_pos_limits | -1.0 | 软关节限位 |
| terminated | -20.0 | 终止/想象存活率 |
| obstacle_progress | 0.5 | 纵向越障进度 |
| accumulated_motion_tracking | -0.3 | SE(2)累积运动误差 |
| feet_clearance | +0.25 | 移动时、非接触摆动足，局部地面以上5cm，尺度2.5cm；达到5cm后饱和，允许更高越障抬腿 |
| diagonal_gait | -0.15 | FL/RR、FR/RL对角支撑一致性及两足支持软约束；平地、斜坡、碎石 |
| feet_slip | -0.10 | 接触足水平速度平方 |
| excessive_lift | -0.05 | 平地超过12cm的额外抬腿 |
| lateral_precision | -0.15 | 非零vy命令的5cm/s尺度Huber误差 |
| vertical_stability | -0.25 | 机身垂直速度 |
| roll_pitch_rate | -0.05 | 横滚和俯仰角速度 |

步态项使用相同Go2足端运动学与terrain atlas，真实路径采用实测接触，想象路径采用WM接触概率。抬腿项由运动命令、摆动及足端速度共同门控。对角步态权重为软偏置，楼梯和平台上允许自由支撑调整。镜像Actor loss权重0.15，平地纵向、侧移、旋转和混合命令均适用。

## 三、地形与训练配置

- 双向楼梯踏步宽0.30 m，2/4/8/12/16/20 cm；双平台2–20cm；斜坡3–15°；碎石2–12cm。六类地形分配15%平地、30%上楼、15%下楼、10%平台、10%斜坡、20%碎石。课程从初级难度开始，保持V8低中级保留机制。
- vx [-0.5,1.0]、vy [-0.4,0.4]、wz [-1,1]。非零平移命令下限0.05 m/s，零速、启停、障碍进入保留。
- 2048环境，512 Replay steps，WM window8、batch2048、每迭代4次更新，Actor H32、batch4096、micro1024，Critic5×4。
- 从零初始化 Go2 Actor、WM、Critic。采用原 Go2W 从头训练的lr 2e-4、Actor scale0.3、1000-update ramp、20000-update hold，512迭代WM预热。
- 7.5小时训练总墙钟预算（含WM预热），每45分钟保存完整checkpoint，最终停止时保存checkpoint。不会把Go2W Actor权重载入不同的Go2 schema。

## 四、验证

真实16环境短测试完成WM 5 / Actor 4 / Critic 8次更新。2048环境完整尺寸分别进行了 eager 与 compiled 测试，均完成WM 8 / Actor 1 / Critic 20次更新、零跳过、零非有限环境。编译前后最后WM loss 22.4990807 / 22.4990997，Actor loss 0.58875024 / 0.58875006，Actor第一层梯度范数 0.04066368 / 0.04066349。compiled PyTorch峰值显存约3102 MiB。

Go2足端FK与物理site的最大位置误差，reset后3.81微米，真实step后7.63微米。真实history与纯Torch构造一致；强制单环境timeout验证该行Replay无效、reset history和上一动作清零，其他15环境正常。镜像往返、足端/Critic训练梯度、0.05平移采样下限、完整checkpoint恢复、短程真实Play式headless评测和TorchScript均通过。正式训练尚未得到运动能力评测结果。

## 五、复现

在本仓库根目录执行：

```bash
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
RUN=/home/yifeiy/ws_go2_unilab/artifacts/go2_reference_reproduction/go2_new_run
mkdir -p "$RUN"
"$A/venv/bin/python" -B tools/go2_reference/prepare.py "$RUN/source"
cd "$RUN/source"
PYTHONDONTWRITEBYTECODE=1 "$A/venv/bin/python" -B train.py --output "$RUN/train"
```

实际运行的source/包含精确生效代码、Go2资产、配置及source_manifest.json。后续在相同source目录运行：

```bash
"$A/venv/bin/python" -B evaluate.py "$RUN/train/model_STEP.pt" \
  --command 0.3 0 0 --seconds 10 --output "$RUN/eval_flat_vx030"
"$A/venv/bin/python" -B export.py "$RUN/train/model_STEP.pt" "$RUN/actor.ts.pt"
```

evaluate.py支持固定地形、level及三轴速度命令，保存真实轨迹和指标。恢复使用train.py的--resume和新--output，保留模型、optimizer和课程，按原协议重建Replay并预热。
