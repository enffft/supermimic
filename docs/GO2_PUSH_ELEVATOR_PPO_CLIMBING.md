# Go2 PPO 基础攀爬与双前腿搭墙

设计版本 `ppo-climbing/1`。分支 `feat/push-elevator`，开发基线 `0837fe2d62cdc87ba9ad9e49b4db55d9232fc3b8`，PPO 实现提交 `d17af9a58f489b2cf0e7c4f9104b4897bf18d6e9`。

统一 PPO Actor 在 UniLab + mjwarp 的真实仿真转移上学习平地行走、接近坡面、前足转移和稳定支撑。15° 真实闭环短测已经能接近并获得双前足坡面承载。两前足同时进入各自支撑区域和保持 1 秒均尚未出现。120 分钟正式训练待确认。

《Legs as Manipulator》§III-A 将步行和爬坡放在同一个低级 locomotion 技能中，通过逐步增加坡度训练到垂直面，并在搭墙后才用姿态正则。这里采用统一动作坐标、水平速度跟踪、前足区域和落脚奖励，并以较弱 Root 正则替代论文中的搭墙后关节姿势正则。坡脚距离按本项目 0.75 m 场景和 Go2 尺寸确定。 [论文 §III-A](https://robot-skills.github.io/resources/legmanip.pdf#page=3) · [上一轮 75 cm 复盘](GO2_PUSH_ELEVATOR_LOW_BUTTON_TRAINING_REVIEW.md)

## 固定动作与 Actor 迁移

读取编译 MuJoCo 模型的关节机械限位和实际启用的执行器限位。逐关节留 0.03 rad 余量后得到命令上下限。每步执行 `q_des = midpoint + scale × clamp(sample, -1, 1)`，平地、攀爬及各坡度共用同一映射。UniLab 从后端按关节读出的限位与表中 URDF/MJCF 一致。XML 的执行器 `ctrlrange` 数值较宽且 `ctrllimited=false`，实际安全范围采用机械限位及上述余量。保留 50 Hz、混合仿真的 2 ms 物理步、内置位置 PD（Kp=40，Kd=1），hip/thigh 力矩上限 23.7 N·m，calf 35.55 N·m。 [核对的 Unitree Go2 URDF](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/resources/robots/go2/urdf/go2.urdf)

| 关节 | URDF / MJCF / UniLab 限位（rad） | 默认位置（rad） | 中心（rad） | 尺度（rad） | 命令范围（rad） |
|---|---:|---:|---:|---:|---:|
| FL_hip | [−1.04720, 1.04720] | 0.10 | 0.00000 | 1.01720 | [−1.01720, 1.01720] |
| FL_thigh | [−1.57080, 3.49070] | 0.80 | 0.95995 | 2.50075 | [−1.54080, 3.46070] |
| FL_calf | [−2.72270, −0.83776] | −1.50 | −1.78023 | 0.91247 | [−2.69270, −0.86776] |
| FR_hip | [−1.04720, 1.04720] | −0.10 | 0.00000 | 1.01720 | [−1.01720, 1.01720] |
| FR_thigh | [−1.57080, 3.49070] | 0.80 | 0.95995 | 2.50075 | [−1.54080, 3.46070] |
| FR_calf | [−2.72270, −0.83776] | −1.50 | −1.78023 | 0.91247 | [−2.69270, −0.86776] |
| RL_hip | [−1.04720, 1.04720] | 0.10 | 0.00000 | 1.01720 | [−1.01720, 1.01720] |
| RL_thigh | [−0.52360, 4.53790] | 1.00 | 2.00715 | 2.50075 | [−0.49360, 4.50790] |
| RL_calf | [−2.72270, −0.83776] | −1.50 | −1.78023 | 0.91247 | [−2.69270, −0.86776] |
| RR_hip | [−1.04720, 1.04720] | −0.10 | 0.00000 | 1.01720 | [−1.01720, 1.01720] |
| RR_thigh | [−0.52360, 4.53790] | 1.00 | 2.00715 | 2.50075 | [−0.49360, 4.50790] |
| RR_calf | [−2.72270, −0.83776] | −1.50 | −1.78023 | 0.91247 | [−2.69270, −0.86776] |

固定映射覆盖机械范围的 96.8%–98.8%。核对了 15°、30°、60°、90° 名义构型和 Play 可选的 81 条 FL Bank 记录，全部参考关节目标可表达。

初始化仅使用纯 Locomotion checkpoint 的第 403 次 Actor 权重。沿用 222 维历史主体、原始输入缩放以及 SiLU/Tanh 网络。另加 3 维真实机体系线速度（除以 1.5 m/s）和 4 维布尔足接触，第一层的 7 个新增输入列初始化为零。Tanh 后接可训练的 12×12 线性适配层，初始对角元为 `0.25 / scale`，bias 为 `(q0 - midpoint) / scale`。适配层之后的输出可覆盖整个执行范围。本体历史中的上一动作按实际执行的 `(q_des - q0) / 0.25` 写入全部 5 帧历史。训练改变的是网络权重和探索分布。

RSL-RL 5.5.1 的 Gaussian `log_std_param` 为逐关节向量。初始化为 `log(0.075 rad / scale)`，之后与 Actor 共同学习。存储、旧对数概率及新对数概率使用同一个未裁剪样本，执行端单独裁剪。独立 280 维 Critic 接收 Actor 输入以及有界的分面足端力、扭矩、支撑区域和 Root 目标，训练从新 Critic、优化器、rollout storage 和课程开始。7 个 Teacher 通道的实测信息目前来自仿真，部署时需要相应观测估计。

## 支撑和按钮几何

在实际有限坡面的坡脚中心建立 `(u, v, n)` 坐标，分别表示上坡、横向和外法向。参考前足点各扩展约 ±0.18 m 和 ±0.10 m，按板边、沿面下限 0.25 m、左右脚分离和按钮净空裁剪矩形。两矩形至少间隔 0.044 m。目标按钮与相邻按钮按 17.5 mm 帽半径、22 mm 足半径、10 mm 余量保留空间，允许前足选择区域内不同落点。15° 名义 FL 的沿坡范围为 0.284–0.630 m，FR 为 0.284–0.644 m。90° 分别为 0.433–0.630 m 和 0.433–0.793 m。

用足端球面沿法向的候选接触点计算到三维矩形的最近距离，距离同时包含沿面越界与法向间隙。区域有效性要求 法向间隙绝对值不超过 0.035 m，有效承载还要求独立的真实坡面足端力。按钮的接口接收足端球面候选点或实测接触点，将其投影到帽面切平面，返回 `max(0, planar_distance - 0.0175)`。3.5 mm 行程、2.5 mm 触发以及指定位移和真实接触判断沿用原按钮物理。PPO 记录意外接触，按钮区域仅用于几何和显示。

## 攀爬奖励与课程

Goal A 提供远处全向位置和朝向修正。进入坡前走廊后向坡面维持 0.15 m/s，横向或朝向不一致时降低向前速度。越过 Goal A 后继续推进。双前足同时在各自区域建立承载时平滑减速至零，卸载后恢复。平地环境沿用原有速度命令分布、速度和步态奖励，动作变化项用实际关节目标差换算到原单位，跌倒结算增加一次 −2。

| 攀爬项 | 权重 | 计分条件 |
|---|---:|---|
| 平面速度、偏航跟踪 | 1.5 / 0.5 | 航向平面 XY、重力轴角速度，对误差使用 `exp(-5 × error)` |
| 前足区域 | 1.5 | 两足分别计高斯距离，尺度 0.20 m，远区使用 25% 权重 |
| Feet Air | 0.35 | 已有地面或坡面接触后才开始计腾空，落脚时按约 0.20 s、距离缩短和上坡位置计一次。0.45 s 以上归零 |
| 单足、双足承载 | 0.8 / 1.4 | 区域内每足按 `clip(F / 5 N, 0, 1)`。单足取均值，双足取乘积并乘后足地面支撑比例 |
| 稳定、Root 弱正则 | 1.1 / 0.15 | 建立四足接触关系后，按机身速度、角速度和滑移调节。位置和姿态误差用于软正则 |
| 关节目标变化、Hip、机械功、滑移 | −0.12 / −0.10 / −0.003 / −0.40 | 物理角度差、Hip 角度、绝对关节功率和支撑足切向速度 |
| 关节加速度、关节软限位 | −2.5×10⁻⁷ / −1.0 | 沿用平地的量纲和正则 |
| 碰撞或误触、跌倒、首次稳定 | −2 / −2 / +3 | 普通率和碰撞按控制周期缩放。腾空、跌倒和首次稳定按事件计分 |

每个正式训练世界独立分配固定任务。平地 30%，攀爬 70%。攀爬采用普通站立和墙前站立各 50%，初始坡度 15°，累计两次自主稳定成功后 reset 晋级。课程为 **15°、20°、30°、40°、50°、60°、70°、80°、90°**。失败保留当级信用，90° 封顶，训练时沿坡面按钮距离固定为 0.75 m。0.70 和 0.80 m 用于 Play 或 Evaluate。

一次稳定要求双前足分别在区域内且各承载 ≥2.5 N，两后足真实地面向上力 >0.1 N，支撑足切向速度 <0.08 m/s，机身速度 <0.10 m/s，角速度 <0.45 rad/s，连续 50 步，并在回合结算时保持无跌倒、非预期碰撞和误触。精确 Root Pose 不参与晋级。Manipulation Ready 单独记录稳定时的 Root 位置误差 ≤0.32 m、姿态误差 ≤0.65 rad，以及指定腿表面点到按钮区的沿面距离 0.065–0.42 m。该指标只度量当前几何和稳定性。

## 实测结果

- **动作迁移。** 同一份历史 Actor、同一初始条件和 10 组固定指令，每组 8 世界、5 秒。分别在历史 5 ms 物理步和混合配置的 2 ms 物理步闭环测试。两种物理步的迁移前后均为 0/80 跌倒。用同一输入对比物理目标，最大误差为 1.79×10⁻⁷ rad。5 ms 时五帧历史最大差 5.87×10⁻⁴（各通道原单位），机身位置最大差 2.18 µm。2 ms 时对应 1.50×10⁻⁴ 和 0.81 µm。迁移前后平均 XY/Yaw RMSE 在 5 ms 下均为 0.0882 m/s 和 0.1022 rad/s，2 ms 下均为 0.0902 m/s 和 0.0967 rad/s。
- **奖励和课程。** 受控奖励排序覆盖正常推进、主动接近区域、单脚和双脚承载、坡脚接触、倒地、保持时序、Feet Air 以及按钮圆边界。GPU 合成独立成功事件按两次信用晋级，从 15° 完整升至 90°，验证失败不降级、其他世界不跟随、坡面几何只在 reset 更新和 90° 封顶。在 20° 已获得一次信用时，用真实 PPO checkpoint 文件往返验证了恢复。
- **GPU 更新。** RTX 4070 SUPER，CUDA 驱动 12.2，UniSim 2.7.1、MuJoCo/MJWarp 3.11.0，运行于 eager。每世界 32 步，5 epochs，minibatch 1,024。默认 3,072 世界为 98,304 transitions／update、96 minibatches／epoch。折扣 0.99，GAE λ=0.95，初始学习率 2×10⁻⁴，clip 0.20，adaptive KL 目标 0.01，entropy 0.01，value loss 1.0，梯度范数上限 1.0。本轮测得原始动作、旧 log-prob、GAE return/advantage、PPO loss、Actor/Critic 权重和 Gaussian std 均有限，Actor 和 Critic 的输出均变化，接触容量溢出全程为零。3072 世界从第 3 次恢复并完成第 4 次，尝试切换世界数被严格恢复校验拒绝。独立 128 世界短运行收到 SIGINT 后在第 2 次结束并保存。
- **真实闭环技能。** 第 4 次短测权重在 15° 从普通站立和墙前站立各评估 16 回合。Goal A 到达分别 16/16 和 14/16，两组均为双前足承载 16/16、双前足入区 0/16、稳定搭墙 0/16、跌倒 0/16。10 组确定性平地指令在同一权重下 0/80 跌倒，平均 XY/Yaw RMSE 为 0.0871 m/s 和 0.0983 rad/s。3072 世界第 3 次更新的在线随机探索中，65 个结束的平地回合有 6 次跌倒。短测只覆盖最初几次优化，实际学习能否保住运控、转移到区域内并晋级仍需长程实测。
- **Play。** 15° 和 90° 的截图都使用 PPO 短测权重，画面同时显示当前机器人、alpha 0.35 的规则构型 Ghost、Goal A、Root 坐标轴、支撑点、绿色允许区域和黄色按钮圆环。白色机器人前足用红／粉标记。测试核对显示专用 FK 的 19 维目标 qpos，真实 qpos 与场景数据保持原值。15° 另录制了 2 秒 MP4。 `G` 切换 Ghost，`M` 切换区域和标记，空格暂停。
- 相关回归通过 58 项，逐项记录见验证数据。训练主指标按每次更新期间结算的回合统计。分坡度成功率从本次运行开始累计。 `single_front_support` 统计至少一只前足有效承载，`dual_front_support` 与 `dual_region_support` 分别统计两足原始载荷和两足在区承载。 `ppo/kl` 为同一批 rollout 输入在更新前后的 Gaussian KL。 [数值记录](../results/push_elevator_ppo_climbing/validation.json)

| 世界数 | 短测更新 | minibatches／epoch | 端到端吞吐中位数（transitions/s） | Torch 峰值内存 |
|---|---:|---:|---:|---:|
| 128 | 3 | 4 | 1,961 | 121 MiB |
| 3,072 | 3 + 恢复 1 次 | 96 | 9,939 | 363 MiB |
| 4,096 | 3 | 128 | 10,665 | 457 MiB |

吞吐包含采样、GAE、全部 PPO minibatch 更新和指标计算，按恢复前的前三次更新比较。Torch 显存统计不含 Warp 及桌面缓冲。4,096 世界在此机器的短测吞吐高约 7.3%，正式命令显式用 4,096。配置文件保留 3,072 默认值。

![15° PPO 真实机器人、Ghost 与支撑区域](../results/push_elevator_ppo_climbing/play_15deg.png)

![90° PPO 真实机器人、Ghost 与支撑区域](../results/push_elevator_ppo_climbing/play_90deg.png)

## 训练、恢复、播放和评估

下列命令可从任意目录执行。每 25 次更新保存独立编号 checkpoint，首轮和退出时也保存。 `checkpoint.pt` 指向最近一次独立文件。按 Ctrl+C 或发送 SIGTERM 会在更新边界保存。恢复使用相同环境规模、课程、构型库、动作和 PPO 配置，恢复优化器、随机数和坡度信用，并重新开始各世界的物理回合。 `--minutes` 为包含已完成训练时间的总预算。

```bash
GO2_PPO_ROOT=/home/yifeiy/ws_supermimic_push_elevator
GO2_PPO_PY=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
GO2_PPO_RUN="$GO2_PPO_ROOT/logs/go2_ppo_climbing"
GO2_PPO_SOURCE="$GO2_PPO_ROOT/logs/go2_terrain_teacher_150m_120m/loco_checkpoint.pt"

go2_ppo() {
  PYTHONPATH="$GO2_PPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 \
    "$GO2_PPO_PY" -m supermimic.push_elevator.ppo_climbing_cli "$@"
}

# 确认后启动正式训练
go2_ppo train --backend mjwarp --envs 4096 --init-loco "$GO2_PPO_SOURCE" \
  --minutes 120 --log-dir "$GO2_PPO_RUN"

go2_ppo train --resume "$GO2_PPO_RUN/checkpoint.pt" --minutes 120 --log-dir "$GO2_PPO_RUN"

MUJOCO_GL=glfw go2_ppo play "$GO2_PPO_RUN/checkpoint.pt" --slope 15
MUJOCO_GL=glfw go2_ppo play "$GO2_PPO_RUN/checkpoint.pt" --slope 30
MUJOCO_GL=glfw go2_ppo play "$GO2_PPO_RUN/checkpoint.pt" --slope 90

go2_ppo evaluate "$GO2_PPO_RUN/checkpoint.pt" --slope 15 --distance 0.75 \
  --envs 16 --seconds 10 --output "$GO2_PPO_RUN/evaluation/brace_15deg.json"
go2_ppo evaluate "$GO2_PPO_RUN/checkpoint.pt" --loco --envs 8 --seconds 5 \
  --output "$GO2_PPO_RUN/evaluation/locomotion.json"

"$GO2_PPO_PY" -m tensorboard.main --logdir "$GO2_PPO_RUN" --host 127.0.0.1 --port 6006
```

当前可用本地短测 `$GO2_PPO_ROOT/logs/ppo_checks.2VTjH9/final128/checkpoint.pt` 代入 Play，或用 `--headless --screenshot <png路径>` 和 `--video <mp4路径>` 录制。运行期间每秒输出坡度和级别、速度指令、两前足区域距离和法向力、两后足接地、保持时长、Root 误差、搭墙和 Manipulation Ready 状态。该短测权重和正式训练权重分别保存在各自的本地目录。

## 后续 SuperMimic 对照

后续在同一机器人、固定关节坐标、区域奖励与同一课程上做算法对照。已有复盘指出世界模型数据复用偏低，应核对官方 SuperMimic 的加速度预测与解析积分、TGI 的完整接触响应矩阵，以及接触事件 Gradient Cut、likelihood-ratio 辅助策略梯度和 Actor EMA。首先按接触阶段检查 H32 跌倒与支撑丢失，再比较训练吞吐。资源约束优先通过 minibatch、microbatch 或梯度累积处理。 [Terrain-Grounded SuperMimic 设计](GO2_PUSH_ELEVATOR_TERRAIN_GROUNDED_SUPERMIMIC.md) · [搭墙与接近设计](GO2_PUSH_ELEVATOR_APPROACH_AND_BRACING.md)
