# Go2W SuperMimic 在 MJLab 与 Legged Gym 中的跟踪性能与差异分析

实验日期为2026年12月19日。整理日期为2026年12月20日。本报告针对16自由度 **Go2W轮足机器人**，沿用V8结构化 World Model、Actor imagination/BPTT 和 Critic。数据来自实际 MJLab/MuJoCo Warp 与 Isaac Gym Preview 4/GPU PhysX 仿真。本次整理复用已完成的物理评测。

## 1. 主要结论

- MJLab训练的145k策略直接迁移到Legged Gym后，纵向、侧向、旋转RMSE分别增至原来的3.40、1.26、4.12倍。常规纵向速度和20/25cm楼梯通过能力基本保留，偏航响应的退化最明显。
- 在PhysX中重学动力学并联合训练4小时后，旋转RMSE从0.13825下降到0.05567rad/s，改善59.7%，恢复了原始跨后端额外旋转误差的78.9%。纵向RMSE改善10.5%，侧向RMSE增加38.6%。最终三轴精度仍低于MJLab原生145k。
- 30秒低速侧移时，直接迁移策略的侧向净位移仍约为1.35m，但纵向串扰达到0.569m。后训练将纵向串扰降至0.044m，同时侧向净位移降为0.624m。这说明评估全向运动需要同时考察目标轴速度、非目标轴速度和累计位姿。
- 4小时后训练阶段出现能力取舍。最初在PhysX中通过全部4个严格楼梯工况的策略，联合训练早期全部失败，约3小时恢复3个，最终通过2个。
- 已经确认同一组Actor权重对两个物理后端的响应不同。接触求解、执行器离散化及有损观测是具体的解释机制，接触参数的单因素因果贡献仍需系统辨识和控制变量实验。

## 2. 实验对象和协议

| 策略 | 训练后端 | 评测后端 | 权重 | 有效Actor更新 |
|---|---|---|---|---:|
| MJLab 145k | MJLab/MuJoCo Warp | MJLab/MuJoCo Warp | model_46900.pt | 145,000累计 |
| PhysX 145k direct | 同一MJLab策略 | Legged Gym/Isaac Gym PhysX | 同一145k权重 | 迁移后0 |
| PhysX +4h | PhysX warm-start及后训练 | Legged Gym/Isaac Gym PhysX | model_6533.pt | 迁移后5,989 |

Legged Gym实现位于本机 `/home/yifeiy/rl_quadruped_perceptive_locomotion/go2w_supermimic_isaac/`，通过Legged Gym的BaseTask接入Isaac Gym GPU PhysX。实际训练使用连续的SuperMimic训练链路，包括新WM、Critic、Replay与Actor BPTT。它没有采用Legged Gym默认PPO更新方法。

MJLab原训练和PhysX适应训练分别使用PyTorch 2.11.0+cu126及2.4.1+cu121。MJLab版本为1.6.1，MuJoCo和MuJoCo Warp版本为3.11.0。后训练迁移源为SuperMimic commit `969a6918c0553ee47d05f8b30bcdcc70ce7a3c76`，原训练参考源码commit为 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。

**评测协议**采用历史58个配对工况，包括23个平地精度工况、15个30秒低速工况、16个复杂地形运动工况、4个严格楼梯通过工况。每个后训练checkpoint均完成同一矩阵，共8×58=464条新增PhysX物理rollout，加上迁移基线58条及原MJLab对应58条，共580条不同的物理试验。逐工况记录保存在[all_cases.csv](data/all_cases.csv)，其中522行分别对应9个PhysX评测权重，MJLab 145k匹配结果在对应行重复引用。

双方统一名义机器人几何、初始姿态、关节初始位置及速度、seed=2026、terrain seed=0、控制周期20ms及物理周期5ms。评测关闭观测噪声、探索噪声、摩擦/质心/编码器随机化。地形按原几何规格在不同引擎构建，碎石测试使用历史单tile随机种子。匹配的reset offset、动作比例及碰撞阈值已由两个评测manifest核对一致。两引擎接触模型和材料语义本身有差异，详见第5节。

平地精度采用历史23个10秒工况的5.00–9.98s共250个控制采样点。每轴只统计对应非零单轴指令，先计算每个工况RMSE再等权平均。vx为±0.01、±0.05、±0.30m/s，共6个工况；vy为±0.02、±0.05、±0.10、±0.20m/s，共8个；wz为±0.02、±0.10、±0.20、±0.40rad/s，共8个。零速站立单独保留。所有三个主要策略的这23个工况均完整结束。

原MJLab评测定义见[外部策略基准报告](../go2w_external_policy_benchmark/report.md)和[评测manifest](../go2w_external_policy_benchmark/data/evaluation_manifest.json)。本报告的原始数据来源、哈希和训练快照信息见[provenance.json](data/provenance.json)及[training_provenance.json](data/training_provenance.json)。

## 3. 跟踪效果对比

### 3.1 平地三轴速度RMSE

| Method | vx RMSE (m/s) ↓ | vy RMSE (m/s) ↓ | wz RMSE (rad/s) ↓ |
|---|---:|---:|---:|
| MJLab 145k | **0.00329** | **0.01208** | **0.03359** |
| PhysX 145k direct | 0.01119 | 0.01519 | 0.13825 |
| PhysX +4h | 0.01001 | 0.02106 | 0.05567 |

直接迁移保持全部Actor参数及RunningNorm，因此首两行呈现的是同一策略对后端变化的响应。后训练4小时相较直接迁移的vx、vy、wz RMSE变化分别为−10.5%、+38.6%、−59.7%。

后训练仅采样非零vx、vy幅值不低于0.05m/s的命令。从旧23工况中剔除超出本轮线速度训练域的±0.01m/s纵向与±0.02m/s侧向，再计算共同命令域结果。

| Method | vx RMSE (m/s), 4 cases | vy RMSE (m/s), 6 cases | wz RMSE (rad/s), 8 cases |
|---|---:|---:|---:|
| MJLab 145k | **0.00412** | **0.00983** | **0.03359** |
| PhysX 145k direct | 0.01143 | 0.01387 | 0.13825 |
| PhysX +4h | 0.01077 | 0.02100 | 0.05567 |

去掉较低线速度工况后，PhysX后训练侧向误差仍增加51.4%，侧移退化发生在当前训练采样范围内。

![三轴命令与稳态响应](figures/flat_command_response.png)

逐指令的稳态实测速度如下，正负方向分别展示以保留不对称信息。

| Target | MJLab 145k | PhysX 145k direct | PhysX +4h |
|---|---:|---:|---:|
| vx = −0.30 m/s | −0.2984 | −0.2959 | −0.3038 |
| vx = +0.30 m/s | 0.3082 | 0.3072 | 0.3010 |
| vx = −0.05 m/s | −0.0502 | −0.0417 | −0.0411 |
| vx = +0.05 m/s | 0.0472 | 0.0405 | 0.0535 |
| vy = −0.05 m/s | −0.0557 | −0.0591 | −0.0360 |
| vy = +0.05 m/s | 0.0451 | 0.0485 | 0.0187 |
| vy = −0.20 m/s | −0.1988 | −0.2030 | −0.1987 |
| vy = +0.20 m/s | 0.1997 | 0.2091 | 0.1767 |
| wz = −0.10 rad/s | −0.0732 | +0.0144 | −0.0510 |
| wz = +0.10 rad/s | 0.0083 | −0.0014 | 0.0594 |
| wz = −0.20 rad/s | −0.1904 | −0.0304 | −0.1666 |
| wz = +0.20 rad/s | 0.1945 | 0.0395 | 0.1601 |
| wz = −0.40 rad/s | −0.4090 | −0.1622 | −0.4034 |
| wz = +0.40 rad/s | 0.4060 | 0.1878 | 0.3537 |

常规0.30m/s纵向速度几乎没有迁移损失。原MJLab在正向0.10rad/s已经存在旋转死区，PhysX直接迁移使死区与低增益进一步扩大。联合训练恢复了正、反0.20–0.40rad/s的旋转响应，正向0.10rad/s也获得改善，但±0.02rad/s仍接近停滞。

为判断偏航误差来自稳态偏置还是瞬时波动，对8个单轴偏航工况另做偏差—方差分解。每工况250个样本，利用 MSE = (mean − command)² + Var(velocity)，等权汇总各项后开方。该表的RMS偏差及RMS波动与前述逐工况RMSE等权平均具有不同统计定义。

| Method | RMS稳态偏差 (rad/s) | RMS工况内波动 (rad/s) | 偏差占汇总MSE比例 |
|---|---:|---:|---:|
| MJLab 145k | 0.0354 | 0.0204 | 75.1% |
| PhysX 145k direct | 0.1503 | 0.0565 | 87.6% |
| PhysX +4h | 0.0346 | 0.0468 | 35.3% |

直接迁移后的偏航误差主要表现为稳定的欠跟踪。适应训练大幅减少稳态偏差，剩余的瞬时偏航波动仍高于MJLab。这一变化与策略学会补偿PhysX下的平均旋转响应一致。

### 3.2 低速侧移与长期位姿

使用同一30秒命令 (vx, vy, wz)=(0, 0.05, 0)，理想侧移1.5m。所有轨迹从共同的初始pose定义初始机身坐标系，参考朝向固定，实际位置未做事后拟合。初始坐标来自历史评测manifest以及PhysX原始轨迹保存的initial_position、initial_yaw。

| Metric | MJLab 145k | PhysX 145k direct | PhysX +4h |
|---|---:|---:|---:|
| 末5秒平均vy (m/s) | 0.04506 | 0.04851 | 0.01986 |
| 沿初始侧向净位移 (m) ↑ | 1.351 | 1.351 | 0.624 |
| 初始纵向偏移 (m) | +0.014 | −0.569 | −0.044 |
| 净偏航 (rad) | +0.115 | +0.371 | −0.185 |
| 最终位置误差 (m) ↓ | **0.150** | 0.588 | 0.877 |

![30秒低速侧移轨迹、速度与偏航](figures/low_speed_lateral.png)

迁移后虽然末段机身侧向速度接近目标，纵向速度串扰与偏航漂移会同时经机身到世界的坐标变换积分，造成明显的全局轨迹弯曲。PhysX后训练的低速侧移更慢、路径纵向分量更小，但累计目标位移完成率下降为41.6%，最终位置误差进一步增加。这正是单轴速度误差、稳定性和整体位姿跟踪需要联合评价的原因。

### 3.3 复杂地形跟踪与楼梯通过

使用既有16个复杂地形工况。下面只纳入三个策略均完整执行运动协议的共同子集，计算进入地形后的对应目标轴RMSE。共有2个纵向、7个侧向和6个旋转工况。原MJLab 16cm双平台旋转提前终止，其失败前的短窗口RMSE从这一共同子集排除。完成运动协议仅表示持续执行到结束，严格越障结果另见下一表。

| Terrain / Command | MJLab 145k | PhysX 145k direct | PhysX +4h |
|---|---:|---:|---:|
| 7.8° slope / vy=+0.15 m/s | 0.0160 | 0.0210 | **0.0149** |
| 7.8° slope / wz=+0.30 rad/s | **0.0380** | 0.1672 | 0.0725 |
| 8cm rubble / vy=+0.15 m/s | 0.0363 | **0.0327** | 0.0405 |
| 8cm rubble / wz=+0.30 rad/s | **0.0902** | 0.1702 | 0.1019 |
| 12cm stairs up / vy=+0.15 m/s | 0.0294 | 0.0303 | **0.0226** |
| 12cm stairs up / wz=+0.30 rad/s | **0.1173** | 0.1816 | 0.1409 |
| 16cm stairs up / vy=+0.15 m/s | **0.0289** | 0.0416 | 0.0300 |
| 16cm stairs up / wz=+0.30 rad/s | **0.1372** | 0.1838 | 0.2276 |
| 16cm stairs down / vy=+0.15 m/s | **0.0549** | 0.0631 | 0.0853 |
| 16cm stairs down / wz=+0.30 rad/s | 0.1242 | 0.1889 | **0.1169** |

三轴共同完成子集的汇总如下。

| Method | vx RMSE (m/s) | vy RMSE (m/s) | wz RMSE (rad/s) |
|---|---:|---:|---:|
| MJLab 145k | **0.04265** | **0.03213** | **0.09319** |
| PhysX 145k direct | 0.04768 | 0.03511 | 0.17835 |
| PhysX +4h | 0.05763 | 0.03656 | 0.12550 |

PhysX适应后复杂地形偏航RMSE下降29.6%，但16cm上楼旋转误差反而增加。这与恢复平地旋转响应并不矛盾，因为楼梯上的轮子载荷、接触顺序及腿部支撑形态变化更大。

严格楼梯通过要求后轮越过最后一级、机身高度和姿态满足条件、至少两轮正常接触，并继续稳定向前3秒。表内时间为首次满足越障判据的时刻，所有通过项目均满足后续恢复条件。

| 工况 | MJLab 145k | PhysX 145k direct | PhysX +4h |
|---|---:|---:|---:|
| 20cm上楼, vx=0.10m/s | 29.46s | 30.78s | **26.16s** |
| 25cm上楼, vx=0.10m/s | **31.18s** | 32.42s | 失败，1.21m处停滞 |
| 25cm上楼, vx=0.30m/s | 10.94s | 11.10s | **10.86s** |
| 25cm下楼, vx=0.30m/s | **9.30s** | 9.58s | 失败，4.12s严重非轮碰撞 |
| 严格通过工况数 | **4/4** | **4/4** | 2/4 |

迁移前的Actor已经学习到具有一定跨引擎鲁棒性的越障行为。后训练使原有复杂地形能力发生变化，部分上楼性能提升，低速25cm上楼及25cm下楼能力丢失。

## 4. Legged Gym后训练过程

原145k Actor与其RunningNorm按参数逐项加载，地形类型和难度分布继承原checkpoint。PhysX的WM、Critic、target Critic、优化器及Replay重新初始化。

- 512次动力学预热迭代，实际2020次WM更新，冻结Actor和其归一化统计。
- 32次Critic预热迭代，结束时累计2148次WM更新和640次Critic更新，Actor仍与初始权重逐位相同。
- 再进行4小时联合更新，2048个真实物理环境，WM batch 2048，Actor imagination batch 4096，H32即0.64秒想象展开。联合阶段末完成5,989次有效Actor更新、26,104次WM累计更新、120,420次Critic累计更新，未出现跳过更新。实际使用FP32、fixed-shape eager WM/eager imagination。

| 联合训练时间(h) | Actor更新 | vx RMSE | vy RMSE | wz RMSE | 楼梯通过 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0 | 0.01119 | **0.01519** | 0.13825 | **4/4** |
| 0.61 | 856 | 0.06240 | 0.02081 | 0.08644 | 0/4 |
| 1.04 | 1,456 | 0.01892 | 0.02414 | 0.08483 | 0/4 |
| 1.59 | 2,256 | 0.02051 | 0.02323 | 0.08023 | 0/4 |
| 2.11 | 3,056 | 0.02077 | 0.02232 | 0.07378 | 0/4 |
| 2.63 | 3,856 | 0.02205 | 0.02113 | 0.07114 | 2/4 |
| 3.01 | 4,456 | 0.01689 | 0.02057 | 0.06651 | 3/4 |
| 3.53 | 5,256 | 0.01362 | 0.02111 | 0.06668 | 3/4 |
| 4.00 | 5,989 | **0.01001** | 0.02106 | **0.05567** | 2/4 |

以上RMSE单位与第3.1节一致。完整8个后训练保存点的逐工况结果和真实完成数见[checkpoint_summary.csv](data/checkpoint_summary.csv)。

![后训练精度与楼梯通过随时间变化](figures/adaptation_progress.png)

接近1小时的模型已能恢复大部分常规偏航响应，但要经过约2.6–3小时才重新稳定通过部分高楼梯。3.01小时的 `model_5000.pt` 完成57/58工况，在适应后所有保存点中完成数最多；最终 `model_6533.pt` 的平地纵向和旋转精度为适应策略中最好。原迁移策略的侧移精度及全部楼梯通过在本轮后训练中仍未同时恢复。

## 5. 为什么两个物理后端会产生不同的运动表现

### 5.1 观测和动作契约已经对齐

| 项目 | MJLab/MuJoCo | Legged Gym/PhysX |
|---|---|---|
| Actor | 245→256→128→64→16，ELU，RunningNorm，Tanh | 同一网络和参数格式 |
| 观察历史 | 49D单帧，5帧，term-major，旧帧到新帧 | 同一顺序，reset重复初帧 |
| 观察内容 | 机身角速度、projected gravity、12腿位置相对默认姿态、12腿速度×0.05、16维上一动作、3维速度命令 | 同一构造 |
| 动作顺序 | FL、FR、RL、RR的12腿目标，随后FL、FR、RL、RR四轮 | 通过名称映射，腿索引0,1,2,4,5,6,8,9,10,12,13,14，轮索引3,7,11,15 |
| 腿位置目标 | 默认姿态 + action × [0.25,0.6,0.8] | 同一物理关节目标 |
| 轮速度目标 | action × 35，限幅±35rad/s | 同一目标 |
| 控制频率、物理步长 | 50Hz、5ms | 50Hz、5ms |

PhysX实测资产17刚体、16自由度，质量19.126408kg、轮子半径0.086m。转换由原编译MuJoCo模型生成URDF，保留启用的碰撞几何、关节轴、关节限位、质量、惯量。迁移测试验证了245D/265D观测、历史reset、镜像往返及四轮不同符号的轮速顺序。本次实际训练与评测均使用245D。

PhysX的root速度来自质心，已在机身系减去角速度与COM偏移的叉积，转换到root link参考点。迁移时的有限差分校验中，平均线速度差由0.00912降至0.00560m/s。由此可排除常见的直接使用质心速度或轮子索引错序造成的大幅误差，但两个后端在离散速度测量和接触时刻依然存在实际差异。

### 5.2 接触力和摩擦求解是首要物理机制

| 物理实现 | MJLab/MuJoCo Warp | Legged Gym/PhysX |
|---|---|---|
| 接触求解 | Newton，10迭代、20线搜索迭代，elliptic friction cone，impratio=10 | TGS，4 position iterations、1 velocity iteration |
| 接触距离 | 机器人有效碰撞geom的margin=0，CCD 50次 | contact_offset=5mm，rest_offset=0 |
| 轮面摩擦 | 轮geom优先级1，名义滑动摩擦μ=0.8，condim=3 | 地面摩擦0，轮shape名义friction=1.6，按默认材料组合近似μ=0.8 |
| 非轮接触 | condim=1，单法向约束 | 非轮与地面材质摩擦0 |
| 地形表示 | 静态box或倾斜box | 同规格box生成的三角网格 |
| 自碰撞及力观测 | 原geom/body碰撞掩码及地形接触传感器 | 禁用机器人自碰撞，刚体net contact force |

需要区分名义摩擦系数和实际接触冲量。MuJoCo的wheel friction数组为[0.8,0.02,0.001]，condim=3时只有法向和两方向切向约束，后两项参数未形成额外的扭转或滚动摩擦自由度。本次PhysX适配采用双倍轮面系数与零摩擦地面的组合，试图匹配名义切向摩擦。求解器的接触生成、约束正则化、静态到动态摩擦过渡及有效接触斑仍有差异。三角网格也会引入与MuJoCo box不同的边缘法向和接触点组合。

Go2W纵向运动时，轮子可以靠绕轮轴滚动获得平移速度。对于同向纯滚动、低滑移的简化情形，0.30m/s仅需要约3.49rad/s轮速，离35rad/s目标限幅较远。实测三组的0.30m/s纵向均接近目标，符合纵向较容易保留的现象。

横向和原地旋转需要四轮侧向移动、不同腿部支撑及轮面横向剪切。在近似刚性的轮面约束下，原地偏航需要各接触点允许相应的横向相对运动。改变摩擦约束的有效切向刚度或接触载荷分布，即可改变同一动作产生的横向速度和偏航力矩。低速工况的驱动力较小，更接近静摩擦与粘滑切换边界，也更容易出现幅值相关的欠跟踪。

这一物理机制与实测数据吻合。纵向0.30m/s几乎不受损，±0.40rad/s偏航的迁移增益却仅为40%–47%，且87.6%的汇总偏航MSE来自稳态偏差。各引擎未做逐接触点冲量匹配，因此尚不能判断是有效摩擦过大、接触柔顺性变化、腿部微小离地时序变化，还是几种机制共同造成。现有PhysX轨迹保存接触轮数和非轮峰值力，缺少逐轮实际速度、力矩与接触点切向速度，无法直接分解真实滑移和旋转阻力。

### 5.3 电机模型相同的名义增益仍可产生不同动态

腿部hip/thigh增益为Kp=20、Kd=1，力矩上限23.5Nm；calf为Kp=40、Kd=2，上限45Nm。轮子速度控制增益Kv=2，力矩限制45Nm。PhysX adapter的每个5ms物理步显式计算：

```text
tau_leg = clip(Kp * (q_target - q) - Kd * qdot, +/- effort_limit)
tau_wheel = clip(2 * (wheel_target - wheel_qdot), +/- 45)
tau_leg_applied = tau_leg - 0.2 * sign(qdot)
```

PhysX还设置关节粘性阻尼0.1及hip/thigh 0.01、calf/wheel 0.02的armature，腿部Coulomb loss通过显式符号项近似。MuJoCo使用内置position actuator、XML velocity actuator和implicitfast积分，关节frictionloss通过约束实现。MuJoCo在积分中考虑速度相关的力，PhysX移植在每个物理步开始根据当前关节速度计算显式力矩。两者的力矩限制、静止附近阻尼处理及电机受外力时的速度误差因而可能不同。

在低速侧移或旋转时，Actor的腿部动作常涉及很小的关节位置与速度变化，Coulomb loss在零速度附近的行为会影响腿部何时卸载、何时重新接地。与接触求解共同作用后，微步策略的位移和偏航增益可能显著变化。在当前数据中没有电机阶跃或等动作开环回放的分量实验，不能将全部迁移误差归因于这一项。

### 5.4 Blind Actor对物理模型存在天然依赖

245D Actor不包含机身真实线速度、实际轮关节角速度及全局位置/偏航误差。控制周期20ms、五帧历史给出的本体历史窗口约0.1秒。它只能根据IMU角速度、重力方向、腿位置/速度、历史动作及命令来隐式推断运动状态。

在MJLab训练获得的映射中，历史轮速动作可以作为实际滚动响应的代理。换到PhysX后，同一轮速目标与腿部状态对应的实际轮速、接触载荷和机身速度可能变化。缺少实际轮速及线速度反馈，会使Actor难以区分“轮子按目标滚动但机身发生打滑”与“轮子负载导致转速没有达到目标”。偏航角速度虽然直接可观测，网络的纠偏动作本身仍依赖原先学到的接触、腿部卸载和轮速控制关系。

长期侧移还存在一个可观测性限制。Projected gravity无法给出绝对yaw，Actor没有全局位姿误差输入。因此0.05m/s机身Vy接近命令时，长期heading偏差和横向耦合仍可能累积为较大的世界轨迹误差。训练奖励及Critic中存在累积运动误差项，可以通过学习减小漂移，但Actor仍受到部署观测契约限制。本轮没有训练265D轮速观测Actor，增加该观测后的收益尚未测量。

### 5.5 重学动力学改变了Actor的优化梯度

SuperMimic利用结构化WM和短时展开来更新Actor。在训练中，WM拟合真实后端的状态增量、位置残差、接触及碰撞，Actor则沿H32预测状态对回报求导。可以将同一动作的后端动态差异理解为真实转移函数从 $f_{MJ}(s,a)$ 变成 $f_{PX}(s,a)$。即使使用相同的奖励、Actor架构与动作比例，∂f/∂a 的变化也会改变速度跟踪与越障回报的梯度。

本次适应通过新Replay与新WM学习PhysX动力学。日志显示首次联合更新时WM loss为15.316，最终为4.968，Actor loss由−1.737变化到−7.429。预热期间Actor和其norm逐位相等的检查已经通过，说明正式联合更新前保留了迁移基线。联合阶段逐渐改善旋转速度平均偏差，表明新动力学及后续Actor更新能够学习新的控制映射。上述loss使用在线变化的采样分布和归一化，不能直接解释为跨后端统一误差，也不能单凭loss下降判断复杂地形的实际能力。

联合阶段期间，Actor的RunningNorm也重新在线更新。策略的有效输入尺度、第一层网络计算和动作分布会随新数据改变。早期新WM与新Critic尚未充分适应，而Actor同时开始更新，与观察到的先损失越障能力、之后部分恢复的过程一致。现有记录能够证明参数发生了有效更新并出现能力变化，WM误差、归一化更新、Critic误差及Actor参数漂移各自贡献尚未独立测量。

### 5.6 训练预算、命令分布和多任务取舍

MJLab的145k是长期连续训练所得，PhysX本次从该权重出发新增5,989次Actor更新。训练步数、优化器历史、WM和Replay成熟程度差异较大。PhysX使用已有PyTorch环境下的eager计算路径，MJLab历史训练使用queued、fixed-shape compiled WM与compiled imagination。4小时后训练只代表当前计算预算下的适应结果。

核对冻结PhysX默认配置与适应配置，修改限于非零vx/vy命令采样下限0.05m/s（原专门低速纵向下限0.01、侧向下限0.02），并在通用命令采样中设置min_linear_command_magnitude。reward参数、地形级别和WM结构保留。训练时的场景课程、接触终止分布与新Replay最终仍会受PhysX物理反馈影响，因此实际采样到的成功越障轨迹和困难样本比例也可能变化。

课程统计也记录了这一变化。继承145k地形分布后，上楼环境中的20cm及以上级别由296个降至139个，下楼相应级别由259个降至209个。上楼高难度环境比例在训练结束时明显缩小，即使初始课程分布相同，后续真实采集的难度分布也会随策略成败发生变化。该统计与高楼梯能力退化一致，不能独立确定环境占比变化对最终Actor性能的因果贡献。

沿用的V8速度损失对精确尺度和宽尺度进行加权，线速度尺度为0.05和0.5m/s，角速度尺度为0.1和0.7rad/s，权重0.3和2.0；另有姿态、动作率、力矩、碰撞、累积运动、镜像及滚动相关项。纯侧向和纯偏航主动解除平地滚动偏好，策略可以通过步态变化调整全向运动。H32为0.64秒，而低速长期位姿评测持续30秒，Critic和累积误差奖励需要提供长期信用分配。多任务总回报允许出现当前所观察到的取舍，旋转响应恢复的同时，侧移偏差和特定越障失败率上升。

由共同域RMSE可知，侧移退化仍出现在0.05–0.20m/s的既有训练域，不能全由低速采样下限变化解释。要将归因进一步收敛到具体模块，需要在相同PhysX场景、相同真实Replay起点下观测每轮实际qvel、目标/实际力矩与接触滑移，并比较只更新WM、冻结Actor norm、固定WM后更新Actor等阶段性结果。若要单独量化接触及执行器贡献，应在同一冻结Actor下分别控制摩擦/求解器和力矩实现，并采用同样的观测与真实动作序列。现有评测完成了冻结策略跨后端与PhysX后训练的比较，未进行这些单因素消融。

## 6. 研究结论的适用范围

本轮证实SuperMimic Go2W算法能迁移到Isaac Gym/PhysX并通过动力学重学继续优化速度控制。最有辨识度的现象是直接迁移后的偏航低增益，以及后训练恢复旋转与损失部分侧移、越障能力的并行变化。

评测为seed=2026的确定性单seed样本，采用名义物理条件。没有为PhysX +4h权重重新运行MJLab，也没有从随机初始化训练一份等量Actor更新的PhysX策略，更没有真实机器人数据。由此可以评价本轮跨后端适应效果，但尚无依据确定两个物理引擎的最终性能上限、真实物理准确性或某个接触参数的独立贡献。

## 7. 文件和复现

### 本地来源

- MJLab 145k权重：`/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/omni_precision_joint_20261216_seed0/model_46900.pt`
  - SHA256 `5f57101a6da654ad7afd9de046c4e4b35c83f453a08eeb9bc558e6f227be22a5`
- PhysX直接迁移评测：`/home/yifeiy/rl_quadruped_perceptive_locomotion/logs/go2w_supermimic_adaptation_20261219_XlLTRK/backend_comparison/`
- PhysX正式训练：`/home/yifeiy/rl_quadruped_perceptive_locomotion/logs/go2w_physx_adaptation_20261219_nPb93r/`
  - 冻结源码位于该目录 `source/go2w_supermimic_isaac/`，主要文件为 `environment.py`、`courses.py`、`assets/convert_mjcf.py`、`train.py`、`compare_backends.py`、`core/policy.py`、`core/precision_optimization.py`、`core/learner.py`。
  - 最终权重位于 `train/model_6533.pt`，SHA256 `e03f509f6be5943963c82dea0ff83bc6e10b8b96d76dbdf0958271698fba3094`。
  - 后训练评测位于 `evaluation_58cases_rcVuqZ/`。
- MJLab物理原始轨迹：`/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/external_policy_benchmark/common/`。

源码与数据哈希见[training_provenance.json](data/training_provenance.json)和[provenance.json](data/provenance.json)。所有8个PhysX后训练权重的SHA256已与各自评测manifest交叉核对。

### 提交内文件

- [522条逐项评测结果](data/all_cases.csv)及[9个时间点汇总](data/checkpoint_summary.csv)来自原PhysX评测。
- [平地各单轴命令对应速度和RMSE](data/flat_case_metrics.csv)、[分解误差与轨迹统计](data/analysis_statistics.json)由原始结果自动计算。
- [平地跟踪图 PDF](figures/flat_command_response.pdf)、[30秒侧移轨迹 PDF](figures/low_speed_lateral.pdf)、[训练阶段变化 PDF](figures/adaptation_progress.pdf)均提供PNG版本。所有权重、原始训练日志及NPZ轨迹保存在上述本地artifact目录。
- [analyze.py](analyze.py) 可复现新增表格统计和图形，同时验证历史数据哈希与配对协议。

在本机使用已安装的MJLab Python环境从保存的物理评测数据复算，无需运行训练或重新执行仿真。以下命令已实测。

```bash
cd /home/yifeiy/ws_go2_unilab/supermimic-go2w-reference-reproduction
A=/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction
P=/home/yifeiy/rl_quadruped_perceptive_locomotion/logs
"$A/venv/bin/python" docs/experiments/go2w_mjlab_legged_gym_comparison/analyze.py \
  --direct "$P/go2w_supermimic_adaptation_20261219_XlLTRK/backend_comparison" \
  --adapted "$P/go2w_physx_adaptation_20261219_nPb93r/evaluation_58cases_rcVuqZ" \
  --mujoco-traces "$A/external_policy_benchmark/common"
```
